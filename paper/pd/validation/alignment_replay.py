"""Replay the numerical checks for Figure S19 and Tables S6–S10."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import NamedTuple

import mne
import numpy as np

from lfptensorpipe.app.alignment.method_params import validate_alignment_method_params
from lfptensorpipe.app.alignment.warper_builder import (
    _build_warper,
    _resolve_target_duration_s,
    _resolve_target_n_samples,
)
from paper.pd.validation.alignment_fixed_windows import WINDOWS, compare_windows

METHODS = {
    "stitch_trials": "concat_warper",
    "line_up_key_events": "linear_warper",
    "clip_around_event": "pad_warper",
    "stack_trials": "stack_warper",
    "cue_response": "linear_warper",
}


class _Run(NamedTuple):
    name: str
    parameters: dict
    expected_epochs: list
    truth: np.ndarray
    axis: np.ndarray


def _runs(group, manifest, validation, outputs):
    """Read the decisions and analytic references stored by each benchmark."""
    if group == "line_up_key_events":
        checks = [
            ("baseline", validation["baseline"]),
            ("original_timing", validation["original_timing"]),
            *((row["name"], row) for row in validation["parameter_checks"]),
        ]
        aligned = outputs["aligned_timing_truth"]
        phase = outputs["phase_percent"]
        for name, check in checks:
            truth = (
                outputs["original_timing_truth"]
                if name == "original_timing"
                else np.broadcast_to(aligned, check["shape"])
            )
            yield _Run(
                name,
                check["effective_method_parameters"],
                check["accepted_pairs_samples"],
                truth,
                phase,
            )
    elif group == "cue_response":
        pairs = {case["name"]: case["pair_labels"] for case in manifest["cue_cases"]}
        for row in manifest["runs"]:
            name = row["name"]
            params = {
                "drop_bad": row["drop_bad"],
                "drop_fields": ["bad", "edge"],
                "sample_rate": validation["alignment_runs"][name][
                    "requested_output_rate_hz"
                ],
                "cue_response": {
                    **manifest["target_defaults"],
                    **row["settings"],
                    "event_pairs": [pairs[key] for key in row["pairs"]],
                },
            }
            labels = [pairs[key]["response_label"] for key in row["expected"]]
            yield _Run(
                name,
                params,
                labels,
                outputs[name + "_reference"],
                outputs[name + "_time_s"],
            )
    else:
        bounds_key = (
            "merged_segments_raw_samples"
            if group == "stitch_trials"
            else "pairs_raw_samples"
        )
        axis_suffix = "_percent" if group == "stack_trials" else "_time_s"
        for name, params in manifest["run_parameters"].items():
            yield _Run(
                name,
                params,
                validation[name][bounds_key],
                outputs[name + "_truth"],
                outputs[name + axis_suffix],
            )


def _recording_clocks(group: str, manifest: dict, annotations_path: Path):
    """Build two Raw origins using the same record-relative annotation ledger."""
    with annotations_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if group == "cue_response":
        rate, length = manifest["raw_rate_hz"], manifest["raw_n_samples"]
        starts = np.array([int(row["start_raw_sample"]) for row in rows])
        durations = np.array([int(row["end_raw_sample"]) for row in rows]) - starts
        labels = [row["label"] for row in rows]
    else:
        length_key = (
            "source_sample_count"
            if group == "line_up_key_events"
            else "raw_sample_count"
        )
        rate, length = manifest["source_rate_hz"], manifest[length_key]
        starts = np.array([int(row["start_sample"]) for row in rows])
        durations = np.array([int(row["duration_samples"]) for row in rows])
        labels = [row["description"] for row in rows]

    annotations = mne.Annotations(starts / rate, durations / rate, labels)
    for first_samp in (0, 500_003):
        raw = mne.io.RawArray(
            np.zeros((1, length)),
            mne.create_info(["synthetic"], rate),
            first_samp=first_samp,
            verbose=False,
        )
        raw.set_annotations(annotations)
        yield raw


def _check_run(raw, method, run, tensor, source_times, decimation):
    rate = raw.info["sfreq"]
    call = dict(method=method, method_params=run.parameters)
    epochs, warp = _build_warper(raw, **call)
    selected = epochs["ALL"]
    if "cue_response" in run.parameters:
        np.testing.assert_array_equal([e.label for e in selected], run.expected_epochs)
    else:
        spans = (
            selected[0].intervals_s
            if method == "concat_warper"
            else [(e.start_t, e.end_t) for e in selected]
        )
        np.testing.assert_array_equal(
            np.rint(np.asarray(spans) * rate), run.expected_epochs
        )

    count = (
        None
        if run.name == "native_copy"
        else _resolve_target_n_samples(epochs_by_label=epochs, **call)
    )
    kwargs = {"source_times": source_times} if method == "linear_warper" else {}
    values, axis, _ = warp(tensor, sr=rate / decimation, n_samples=count, **kwargs)
    if method in ("concat_warper", "pad_warper") or "cue_response" in run.parameters:
        axis = axis / 100 * _resolve_target_duration_s(epochs_by_label=epochs, **call)
    np.testing.assert_allclose(axis, run.axis, rtol=0, atol=1e-12)
    np.testing.assert_allclose(values, run.truth, rtol=0, atol=1e-12, equal_nan=True)
    finite = np.isfinite(run.truth)
    error = float(np.max(np.abs(values[finite] - run.truth[finite]), initial=0))
    return error, values, axis


def _check_invalid_pairs(raw, manifest):
    """Check the three rejected pairings in Table S7 at their stated stages."""
    checks = manifest["malformed_pair_checks"]
    for name, expected in checks.items():
        params = {
            "sample_rate": manifest["raw_rate_hz"] / manifest["decimation"],
            "drop_bad": True,
            "cue_response": {
                **manifest["target_defaults"],
                "event_pairs": [expected["labels"]],
            },
        }
        valid, normalized, message = validate_alignment_method_params(
            "linear_warper", params, annotation_labels=list(raw.annotations.description)
        )
        stage = "configuration"
        if valid:
            stage = "warper"
            try:
                _build_warper(raw, method="linear_warper", method_params=normalized)
            except ValueError as exc:
                message = str(exc)
            else:
                raise AssertionError(f"{name} unexpectedly produced a warper")
        if stage != expected["stage"] or expected["message"] not in message:
            raise AssertionError(f"{name} failed at {stage} with {message}")
    print(f"cue_response: {len(checks)} invalid pairings rejected as expected")


def _load_inputs(data: Path):
    """Read the same fixture for the numerical replay and Figure S19."""
    manifest = json.loads((data / "fixture_manifest.json").read_text())
    validation = json.loads((data / "validation.json").read_text())
    with np.load(data / "input_tensor.npz", allow_pickle=False) as inputs:
        return manifest, validation, inputs["tensor"][0], inputs["time_s"]


def replay(directory: Path, *, windows=None) -> tuple[int, float]:
    group = directory.name
    data = directory / "data"
    manifest, validation, tensor, times = _load_inputs(data)
    clocks = tuple(_recording_clocks(group, manifest, data / "annotations.csv"))
    if group == "cue_response":
        _check_invalid_pairs(clocks[0], manifest)

    count, max_error = 0, 0.0
    with np.load(data / "alignment_outputs.npz", allow_pickle=False) as outputs:
        for run in _runs(group, manifest, validation, outputs):
            for raw in clocks:
                error, values, axis = _check_run(
                    raw, METHODS[group], run, tensor, times, manifest["decimation"]
                )
                max_error = max(error, max_error)
                key = (group, run.name)
                if windows is not None and raw.first_samp == 0 and key in WINDOWS:
                    rate = raw.info["sfreq"] / manifest["decimation"]
                    windows[key] = tensor[0, 0], rate, values, axis
            count += 1
    return count, max_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        required=True,
        type=Path,
        help="Directory created by alignment_generate or the original study archive.",
    )
    parser.add_argument(
        "--fieldtrip-root", type=Path, help="Also run ft_redefinetrial via MATLAB."
    )
    parser.add_argument(
        "--comparison-dir", type=Path, help="Save fixed windows in a fresh directory."
    )
    args = parser.parse_args()
    windows = {}
    for group in METHODS:
        runs, error = replay(args.archive / group, windows=windows)
        print(
            f"{group}: {runs} runs matched, maximum finite error {error:.3g} across both raw origins"
        )
    compare_windows(windows, args.fieldtrip_root, args.comparison_dir)


if __name__ == "__main__":
    main()
