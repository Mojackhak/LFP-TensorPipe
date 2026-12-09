"""Verify the saved band, phase and native-timeline features in Table S10."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import mne
import numpy as np
import pandas as pd

from lfptensorpipe.app.alignment.service import (
    create_alignment_paradigm,
    finish_alignment_epochs,
    run_align_epochs,
    update_alignment_paradigm,
)
from lfptensorpipe.app.config_store import AppConfigStore
from lfptensorpipe.app.features.derive_defaults import _load_collapse_base_cfg
from lfptensorpipe.app.features.extract_runner import _extract_metric_outputs
from lfptensorpipe.app.features.service import (
    features_derivatives_root,
    run_extract_features,
)
from lfptensorpipe.app.path_resolver import PathResolver, RecordContext
from lfptensorpipe.app.preproc.paths import preproc_step_log_path, preproc_step_raw_path
from lfptensorpipe.app.runlog_store import RunLogRecord, write_run_log
from lfptensorpipe.app.shared.generation_lineage import (
    new_result_generation_id,
    params_with_generation_lineage,
)
from lfptensorpipe.app.tensor.paths import (
    tensor_metric_log_path,
    tensor_metric_tensor_path,
)
from lfptensorpipe.io.pkl_io import load_pkl, save_pkl
from lfptensorpipe.lfp.burst.semantics import burst_value_semantics
from lfptensorpipe.utils.transforms import (
    attach_transform_policy,
    get_transform_policy,
    transform_policy_metadata,
)

SEEDS = tuple(range(42, 62))
TOLERANCE = 1e-12
RAW_RATE = 500
RECORD_SECONDS = 120
SOURCE_DECIM = 12
BURST_DISPLAY_RATE = 20
SOURCE_SAMPLES = RECORD_SECONDS * RAW_RATE // SOURCE_DECIM
FREQUENCIES = np.arange(13.0, 36.0)
FREQUENCY_OFFSET = (FREQUENCIES - 16.5) / 10.0
LOW_BETA = "Low beta"
LOW_BETA_ROW = {"name": LOW_BETA, "start": 13.0, "end": 20.0}
PIECEWISE_SOURCE = ((12, 18, 2), (24, 36, 8))
PIECEWISE_PHASES = {"Full": (0.0, 18.0), "Pre-seam": (5.976, 6.0)}
PIECEWISE_MEANS = {"Full": (6 * 2 + 12 * 8) / 18, "Pre-seam": 2.0}
BURST_PHASES = {"Early": (0.0, 10.0), "Late": (10.0, 20.0), "Clipped": (3.0, 7.0)}
BURST_REFERENCES = {
    "Early": dict(occupancy=40.0, rate=0.2, duration=2.0, mean=4.0),
    "Late": dict(occupancy=50.0, rate=0.1, duration=5.0, mean=9.0),
    "Clipped": dict(occupancy=50.0, rate=0.5, duration=1.0, mean=8.0),
}
BURST_UNITS = {
    "occupancy": "%",
    "rate": "events/s",
    "duration": "s",
    "mean": "threshold multiples",
}


def _piecewise_tensor(seed: int) -> np.ndarray:
    """Cancel adjacent interior perturbations within each retained segment."""
    rng = np.random.default_rng(seed)
    tensor = np.full((1, 1, FREQUENCIES.size, SOURCE_SAMPLES), 10.0)
    for start_s, stop_s, level in PIECEWISE_SOURCE:
        start = start_s * RAW_RATE // SOURCE_DECIM
        stop = stop_s * RAW_RATE // SOURCE_DECIM
        tensor[0, 0, :, start:stop] = (level + FREQUENCY_OFFSET)[:, None]
        perturbation = rng.uniform(
            -0.25, 0.25, size=(FREQUENCIES.size, (stop - start - 2) // 2)
        )
        tensor[0, 0, :, start + 1 : stop - 1 : 2] += perturbation
        tensor[0, 0, :, start + 2 : stop - 1 : 2] -= perturbation
    return tensor


def _burst_tensor(seed: int) -> tuple[np.ndarray, list[dict]]:
    """Move two events within their phase windows and cancel log2 perturbations."""
    rng = np.random.default_rng(seed)
    early = int(rng.integers(15 * RAW_RATE, 16 * RAW_RATE + 1))
    late = int(rng.integers(22 * RAW_RATE, 24 * RAW_RATE + 1))
    events = [
        (11 * RAW_RATE, 14 * RAW_RATE, 2),
        (early, early + RAW_RATE, 32),
        (late, late + 5 * RAW_RATE, 9),
    ]
    tensor = np.zeros((1, 1, 1, RECORD_SECONDS * RAW_RATE))
    first_start, first_end, first_base = events[0]
    cut = 13 * RAW_RATE
    parts = [(first_start, cut, first_base), (cut, first_end, first_base), *events[1:]]
    for start, stop, base in parts:
        perturbation = rng.uniform(-0.25, 0.25, size=(stop - start) // 2)
        tensor[0, 0, 0, start:stop:2] = base * np.exp2(perturbation)
        tensor[0, 0, 0, start + 1 : stop : 2] = base * np.exp2(-perturbation)
    event_records = [
        {"start_sample": start, "stop_sample": stop, "base_amplitude": base}
        for start, stop, base in events
    ]
    return tensor, event_records


def _record_fixture(
    path: Path, piecewise: np.ndarray, burst: np.ndarray
) -> PathResolver:
    """Stage the annotated clock and analytic inputs with accepted lineage."""
    resolver = PathResolver(RecordContext(path, "sub-001", "synthetic"))
    resolver.ensure_record_roots()
    raw = mne.io.RawArray(
        np.zeros((1, RECORD_SECONDS * RAW_RATE)),
        mne.create_info(["ch01"], RAW_RATE),
        verbose="ERROR",
    )
    raw.set_annotations(
        mne.Annotations(
            [12.0, 12.0, 24.0, 10.0],
            [24.0, 6.0, 12.0, 20.0],
            ["clip", "stitch", "stitch", "stack"],
        )
    )
    raw_path = preproc_step_raw_path(resolver, "raw")
    finish_path = preproc_step_raw_path(resolver, "finish")
    raw.save(raw_path, verbose="ERROR")
    copyfile(raw_path, finish_path)
    raw_generation = new_result_generation_id()
    finish_generation = new_result_generation_id()
    for step, artifact, generation, inputs, extra in (
        ("raw", raw_path, raw_generation, {}, {}),
        (
            "finish",
            finish_path,
            finish_generation,
            {"preproc/raw": raw_generation},
            {"source_step": "raw"},
        ),
    ):
        params = params_with_generation_lineage(
            extra, result_generation_id=generation, input_generations=inputs
        )
        write_run_log(
            preproc_step_log_path(resolver, step),
            RunLogRecord(
                step=step,
                completed=True,
                params=params,
                input_path=str(raw_path),
                output_path=str(artifact),
                message="Synthetic annotation clock",
            ),
        )
    for metric, tensor, frequencies, decim, transform in (
        ("raw_power", piecewise, FREQUENCIES.tolist(), SOURCE_DECIM, "none"),
        ("burst", burst, [LOW_BETA], 1, "log10"),
    ):
        target = tensor_metric_tensor_path(resolver, metric, create=True)
        meta = {
            "axes": {
                "epoch": [0],
                "channel": ["ch01"],
                "freq": frequencies,
                "time": np.arange(tensor.shape[-1]) * (decim / RAW_RATE),
            },
            "params": {"decim_eff": decim},
            "value_transform_policy": transform_policy_metadata(
                get_transform_policy(transform)
            ),
        }
        if metric == "burst":
            meta["value_semantics"] = burst_value_semantics()
        save_pkl({"tensor": tensor, "meta": meta}, target)
        params = params_with_generation_lineage(
            {},
            result_generation_id=new_result_generation_id(),
            input_generations={"preproc/finish": finish_generation},
        )
        write_run_log(
            tensor_metric_log_path(resolver, metric, create=True),
            RunLogRecord(
                step=metric,
                completed=True,
                params=params,
                input_path=str(finish_path),
                output_path=str(target),
                message="Analytic synthetic tensor",
            ),
        )
    return resolver


def _extract(
    resolver: PathResolver,
    config: AppConfigStore,
    *,
    trial: str,
    method: str,
    method_params: dict,
    metric: str,
    phases: dict[str, tuple[float, float]],
    time_unit: str,
) -> Path:
    """Run the configured trial and return the directory of saved feature tables."""
    context = resolver.context
    ok, message, _ = create_alignment_paradigm(config, context=context, name=trial)
    if not ok:
        raise RuntimeError(f"{trial} trial creation failed. {message}")
    ok, message = update_alignment_paradigm(
        config, context=context, slug=trial, method=method, method_params=method_params
    )
    if not ok:
        raise RuntimeError(f"{trial} setup failed. {message}")
    ok, message, rows = run_align_epochs(
        context, config_store=config, paradigm_slug=trial, selected_metrics=[metric]
    )
    if not ok or len(rows) != 1:
        raise RuntimeError(f"{trial} expected one aligned epoch. {message}")
    ok, message = finish_alignment_epochs(
        context,
        paradigm_slug=trial,
        picked_epoch_indices=[0],
        selected_metrics=[metric],
    )
    if not ok:
        raise RuntimeError(f"{trial} Finish failed. {message}")
    axes = {
        "time_unit": time_unit,
        "times": [
            {"name": phase, "start": start, "end": end}
            for phase, (start, end) in phases.items()
        ],
        "bands": [LOW_BETA_ROW] if metric == "raw_power" else [],
    }
    enabled = {
        "raw": False,
        "spectral": metric == "raw_power",
        "trace": False,
        "scalar": True,
    }
    ok, message = run_extract_features(
        context,
        config_store=config,
        paradigm_slug=trial,
        axes_by_metric={metric: axes},
        enabled_outputs_by_metric={metric: enabled},
        selected_metrics=[metric],
    )
    if not ok:
        raise RuntimeError(f"{trial} Extract Features failed. {message}")
    return features_derivatives_root(resolver, trial_slug=trial) / metric


def _phase_values(directory: Path, stem: str, phases: dict, *, band: str | None = None):
    table = load_pkl(directory / f"{stem}.pkl")
    if len(table) != len(phases) or set(table["Phase"]) != phases.keys():
        raise ValueError(f"Unexpected phase labels in {directory / stem}.")
    if band is not None and set(table["Band"]) != {band}:
        raise ValueError(f"Unexpected band labels in {directory / stem}.")
    return table.set_index("Phase")["Value"]


def _comparison(observed, reference) -> dict:
    values = np.asarray(observed, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite feature values {values}.")
    error = np.abs(values - reference)
    return {
        "observed": values.tolist(),
        "max_absolute_error": float(error.max()),
        "passed": bool((error <= TOLERANCE).all()),
    }


def _ordinary_means(seed: int, directory: Path) -> list[dict]:
    """Replay the percent-phase section of Table S10 from an aligned tensor."""
    phase = np.linspace(0.0, 100.0, SOURCE_SAMPLES)
    low = 0.5 + phase / 50.0
    high = 4.5 - phase / 50.0
    frequency = FREQUENCIES[:, None]
    profile = np.where(
        frequency <= 20,
        2.5 + (2 * low - 5) * (20 - frequency) / 7,
        2.5 + (2 * high - 5) * (frequency - 20) / 15,
    )
    rng = np.random.default_rng(seed)
    for left, right in ((0, 7), (7, 22)):
        for offset in range(1, (right - left + 1) // 2):
            noise = rng.uniform(-0.25, 0.25, size=phase.size)
            profile[left + offset] += noise
            profile[right - offset] -= noise

    phase_rows = [
        {"name": "A", "start": 0.0, "end": 50.0},
        {"name": "B", "start": 50.0, "end": 100.0},
    ]
    bands = [LOW_BETA_ROW, {"name": "High beta", "start": 20.0, "end": 35.0}]
    observations = []
    for metric, mode, values, reference in (
        ("raw_power", "dB", np.exp2(profile), ((2.0, 4.0), (16.0, 8.0))),
        ("coherence", "fisherz", (profile + 2.0) / 10.0, ((0.3, 0.4), (0.6, 0.5))),
    ):
        channel = "ch01" if metric == "raw_power" else ("ch01", "ch02")
        grid = pd.DataFrame(values, index=FREQUENCIES, columns=phase)
        payload = pd.DataFrame({"Channel": [channel], "Value": [grid]})
        payload.attrs = attach_transform_policy({}, get_transform_policy(mode))
        source = directory / f"{metric}.pkl"
        save_pkl(payload, source)
        result = _extract_metric_outputs(
            metric_key=metric,
            src_path=source,
            deriv_root=directory,
            derive_param_cfg={},
            reducer_cfg={},
            reducer_rule_by_method={},
            collapse_base_cfg=_load_collapse_base_cfg(None),
            alignment_method="linear_warper",
            axis_node={"time_unit": "percent", "times": phase_rows, "bands": bands},
            override_outputs={"raw": False, "spectral": False, "trace": False, "scalar": True},
            reducer_override="mean",
            export_xlsx=False,
        )
        if result.errors:
            raise RuntimeError(f"{metric} ordinary mean failed: {result.errors}")
        output = load_pkl(directory / metric / "mean-scalar.pkl").set_index(["Band", "Phase"])
        for band, expected in zip(bands, reference, strict=True):
            for window, target in zip(phase_rows, expected, strict=True):
                value = float(output.at[(band["name"], window["name"]), "Value"])
                observations.append({
                    "seed": seed,
                    "metric": metric,
                    "band": band["name"],
                    "phase": window["name"],
                    "reference": target,
                    **_comparison(value, target),
                })
    return observations


def _observe_seed(
    path: Path, config: AppConfigStore, seed: int
) -> tuple[list[dict], dict]:
    burst, events = _burst_tensor(seed)
    resolver = _record_fixture(path, _piecewise_tensor(seed), burst)
    piecewise = []
    for trial, method, extra in (
        (
            "clip",
            "pad_warper",
            dict(pad_left=0.0, anno_left=6.0, anno_right=12.0, pad_right=0.0),
        ),
        ("stitch", "concat_warper", {}),
    ):
        directory = _extract(
            resolver,
            config,
            trial=trial,
            method=method,
            metric="raw_power",
            method_params={
                "annotations": [trial],
                "sample_rate": RAW_RATE / SOURCE_DECIM,
                **extra,
            },
            phases=PIECEWISE_PHASES,
            time_unit="s",
        )
        scalar = _phase_values(
            directory, "mean-scalar", PIECEWISE_PHASES, band=LOW_BETA
        )
        spectral = _phase_values(directory, "mean-spectral", PIECEWISE_PHASES)
        for phase, expected in PIECEWISE_MEANS.items():
            spectrum = spectral.loc[phase]
            if not np.array_equal(spectrum.index.to_numpy(), FREQUENCIES):
                raise ValueError(f"Unexpected frequency labels for {trial} {phase}.")
            piecewise.append(
                {
                    "seed": seed,
                    "method": trial,
                    "phase": phase,
                    "mean-scalar": _comparison(scalar.loc[phase], expected),
                    "mean-spectral": _comparison(spectrum, expected + FREQUENCY_OFFSET),
                }
            )

    phases_percent = {
        name: (start * 5, end * 5) for name, (start, end) in BURST_PHASES.items()
    }
    directory = _extract(
        resolver,
        config,
        trial="stack",
        method="stack_warper",
        metric="burst",
        method_params={"annotations": ["stack"], "sample_rate": BURST_DISPLAY_RATE},
        phases=phases_percent,
        time_unit="percent",
    )
    features = {
        reducer: _phase_values(
            directory, f"{reducer}-scalar", BURST_PHASES, band=LOW_BETA
        )
        for reducer in BURST_UNITS
    }
    scores = {
        phase: {
            reducer: _comparison(features[reducer].loc[phase], expected)
            for reducer, expected in references.items()
        }
        for phase, references in BURST_REFERENCES.items()
    }
    return piecewise, {"seed": seed, "events": events, "phases": scores}


def _summary(comparisons: list[dict]) -> dict:
    return {
        "max_absolute_error": max(item["max_absolute_error"] for item in comparisons),
        "passed": sum(item["passed"] for item in comparisons),
        "seeds": len(comparisons),
    }


def _write_results(root: Path, piecewise: list[dict], burst: list[dict]) -> None:
    tables, data = root / "tables", root / "data"
    tables.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    common = {
        "seeds": SEEDS,
        "duration_s": RECORD_SECONDS,
        "tolerance": TOLERANCE,
        "perturbation_range": [-0.25, 0.25],
        "numpy": np.__version__,
    }
    piecewise_summary = [
        {
            "method": method,
            "phase": phase,
            "window_s": PIECEWISE_PHASES[phase],
            "expected_scalar": reference,
            "expected_spectral": (reference + FREQUENCY_OFFSET).tolist(),
            **{
                output: _summary(
                    [
                        item[output]
                        for item in piecewise
                        if item["method"] == method and item["phase"] == phase
                    ]
                )
                for output in ("mean-scalar", "mean-spectral")
            },
        }
        for method in ("clip", "stitch")
        for phase, reference in PIECEWISE_MEANS.items()
    ]
    piecewise_lines = [
        "# Clip and Stitch native piecewise Mean",
        "",
        "Twenty synthetic tensors with seeds 42–61 provide two retained segments at [12, 18) and [24, 36) s. "
        "Their baselines are 2 + g(f) and 8 + g(f), where g(f) = (f − 16.5) / 10. "
        "Opposite interior perturbations cancel within each segment. "
        "The mean-scalar uses Low beta [13, 20) Hz. "
        "The mean-spectral score compares the saved value at each of the 23 frequencies. "
        "Errors are in a.u. and the absolute tolerance is 1e-12.",
        "",
        "| Method | Elapsed phase | Scalar reference | Scalar max error "
        "| Spectral reference | Spectral max error | Seeds passed |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for row in piecewise_summary:
        start, end = row["window_s"]
        reference = row["expected_scalar"]
        scalar, spectral = row["mean-scalar"], row["mean-spectral"]
        passed = sum(
            item["mean-scalar"]["passed"] and item["mean-spectral"]["passed"]
            for item in piecewise
            if item["method"] == row["method"] and item["phase"] == row["phase"]
        )
        piecewise_lines.append(
            f'| {row["method"].title()} | [{start:g}, {end:g}) s | {reference:g} '
            f'| {scalar["max_absolute_error"]:.3g} | {reference:g} + g(f) '
            f'| {spectral["max_absolute_error"]:.3g} | {passed}/{len(SEEDS)} |'
        )
    burst_summary = {
        phase: {
            reducer: _summary([item["phases"][phase][reducer] for item in burst])
            for reducer in BURST_UNITS
        }
        for phase in BURST_PHASES
    }
    burst_lines = [
        "# Native Burst phase scalars",
        "",
        "Twenty 500 Hz native tensors with seeds 42–61 each contain three events. Two onsets vary by seed. "
        "Paired log2-amplitude perturbations preserve the geometric means within each scored window. "
        "Stack Trials maps the source epoch [10, 30) s to 20 s with a 20 Hz display axis. "
        "Each feature entry gives the analytic reference and the maximum absolute "
        "error across seeds in the stated units.",
        "",
        "| Elapsed phase | Occupancy (%) | Rate (events/s) | Mean duration (s) "
        "| Geometric mean amplitude (threshold multiples) | Seeds passed |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for phase, (start, stop) in BURST_PHASES.items():
        cells = [
            f'{BURST_REFERENCES[phase][metric]:g} / {score["max_absolute_error"]:.3g}'
            for metric, score in burst_summary[phase].items()
        ]
        passed = sum(
            all(score["passed"] for score in item["phases"][phase].values())
            for item in burst
        )
        burst_lines.append(
            f"| [{start:g}, {stop:g}) s | "
            + " | ".join(cells)
            + f" | {passed}/{len(SEEDS)} |"
        )
    for name, lines, report in (
        (
            "clip_stitch_piecewise_mean",
            piecewise_lines,
            {
                "tensor_shape": [1, 1, FREQUENCIES.size, SOURCE_SAMPLES],
                "time_step_s": SOURCE_DECIM / RAW_RATE,
                "reduction_domain": "native",
                "frequency_hz": FREQUENCIES.tolist(),
                "source_segments": PIECEWISE_SOURCE,
                "unit": "a.u.",
                "summary": piecewise_summary,
                "observations": piecewise,
            },
        ),
        (
            "native_burst_scalar",
            burst_lines,
            {
                "tensor_shape": [1, 1, 1, RECORD_SECONDS * RAW_RATE],
                "source_rate_hz": RAW_RATE,
                "display_rate_hz": BURST_DISPLAY_RATE,
                "source_epoch_s": [10, 30],
                "phase_windows_s": BURST_PHASES,
                "units": BURST_UNITS,
                "references": BURST_REFERENCES,
                "summary": burst_summary,
                "observations": burst,
            },
        ),
    ):
        detail_name = f"{name}_validation.json"
        lines.extend(["", f"[Seed-level observations](../data/{detail_name})"])
        with (tables / f"{name}_summary.md").open("x", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")
        with (data / detail_name).open("x", encoding="utf-8") as stream:
            json.dump({**common, **report}, stream, indent=2, allow_nan=False)
            stream.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    output = parser.parse_args().output_dir
    ordinary, piecewise, burst = [], [], []
    with TemporaryDirectory(prefix="lfptp-extract-features-") as temporary:
        work = Path(temporary)
        config = AppConfigStore(work / "config")
        for seed in SEEDS:
            piecewise_seed, burst_seed = _observe_seed(work / str(seed), config, seed)
            piecewise.extend(piecewise_seed)
            burst.append(burst_seed)
            ordinary.extend(_ordinary_means(seed, work / str(seed)))
            print(f"Scored seed {seed}", flush=True)
    _write_results(output, piecewise, burst)
    pd.DataFrame(ordinary).to_csv(output / "data" / "beta_phase_means.csv", index=False, mode="x")
    scores = ordinary + [item[kind] for item in piecewise for kind in ("mean-scalar", "mean-spectral")]
    scores.extend(score for item in burst for phase in item["phases"].values() for score in phase.values())
    # A spectrum contributes one comparison per frequency bin in the published table.
    scalar_count = sum(np.size(s["observed"]) for s in scores)
    passed = all(s["passed"] for s in scores)
    print(f"Scored {scalar_count} individual values. All within tolerance: {passed}. Results at {output}")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
