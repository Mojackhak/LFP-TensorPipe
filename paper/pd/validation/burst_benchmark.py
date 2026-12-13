"""Generate, run, and archive the paired synthetic Burst B4 experiment."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from functools import partial
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from lfptensorpipe.ground_truth.burst import (
    BACKGROUND_RMS_UV,
    BAND_HZ,
    BAND_NAME,
    CARRIER_HZ,
    CHANNEL,
    COMPANION_BAND_HZ,
    COMPANION_CARRIER_HZ,
    DURATION_REFERENCE_HZ,
    HALF_LABELS,
    HALF_MARGIN_S,
    HALF_SAMPLES,
    MINIMUM_GAP_S,
    SFREQ,
    SNR_DB,
    TAPER_FRACTION,
    generate_burst_record,
)
from lfptensorpipe.ground_truth.common import derive_seed, export_gt_bundle
from lfptensorpipe.io.burst_thresholds import (
    build_burst_threshold_payload,
    load_burst_threshold_json,
    select_burst_threshold_subset,
    write_burst_threshold_json,
)
from lfptensorpipe.lfp.burst.grid import grid

from .burst_stats import score_comparison, short_detection_count, write_summaries

DEFAULT_ROOT = Path("build/benchmarks/build_tensor/burst")
METHOD_LABELS = {
    "hilbert-iir": "Hilbert IIR",
    "hilbert-fir": "Hilbert FIR",
    "morlet": "Morlet",
    "multitaper": "Multitaper",
}
COMPARISONS = (("A", 0, 0), ("B", 1, 0), ("C", 1, 1))
_BANDS = {BAND_NAME: BAND_HZ}


@dataclass(frozen=True)
class BurstConfig:
    seed: int
    replicates: list[int]
    percentile: float
    min_cycles: float
    max_cycles: float | None
    threshold_only_min_cycles: float
    minimum_iou: float
    methods: dict[str, dict]


BURST_PROTOCOL = BurstConfig(
    seed=20261130,
    replicates=list(range(1, 21)),
    percentile=75.0,
    min_cycles=2.0,
    max_cycles=None,
    threshold_only_min_cycles=0.03,
    minimum_iou=0.5,
    methods={
        "hilbert-iir": {
            "method": "hilbert",
            "hilbert_filter_method": "iir",
            "hilbert_edge_tolerance_pct": 10.0,
        },
        "hilbert-fir": {
            "method": "hilbert",
            "hilbert_filter_method": "fir",
            "hilbert_edge_tolerance_pct": 10.0,
        },
        "morlet": {"method": "morlet", "morlet_n_cycles": 7.0, "freq_step_hz": 1.0},
        "multitaper": {
            "method": "multitaper",
            "mt_n_cycles": 7.0,
            "mt_time_bandwidth_product": 4.0,
            "freq_step_hz": 1.0,
        },
    },
)


def read_burst_protocol(data: Path) -> BurstConfig:
    """Read the actual seed selection and estimator settings for this run."""
    return BurstConfig(**json.loads((data / "burst_protocol.json").read_text(encoding="utf-8")))


def _export_input(destination, replicate, seed, truth):
    half_s = HALF_SAMPLES / SFREQ
    raw = mne.io.RawArray(
        truth.voltage_v[None, :],
        mne.create_info([CHANNEL], SFREQ, ch_types="dbs"),
        verbose="ERROR",
    )
    raw.set_annotations(
        mne.Annotations([0.0, half_s], [half_s, half_s], list(HALF_LABELS))
    )
    bundle = export_gt_bundle(
        destination,
        "ground_truth",
        raw=raw,
        fif_format="double",
        metadata={
            "replicate": replicate,
            "seed": seed,
            "sample_rate_hz": SFREQ,
            "duration_s": 2 * half_s,
            "voltage_unit": "V",
            "channel": CHANNEL,
            "band": BAND_NAME,
            "band_hz": BAND_HZ,
            "carrier_hz": CARRIER_HZ,
            "companion_band_hz": COMPANION_BAND_HZ,
            "companion_carrier_hz": COMPANION_CARRIER_HZ,
            "duration_reference_hz": DURATION_REFERENCE_HZ,
            "background_exponent": 1.5,
            "background_rms_uv": BACKGROUND_RMS_UV,
            "background_calibration_hz": [1.0, 100.0],
            "snr_db": dict(zip(HALF_LABELS, SNR_DB, strict=True)),
            "gt_occupancy_pct": [
                float(100 * mask.mean()) for mask in np.split(truth.gt_burst_mask, 2)
            ],
            "half_margin_s": HALF_MARGIN_S,
            "packet_minimum_gap_s": MINIMUM_GAP_S,
            "tukey_taper_fraction": TAPER_FRACTION,
        },
        arrays={
            "background_v": truth.background_v,
            "injected_envelope_v": truth.injected_envelope_v,
            "companion_envelope_v": truth.companion_envelope_v,
            "gt_burst_mask": truth.gt_burst_mask,
        },
    )
    pd.DataFrame(truth.events).to_csv(destination / "events.csv", index=False)
    return mne.io.read_raw_fif(bundle["fif"], preload=True, verbose="ERROR")


def _check_threshold_replay(compute, estimate, metadata, destination, config):
    thresholds = metadata["qc"]["thresholds"]
    signature = metadata["params"]["estimator_signature"]
    file_path = destination / "thresholds.json"
    payload = build_burst_threshold_payload(
        channels=[CHANNEL],
        bands=_BANDS,
        values=thresholds,
        estimator=signature,
    )
    write_burst_threshold_json(payload, file_path)
    restored, _ = select_burst_threshold_subset(
        load_burst_threshold_json(file_path),
        channels=[CHANNEL],
        bands=_BANDS,
        estimator=signature,
    )
    replay, replay_metadata = compute(
        thresholds=restored,
        min_cycles=config.min_cycles,
        max_cycles=config.max_cycles,
    )
    threshold_equal = np.array_equal(thresholds, replay_metadata["qc"]["thresholds"])
    missing_equal = np.array_equal(np.isnan(estimate), np.isnan(replay))
    tensor_equal = np.array_equal(estimate, replay, equal_nan=True)
    if not (threshold_equal and tensor_equal):
        raise RuntimeError(f"Burst threshold replay differs for {file_path}.")
    return {
        "threshold_equal": threshold_equal,
        "nan_mask_equal": missing_equal,
        "tensor_equal": tensor_equal,
        "max_abs_tensor_diff": float(np.nanmax(np.abs(estimate - replay))),
        "guard_samples": metadata["params"]["edge_guard_samples_by_band"][0],
    }


def _evaluate_method(raw, options, config, destination):
    compute = partial(
        grid,
        raw,
        bands=_BANDS,
        percentile=config.percentile,
        decim=1,
        baseline_match="exact",
        baseline_fallback="raise",
        **options,
    )
    accepted = {}
    valid = np.ones(raw.n_times, dtype=bool)
    threshold_values = []
    for half in HALF_LABELS:
        primary, metadata = compute(
            baseline_keep=[half],
            min_cycles=config.min_cycles,
            max_cycles=config.max_cycles,
        )
        thresholds = metadata["qc"]["thresholds"]
        threshold_values.append(float(thresholds[0, 0]))
        if half == HALF_LABELS[0]:
            audit = _check_threshold_replay(
                compute, primary, metadata, destination, config
            )
        reference, _ = compute(
            thresholds=thresholds,
            min_cycles=config.threshold_only_min_cycles,
            max_cycles=None,
        )
        gated, _ = compute(
            thresholds=thresholds, min_cycles=config.min_cycles, max_cycles=None
        )
        for name, tensor in (
            ("recovery", primary),
            ("threshold_only", reference),
            ("minimum", gated),
        ):
            values = tensor[0, 0, 0]
            valid &= np.isfinite(values)
            accepted[(half, name)] = values > 1.0
    return accepted, valid, threshold_values, audit


def _compute_seed(replicate, config, destination):
    rng_seed = derive_seed(config.seed, "burst", replicate)
    truth = generate_burst_record(rng_seed)
    seed_root = destination / f"seed-{replicate:02d}"
    raw = _export_input(seed_root, replicate, rng_seed, truth)
    methods = {
        name: _evaluate_method(raw, config.methods[name], config, seed_root / name)
        for name in METHOD_LABELS
    }
    common = np.logical_and.reduce([result[1] for result in methods.values()])
    offsets = common[:HALF_SAMPLES] & common[HALF_SAMPLES:]
    short_intervals = [
        [
            (
                row["onset_sample"] - index * HALF_SAMPLES,
                row["offset_sample"] - index * HALF_SAMPLES,
            )
            for row in truth.events
            if row["event_class"] == "short_transient" and row["half"] == half
        ]
        for index, half in enumerate(HALF_LABELS)
    ]
    rows = []
    audits = []
    output_masks = {"common_valid_offsets": offsets}
    for name, (accepted, valid, thresholds, audit) in methods.items():
        audits.append({"seed": replicate, "method": name, **audit})
        output_masks[f"{name}_valid"] = valid
        output_masks.update(
            {f"{name}_{half}_{gate}": mask for (half, gate), mask in accepted.items()}
        )
        for comparison, half_index, threshold_index in COMPARISONS:
            baseline = HALF_LABELS[threshold_index]
            support = slice(half_index * HALF_SAMPLES, (half_index + 1) * HALF_SAMPLES)
            scores = score_comparison(
                truth.gt_burst_mask[support],
                accepted[(baseline, "recovery")][support],
                offsets,
                sfreq=SFREQ,
                minimum_iou=config.minimum_iou,
            )
            n_before = short_detection_count(
                accepted[(baseline, "threshold_only")][support] & offsets,
                short_intervals[half_index],
            )
            n_after = short_detection_count(
                accepted[(baseline, "minimum")][support] & offsets,
                short_intervals[half_index],
            )
            rows.append(
                {
                    "seed": replicate,
                    "method": name,
                    "comparison": comparison,
                    "half": HALF_LABELS[half_index],
                    "snr_db": SNR_DB[half_index],
                    "threshold_source": baseline,
                    "threshold_magnitude": thresholds[threshold_index],
                    **scores,
                    "short_injections_n": len(short_intervals[half_index]),
                    "short_threshold_only_n": n_before,
                    "short_gated_n": n_after,
                    "short_removed_n": n_before - n_after,
                }
            )
    np.savez_compressed(seed_root / "detection_masks.npz", **output_masks)
    return rows, audits


def compute(root: Path, replicates: list[int] | None) -> Path:
    """Run the selected seeds on each estimator and record their settings."""
    config = BURST_PROTOCOL
    selected = config.replicates if replicates is None else replicates
    if (
        not selected
        or len(set(selected)) != len(selected)
        or set(selected) - set(config.replicates)
    ):
        raise ValueError(
            "Choose distinct replicate IDs from the benchmark configuration."
        )
    if set(config.methods) != set(METHOD_LABELS):
        raise ValueError("The benchmark requires the four declared Burst methods.")
    root.mkdir(parents=True, exist_ok=False)
    data_dir = root / "data"
    data_dir.mkdir()
    recipe = {**asdict(config), "replicates": list(selected)}
    (data_dir / "burst_protocol.json").write_text(
        json.dumps(recipe, indent=2) + "\n", encoding="utf-8"
    )
    rows = []
    audits = []
    for replicate in selected:
        seed_rows, seed_audits = _compute_seed(replicate, config, data_dir)
        rows.extend(seed_rows)
        audits.extend(seed_audits)
        print(
            f"Seed {replicate:02d}: {len(seed_rows)} scores and four exact threshold replays",
            flush=True,
        )
    scores = pd.DataFrame(rows)
    scores.to_csv(data_dir / "seed_scores.csv", index=False)
    pd.DataFrame(audits).to_csv(data_dir / "threshold_replay.csv", index=False)
    write_summaries(scores, data_dir)
    return root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--replicate", type=int, action="append")
    args = parser.parse_args(argv)
    print(compute(args.output_root, args.replicate))


if __name__ == "__main__":
    main()
