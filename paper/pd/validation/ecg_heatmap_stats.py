"""Score the ECG cleaner parameter grid on paired synthetic LFP inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from functools import partial
import logging
from pathlib import Path
import tempfile
import time
import warnings

import numpy as np
import pandas as pd


SEED, SFREQ, DURATION = 42, 500, 60
CHANNELS = [f"ch{number:02d}" for number in range(1, 9)]
REPLICATES = tuple(range(40, 60))
WAVEFORMS = (
    ("E1", 0, "Clean"),
    ("E1", 40, "Stationary QRS"),
    ("E1", 80, "Stationary QRS"),
    ("E2", 40, "Drifting QRS"),
    ("E2", 80, "Drifting QRS"),
    ("E3", 40, "Full PQRST"),
    ("E3", 80, "Full PQRST"),
)
Z_VALUES = (2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6)
CROPS_UV = (10, 20, 40, 60, 80, 100, 120, 200)
WINDOWS = ((150, 150, False), (200, 200, False), (250, 400, False), (250, 400, True))
RANKS = (1, 2, 3, 4)
PASS_FRACTIONS = (0.85, 0.90, 0.95, 1.00)
AXES = {
    "template": (
        tuple(f"{z:g}" for z in Z_VALUES),
        ("QRS ±150", "QRS ±200", "QRS -250/+400", "PQRST -250/+400"),
    ),
    "svd": (tuple(f"{z:g}" for z in Z_VALUES), tuple(map(str, RANKS))),
    "perceive": (
        tuple(map(str, CROPS_UV)),
        tuple(f"{fraction:.2f}" for fraction in PASS_FRACTIONS),
    ),
}
CELL_KEYS = ["method", "scenario", "waveform", "amplitude_uv", "x_index", "y_index"]
CHANNEL_FILE = "ecg_heatmap_channels.csv.gz"
VALUE_FILE = "ecg_heatmap_values.csv"
REFERENCE_FILE = "ecg_heatmap_reference.csv"
REFERENCE_KEYS = ["replicate", "scenario", "amplitude_uv", "channel"]


@contextmanager
def _new_shard(target):
    """Publish complete scenario/replicate output and protect existing results."""
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        data = Path(tmp) / "data"
        data.mkdir()
        yield data
        data.rename(target)


def configurations():
    for x_index, z_min in enumerate(Z_VALUES):
        detection = {
            "force_orientation": "negative",
            "window_ms": 200.0,
            "min_interpeak_ms": 300.0,
            "peak_height_range": (z_min, np.inf),
        }
        for y_index, (pre, post, pqrst) in enumerate(WINDOWS):
            yield "template", x_index, y_index, dict(
                detection, pre_ms=pre, post_ms=post, pqrst=pqrst
            )
        for y_index, rank in enumerate(RANKS):
            yield "svd", x_index, y_index, dict(
                detection, pre_ms=150.0, post_ms=150.0, pqrst=False, components=rank
            )
    for x_index, crop in enumerate(CROPS_UV):
        for y_index, fraction in enumerate(PASS_FRACTIONS):
            yield "perceive", x_index, y_index, {
                "threshold_v": crop * 1e-6,
                "pass_rate": fraction,
                "min_bpm": 40,
                "max_bpm": 180,
                "enforce_max_interval": True,
            }


def replicate_inputs(replicate):
    """Yield the clean LFP, its spectra and each paired waveform input of one replicate."""
    from lfptensorpipe.ground_truth.ecg import (
        EcgGroundTruthCase,
        e2_modulation,
        generate_b3_base_lfp,
        generate_ecg_case,
        generate_heartbeat_train,
        unit_ecg_train,
    )

    from .ecg_score import spectrum

    n_samples = DURATION * SFREQ
    base = generate_b3_base_lfp(SEED, replicate, CHANNELS, SFREQ, n_samples) * (8 / 20)
    times = generate_heartbeat_train(SEED, replicate, SFREQ, DURATION)
    modulation = e2_modulation(SEED, replicate, times)
    units = {
        "E1": unit_ecg_train(times, SFREQ, n_samples),
        "E2": unit_ecg_train(times, SFREQ, n_samples, modulation=modulation),
        "E3": unit_ecg_train(times, SFREQ, n_samples, full=True),
    }
    clean_spectra = [spectrum(trace, SFREQ, 1.0) for trace in base]
    for scenario, amplitude, waveform in WAVEFORMS:
        case = EcgGroundTruthCase(scenario, amplitude, -int(amplitude > 0))
        data, ecg, truth, bad = generate_ecg_case(case, base, units[scenario], times, SFREQ)
        yield base, clean_spectra, scenario, amplitude, waveform, data, ecg, truth, bad


def score_reference(replicate):
    """Score every uncorrected channel input against its clean LFP."""
    from .ecg_score import spectral_scores, spectrum

    span = [slice(0, DURATION * SFREQ)]
    rows = []
    for _, clean_spectra, scenario, amplitude, _, data, _, _, _ in replicate_inputs(replicate):
        for name, x, clean in zip(CHANNELS, data, clean_spectra):
            spectral = spectral_scores([spectrum(x, SFREQ, 1.0)], [clean], span)
            rows.append({
                "replicate": replicate, "scenario": scenario, "amplitude_uv": amplitude,
                "channel": name,
                "none_lowbeta_mae_db": spectral["lowbeta_mae_db"],
                "none_highbeta_mae_db": spectral["highbeta_mae_db"],
            })
    return rows


def score_replicate(replicate, root):
    import mne

    from lfptensorpipe.preproc.ecg_remover import raw_call_ecgremover

    from .ecg_score import match_events, spectral_scores, spectrum, waveform_scores

    start = time.monotonic()
    mne.set_log_level("ERROR")
    logging.getLogger("lfptensorpipe.preproc.ecg_remover").setLevel(logging.ERROR)
    span = [slice(0, DURATION * SFREQ)]
    info = mne.create_info(CHANNELS, SFREQ, ch_types="dbs")
    settings = tuple(configurations())
    rows = []

    for base, clean_spectra, scenario, amplitude, waveform, data, ecg, truth, bad in replicate_inputs(replicate):
        raw = mne.io.RawArray(data, info, verbose=False)
        valid_truth = np.ones(truth.size, dtype=bool)
        bypass_scores = {}
        for method, x_index, y_index, overrides in settings:
            events, diagnostics = {}, {}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                cleaned, _ = raw_call_ecgremover(
                    raw, method, CHANNELS, verbose=False,
                    _events_out=events, _diagnostics_out=diagnostics, **overrides,
                )
            run_warnings = " | ".join(sorted({str(item.message) for item in caught}))
            for i, (name, y, diag) in enumerate(
                zip(CHANNELS, cleaned.get_data(), diagnostics["channel_diagnostics"])
            ):
                detected = events[name]["detected"]
                hits = np.count_nonzero(match_events(truth, detected, SFREQ, 20.0) >= 0)
                changed = not np.array_equal(y, data[i])
                if changed or i not in bypass_scores:
                    recovery, _ = waveform_scores(
                        y, base[i], ecg, truth, valid_truth, bad[i], SFREQ, scenario == "E3",
                    )
                    spectral = spectral_scores(
                        [spectrum(y, SFREQ, 1.0)], [clean_spectra[i]], span
                    )
                    if not changed:
                        bypass_scores[i] = recovery, spectral
                else:
                    recovery, spectral = bypass_scores[i]
                rows.append({
                    "replicate": replicate, "scenario": scenario, "waveform": waveform,
                    "amplitude_uv": amplitude, "method": method, "channel": name,
                    "x_index": x_index, "y_index": y_index,
                    "tp": hits, "fp": len(detected) - hits, "fn": truth.size - hits,
                    "detected": len(detected), "corrected": len(events[name]["corrected"]),
                    "changed": changed, "unchanged_reason": diag["unchanged_reason"],
                    "run_warnings": run_warnings, "qrs_atten_db": recovery["atten_db"],
                    "lowbeta_mae_db": spectral["lowbeta_mae_db"],
                    "highbeta_mae_db": spectral["highbeta_mae_db"],
                    "p_uv": recovery["p_uv"], "t_uv": recovery["t_uv"],
                })

    with _new_shard(root / "replicates" / f"rep-{replicate}") as folder:
        pd.DataFrame(rows).to_csv(folder / CHANNEL_FILE, index=False)
    return f"Scored replicate {replicate}: {len(rows):,} channel results in {time.monotonic() - start:.1f} s"


def summarize(root):
    channels = pd.concat([
        pd.read_csv(root / "replicates" / f"rep-{replicate}" / CHANNEL_FILE, float_precision="round_trip")
        for replicate in REPLICATES
    ], ignore_index=True)
    reference = pd.read_csv(root / REFERENCE_FILE, float_precision="round_trip")
    scored = channels.merge(reference, on=REFERENCE_KEYS, how="left", validate="many_to_one")
    if scored[["none_lowbeta_mae_db", "none_highbeta_mae_db"]].isna().any().any():
        raise ValueError("The uncorrected reference does not cover every channel result.")
    scored["beta_reduction_db"] = (
        scored[["none_lowbeta_mae_db", "none_highbeta_mae_db"]].max(axis=1)
        - scored[["lowbeta_mae_db", "highbeta_mae_db"]].max(axis=1)
    )
    expected_cells = len(WAVEFORMS) * sum(len(x) * len(y) for x, y in AXES.values())
    groups = scored.groupby(CELL_KEYS + ["replicate"], sort=True)
    if len(groups) != expected_cells * len(REPLICATES) or not groups["channel"].nunique().eq(len(CHANNELS)).all():
        raise ValueError("The channel table does not cover the full heatmap grid.")

    recovery = ["qrs_atten_db", "lowbeta_mae_db", "highbeta_mae_db", "beta_reduction_db", "p_uv", "t_uv"]
    per_rep = groups[recovery].median()
    tp, fp, fn = (groups[key].sum() for key in ("tp", "fp", "fn"))
    denom = 2 * tp + fp + fn
    per_rep["r_peak_f1"] = (2 * tp / denom).where(tp + fn > 0)
    cells = per_rep[recovery].groupby(level=CELL_KEYS).median()
    cells["r_peak_f1"] = per_rep["r_peak_f1"].groupby(level=CELL_KEYS).mean()
    cells["beta_psd_mae_db"] = cells[["lowbeta_mae_db", "highbeta_mae_db"]].max(axis=1)
    cells = cells.reset_index()
    cells["x_value"] = [AXES[m][0][x] for m, x in zip(cells.method, cells.x_index)]
    cells["y_value"] = [AXES[m][1][y] for m, y in zip(cells.method, cells.y_index)]
    with (root / CHANNEL_FILE).open("xb") as output:
        channels.to_csv(output, index=False, compression="gzip")
    cells.to_csv(root / VALUE_FILE, index=False, mode="x")
    print(f"Summarized {len(channels):,} channel results into {len(cells)} cells.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "reference", "summarize"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--replicate", type=int, action="append", choices=REPLICATES)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "summarize":
        summarize(args.output_root)
        return

    selected = args.replicate or REPLICATES
    if args.stage == "reference":
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = [row for result in pool.map(score_reference, selected) for row in result]
        pd.DataFrame(rows).to_csv(args.output_root / REFERENCE_FILE, index=False, mode="x")
        print(f"Scored {len(rows):,} uncorrected channel inputs.")
        return

    run = partial(score_replicate, root=args.output_root)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, replicate) for replicate in selected]
        for result in as_completed(futures):
            print(result.result(), flush=True)


if __name__ == "__main__":
    main()
