"""Prepare the shared Figure 5B and S11G line-noise example."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

CASE_ID = "f2_60_stationary_20_00"
SFREQ = 500.0
WINDOW_SAMPLES = tuple(round(t * SFREQ) for t in (30.000, 30.100))
TARGETS_HZ = (50.0, 100.0, 150.0)
INPUT = "Input"
CLEAN = "Clean"
PALETTE = {INPUT: "#E64B35", CLEAN: "#4DBBD5", "OFF": "#00A087", "ON": "#3C5488"}
LINE_STYLES = {CLEAN: ":", "ON": "--"}
LINE_WIDTHS = {INPUT: 0.60, CLEAN: 0.60, "OFF": 0.85, "ON": 0.85}
HARMONIC_MARKERS = {
    CLEAN: dict(marker="o", markersize=5.0, markerfacecolor="none", markeredgewidth=0.45),
    "OFF": dict(marker="s", markersize=3.2, markerfacecolor="none", markeredgewidth=0.45),
    "ON": dict(marker="o", markersize=1.7, markeredgewidth=0),
}


def calibrated_case(benchmark: Path, case_id: str):
    with np.load(benchmark / "inputs" / f"{case_id}.npz") as source:
        clean = source["s"]
        injected = source["i"]

    n_samples = clean.shape[-1]
    frequency = np.fft.rfftfreq(n_samples, d=1 / SFREQ)
    calibration_band = (frequency >= 1) & (frequency <= 100)
    band_component = np.fft.irfft(
        np.fft.rfft(clean, axis=-1) * calibration_band, n=n_samples, axis=-1
    )
    scale = 8e-6 / np.sqrt(np.mean(band_component**2, axis=-1))
    return clean * scale[:, None], injected * scale[:, None], scale


def apply_removepli_entered_frequency(raw, limit_over_subtraction):
    from lfptensorpipe.preproc.filter import finalize_reviewed_lfp_filter
    from paper.pd.validation.filter_f2 import notch_model

    spec = notch_model("removepli", limit_over_subtraction)
    spec["params_by_method"]["removepli"]["frequency_initialization"] = "nominal"
    filtered, _ = finalize_reviewed_lfp_filter(
        raw,
        reviewed_annotations=raw.annotations,
        reviewed_bads=[],
        l_freq=None,
        h_freq=None,
        notches=TARGETS_HZ,
        notch_widths=1.0,
        isolate_bad_boundaries=False,
        mark_filter_edges=False,
        notch_model=spec,
        n_jobs=1,
    )
    return filtered.get_data()


def example_waveforms(benchmark: Path):
    from paper.pd.validation.filter_f2 import MODELS, apply_method
    from paper.pd.validation.filter_io import raw_for

    clean, injected, scale = calibrated_case(benchmark, CASE_ID)
    contaminated = clean + injected
    raw = raw_for(contaminated, SFREQ)

    waveforms = {"input": contaminated[0], "clean_lfp": clean[0]}
    for model in MODELS:
        for state in ("off", "on"):
            method = f"{model}_{state}"
            if model == "removepli":
                waveforms[method] = apply_removepli_entered_frequency(raw, state == "on")[0]
            else:
                waveforms[method] = apply_method(raw, method, TARGETS_HZ)[0]

    return waveforms, injected[0], scale


def shared_y_axis(values):
    lower = 10 * int(np.floor((values.min() - 1) / 10))
    upper = 10 * int(np.ceil((values.max() + 1) / 10))
    return (lower, upper), tuple(range(lower, upper + 1, 10))


def example_facets():
    from paper.pd.validation.filter_f2 import MODELS

    facets = {}
    for model in MODELS:
        facets[model] = {
            INPUT: "input",
            CLEAN: "clean_lfp",
            "OFF": f"{model}_off",
            "ON": f"{model}_on",
        }
    return facets


def example_panel_data(waveforms):
    from paper.pd.validation.filter_f2 import spectrum

    signals = np.stack(list(waveforms.values()))
    start, stop = WINDOW_SAMPLES
    time_ms = np.arange(stop - start) * (1000 / SFREQ)
    time_uv = signals[:, start:stop] * 1e6

    full_frequency = np.fft.rfftfreq(signals.shape[-1], d=1 / SFREQ)
    display = (full_frequency >= 1) & (full_frequency <= 200)
    frequency = full_frequency[display]
    psd_db = 10 * np.log10(spectrum(signals, SFREQ)[:, display] * 1e12)
    return {
        "Time domain": (time_ms, dict(zip(waveforms, time_uv)), shared_y_axis(time_uv)),
        "PSD": (frequency, dict(zip(waveforms, psd_db)), shared_y_axis(psd_db)),
    }


def prepare_example(benchmark: Path, output: Path):
    example_path = output / "line_noise_example.npz"
    if example_path.exists():
        raise FileExistsError(example_path)
    waveforms, injected, scale = example_waveforms(benchmark)
    np.savez_compressed(
        example_path,
        **waveforms,
        frequency_initialization="nominal",
        injected_line_noise=injected,
        source_case=CASE_ID,
        channel="ch01",
        sfreq=SFREQ,
        calibration_band_hz=(1.0, 100.0),
        target_rms_uv=8.0,
        channel_calibration_scale=scale,
        window_samples=WINDOW_SAMPLES,
        targets_hz=TARGETS_HZ,
    )
    print(example_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    args.output.mkdir(parents=True, exist_ok=True)
    prepare_example(args.benchmark, args.output)


if __name__ == "__main__":
    main()
