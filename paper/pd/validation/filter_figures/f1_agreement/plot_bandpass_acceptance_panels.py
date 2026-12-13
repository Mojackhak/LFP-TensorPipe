"""Render the standalone F1 response-error and sample-alignment panels."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from scipy import signal
from .plot_bandpass_psd_panels import (
    BLUE,
    FIELDTRIP,
    FREQUENCY_LIMITS,
    MARGIN,
    TENSORPIPE,
    bandpass_outputs,
    render_panel,
)


def normalized_xcorr(a, b):
    a, b = a - a.mean(), b - b.mean()
    lags = signal.correlation_lags(len(a), len(b))
    corr = signal.correlate(a, b, mode="full", method="fft")
    corr /= np.linalg.norm(a) * np.linalg.norm(b)
    peak = int(lags[np.argmax(corr)])
    return lags, corr, peak


def response_error(benchmark: Path):
    records = pd.read_pickle(benchmark / "filter_f1_response.pkl")
    impulse = next(
        record for record in records
        if record["kind"] == "impulse" and record["method"] == "TensorPipe"
    )
    theory = next(record for record in records if record["kind"] == "theory")
    frequency = impulse["frequency"]
    np.testing.assert_array_equal(frequency, theory["frequency"])
    low, high = FREQUENCY_LIMITS
    passband = (frequency >= low) & (frequency <= high)
    error = np.abs(impulse["response"][passband] - theory["response"][passband])
    acceptance = pd.read_csv(benchmark / "filter_acceptance.csv").set_index("check")
    criterion = acceptance.loc["F1 centered impulse"]
    np.testing.assert_allclose(error.max(), criterion["observed"], rtol=1e-12, atol=0)
    return frequency[passband], error, float(criterion["upper_bound"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    args.output.mkdir(parents=True, exist_ok=True)

    error_path = args.output / "bandpass_response_error.pdf"
    alignment_path = args.output / "bandpass_sample_alignment.pdf"
    if error_path.exists() or alignment_path.exists():
        raise FileExistsError("Choose an output directory without the two acceptance PDFs.")

    frequency, error, tolerance = response_error(args.benchmark)
    error_label = "Complex response error"
    render_panel(
        frequency,
        {error_label: error},
        {error_label: BLUE},
        "Complex response\nerror",
        (1e-17, 3e-10),
        (1e-16, 1e-14, 1e-12, 1e-10),
        error_path,
        x_ticks=(1, 50, 100, 150, 200),
        x_log=False,
        y_log=True,
        y_tick_labels=("10⁻¹⁶", "10⁻¹⁴", "10⁻¹²", "10⁻¹⁰"),
        horizontal_lines=[tolerance],
        hline_style="--",
    )

    paired_v, sfreq = bandpass_outputs(args.benchmark)
    tensorpipe, fieldtrip = paired_v[:, MARGIN:-MARGIN]
    lags, correlation, peak = normalized_xcorr(fieldtrip, tensorpipe)
    shown = np.abs(lags) <= 8
    pair_label = f"{FIELDTRIP} vs {TENSORPIPE}"
    render_panel(
        lags[shown],
        {pair_label: correlation[shown]},
        {pair_label: BLUE},
        "Normalized\ncross-correlation",
        (0.55, 1.05),
        (0.6, 0.7, 0.8, 0.9, 1.0),
        alignment_path,
        x_label="Lag (samples)",
        x_limits=(-8.5, 8.5),
        x_ticks=(-8, -4, 0, 4, 8),
        x_log=False,
        vertical_lines=[0.0],
        mark_samples=True,
    )
    print(f"Maximum complex response error {error.max():.6g} at {frequency[error.argmax()]:g} Hz.")
    print(f"{pair_label}: peak at {peak} samples ({peak * 1e3 / sfreq:g} ms).")


if __name__ == "__main__":
    main()
