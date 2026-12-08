"""Render the two standalone F1 time-domain panels in PLOT_PARAMETERS.md."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

from .plot_bandpass_psd_panels import (
    BLUE,
    FIELDTRIP,
    RED,
    TENSORPIPE,
    bandpass_outputs,
    render_panel,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    args.output.mkdir(parents=True, exist_ok=True)

    waveform_path = args.output / "bandpass_waveforms.pdf"
    difference_path = args.output / "bandpass_waveform_difference.pdf"
    if waveform_path.exists() or difference_path.exists():
        raise FileExistsError("Choose an output directory without the two waveform PDFs.")

    paired_v, sfreq = bandpass_outputs(args.benchmark)
    start = round(29.750 * sfreq)
    stop = round(30.250 * sfreq)
    tensorpipe_v, fieldtrip_v = paired_v[:, start:stop]
    time_ms = np.arange(stop - start) * (1_000 / sfreq)
    time_axis = dict(
        x_label="Time in window (ms)",
        x_limits=(0, 500),
        x_ticks=(0, 250, 500),
        x_log=False,
    )

    render_panel(
        time_ms,
        {TENSORPIPE: tensorpipe_v * 1e6, FIELDTRIP: fieldtrip_v * 1e6},
        {TENSORPIPE: RED, FIELDTRIP: BLUE},
        "Amplitude (µV)",
        (-32, 30),
        (-30, -20, -10, 0, 10, 20, 30),
        waveform_path,
        legend_location="lower right",
        **time_axis,
    )
    difference_uv = (fieldtrip_v - tensorpipe_v) * 1e6
    difference_label = f"{FIELDTRIP} − {TENSORPIPE}"
    render_panel(
        time_ms,
        {difference_label: difference_uv},
        {difference_label: BLUE},
        f"Difference (µV)\n{FIELDTRIP} −\n{TENSORPIPE}",
        (-0.08, 0.08),
        (-0.08, -0.04, 0, 0.04, 0.08),
        difference_path,
        zero=True,
        **time_axis,
    )
    print(f"{difference_label}: {difference_uv.min():.5f} to {difference_uv.max():.5f} µV.")


if __name__ == "__main__":
    main()
