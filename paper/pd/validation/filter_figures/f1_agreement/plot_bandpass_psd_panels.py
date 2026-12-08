"""Render the two standalone PSD panels specified in paper/pd/PLOT_PARAMETERS.md."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd
from scipy.io import loadmat

BOX_MM = (30, 25)
FREQUENCY_LIMITS = (1, 200)
FREQUENCY_TICKS = (1, 5, 20, 50, 200)
CASE_ID = "f1_08"
CHANNEL = "ch06"
MARGIN = 842
TENSORPIPE = "LFP-TensorPipe"
FIELDTRIP = "FieldTrip FIR"
RATIO = f"{FIELDTRIP} /\n{TENSORPIPE}"
RED = "#F2000E"
BLUE = "#0E6AAF"


def bandpass_outputs(root: Path) -> tuple[np.ndarray, float]:
    """Return the paired complete-record FIR outputs in volts and the sampling rate."""
    from paper.pd.validation.filter_band_boundary import run_filter

    reference = loadmat(
        root / "diagnostics/f1_agreement/f1_08_clean_fieldtrip_fir.mat",
        simplify_cells=True,
    )
    assert (reference["case_id"], reference["channel"]) == (CASE_ID, CHANNEL)
    fs = reference["sfreq"]
    tensorpipe, _ = run_filter(reference["clean_input_v"][None, :], fs)
    series = np.stack((tensorpipe.get_data()[0], reference["firws_output_v"]))
    assert series.shape == (2, 30000) and fs == 500
    return series, fs


def bandpass_psd(root: Path) -> tuple[np.ndarray, np.ndarray]:
    from paper.pd.validation.filter_f2 import spectrum

    series, fs = bandpass_outputs(root)
    series = series[:, MARGIN:-MARGIN]
    density = spectrum(series, fs)
    f = np.fft.rfftfreq(series.shape[1], d=1 / fs)
    lo, hi = FREQUENCY_LIMITS
    display = (f >= lo) & (f <= hi)
    assert np.all(density[:, display] > 0)
    return f[display], density[:, display]


def render_panel(
    coordinates,
    curves,
    palette,
    y_label,
    y_limits,
    y_ticks,
    path,
    *,
    x_label="Frequency (Hz)",
    x_limits=FREQUENCY_LIMITS,
    x_ticks=FREQUENCY_TICKS,
    x_log=True,
    y_log=False,
    y_tick_labels=None,
    zero=False,
    horizontal_lines=None,
    hline_style=":",
    vertical_lines=None,
    mark_samples=False,
    line_styles=None,
    line_widths=None,
    sample_markers=None,
    legend_location=None,
    legend_columns=1,
):
    from paper.pd.viz.visualpaper import plot_double_interaction_series

    frame = pd.DataFrame(
        [
            {"Method": label, "Panel": "Signal", "Value": pd.Series(values, index=coordinates)}
            for label, values in curves.items()
        ]
    )
    if y_tick_labels is None:
        y_tick_labels = [f"{value:g}".replace("-", "−") for value in y_ticks]
    fig = plot_double_interaction_series(
        df=frame,
        value_col="Value",
        x_var="Method",
        x_levels=list(curves),
        panel_var="Panel",
        panel_levels=["Signal"],
        x_label=x_label,
        y_label=y_label,
        x_limits=x_limits,
        y_limits=y_limits,
        y_ticks=y_ticks,
        y_tick_labels=y_tick_labels,
        x_log=x_log,
        y_log=y_log,
        title=None,
        font_family="Arial Unicode MS",
        axis_label_fontsize=7,
        tick_label_fontsize=6,
        line_palette=palette,
        line_width=1.0,
        line_alpha=1.0,
        show_ribbon=False,
        horizontal_lines=[0.0] if zero else horizontal_lines,
        hline_color="#404040",
        hline_style=hline_style,
        hline_width=0.60,
        hline_alpha=0.60,
        vertical_lines=vertical_lines,
        vline_color="#404040",
        vline_style=":",
        vline_width=0.60,
        vline_alpha=0.60,
        grid=False,
        show_top_right_axes=False,
        strip_top_height_mm=0.0,
        strip_pad_mm=0.0,
        x_label_offset_mm=5.0,
        y_label_offset_mm=7.0,
        legend_loc="none",
        boxsize=BOX_MM,
        transparent=True,
        dpi=600,
        n_grid=None,
    )
    assert len(fig.axes) == 1
    ax = fig.axes[0]
    y_axis_label = next(text for text in fig.texts if text.get_text() == y_label)
    y_axis_label.set_multialignment("center")
    ax.set_xticks(x_ticks, labels=[str(tick).replace("-", "−") for tick in x_ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="both", which="major", width=0.60, labelsize=6)
    for spine in ax.spines.values():
        spine.set_linewidth(0.60)
    for label, data in curves.items():
        line = next(item for item in ax.lines if item.get_label() == label)
        np.testing.assert_array_equal(line.get_xdata(), coordinates)
        np.testing.assert_array_equal(line.get_ydata(), data)
        assert data.min() >= y_limits[0] and data.max() <= y_limits[1]
        if line_widths is not None and label in line_widths:
            line.set_linewidth(line_widths[label])
        if line_styles is not None and label in line_styles:
            line.set_linestyle(line_styles[label])
        elif label == FIELDTRIP:
            line.set_linestyle("--")
        if mark_samples:
            line.set_marker("o")
            line.set_markersize(2)
    markers = sample_markers or {}
    for label, (indices, style) in markers.items():
        ax.plot(
            coordinates[indices],
            curves[label][indices],
            color=palette[label],
            linestyle="None",
            zorder=5,
            **style,
        )
    if legend_location is not None:
        outside_top = legend_location == "outside_top"
        legend = ax.legend(
            loc="lower center" if outside_top else legend_location,
            bbox_to_anchor=(0.5, 1.02) if outside_top else None,
            ncols=legend_columns,
            columnspacing=0.45,
            prop={"family": "Arial Unicode MS", "size": 7},
            framealpha=0.90,
            handlelength=1.2,
            handletextpad=0.40,
            borderpad=0.24,
            borderaxespad=0.60,
            labelspacing=0.25,
        )
        for handle, text in zip(legend.get_lines(), legend.get_texts()):
            label = text.get_text()
            if label in markers:
                handle.set(**markers[label][1])
        frame = legend.get_frame()
        frame.set_facecolor("white")
        frame.set_edgecolor("#CCCCCC")
        frame.set_linewidth(0.60)
        frame.set_boxstyle("round", pad=0.16)
    assert not ax.get_title()
    axes_mm = ax.get_position().size * fig.get_size_inches() * 25.4
    np.testing.assert_allclose(axes_mm, BOX_MM, atol=1e-9, rtol=0)
    fig.savefig(path, bbox_inches="tight", dpi=600)
    plt.close(fig)
    print(f"{path.name}: {axes_mm[0]:g} × {axes_mm[1]:g} mm, {len(coordinates)} native coordinates")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    from matplotlib.font_manager import FontProperties, findfont

    findfont(FontProperties(family="Arial Unicode MS"), fallback_to_default=False)
    args.output.mkdir(parents=True, exist_ok=True)
    absolute = args.output / "bandpass_psd.pdf"
    ratio = args.output / "bandpass_psd_ratio.pdf"
    if absolute.exists() or ratio.exists():
        raise FileExistsError("Choose an output directory without the two PSD PDFs.")
    freq, density = bandpass_psd(args.benchmark)
    db = 10 * np.log10(density * 1e12)
    ratio_db = 10 * np.log10(density[1] / density[0])
    render_panel(
        freq,
        {TENSORPIPE: db[0], FIELDTRIP: db[1]},
        {TENSORPIPE: RED, FIELDTRIP: BLUE},
        "PSD (dB)",
        (-32, 15),
        (-30, -20, -10, 0, 10),
        absolute,
        legend_location="lower left",
    )
    render_panel(
        freq,
        {RATIO: ratio_db},
        {RATIO: BLUE},
        f"PSD ratio (dB)\n{RATIO}",
        (-0.01, 0.06),
        (0, 0.02, 0.04, 0.06),
        ratio,
        zero=True,
    )
    print(f"{CASE_ID} / {CHANNEL}. Absolute PSD {db.min():.4f} to {db.max():.4f} dB.")
    print(f"{FIELDTRIP} / {TENSORPIPE} PSD ratio {ratio_db.min():.7f} to {ratio_db.max():.7f} dB.")


if __name__ == "__main__":
    main()
