"""Render the combined F2 time-domain and PSD figure from saved waveforms."""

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

from .plot_line_noise_panels import (
    HARMONIC_MARKERS,
    LINE_STYLES,
    LINE_WIDTHS,
    PALETTE,
    SFREQ,
    TARGETS_HZ,
    WINDOW_SAMPLES,
    example_facets,
    example_panel_data,
)

FACET_LABELS = {
    "input": "Input",
    "sinusoidal_regression": "Sinusoidal regression",
    "mne_spectrum_fit": "MNE spectrum fit",
    "cleanline": "CleanLine",
    "removepli": "removePLI",
}
X_LIMITS = {"Time domain": (0, 100), "PSD": (1, 200)}
X_TICKS = {"Time domain": (0, 50, 100), "PSD": (1, 50, 100, 150, 200)}
X_LABELS = {"Time domain": "Time in window (ms)", "PSD": "Frequency (Hz)"}
Y_LABELS = {"Time domain": "Amplitude (µV)", "PSD": "PSD (dB)"}
BOX_MM = (30, 25)
FONT_FAMILY = "Arial Unicode MS"


def add_column_labels(fig, axes, y_labels, x_labels=None):
    """Place the shared labels beside and below the fixed plotting boxes."""
    width_mm, height_mm = fig.get_size_inches() * 25.4
    for column, y_label in enumerate(y_labels):
        lower = axes[-1, column].get_position()
        upper = axes[0, column].get_position()
        if x_labels is not None:
            fig.text(
                lower.x0 + lower.width / 2,
                lower.y0 - 5 / height_mm,
                x_labels[column],
                ha="center",
                va="top",
                fontsize=7,
            )
        fig.text(
            lower.x0 - 7 / width_mm,
            (lower.y0 + upper.y1) / 2,
            y_label,
            ha="right",
            va="center",
            rotation=90,
            fontsize=7,
        )


def combined_figure(example: Path, *, methods_only=False, removepli_waveforms=None):
    from paper.pd.viz.visualpaper import plot_triple_interaction_series

    facets = example_facets()
    if methods_only:
        del facets["input"]
    names = dict.fromkeys(key for curves in facets.values() for key in curves.values())
    with np.load(example) as data:
        if float(data["sfreq"]) != SFREQ or tuple(data["window_samples"]) != WINDOW_SAMPLES:
            raise ValueError("The example does not match the F2 display sampling grid.")
        waveforms = {name: data[name] for name in names}
        if removepli_waveforms is not None:
            with np.load(removepli_waveforms) as override:
                for key in ("source_case", "channel", "sfreq"):
                    if not np.array_equal(override[key], data[key]):
                        raise ValueError(f"The removePLI waveforms do not match the example {key}.")
                if str(override["frequency_initialization"]) != "nominal":
                    raise ValueError("The removePLI waveforms must use entered-frequency startup.")
                for key in ("removepli_off", "removepli_on"):
                    values = override[key]
                    if values.shape != waveforms[key].shape:
                        raise ValueError(f"The {key} waveform does not match the example length.")
                    waveforms[key] = values
    panels = example_panel_data(waveforms)
    frame = pd.DataFrame(
        {
            "Curve": curve,
            "Panel": panel,
            "Facet": FACET_LABELS[facet],
            "Value": pd.Series(data[key], index=x),
        }
        for facet, keys in facets.items()
        for panel, (x, data, _) in panels.items()
        for curve, key in keys.items()
    )
    fig = plot_triple_interaction_series(
        frame,
        value_col="Value",
        x_var="Curve",
        panel_var="Panel",
        facet_var="Facet",
        x_levels=list(PALETTE),
        panel_levels=list(panels),
        facet_levels=[FACET_LABELS[facet] for facet in facets],
        single_x_label=False,
        single_y_label=False,
        x_limits=X_LIMITS,
        y_limits={panel: limits for panel, (_, _, (limits, _)) in panels.items()},
        title=None,
        font_family=FONT_FAMILY,
        line_palette=PALETTE,
        line_alpha=1.0,
        show_ribbon=False,
        grid=False,
        dpi=600,
        show_top_right_axes=False,
        axis_label_fontsize=7,
        tick_label_fontsize=6,
        label_fontsize=7,
        label_fontweight="bold",
        label_top_bg_color="#D7E3E0",
        label_right_bg_color="#E3DCCF",
        strip_top_height_mm=4.5,
        strip_right_width_mm=4.5,
        strip_pad_mm=2.0,
        legend_loc="none",
        boxsize=BOX_MM,
        panel_gap=(12, 3),
        transparent=True,
        sharex="col",
        sharey="col",
        n_grid=None,
    )
    axes = np.asarray(fig.axes[:len(facets)*len(panels)]).reshape(len(facets), len(panels))
    frequency, _, _ = panels["PSD"]
    harmonic_indices = np.asarray([np.argmin(abs(frequency - f)) for f in TARGETS_HZ])
    for column, (panel, (_, _, (_, y_ticks))) in enumerate(panels.items()):
        for row, ax in enumerate(axes[:, column]):
            bottom = row == len(facets) - 1
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_xticks(X_TICKS[panel])
            ax.set_yticks(y_ticks)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.tick_params(
                which="major", width=0.60, labelsize=6, bottom=bottom, labelbottom=bottom
            )
            for spine in ax.spines.values():
                spine.set_linewidth(0.60)

            traces = list(ax.lines)
            for line in traces:
                label = line.get_label()
                line.set_linestyle(LINE_STYLES.get(label, "-"))
                line.set_linewidth(LINE_WIDTHS[label])
            if panel == "PSD":
                for line in traces:
                    label = line.get_label()
                    if label in HARMONIC_MARKERS:
                        ax.plot(
                            frequency[harmonic_indices],
                            line.get_ydata()[harmonic_indices],
                            linestyle="None",
                            color=PALETTE[label],
                            zorder=5,
                            **HARMONIC_MARKERS[label],
                        )

    add_column_labels(
        fig,
        axes,
        [Y_LABELS[panel] for panel in panels],
        [X_LABELS[panel] for panel in panels],
    )

    legend_axis = axes[list(facets).index("sinusoidal_regression"), 1]
    line_handles = {line.get_label(): line for line in legend_axis.lines}
    _, height_mm = fig.get_size_inches() * 25.4
    grid_cx = 0.5 * (axes[-1, 0].get_position().x0 + axes[-1, 1].get_position().x1)
    legend_y = axes[-1, 0].get_position().y0 - 10.2 / height_mm
    legend = fig.legend(
        handles=[line_handles[label] for label in ("Input", "Clean", "OFF", "ON")],
        loc="upper center",
        bbox_to_anchor=(grid_cx, legend_y),
        ncols=4,
        prop={"family": FONT_FAMILY, "size": 7},
        framealpha=0.90,
        handlelength=1.2,
        handletextpad=0.35,
        columnspacing=0.80,
        borderpad=0.25,
    )
    for handle, text in zip(legend.get_lines(), legend.get_texts()):
        handle.set(**HARMONIC_MARKERS.get(text.get_text(), {}))
    legend_frame = legend.get_frame()
    legend_frame.set_facecolor("white")
    legend_frame.set_edgecolor("#CCCCCC")
    legend_frame.set_linewidth(0.60)
    legend_frame.set_boxstyle("round", pad=0.16)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--example", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods-only", action="store_true", help="Omit the standalone input row.")
    parser.add_argument(
        "--removepli-waveforms", type=Path,
        help="Use entered-frequency removePLI outputs for the same example.",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    sys.path.insert(0, str(args.repo))
    fig = combined_figure(
        args.example,
        methods_only=args.methods_only,
        removepli_waveforms=args.removepli_waveforms,
    )
    fig.savefig(args.output, bbox_inches="tight", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
