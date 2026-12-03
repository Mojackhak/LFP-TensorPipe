"""Render PD Raw Power statistical figures from paired seed-level TFR errors."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np
import pandas as pd

from ..viz.visualpaper import plot_triple_interaction_scalar, plot_triple_interaction_series
from .spectral_paths import RAW_POWER_ARCHIVE
from .spectral_viz import DPI, FREQUENCY_TICKS, TOP_STRIP_STYLE, _save_pdf


NPG_COLORS = ("#E64B35", "#4DBBD5", "#00A087")


def _setting_labels(frame, method):
    return [
        f"FWHM = {duration:.1f} s"
        if method == "morlet"
        else f"T₀ = {duration:.1f} s, P = {product:g}"
        for duration, product in zip(
            frame["resolution_s"], frame["bandwidth_product"], strict=True
        )
    ]


def render(archive: Path, output: Path) -> list[Path]:
    table = pd.read_csv(archive)
    groups = table.groupby(
        ["method", "resolution_s", "bandwidth_product", "comparison"], dropna=False
    )["seed"]
    if groups.ngroups != 18 or not (groups.size().eq(20) & groups.nunique().eq(20)).all():
        raise ValueError("Raw Power boxplots require 18 groups with 20 distinct seeds each.")
    error = table["mae_db"]
    if not (np.isfinite(error) & (error >= 0)).all():
        raise ValueError("Raw Power TFR MAE must be finite and nonnegative.")
    comparisons = table["comparison"].drop_duplicates().tolist()
    palette = dict(zip(comparisons, NPG_COLORS, strict=True))
    y_limits = (0, float(np.ceil(error.max() + 0.15)))
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context({"pdf.fonttype": 42}):
        for method in ("morlet", "multitaper"):
            frame = table.loc[table["method"] == method].copy()
            frame["facet"] = _setting_labels(frame, method)
            facets = frame["facet"].drop_duplicates().tolist()
            fig = plot_triple_interaction_scalar(
                frame,
                value_col="mae_db",
                x_var="comparison",
                panel_var="method",
                facet_var="facet",
                x_levels=comparisons,
                panel_levels=[method],
                facet_levels=facets,
                y_label="TFR MAE (dB)",
                y_limits=y_limits,
                single_x_label=False,
                xtick_rotation=90,
                font_family="Arial Unicode MS",
                jitter_palette=palette,
                fill_palette=palette,
                outline_var="comparison",
                outline_palette=palette,
                jitter_width=0.36,
                jitter_alpha=0.75,
                jitter_size=4,
                box_width=0.52,
                fill_alpha=0.25,
                box_edge_width=0.60,
                median_linewidth=0.60,
                whisker_linewidth=0.60,
                cap_linewidth=0.60,
                outlier_markersize=0,
                whiskers="tukey",
                show_raw_mean_line=False,
                show_emm_line=False,
                show_emm_ci=False,
                show_brackets=False,
                grid=False,
                dpi=DPI,
                show_top_right_axes=False,
                axis_label_fontsize=7,
                tick_label_fontsize=6,
                label_right_bg_color="#E3DCCF",
                strip_right_width_mm=4.5,
                y_label_offset_mm=7.0,
                boxsize=(18, 25),
                panel_gap=(3, 3),
                sharex="col",
                sharey=True,
                transparent=True,
                **TOP_STRIP_STYLE,
            )
            axes = fig.axes[:len(facets)]
            for index, ax in enumerate(axes):
                bottom = index == len(axes) - 1
                ax.set_xlabel("")
                ax.tick_params(width=0.60, bottom=bottom, labelbottom=bottom)
                for spine in ax.spines.values():
                    spine.set_linewidth(0.60)
            for label in axes[-1].get_xticklabels():
                label.set_rotation_mode("anchor")
                label.set_horizontalalignment("right")
                label.set_verticalalignment("center")
            axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            path = output / f"spectral_tfr_{method}_seed_mae.pdf"
            _save_pdf(fig, path, top_label=method.title())
            paths.append(path)
    return paths


def render_frequency(archive: Path, output: Path) -> list[Path]:
    table = pd.read_csv(archive)
    if not (np.isfinite(table["mae_db"]) & (table["mae_db"] >= 0)).all():
        raise ValueError("Raw Power TFR MAE must be finite and nonnegative.")
    comparisons = table["comparison"].drop_duplicates().tolist()
    palette = dict(zip(comparisons, NPG_COLORS, strict=True))
    frequency_keys = [
        "method", "resolution_s", "bandwidth_product", "comparison", "frequency_hz"
    ]
    seed_pairs = table.groupby([*frequency_keys, "seed"], sort=False, dropna=False)
    if set(table["state"]) != {"A", "B"} or not (
        seed_pairs.size().eq(2) & seed_pairs["state"].nunique().eq(2)
    ).all():
        raise ValueError("Frequency MAE requires matched A and B scores for every seed.")
    paired = seed_pairs["mae_db"].mean().reset_index()
    frequencies = np.sort(paired["frequency_hz"].unique())
    summary = paired.groupby(frequency_keys, dropna=False)["mae_db"].agg(
        ["count", "mean", "sem"]
    )
    if (
        not np.array_equal(frequencies, np.arange(2.0, 96.0))
        or set(paired["seed"]) != set(range(1, 21))
        or len(summary) != 18 * frequencies.size
        or not summary["count"].eq(20).all()
    ):
        raise ValueError("Frequency MAE requires 20 seeds at each Raw Power frequency and setting.")
    # Reserve room above the SEM ribbons for the in-panel legend.
    y_limits = (0, float(np.ceil(1.5 * (summary["mean"] + summary["sem"]).max())))
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context({"pdf.fonttype": 42}):
        for method in ("morlet", "multitaper"):
            frame = paired.loc[paired["method"] == method].copy()
            frame["facet"] = _setting_labels(frame, method)
            facets = frame["facet"].drop_duplicates().tolist()
            series = [
                {
                    "method": method,
                    "facet": facet,
                    "comparison": label,
                    "value": seed.set_index("frequency_hz")["mae_db"],
                }
                for (facet, label, _), seed in frame.groupby(
                    ["facet", "comparison", "seed"], sort=False
                )
            ]
            fig = plot_triple_interaction_series(
                pd.DataFrame(series),
                value_col="value",
                x_var="comparison",
                panel_var="method",
                facet_var="facet",
                x_levels=comparisons,
                panel_levels=[method],
                facet_levels=facets,
                x_label="Frequency (Hz)",
                y_label="Steady-state TFR MAE (dB)",
                x_limits=(frequencies[0], frequencies[-1]),
                y_limits=y_limits,
                x_log=True,
                font_family="Arial Unicode MS",
                line_palette=palette,
                line_width=1.0,
                line_alpha=1.0,
                show_ribbon=True,
                ribbon="sem",
                ribbon_alpha=0.30,
                grid=False,
                dpi=DPI,
                show_top_right_axes=False,
                axis_label_fontsize=7,
                tick_label_fontsize=6,
                label_right_bg_color="#E3DCCF",
                strip_right_width_mm=4.5,
                legend_loc="none",
                boxsize=(30, 25),
                panel_gap=(3, 3),
                x_label_offset_mm=5.0,
                y_label_offset_mm=7.0,
                transparent=True,
                n_grid=frequencies.size,
                **TOP_STRIP_STYLE,
            )
            axes = fig.axes[:len(facets)]
            for ax in axes:
                ax.tick_params(width=0.60)
                for spine in ax.spines.values():
                    spine.set_linewidth(0.60)
                for line in ax.get_lines():
                    if line.get_label() == "FieldTrip − truth":
                        line.set_linestyle("--")
            axes[-1].set_xticks(
                FREQUENCY_TICKS, labels=[str(tick) for tick in FREQUENCY_TICKS]
            )
            axes[-1].xaxis.set_minor_locator(NullLocator())
            axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            handles, labels = axes[0].get_legend_handles_labels()
            labels = [
                "Cross-tool difference" if label == "LFP-TensorPipe − FieldTrip" else label
                for label in labels
            ]
            legend = axes[0].legend(
                handles,
                labels,
                loc="upper right",
                fontsize=6,
                framealpha=0.90,
                handlelength=1.2,
                handletextpad=0.35,
                borderpad=0.30,
            )
            legend.get_frame().set_edgecolor("#CCCCCC")
            legend.get_frame().set_linewidth(0.60)
            path = output / f"spectral_tfr_{method}_frequency_mae.pdf"
            _save_pdf(fig, path, top_label=method.title())
            paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--output", type=Path, default=RAW_POWER_ARCHIVE / "figures",
        help="PDF directory (default: %(default)s)",
    )
    parser.add_argument(
        "--by-frequency", action="store_true", help="Render the steady-state MAE curves."
    )
    args = parser.parse_args()
    renderer = render_frequency if args.by_frequency else render
    for path in renderer(args.archive, args.output):
        print(path)


if __name__ == "__main__":
    main()
