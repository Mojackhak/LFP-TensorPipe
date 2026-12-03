"""Render the full SpecParam periodic baseline and smoothing ablation figure set."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np
import pandas as pd

from ..viz import visualpaper as vp
from .spectral_paths import SPECPARAM_ARCHIVE
from .specparam_benchmark import COMPARISONS, CONDITIONS, MAE_TABLE, MEAN_ARCHIVE, RAMP_S, SMOOTHING
from .specparam_score import FREQUENCY_TABLE, SMOOTHING_ARCHIVE, TOOLS
from .specparam_steady import SMOOTHING_COLORS, render_frequency, render_spectra
from .spectral_viz import (
    DPI,
    FREQUENCY_TICKS,
    TOP_STRIP_STYLE,
    _save_pdf,
    _setting_label,
    _write_heatmap_pdf,
    _write_truth_psd,
)


FONT = "Arial Unicode MS"
RIGHT_STRIP_COLOR = "#E3DCCF"
TIME_TICKS = (20, 40, 60, 80, 100)
POWER_TIME_TICKS = (30, 60, 90)


def _facet_labels(method, resolutions, products):
    if method == "morlet":
        return [f"FWHM = {resolution:.1f} s" for resolution in resolutions]
    return [
        f"T₀ = {resolution:.1f} s, P = {product:g}"
        for resolution, product in zip(resolutions, products, strict=True)
    ]


def _truth_figures(output, mode, times, frequencies, truth, limit, *, transition_center_s):
    ticks = np.linspace(0, limit, 5)
    tfr_path = output / f"spectral_periodic_{mode}_tfr_truth.pdf"
    psd_path = output / f"spectral_periodic_{mode}_psd_truth.pdf"
    truth_frame = pd.DataFrame(truth, index=frequencies, columns=times)
    fig = vp.plot_single_effect_df(
        pd.DataFrame({"Value": [truth_frame]}), cmap="viridis",
        vmin=0, vmax=limit, vmode="manual", colorbar_label="Periodic power (dB)",
        x_label="Time (s)", y_label="Frequency (Hz)", y_log=True,
        font_family=FONT, axis_label_fontsize=7, tick_label_fontsize=6,
        boxsize=(30.0, 25.0), x_label_offset_mm=5.0, y_label_offset_mm=7.0,
        colorbar_width_mm=3.0, colorbar_pad_mm=2.0, cbar_label_offset_mm=8.0,
        dpi=DPI, transparent=True,
    )
    _write_heatmap_pdf(
        fig, tfr_path, times, frequencies, ticks,
        top_label=f"Truth ({mode})", time_ticks=TIME_TICKS,
        transition_center_s=transition_center_s,
    )
    _write_truth_psd(
        psd_path, frequencies, truth, (0, limit), ticks, y_label="Periodic power (dB)",
        legend_loc="upper left",
    )
    return tfr_path, psd_path


def _tfr_figure(path, times, frequencies, values, sampled, column_labels, facets, color_ticks, *,
                cmap_name, colorbar_label, transition_center_s, time_ticks=TIME_TICKS):
    """Draw native-grid TFR panels using the Raw Power geometry."""
    fig, axes, layout = vp._init_box_figure(
        nrows=len(facets), ncols=len(column_labels), boxsize_mm=(30.0, 25.0),
        panel_gap_mm=(3.0, 3.0), strip_top_height_mm=4.5, strip_right_width_mm=4.5,
        strip_pad_mm=2.0, colorbar_width_mm=3.0, colorbar_pad_mm=2.0,
        x_label_text="Time (s)", y_label_text="Frequency (Hz)",
        colorbar_label_text=colorbar_label,
        x_label_offset_mm=5.0, y_label_offset_mm=7.0, cbar_label_offset_mm=8.0,
        axis_label_fontsize=7, dpi=DPI, font_family=FONT, transparent=True,
    )
    cmap = plt.get_cmap(cmap_name).with_extremes(bad="#BDBDBD")
    for row, panels in enumerate(axes):
        native = sampled[row]
        for column, ax in enumerate(panels):
            image = ax.pcolormesh(
                times[native], frequencies, values[row, column][:, native], shading="nearest",
                cmap=cmap, vmin=color_ticks[0], vmax=color_ticks[-1], rasterized=True,
            )
            bottom = row == len(facets) - 1
            ax.set_yscale("log")
            ax.set_xlim(times[[0, -1]])
            ax.set_ylim(frequencies[[0, -1]])
            ax.set_xticks(time_ticks)
            ax.set_yticks(FREQUENCY_TICKS, labels=[str(tick) for tick in FREQUENCY_TICKS])
            ax.yaxis.set_minor_locator(NullLocator())
            ax.tick_params(width=0.60, labelsize=6, bottom=bottom, labelbottom=bottom,
                           labelleft=column == 0)
            for spine in ax.spines.values():
                spine.set_linewidth(0.60)
    right_edge = vp._add_strips_mm(
        fig, axes, col_labels=column_labels, row_labels=facets,
        label_right_bg_color=RIGHT_STRIP_COLOR, strip_right_width_mm=4.5,
        **TOP_STRIP_STYLE,
    )
    vp._draw_global_labels_and_title(
        fig, layout, x_label="Time (s)", y_label="Frequency (Hz)",
        axis_label_fontsize=7, title=None, font_family=FONT,
    )
    vp._add_global_colorbar(
        fig, layout, image, right_edge=right_edge,
        colorbar_label=colorbar_label, tick_label_fontsize=6,
        axis_label_fontsize=7, font_family=FONT,
    )
    if "\n" in colorbar_label:
        next(text for text in fig.texts if text.get_text() == colorbar_label).set_multialignment("center")
    _write_heatmap_pdf(
        fig, path, times, frequencies, color_ticks,
        time_ticks=time_ticks, transition_center_s=transition_center_s,
    )


def _mae_figure(path, frame, comparisons, facets, title, upper_limit):
    palette = dict(zip(comparisons, SMOOTHING_COLORS[:len(comparisons)], strict=True))
    fig = vp.plot_triple_interaction_scalar(
        frame, value_col="mae_db", x_var="comparison", panel_var="method",
        facet_var="facet", x_levels=list(comparisons), panel_levels=[frame["method"].iat[0]],
        facet_levels=facets, y_label="Periodic TFR MAE (dB)", y_limits=(0, upper_limit),
        single_x_label=False, xtick_rotation=90, font_family=FONT, jitter_palette=palette,
        fill_palette=palette, outline_var="comparison", outline_palette=palette,
        jitter_width=0.36, jitter_alpha=0.75, jitter_size=4, box_width=0.52,
        fill_alpha=0.25, box_edge_width=0.60, median_linewidth=0.60,
        whisker_linewidth=0.60, cap_linewidth=0.60, outlier_markersize=0,
        whiskers="tukey", show_raw_mean_line=False, show_emm_line=False,
        show_emm_ci=False, show_brackets=False, grid=False, dpi=DPI,
        show_top_right_axes=False, axis_label_fontsize=7, tick_label_fontsize=6,
        label_right_bg_color=RIGHT_STRIP_COLOR, strip_right_width_mm=4.5,
        y_label_offset_mm=7.0, boxsize=(6 * len(comparisons), 25), panel_gap=(3, 3),
        sharex="col", sharey=True, transparent=True, **TOP_STRIP_STYLE,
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
    vp._add_strips_mm(
        fig, np.array([[axes[0]]]), col_labels=[title],
        **(TOP_STRIP_STYLE | {"strip_top_height_mm": 7.0}),
    )
    title_strip = fig.axes[-1]
    bounds = title_strip.get_position()
    title_width = max(18.0, 6.0 * len(comparisons)) / (25.4 * fig.get_figwidth())
    title_strip.set_position([
        bounds.x0 + (bounds.width - title_width) / 2, bounds.y0,
        title_width, bounds.height,
    ])
    _save_pdf(fig, path)


def render(data: Path, output: Path, *, smoothing_only=False, estimated_tfr=False) -> list[Path]:
    transition_center_s = float(np.mean(RAMP_S))
    with np.load(data / MEAN_ARCHIVE) as archive:
        times = archive["times_s"]
        frequencies = archive["frequencies_hz"]
        modes = archive["modes"]
        methods = archive["methods"]
        resolutions = archive["resolutions_s"]
        products = archive["bandwidth_products"]
        truth = archive["periodic_truth_db"]
        differences = archive["differences_db"]
        sampled = archive["sampled"]
    with np.load(data / SMOOTHING_ARCHIVE) as archive:
        cases = archive["cases"]
        ablation = archive["differences_db"]
    baseline_power = truth[:, None, None] + differences[:, :, :len(TOOLS)]
    ablation_power = truth[0] + ablation
    max_power = max(1.0, np.nanmax(baseline_power), np.nanmax(ablation_power))
    power_limit = 5.0 * np.ceil(max_power / 5.0)
    power_ticks = np.arange(0, power_limit + 5.0, 5.0)
    if not estimated_tfr:
        table = pd.read_csv(data / MAE_TABLE)
        baseline_table = table.loc[table["experiment"] == "baseline"]
        truth_limit = max(10.0, float(np.ceil(truth.max())))
        error_limit = float(np.ceil(max(1.0, np.nanmax(np.abs(differences)), np.nanmax(np.abs(ablation)))))
        error_ticks = np.linspace(-error_limit, error_limit, 5)
        upper_limit = float(np.ceil(table["mae_db"].max() + 0.15))
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context({"pdf.fonttype": 42, "font.family": FONT}):
        for index, mode in enumerate(() if smoothing_only else modes):
            tool_labels = TOOLS[:1] if mode == "fixed_floor" else TOOLS
            comparisons = COMPARISONS[:1] if mode == "fixed_floor" else COMPARISONS
            if not estimated_tfr:
                paths.extend(_truth_figures(
                    output, mode, times, frequencies, truth[index], truth_limit,
                    transition_center_s=transition_center_s,
                ))
            for method in ("morlet", "multitaper"):
                selected = methods == method
                facets = _facet_labels(method, resolutions[selected], products[selected])
                stem = f"spectral_periodic_{mode}_{method}"
                power_path = output / f"{stem}_power.pdf"
                _tfr_figure(
                    power_path, times, frequencies, baseline_power[index, selected, :len(tool_labels)],
                    sampled[selected], tool_labels, facets, power_ticks, cmap_name="viridis",
                    colorbar_label=f"{method.title()} periodic power (dB)", time_ticks=POWER_TIME_TICKS,
                    transition_center_s=transition_center_s,
                )
                paths.append(power_path)
                if estimated_tfr:
                    continue
                tfr_path = output / f"{stem}.pdf"
                _tfr_figure(
                    tfr_path, times, frequencies,
                    differences[index, selected, :len(comparisons)], sampled[selected], comparisons,
                    facets, error_ticks, cmap_name="RdBu_r",
                    colorbar_label=f"{method.title()} periodic power difference (dB)",
                    transition_center_s=transition_center_s,
                )
                frame = baseline_table.loc[(baseline_table["mode"] == mode) &
                                           (baseline_table["method"] == method)].copy()
                frame["facet"] = _facet_labels(
                    method, frame["resolution_s"], frame["bandwidth_product"],
                )
                mae_path = output / f"{stem}_seed_mae.pdf"
                _mae_figure(mae_path, frame, comparisons, facets, f"{method.title()}\n{mode}", upper_limit)
                paths.extend((tfr_path, mae_path))
        for method in ("morlet", "multitaper"):
            grouped = methods[cases] == method
            selected = cases[grouped]
            facets = [_setting_label(*CONDITIONS[case]) for case in selected]
            stem = f"spectral_periodic_smoothing_{method}"
            power_path = output / f"{stem}_power.pdf"
            _tfr_figure(
                power_path, times, frequencies, ablation_power[grouped], sampled[selected],
                SMOOTHING, facets, power_ticks, cmap_name="viridis",
                colorbar_label=f"{method.title()} periodic\npower (dB)\n{TOOLS[0]}", time_ticks=POWER_TIME_TICKS,
                transition_center_s=transition_center_s,
            )
            paths.append(power_path)
            if estimated_tfr:
                continue
            tfr_path = output / f"{stem}.pdf"
            _tfr_figure(
                tfr_path, times, frequencies, ablation[grouped], sampled[selected],
                SMOOTHING, facets, error_ticks, cmap_name="RdBu_r",
                colorbar_label=f"{method.title()} periodic\npower difference (dB)\n{TOOLS[0]} − truth",
                transition_center_s=transition_center_s,
            )
            frame = table.loc[(table["experiment"] == "smoothing") & (table["method"] == method)].copy()
            frame["comparison"] = frame["smoothing"]
            frame["facet"] = _facet_labels(method, frame["resolution_s"], frame["bandwidth_product"])
            mae_path = output / f"{stem}_seed_mae.pdf"
            _mae_figure(mae_path, frame, SMOOTHING, facets, f"{method.title()}\nfixed", upper_limit)
            paths.extend((tfr_path, mae_path))
    if not estimated_tfr:
        paths.extend(render_frequency(data / FREQUENCY_TABLE, output, smoothing_only=smoothing_only))
        paths.extend(render_spectra(data / MEAN_ARCHIVE, output, smoothing_only=smoothing_only))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="SpecParam score archive directory")
    parser.add_argument(
        "--output", type=Path, default=SPECPARAM_ARCHIVE / "figures",
        help="PDF directory (default: %(default)s)",
    )
    parser.add_argument("--smoothing-only", action="store_true", help="Select the smoothing figures")
    parser.add_argument("--estimated-tfr", action="store_true", help="Render only estimated periodic TFRs")
    args = parser.parse_args()
    for path in render(args.data, args.output, smoothing_only=args.smoothing_only, estimated_tfr=args.estimated_tfr):
        print(path)


if __name__ == "__main__":
    main()
