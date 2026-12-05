"""Render Figure S8-style Coherence panels from the matched C1 estimates."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np
import pandas as pd

from ..viz import visualpaper as vp
from .connectivity_stats import COMPARISONS, STATES, TOOLS, score
from .spectral_viz import (
    DPI,
    FREQUENCY_TICKS,
    TOP_STRIP_STYLE,
    _save_pdf,
    _setting_label,
    _write_heatmap_pdf,
    _write_truth_psd,
)


COLORS = ("#E64B35", "#4DBBD5", "#00A087")
COMMON_STYLE = {
    "font_family": "Arial Unicode MS",
    "axis_label_fontsize": 7,
    "tick_label_fontsize": 6,
    "boxsize": (30.0, 25.0),
    "panel_gap": (3.0, 3.0),
    "x_label_offset_mm": 5.0,
    "y_label_offset_mm": 7.0,
    "dpi": DPI,
    "transparent": True,
    "label_right_bg_color": "#E3DCCF",
    "strip_right_width_mm": 4.5,
    **TOP_STRIP_STYLE,
}
PLOT_STYLE = COMMON_STYLE | {"grid": False, "show_top_right_axes": False, "legend_loc": "none"}


def _setting_labels(values):
    return [
        _setting_label(method, duration, product)
        for method, duration, product in zip(
            values["methods"], values["resolutions_s"], values["bandwidth_products"], strict=True
        )
    ]


def _heatmap(
    path, values, arrays, rows, columns, bound, *, difference=False, signed=False, metric_label="Coherence",
):
    times = values["times_s"]
    frequencies = values["frequencies_hz"]
    records = []
    for row, surfaces in zip(rows, arrays, strict=True):
        for column, z in zip(columns, surfaces, strict=True):
            sampled = np.any(np.isfinite(z), axis=0)
            if not sampled.any():
                sampled = np.ones(times.size, dtype=bool)
            records.append({
                "Setting": row, "Panel": column,
                "Value": pd.DataFrame(z[:, sampled], index=frequencies, columns=times[sampled]),
            })
    table = pd.DataFrame(records)
    signed_scale = difference or signed
    minimum = -bound if signed_scale else 0.0
    cmap = plt.get_cmap("RdBu_r" if signed_scale else "viridis").with_extremes(bad="#D9D9D9")
    kwargs = dict(
        panel_var="Panel", panel_levels=list(columns), value_col="Value",
        x_label="Time (s)", y_label="Frequency (Hz)", x_limits=tuple(times[[0, -1]]),
        y_limits=tuple(frequencies[[0, -1]]), y_log=True,
        colorbar_label=f"{metric_label} difference" if difference else metric_label,
        colorbar_width_mm=3.0, colorbar_pad_mm=2.0, cbar_label_offset_mm=8.0,
        vmode="manual", vmin=minimum, vmax=bound, cmap=cmap, **COMMON_STYLE,
    )
    single_panel = len(columns) == 1 and len(rows) == 1
    if single_panel:
        kwargs.pop("label_right_bg_color")
        kwargs.pop("strip_right_width_mm")
        fig = vp.plot_double_interaction_df(table, **kwargs)
    else:
        fig = vp.plot_triple_interaction_df(table, facet_var="Setting", facet_levels=list(rows), **kwargs)
    renderer = RendererAgg(1, 1, fig.dpi)
    padding = renderer.points_to_pixels(2.0)
    for ax in fig.axes[:-1]:
        if ax.collections:
            ax.axvline(values["transition_s"].mean(), color="#444444", lw=0.45, ls=":", alpha=0.8)
        for label in ax.texts:
            if label.get_text() in columns:
                width = label.get_window_extent(renderer).width
                available = ax.bbox.width - padding
                if width > available:
                    label.set_fontsize(label.get_fontsize() * available / width)
    _write_heatmap_pdf(
        fig, path, times, frequencies, np.linspace(minimum, bound, 5),
        top_label=columns[0] if single_panel else None,
        time_ticks=(30, 60, 90),
    )


def _style_frequency_axes(axes, last_row):
    for ax in axes:
        ax.tick_params(width=0.60)
        for spine in ax.spines.values():
            spine.set_linewidth(0.60)
    for ax in axes[-last_row:]:
        ax.set_xticks(FREQUENCY_TICKS, labels=[str(f) for f in FREQUENCY_TICKS])
        ax.xaxis.set_minor_locator(NullLocator())


def _legend_in_box(axes, *, loc, labels=None):
    ax = axes[0]
    handles, plotted_labels = ax.get_legend_handles_labels()
    legend = ax.legend(
        handles, plotted_labels if labels is None else labels,
        loc=loc, fontsize=6, framealpha=0.90,
        handlelength=1.2, handletextpad=0.35, borderpad=0.30,
    )
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("#CCCCCC")
    legend.get_frame().set_linewidth(0.60)

    # Reserve only the vertical clearance needed by the legend. Plot dimensions stay fixed.
    renderer = RendererAgg(1, 1, ax.figure.dpi)
    clearance = renderer.points_to_pixels(0.8)
    traces = [
        (line.get_transform().transform_path(line.get_path()), False)
        for line in ax.lines if not line.get_label().startswith("_")
    ]
    traces.extend(
        (ribbon.get_transform().transform_path(path), True)
        for ribbon in ax.collections for path in ribbon.get_paths()
    )
    bounds = legend.get_window_extent(renderer).padded(clearance)
    if not any(path.intersects_bbox(bounds, filled=filled) for path, filled in traces):
        return
    legend.set_loc("upper right")
    bounds = legend.get_window_extent(renderer).padded(clearance)
    if not any(path.intersects_bbox(bounds, filled=filled) for path, filled in traces):
        return
    ceiling = max(np.nanmax(path.vertices[:, 1], initial=ax.bbox.y0) for path, _ in traces)
    lower, upper = ax.get_ylim()
    scale = (ceiling - ax.bbox.y0) / (bounds.y0 - ax.bbox.y0)
    for panel in axes:
        panel.set_ylim(lower, lower + max(1.0, scale) * (upper - lower))


def _steady(
    path, values, indices, names, *, metric_label="Coherence", reference_label="Analytic truth",
    y_limits=(0, 1), y_ticks=(0, 0.25, 0.50, 0.75, 1.0), tools=TOOLS,
):
    reference_and_tools = (reference_label, *tools)
    frequencies = values["frequencies_hz"]
    rows = []
    for index, setting in zip(indices, names, strict=True):
        for state_index, state in enumerate(STATES):
            curves = (values["plateau_truth"][state_index], *values["steady"][index, state_index])
            rows.extend(
                {"Setting": setting, "State": state, "Source": source,
                 "Value": pd.Series(curve, index=frequencies)}
                for source, curve in zip(reference_and_tools, curves, strict=True)
            )
    fig = vp.plot_triple_interaction_series(
        pd.DataFrame(rows), value_col="Value", x_var="Source", panel_var="State",
        facet_var="Setting", x_levels=list(reference_and_tools), panel_levels=list(STATES),
        facet_levels=names, x_label="Frequency (Hz)", y_label=metric_label,
        x_limits=tuple(frequencies[[0, -1]]), x_log=True, y_limits=y_limits,
        y_ticks=y_ticks, line_palette=list(COLORS),
        line_width=1.0, line_alpha=1.0, show_ribbon=False, n_grid=None, **PLOT_STYLE,
    )
    axes = fig.axes[:len(names) * 2]
    for ax in axes:
        for line in ax.lines:
            line.set_linestyle({reference_label: ":", tools[1]: "--"}.get(line.get_label(), "-"))
        for peak in (16, 25):
            ax.axvline(peak, color="#A0A0A0", lw=0.45, ls=":", zorder=0)
    _style_frequency_axes(axes, 2)
    _legend_in_box(axes, loc="best")
    _save_pdf(fig, path)


def _frequency_error(
    path, values, frame, names, ymax, *, method, comparisons=COMPARISONS, metric_label="Coherence",
):
    frequencies = values["frequencies_hz"]
    paired = frame.groupby(["Setting", "comparison", "seed", "frequency_hz"], sort=False)["mae"].mean()
    rows = [
        {"Setting": setting, "Panel": "Frequency-resolved MAE", "comparison": comparison,
         "Value": series.droplevel(["Setting", "comparison", "seed"])}
        for (setting, comparison, _), series in paired.groupby(level=[0, 1, 2], sort=False)
    ]
    fig = vp.plot_triple_interaction_series(
        pd.DataFrame(rows), value_col="Value", x_var="comparison", panel_var="Panel",
        facet_var="Setting", x_levels=list(comparisons), panel_levels=["Frequency-resolved MAE"],
        facet_levels=names, x_label="Frequency (Hz)", y_label=f"Steady-state {metric_label} MAE",
        x_limits=tuple(frequencies[[0, -1]]), x_log=True, y_limits=(0, ymax),
        line_palette=list(COLORS), line_width=1.0, line_alpha=1.0,
        show_ribbon=True, ribbon="sem", ribbon_alpha=0.30, n_grid=frequencies.size,
        **PLOT_STYLE,
    )
    axes = fig.axes[:len(names)]
    _style_frequency_axes(axes, 1)
    for ax in axes:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        for line in ax.lines:
            if len(comparisons) == 3 and line.get_label() == comparisons[1]:
                line.set_linestyle("--")
    labels = axes[0].get_legend_handles_labels()[1]
    if len(comparisons) == 3:
        labels = ["Cross-tool difference" if label == comparisons[-1] else label for label in labels]
    if metric_label == "TRGC":
        labels = [label.replace(" − reference", " − ref.") for label in labels]
    _legend_in_box(axes, loc="upper right", labels=labels)
    _save_pdf(fig, path, top_label=method.title())


def _seed_error(
    path, frame, names, ymax, *, method, comparisons=COMPARISONS, metric_label="Coherence",
):
    palette = dict(zip(comparisons, COLORS[:len(comparisons)], strict=True))
    fig = vp.plot_triple_interaction_scalar(
        frame.assign(Panel="Seed-level MAE"), value_col="mae", x_var="comparison",
        panel_var="Panel", facet_var="Setting", x_levels=list(comparisons),
        panel_levels=["Seed-level MAE"], facet_levels=names, y_label=f"{metric_label} TFR MAE",
        y_limits=(0, ymax), single_x_label=False, xtick_rotation=90,
        jitter_palette=palette, fill_palette=palette, outline_var="comparison",
        outline_palette=palette, jitter_width=0.36, jitter_alpha=0.75, jitter_size=4,
        box_width=0.52, fill_alpha=0.25, box_edge_width=0.60, median_linewidth=0.60,
        whisker_linewidth=0.60, cap_linewidth=0.60, outlier_markersize=0, whiskers="tukey",
        show_raw_mean_line=False, show_emm_line=False, show_emm_ci=False, show_brackets=False,
        sharex="col", sharey=True, **(PLOT_STYLE | {"boxsize": (6.0 * len(comparisons), 25.0)}),
    )
    axes = fig.axes[:len(names)]
    for index, ax in enumerate(axes):
        bottom = index == len(axes) - 1
        ax.set_xlabel("")
        ax.tick_params(width=0.60, bottom=bottom, labelbottom=bottom)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        for spine in ax.spines.values():
            spine.set_linewidth(0.60)
    for label in axes[-1].get_xticklabels():
        label.set_rotation_mode("anchor")
        label.set_horizontalalignment("right")
        label.set_verticalalignment("center")
    _save_pdf(fig, path, top_label=method.title())


def _phase_comparisons(tools):
    baseline, comparator = tools
    right = f"({comparator})" if " + " in comparator else comparator
    return f"{baseline} − truth", f"{comparator} − truth", f"{baseline} − {right}"


def render_truth_figures(
    figures, metric, values, frequency_errors, seed_errors, *, metric_label="Coherence",
    tools=TOOLS, comparisons=COMPARISONS,
) -> list[Path]:
    """Render the same twelve analytic-reference panels for a C1 metric."""
    estimates, truth = values["estimates"], values["truth"]
    errors = np.stack(
        [estimates[:, 0] - truth, estimates[:, 1] - truth, estimates[:, 0] - estimates[:, 1]], axis=1
    )
    difference_bound = np.ceil(np.nanmax(np.abs(errors)) * 10) / 10
    frequencies = values["frequencies_hz"]
    labels = _setting_labels(values)
    settings = dict(zip(values["setting_ids"], labels, strict=True))
    for table in (frequency_errors, seed_errors):
        table["Setting"] = table["setting"].map(settings)
    frequency_limit = np.ceil(frequency_errors["mae"].max() * 10) / 10
    seed_limit = np.ceil(seed_errors["mae"].max() * 10) / 10
    methods = values["methods"]
    order = np.lexsort((values["bandwidth_products"], values["resolutions_s"]))
    figures.mkdir()
    paths = []
    with plt.rc_context({"pdf.fonttype": 42}):
        path = figures / f"{metric}_tfr_truth.pdf"
        _heatmap(path, values, truth[None, None], ["Truth"], ("Analytic truth",), 1,
                 metric_label=metric_label)
        paths.append(path)
        path = figures / f"{metric}_spectrum_truth.pdf"
        _write_truth_psd(
            path, frequencies, values["plateau_truth"].T, (0, 1),
            (0, 0.25, 0.50, 0.75, 1.0), y_label=metric_label, legend_loc="upper left",
        )
        paths.append(path)
        for method in ("morlet", "multitaper"):
            suffix = f"_{method}"
            indices = order[methods[order] == method]
            if "tools_by_setting" in values and len(indices):
                tools = tuple(values["tools_by_setting"][indices[0]])
                comparisons = _phase_comparisons(tools)
            names = [labels[index] for index in indices]
            path = figures / f"{metric}_tfr_estimates{suffix}.pdf"
            _heatmap(path, values, estimates[indices], names, tools, 1, metric_label=metric_label)
            paths.append(path)
            path = figures / f"{metric}_tfr_difference{suffix}.pdf"
            _heatmap(path, values, errors[indices], names, comparisons, difference_bound,
                     difference=True, metric_label=metric_label)
            paths.append(path)
            path = figures / f"{metric}_steady{suffix}.pdf"
            _steady(path, values, indices, names, metric_label=metric_label, tools=tools)
            paths.append(path)
            path = figures / f"{metric}_frequency_mae{suffix}.pdf"
            _frequency_error(path, values, frequency_errors[frequency_errors["Setting"].isin(names)],
                             names, frequency_limit, method=method, comparisons=comparisons, metric_label=metric_label)
            paths.append(path)
            path = figures / f"{metric}_seed_mae{suffix}.pdf"
            _seed_error(path, seed_errors[seed_errors["Setting"].isin(names)], names, seed_limit,
                        method=method, comparisons=comparisons, metric_label=metric_label)
            paths.append(path)
    return paths


def render(output: Path) -> list[Path]:
    data = output / "data"
    archive_path = data / "coherence_surfaces.npz"
    if not archive_path.exists():
        score(output)
    with np.load(archive_path) as archive:
        values = dict(archive)
    return render_truth_figures(
        output / "figures", "coherence", values,
        pd.read_csv(data / "coherence_seed_frequency_mae.csv"),
        pd.read_csv(data / "coherence_seed_mae.csv"),
    )
