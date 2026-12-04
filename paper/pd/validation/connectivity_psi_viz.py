"""Render the twelve S1-style PSI benchmark figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from ..viz import visualpaper as vp
from .connectivity_stats import COMPARISONS, STATES, TOOLS
from .connectivity_trgc_viz import _limit
from .connectivity_viz import COLORS, COMMON_STYLE, PLOT_STYLE, _setting_labels
from .spectral_viz import DPI, TOP_STRIP_STYLE, _save_pdf


BAND_LABELS = ("Low β", "High β")
BAND_POSITIONS = np.arange(len(BAND_LABELS))
TRUTH = "Analytic truth"
STEADY_Y_LIMITS = {
    "morlet_0.3s": (-0.65, 0.35),
    "morlet_5s": (-1.00, 1.00),
    "multitaper_0.3s_p4": (-0.12, 0.12),
    "multitaper_0.3s_p6": (-0.14, 0.10),
    "multitaper_5s_p4": (-0.85, 0.85),
    "multitaper_5s_p6": (-0.55, 0.55),
}
STEADY_LEGEND_SETTINGS = {"morlet": "morlet_0.3s", "multitaper": "multitaper_0.3s_p6"}
BOX_STYLE = dict(
    jitter_width=0.36, jitter_alpha=0.75, jitter_size=2, box_width=0.52, fill_alpha=0.25,
    box_edge_width=0.60, median_linewidth=0.60, whisker_linewidth=0.60, cap_linewidth=0.60,
    outlier_markersize=0, whiskers="tukey", show_raw_mean_line=False, show_emm_line=False,
    show_emm_ci=False, show_brackets=False, sharex="col", sharey=True,
)


def _axis_style(ax):
    ax.tick_params(width=0.60, labelsize=6)
    for spine in ax.spines.values():
        spine.set_linewidth(0.60)


def _heatmaps(path, times, arrays, rows, columns, bound, transition, *, difference=False):
    records = []
    for row, images in zip(rows, arrays, strict=True):
        for column, values in zip(columns, images, strict=True):
            native = np.isfinite(values).any(axis=0)
            records.append({"Setting": row, "Panel": column,
                            "Values": pd.DataFrame(values[:, native], index=BAND_POSITIONS, columns=times[native])})
    kwargs = dict(
        panel_var="Panel", panel_levels=list(columns), value_col="Values",
        x_label="Time (s)", y_label="Band", x_limits=tuple(times[[0, -1]]), y_limits=(-0.5, 1.5),
        colorbar_label="PSI difference" if difference else "PSI", colorbar_width_mm=3.0,
        colorbar_pad_mm=2.0, cbar_label_offset_mm=8.0, vmode="manual", vmin=-bound, vmax=bound,
        cmap=plt.get_cmap("RdBu_r").with_extremes(bad="#D9D9D9"), **COMMON_STYLE,
    )
    single_panel = len(rows) == 1 and len(columns) == 1
    if single_panel:
        kwargs.pop("strip_right_width_mm")
        kwargs.pop("label_right_bg_color")
        fig = vp.plot_double_interaction_df(pd.DataFrame(records), **kwargs)
    else:
        fig = vp.plot_triple_interaction_df(pd.DataFrame(records), facet_var="Setting", facet_levels=list(rows), **kwargs)
    nrows = len(arrays)
    axes = fig.axes[:nrows * len(columns)]
    colorbar = fig.axes[-1]
    renderer = RendererAgg(1, 1, fig.dpi)
    for index, ax in enumerate(axes):
        ax.set_ylim(-0.5, 1.5)
        ax.set_yticks(BAND_POSITIONS, labels=BAND_LABELS)
        ax.set_xticks((30, 60, 90))
        ax.tick_params(axis="x", labelbottom=index // len(columns) == nrows - 1)
        ax.tick_params(axis="y", labelleft=index % len(columns) == 0)
        ax.axvline(transition, color="#404040", lw=0.60, ls=":", alpha=0.60)
        for layer in ax.collections:
            layer.set_rasterized(True)
        _axis_style(ax)
    for ax in fig.axes[len(axes):-1]:
        for label in ax.texts:
            if label.get_text() in columns:
                width = label.get_window_extent(renderer).width
                available = ax.bbox.width - renderer.points_to_pixels(2.0)
                if width > available:
                    label.set_fontsize(label.get_fontsize() * available / width)
    colorbar.set_yticks(np.linspace(-bound, bound, 5))
    _axis_style(colorbar)
    _save_pdf(fig, path, top_label=columns[0] if single_panel else None)


def _framed_legend(ax, *, handles=None, loc="upper right"):
    if handles is None:
        handles, _ = ax.get_legend_handles_labels()
    legend = ax.legend(handles=handles, loc=loc, fontsize=6, framealpha=0.90,
                       facecolor="white", edgecolor="#CCCCCC", handlelength=1.2,
                       handletextpad=0.35, borderpad=0.30, labelspacing=0.35)
    legend.get_frame().set_linewidth(0.60)
    return legend


def _legend_inside(axes, peak, *, handles=None):
    ax = axes[0]
    legend = _framed_legend(ax, handles=handles)
    renderer = RendererAgg(1, 1, ax.figure.dpi)
    legend_bottom = legend.get_window_extent(renderer).y0 - renderer.points_to_pixels(2.0)
    fraction = (legend_bottom - ax.bbox.y0) / ax.bbox.height
    lower, upper = ax.get_ylim()
    upper = max(upper, lower + (peak - lower) / fraction)
    for panel in axes:
        panel.set_ylim(lower, upper)
        panel.yaxis.set_major_locator(MaxNLocator(nbins=5))


def _band_truth(path, plateau, bound):
    font = COMMON_STYLE["font_family"]
    layout = vp._compute_fig_layout_from_box_mm(
        nrows=1, ncols=1, boxsize_mm=COMMON_STYLE["boxsize"], x_label_text="Band", y_label_text="PSI",
        x_label_offset_mm=COMMON_STYLE["x_label_offset_mm"], y_label_offset_mm=COMMON_STYLE["y_label_offset_mm"],
        axis_label_fontsize=7, font_family=font, dpi=DPI,
    )
    fig, ax = plt.subplots(figsize=layout["figsize_in"], dpi=DPI)
    fig.patch.set_alpha(0)
    left, bottom, right, top = layout["rect"]
    fig.subplots_adjust(left=left, bottom=bottom, right=right, top=top)
    ax.set_facecolor("none")
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="#404040", lw=0.60, ls=":", alpha=0.60)
    for k, state in enumerate(STATES):
        ax.plot(BAND_POSITIONS + (k - 0.5) * 0.10, plateau[k], marker=("o", "s")[k],
                markersize=3, linestyle="none", color=COLORS[k], label=state)
    ax.set_xticks(BAND_POSITIONS, labels=BAND_LABELS)
    ax.set_xlim(-0.40, 1.40)
    ax.set_ylim(-bound, bound)
    _axis_style(ax)
    vp._draw_global_labels_and_title(fig, layout, x_label="Band", y_label="PSI",
                                     axis_label_fontsize=7, title=None, font_family=font)
    _legend_inside([ax], float(plateau.max()))
    _save_pdf(fig, path, top_label=TRUTH)


def _band_boxes(path, frame, rows, panels, bands, series, y_label, y_limits, peak=None, *,
                truth=None, top_label=None, legend_panel=0):
    slots = [(band, source) for band in bands for source in series]
    positions = {slot: index for index, slot in enumerate(slots)}
    frame = frame.assign(Position=[positions[key] for key in zip(frame["band"], frame["Series"], strict=True)])
    palette = dict(zip(series, COLORS[1:] if truth is not None else COLORS, strict=True))
    row_limits = isinstance(y_limits, dict)
    box_style = BOX_STYLE | {"sharey": "row"} if row_limits else BOX_STYLE
    fig = vp.plot_triple_interaction_scalar(
        frame, value_col="Value", x_var="Position", panel_var="Panel", facet_var="Setting",
        x_levels=list(range(len(slots))), panel_levels=list(panels), facet_levels=rows,
        x_label="Band", y_label=y_label, y_limits=y_limits,
        jitter_var="Series", fill_var="Series", outline_var="Series",
        jitter_palette=palette, fill_palette=palette, outline_palette=palette,
        **box_style, **(PLOT_STYLE | {"boxsize": (6.0 * len(slots), 25.0)}),
    )
    axes = fig.axes[:len(rows) * len(panels)]
    group_starts = np.arange(len(bands)) * len(series)
    group_centers = group_starts + (len(series) - 1) / 2
    for index, ax in enumerate(axes):
        row, column = divmod(index, len(panels))
        ax.set_xticks(group_centers, labels=BAND_LABELS)
        ax.tick_params(axis="x", labelbottom=row == len(rows) - 1)
        ax.tick_params(axis="y", labelleft=column == 0)
        _axis_style(ax)
        if truth is not None:
            ax.axhline(0, color="#404040", lw=0.60, ls=":", alpha=0.60, zorder=1)
            for start, level in zip(group_starts, truth[column], strict=True):
                ax.plot([start - 0.28, start + len(series) - 0.72], [level, level],
                        color=COLORS[0], linewidth=1.0, linestyle=":", zorder=4)
        for layer in ax.collections:
            layer.set_clip_on(False)
    handles = [Patch(facecolor=to_rgba(color, BOX_STYLE["fill_alpha"]), edgecolor=color,
                     linewidth=0.60, label=label) for label, color in palette.items()]
    if truth is not None:
        handles.insert(0, Line2D([], [], color=COLORS[0], linewidth=1.0, linestyle=":", label=TRUTH))
    if row_limits:
        _framed_legend(axes[legend_panel], handles=handles, loc="lower right")
        for ax in axes:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    else:
        _legend_inside(axes, peak, handles=handles)
    _save_pdf(fig, path, top_label=top_label)


def _seed_boxes(path, frame, rows, method, bound):
    palette = dict(zip(COMPARISONS, COLORS, strict=True))
    fig = vp.plot_triple_interaction_scalar(
        frame.assign(Panel="Seed-level MAE"), value_col="mae", x_var="comparison",
        panel_var="Panel", facet_var="Setting", x_levels=list(COMPARISONS),
        panel_levels=["Seed-level MAE"], facet_levels=rows, y_label="PSI TFR MAE",
        y_limits=(0, bound), single_x_label=False, xtick_rotation=90,
        jitter_palette=palette, fill_palette=palette, outline_var="comparison", outline_palette=palette,
        **BOX_STYLE, **(PLOT_STYLE | {"boxsize": (6.0 * len(COMPARISONS), 25.0)}),
    )
    axes = fig.axes[:len(rows)]
    for i, ax in enumerate(axes):
        bottom = i == len(axes) - 1
        ax.set_xlabel("")
        ax.tick_params(axis="x", bottom=bottom, labelbottom=bottom)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        _axis_style(ax)
    for label in axes[-1].get_xticklabels():
        label.set_rotation_mode("anchor")
        label.set_horizontalalignment("right")
        label.set_verticalalignment("center")
    _save_pdf(fig, path, top_label=method.title())


def _render_band_figures(data, figures, values):
    names = values["setting_ids"]
    labels = dict(zip(names, _setting_labels(values), strict=True))
    bands = values["band_names"]
    plateau = values["plateau_truth"]
    steady = pd.read_csv(data / "psi_seed_bands.csv").rename(columns={"state": "Panel", "tool": "Series", "psi": "Value"})
    steady["Setting"] = steady["setting"].map(labels)
    band_mae = pd.read_csv(data / "psi_seed_band_mae.csv")
    grouped = band_mae.groupby(["setting", "comparison", "band", "seed"])["mae"].agg(["mean", "count"])
    band_mae = grouped["mean"].where(grouped["count"] == len(STATES)).rename("Value").reset_index()
    band_mae = band_mae.rename(columns={"comparison": "Series"})
    band_mae["Setting"] = band_mae["setting"].map(labels)
    order = np.lexsort((values["bandwidth_products"], values["resolutions_s"]))
    method_rows = {method: order[values["methods"][order] == method] for method in ("morlet", "multitaper")}
    first_settings = [names[indices[0]] for indices in method_rows.values()]
    probe = steady["seed"].nunique() == 1
    if probe:
        steady_bound = _limit(plateau, steady["Value"])
        first_steady = steady[steady["setting"].isin(first_settings) & steady["Panel"].eq(STATES[0])]
        steady_peak = max(float(plateau[0].max()), float(first_steady["Value"].max()))
        probe_layout = dict(y_limits=(-steady_bound, steady_bound), peak=steady_peak)
    mae_bound = _limit(band_mae["Value"])
    mae_peak = float(band_mae.loc[band_mae["setting"].isin(first_settings), "Value"].max())

    paths = []
    with plt.rc_context({"pdf.fonttype": 42, "font.family": COMMON_STYLE["font_family"]}):
        path = figures / "psi_band_truth.pdf"
        _band_truth(path, plateau, _limit(plateau, values["steady"]))
        paths.append(path)
        for method, indices in method_rows.items():
            settings = names[indices].tolist()
            rows = [labels[setting] for setting in settings]
            if probe:
                steady_layout = probe_layout
            else:
                legend_row = settings.index(STEADY_LEGEND_SETTINGS[method])
                steady_layout = dict(
                    y_limits={labels[setting]: STEADY_Y_LIMITS[setting] for setting in settings},
                    legend_panel=legend_row * len(STATES) + STATES.index("After"),
                )
            path = figures / f"psi_steady_{method}.pdf"
            _band_boxes(path, steady[steady["Setting"].isin(rows)], rows, STATES, bands, TOOLS,
                        "PSI", truth=plateau, **steady_layout)
            paths.append(path)
            path = figures / f"psi_band_mae_{method}.pdf"
            panel = method.title()
            _band_boxes(path, band_mae[band_mae["Setting"].isin(rows)].assign(Panel=panel),
                        rows, (panel,), bands, COMPARISONS, "Steady-state PSI MAE", (0, mae_bound),
                        mae_peak, top_label=panel)
            paths.append(path)
    return paths


def render(output: Path):
    data = output / "data"
    with np.load(data / "psi_surfaces.npz") as archive:
        values = dict(archive)
    times = values["times_s"]
    transition = values["transition_s"].mean()
    truth, estimates = values["truth"], values["estimates"]
    differences = np.stack((estimates[:, 0] - truth, estimates[:, 1] - truth, estimates[:, 0] - estimates[:, 1]), axis=1)
    estimate_bound, difference_bound = _limit(truth, estimates), _limit(differences)
    names = values["setting_ids"]
    labels = dict(zip(names, _setting_labels(values), strict=True))
    seed = pd.read_csv(data / "psi_seed_mae.csv")
    seed["Setting"] = seed["setting"].map(labels)
    seed_bound = _limit(seed["mae"])

    figures = output / "figures"
    figures.mkdir()
    band_paths = _render_band_figures(data, figures, values)
    paths = []
    order = np.lexsort((values["bandwidth_products"], values["resolutions_s"]))
    with plt.rc_context({"pdf.fonttype": 42, "font.family": COMMON_STYLE["font_family"]}):
        path = figures / "psi_tfr_truth.pdf"
        _heatmaps(path, times, truth[None, None], ["Truth"], (TRUTH,), estimate_bound, transition)
        paths.append(path)
        paths.append(band_paths[0])
        for method in ("morlet", "multitaper"):
            indices = order[values["methods"][order] == method]
            rows = [labels[names[i]] for i in indices]
            path = figures / f"psi_tfr_estimates_{method}.pdf"
            _heatmaps(path, times, estimates[indices], rows, TOOLS, estimate_bound, transition)
            paths.append(path)
            path = figures / f"psi_tfr_difference_{method}.pdf"
            _heatmaps(path, times, differences[indices], rows, COMPARISONS, difference_bound, transition, difference=True)
            paths.append(path)
            paths.extend((figures / f"psi_steady_{method}.pdf", figures / f"psi_band_mae_{method}.pdf"))
            path = figures / f"psi_seed_mae_{method}.pdf"
            _seed_boxes(path, seed[seed["Setting"].isin(rows)], rows, method, seed_bound)
            paths.append(path)
    return paths
