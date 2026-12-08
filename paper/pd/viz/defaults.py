from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Final, Literal

from cmcrameri import cm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

from paper.pd.viz import visualpaper as vdf


# %% canonical PLOT_PARAMETERS.md constants
FONT: Final[str] = "Arial Unicode MS"
DPI: Final[int] = 600
TOP_STRIP_BG: Final[str] = "#D7E3E0"
RIGHT_STRIP_BG: Final[str] = "#E3DCCF"

NPG_PALETTE: Final[tuple[str, ...]] = (
    "#E64B35",
    "#4DBBD5",
    "#00A087",
    "#3C5488",
    "#F39B7F",
    "#8491B4",
    "#91D1C2",
    "#DC0000",
    "#7E6148",
    "#B09C85",
)

BAND_DISPLAY_LABELS: Final[dict[str, str]] = {
    "delta": "δ",
    "theta": "θ",
    "alpha": "α",
    "beta": "β",
    "beta_low": "low-β",
    "beta_high": "high-β",
    "gamma": "γ",
}

BAND_BOUNDARIES_HZ: Final[tuple[float, ...]] = (4.0, 8.0, 13.0, 20.0, 35.0)
SPARSE_FREQ_TICKS_75: Final[tuple[int, ...]] = (2, 4, 8, 13, 35, 75)
SPARSE_FREQ_TICKS_95: Final[tuple[int, ...]] = (2, 4, 8, 13, 35, 95)

BAND_SHADOWS_2_75: Final[tuple[tuple[float, float, str], ...]] = (
    (2.0, 4.0, "#E5E5E540"),
    (4.0, 8.0, "#CCCCCC40"),
    (8.0, 13.0, "#B3B3B340"),
    (13.0, 20.0, "#9A9A9A40"),
    (20.0, 35.0, "#81818140"),
    (35.0, 75.0, "#68686840"),
)

BAND_SHADOWS_2_95: Final[tuple[tuple[float, float, str], ...]] = (
    (2.0, 4.0, "#E5E5E540"),
    (4.0, 8.0, "#CCCCCC40"),
    (8.0, 13.0, "#B3B3B340"),
    (13.0, 20.0, "#9A9A9A40"),
    (20.0, 35.0, "#81818140"),
    (35.0, 95.0, "#68686840"),
)


# %% shared PLOT_PARAMETERS.md matplotlib primitives
def rc_style() -> dict[str, object]:
    """Return canonical rcParams dict matching PLOT_PARAMETERS.md."""
    return {
        "font.family": FONT,
        "font.size": 7.0,
        "axes.labelsize": 7.0,
        "axes.linewidth": 0.60,
        "axes.edgecolor": "#000000",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.60,
        "ytick.major.width": 0.60,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 1.0,
        "ytick.major.pad": 1.0,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "legend.fontsize": 7.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
        "savefig.facecolor": "none",
        "savefig.edgecolor": "none",
        "savefig.transparent": False,
    }


def style_1d_axis(ax: plt.Axes, *, transparent_patch: bool = True) -> None:
    """Apply PLOT_PARAMETERS.md Section 1.3 styling for 1D axes."""
    if transparent_patch:
        ax.patch.set_alpha(0.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.60)
    ax.spines["bottom"].set_linewidth(0.60)
    ax.spines["left"].set_color("#000000")
    ax.spines["bottom"].set_color("#000000")
    ax.tick_params(
        direction="out",
        width=0.60,
        length=2.5,
        pad=1.0,
        labelsize=6.0,
        colors="#000000",
    )
    ax.grid(False)


def apply_log_freq_axis(
    ax: plt.Axes,
    *,
    axis: Literal["x", "y"] = "x",
    xlim: tuple[float, float] = (2.0, 75.0),
    ticks: Sequence[int] = SPARSE_FREQ_TICKS_75,
    show_xticklabels: bool = True,
    show_band_shadows: bool = False,
    band_shadows: Sequence[tuple[float, float, str]] | None = None,
    boundaries_hz: Sequence[float] = BAND_BOUNDARIES_HZ,
) -> None:
    """Configure a log-frequency axis with optional 6-band shading and guides."""
    if axis == "x":
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        labels = [str(t) for t in ticks] if show_xticklabels else ["" for _ in ticks]
        ax.set_xticks(ticks, labels=labels)
        ax.xaxis.set_minor_locator(NullLocator())
        if show_band_shadows:
            spans = (
                band_shadows
                if band_shadows is not None
                else (BAND_SHADOWS_2_95 if xlim[1] > 80.0 else BAND_SHADOWS_2_75)
            )
            for lo, hi, color in spans:
                ax.axvspan(lo, hi, facecolor=color, edgecolor="none", zorder=0)
            for boundary in boundaries_hz:
                if xlim[0] < boundary < xlim[1]:
                    ax.axvline(
                        boundary,
                        color="#404040",
                        linestyle=":",
                        linewidth=0.60,
                        alpha=0.60,
                        zorder=1,
                    )
    else:
        ax.set_yscale("log")
        ax.set_ylim(*xlim)
        ax.set_yticks(ticks, labels=[str(t) for t in ticks])
        ax.yaxis.set_minor_locator(NullLocator())


def add_opaque_top_strip(
    fig: plt.Figure,
    ax: plt.Axes,
    label: str,
    *,
    height_mm: float = 4.5,
    pad_mm: float = 2.0,
    bg_color: str = TOP_STRIP_BG,
) -> plt.Axes:
    """Add an opaque top facet strip preserved under transparent PDF export."""
    fig_h_mm = float(fig.get_figheight()) * 25.4
    pos = ax.get_position()
    h_frac = height_mm / fig_h_mm
    pad_frac = pad_mm / fig_h_mm
    sax = fig.add_axes([pos.x0, pos.y1 + pad_frac, pos.width, h_frac])
    sax.set_xticks([])
    sax.set_yticks([])
    for sp in sax.spines.values():
        sp.set_visible(False)
    sax.patch.set_alpha(0.0)
    sax.add_patch(
        Rectangle(
            (0.0, 0.0),
            1.0,
            1.0,
            transform=sax.transAxes,
            facecolor=bg_color,
            edgecolor="none",
            zorder=0,
        )
    )
    sax.text(
        0.5,
        0.5,
        label,
        transform=sax.transAxes,
        ha="center",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color="#000000",
        fontfamily=FONT,
        zorder=2,
    )
    return sax


def add_opaque_right_strip(
    fig: plt.Figure,
    ax: plt.Axes,
    label: str,
    *,
    width_mm: float = 4.5,
    pad_mm: float = 2.0,
    bg_color: str = RIGHT_STRIP_BG,
) -> plt.Axes:
    """Add an opaque right facet strip preserved under transparent PDF export."""
    fig_w_mm = float(fig.get_figwidth()) * 25.4
    pos = ax.get_position()
    w_frac = width_mm / fig_w_mm
    pad_frac = pad_mm / fig_w_mm
    sax = fig.add_axes([pos.x1 + pad_frac, pos.y0, w_frac, pos.height])
    sax.set_xticks([])
    sax.set_yticks([])
    for sp in sax.spines.values():
        sp.set_visible(False)
    sax.patch.set_alpha(0.0)
    sax.add_patch(
        Rectangle(
            (0.0, 0.0),
            1.0,
            1.0,
            transform=sax.transAxes,
            facecolor=bg_color,
            edgecolor="none",
            zorder=0,
        )
    )
    sax.text(
        0.5,
        0.5,
        label,
        transform=sax.transAxes,
        ha="center",
        va="center",
        rotation=-90,
        fontsize=7.0,
        fontweight="bold",
        color="#000000",
        fontfamily=FONT,
        zorder=2,
    )
    return sax


def visible_inbounds_tick_bboxes(ax: plt.Axes, axis: Literal["x", "y"], renderer) -> list:
    """Return rendered window bboxes for visible in-bounds tick labels only."""
    lo, hi = sorted(ax.get_ylim() if axis == "y" else ax.get_xlim())
    span = max(hi - lo, 1e-12)
    eps = 1e-6 * span
    locs = ax.get_yticks() if axis == "y" else ax.get_xticks()
    labels = ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()
    out = []
    for loc, tick in zip(locs, labels):
        if lo - eps <= float(loc) <= hi + eps and tick.get_visible() and tick.get_text().strip():
            out.append(tick.get_window_extent(renderer))
    return out


def place_global_axis_labels_edge_gap(
    fig: plt.Figure,
    axes: np.ndarray,
    *,
    x_label: str | None = None,
    y_label: str | None = None,
    gap_mm: float = 1.50,
    fontsize: float = 7.0,
) -> None:
    """Place shared global X/Y labels at calibrated 1.50 mm PDF edge-to-edge gap."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w_px = float(fig.bbox.width)
    fig_h_px = float(fig.bbox.height)
    px_per_mm = float(fig.dpi) / 25.4
    # Compensate Arial Unicode MS Agg em-box padding vs exported PDF glyph bboxes.
    y_gap_px = (gap_mm + 0.17) * px_per_mm
    x_gap_px = (gap_mm + 0.98) * px_per_mm

    arr = np.atleast_2d(axes)
    visible_axes = [ax for ax in arr.ravel() if ax.get_visible() and ax.axison]
    grid_x0 = min(ax.get_position().x0 for ax in visible_axes)
    grid_x1 = max(ax.get_position().x1 for ax in visible_axes)
    grid_y0 = min(ax.get_position().y0 for ax in visible_axes)
    grid_y1 = max(ax.get_position().y1 for ax in visible_axes)

    if y_label:
        left_ticks = []
        for ax in arr[:, 0]:
            if not (ax.get_visible() and ax.axison):
                continue
            left_ticks.extend(visible_inbounds_tick_bboxes(ax, "y", renderer))
        if left_ticks:
            # Subscripted mathtext (e.g. $\log_{10}$) includes ~0.30 mm extra descender padding.
            has_math_sub = ("$" in y_label) and ("_" in y_label)
            eff_y_gap_px = ((gap_mm - 0.13) if has_math_sub else (gap_mm + 0.17)) * px_per_mm
            min_x0_px = min(bb.x0 for bb in left_ticks)
            cy = 0.5 * (grid_y0 + grid_y1)
            t_y = fig.text(
                (min_x0_px - eff_y_gap_px) / fig_w_px,
                cy,
                y_label,
                ha="right",
                va="center",
                rotation=90,
                multialignment="center",
                fontsize=fontsize,
                color="#000000",
                fontfamily=FONT,
            )
            fig.canvas.draw()
            bb_y = t_y.get_window_extent(renderer)
            delta_x_frac = ((min_x0_px - bb_y.x1) - eff_y_gap_px) / fig_w_px
            t_y.set_position((t_y.get_position()[0] + delta_x_frac, cy))

    if x_label:
        bottom_ticks = []
        for ax in arr[-1, :]:
            if not (ax.get_visible() and ax.axison):
                continue
            bottom_ticks.extend(visible_inbounds_tick_bboxes(ax, "x", renderer))
        if bottom_ticks:
            min_y0_px = min(bb.y0 for bb in bottom_ticks)
            cx = 0.5 * (grid_x0 + grid_x1)
            t_x = fig.text(
                cx,
                (min_y0_px - x_gap_px) / fig_h_px,
                x_label,
                ha="center",
                va="top",
                fontsize=fontsize,
                color="#000000",
                fontfamily=FONT,
            )
            fig.canvas.draw()
            bb_x = t_x.get_window_extent(renderer)
            delta_y_frac = ((min_y0_px - bb_x.y1) - x_gap_px) / fig_h_px
            t_x.set_position((cx, t_x.get_position()[1] + delta_y_frac))


def place_per_axis_ylabel_edge_gap(
    fig: plt.Figure,
    axes_group: plt.Axes | Sequence[plt.Axes],
    y_label: str,
    *,
    gap_mm: float = 1.50,
    fontsize: float = 7.0,
) -> None:
    """Place a Y-axis label for one axis or a vertical group at calibrated 1.50 mm gap."""
    ax_list = [axes_group] if isinstance(axes_group, plt.Axes) else list(axes_group)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w_px = float(fig.bbox.width)
    px_per_mm = float(fig.dpi) / 25.4
    y_gap_px = (gap_mm + 0.17) * px_per_mm
    ticks = []
    for ax in ax_list:
        ticks.extend(visible_inbounds_tick_bboxes(ax, "y", renderer))
    if not ticks:
        return
    min_x0_px = min(bb.x0 for bb in ticks)
    y0 = min(ax.get_position().y0 for ax in ax_list)
    y1 = max(ax.get_position().y1 for ax in ax_list)
    cy = 0.5 * (y0 + y1)
    t_y = fig.text(
        (min_x0_px - y_gap_px) / fig_w_px,
        cy,
        y_label,
        ha="right",
        va="center",
        rotation=90,
        multialignment="center",
        fontsize=fontsize,
        color="#000000",
        fontfamily=FONT,
    )
    fig.canvas.draw()
    bb_y = t_y.get_window_extent(renderer)
    delta_x_frac = ((min_x0_px - bb_y.x1) - y_gap_px) / fig_w_px
    t_y.set_position((t_y.get_position()[0] + delta_x_frac, cy))


def place_per_axis_xlabel_edge_gap(
    fig: plt.Figure,
    axes_group: plt.Axes | Sequence[plt.Axes],
    x_label: str,
    *,
    gap_mm: float = 1.50,
    fontsize: float = 7.0,
) -> None:
    """Place an X-axis label for one axis or a horizontal row at calibrated 1.50 mm gap."""
    ax_list = [axes_group] if isinstance(axes_group, plt.Axes) else list(axes_group)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_h_px = float(fig.bbox.height)
    px_per_mm = float(fig.dpi) / 25.4
    x_gap_px = (gap_mm + 0.98) * px_per_mm
    ticks = []
    for ax in ax_list:
        ticks.extend(visible_inbounds_tick_bboxes(ax, "x", renderer))
    if not ticks:
        return
    min_y0_px = min(bb.y0 for bb in ticks)
    x0 = min(ax.get_position().x0 for ax in ax_list)
    x1 = max(ax.get_position().x1 for ax in ax_list)
    cx = 0.5 * (x0 + x1)
    t_x = fig.text(
        cx,
        (min_y0_px - x_gap_px) / fig_h_px,
        x_label,
        ha="center",
        va="top",
        fontsize=fontsize,
        color="#000000",
        fontfamily=FONT,
    )
    fig.canvas.draw()
    bb_x = t_x.get_window_extent(renderer)
    delta_y_frac = ((min_y0_px - bb_x.y1) - x_gap_px) / fig_h_px
    t_x.set_position((cx, t_x.get_position()[1] + delta_y_frac))


def style_legend(leg) -> None:
    """Apply PLOT_PARAMETERS.md Section 1.7 legend frame styling."""
    frame = leg.get_frame()
    frame.set_facecolor("#FFFFFF")
    frame.set_edgecolor("#CCCCCC")
    frame.set_linewidth(0.60)
    frame.set_alpha(0.90)


def place_bottom_legend(
    fig: plt.Figure,
    axes: np.ndarray,
    handles: Sequence[object],
    *,
    ncol: int,
    fontsize: float = 7.0,
    gap_mm: float = 2.6,
    anchor_text_substr: str | None = None,
    handlelength: float = 1.2,
    handletextpad: float = 0.35,
    borderpad: float = 0.30,
    columnspacing: float = 0.95,
) -> None:
    """Place a single horizontal shared legend centered below the bottom row."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_h_px = float(fig.bbox.height)
    arr = np.atleast_2d(axes)
    bottom_candidates = [
        bb.y0
        for ax in arr[-1, :]
        for bb in visible_inbounds_tick_bboxes(ax, "x", renderer)
    ]
    if anchor_text_substr:
        for t in fig.texts:
            if anchor_text_substr in t.get_text():
                bottom_candidates.append(t.get_window_extent(renderer).y0)
    bottom_px = min(bottom_candidates) if bottom_candidates else 0.0
    leg_y = (bottom_px - gap_mm * (fig.dpi / 25.4)) / fig_h_px
    cx = 0.5 * (
        min(ax.get_position().x0 for ax in arr.ravel())
        + max(ax.get_position().x1 for ax in arr.ravel())
    )
    leg = fig.legend(
        handles=list(handles),
        loc="upper center",
        bbox_to_anchor=(cx, leg_y),
        ncol=ncol,
        fontsize=fontsize,
        frameon=True,
        handlelength=handlelength,
        handletextpad=handletextpad,
        borderpad=borderpad,
        columnspacing=columnspacing,
    )
    style_legend(leg)


def place_colorbar_label_edge_gap(
    fig: plt.Figure,
    cbar,
    z_label: str,
    *,
    gap_mm: float = 1.50,
    fontsize: float = 7.0,
) -> None:
    """Place a colorbar title (90° rotated) at calibrated 1.50 mm from rightmost tick."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w_px = float(fig.bbox.width)
    px_per_mm = float(fig.dpi) / 25.4
    # Compensate Arial Unicode MS Agg ascender-side em-box padding vs exported PDF glyph bbox.
    z_gap_px = (gap_mm + 0.82) * px_per_mm
    ticks = visible_inbounds_tick_bboxes(cbar.ax, "y", renderer)
    if not ticks:
        return
    max_x1_px = max(bb.x1 for bb in ticks)
    pos = cbar.ax.get_position()
    cy = 0.5 * (pos.y0 + pos.y1)
    t_z = fig.text(
        (max_x1_px + z_gap_px) / fig_w_px,
        cy,
        z_label,
        ha="left",
        va="center",
        rotation=90,
        multialignment="center",
        fontsize=fontsize,
        color="#000000",
        fontfamily=FONT,
    )
    fig.canvas.draw()
    bb_z = t_z.get_window_extent(renderer)
    delta_x_frac = ((max_x1_px + z_gap_px) - bb_z.x0) / fig_w_px
    t_z.set_position((t_z.get_position()[0] + delta_x_frac, cy))


def _bbox_intersection_area(b1, b2) -> float:
    """Return overlap area in display px^2 between two Matplotlib Bbox objects."""
    dx = min(float(b1.x1), float(b2.x1)) - max(float(b1.x0), float(b2.x0))
    dy = min(float(b1.y1), float(b2.y1)) - max(float(b1.y0), float(b2.y0))
    return float(dx * dy) if (dx > 0.0 and dy > 0.0) else 0.0


def _relocate_legend_clear_of_bars(
    fig: plt.Figure,
    ax: plt.Axes,
    bar_artists: Sequence[plt.Line2D],
    *,
    pad_pt: float = 3.0,
) -> None:
    """Move an inside-box legend away from top significance interval bars when needed."""
    leg = ax.get_legend()
    if leg is None or not bar_artists:
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pad_px = pad_pt * float(fig.dpi) / 72.0
    bar_set = set(bar_artists)

    bar_bboxes = []
    for artist in bar_artists:
        bb = artist.get_window_extent(renderer)
        bar_bboxes.append(bb.padded(pad_px, pad_px))

    def _sig_overlap(lbox) -> float:
        return sum(_bbox_intersection_area(lbox, bb) for bb in bar_bboxes)

    cur_box = leg.get_window_extent(renderer)
    if _sig_overlap(cur_box) <= 0.0:
        return

    # Collect display-space data vertices (curves & ribbons) to minimize data occlusion.
    pts_list: list[np.ndarray] = []
    for ln in ax.lines:
        if ln in bar_set:
            continue
        xd = np.asarray(ln.get_xdata(), dtype=float)
        yd = np.asarray(ln.get_ydata(), dtype=float)
        if xd.size > 2:
            mask = np.isfinite(xd) & np.isfinite(yd)
            if np.any(mask):
                pts_list.append(ax.transData.transform(np.column_stack([xd[mask], yd[mask]])))
    for col in ax.collections:
        for path in col.get_paths():
            verts = path.vertices
            if verts.size > 0:
                pts_list.append(ax.transData.transform(verts))
    data_pts = np.vstack(pts_list) if pts_list else np.empty((0, 2), dtype=float)

    def _data_hits(lbox) -> int:
        if data_pts.size == 0:
            return 0
        inside = (
            (data_pts[:, 0] >= lbox.x0)
            & (data_pts[:, 0] <= lbox.x1)
            & (data_pts[:, 1] >= lbox.y0)
            & (data_pts[:, 1] <= lbox.y1)
        )
        return int(np.count_nonzero(inside))

    candidates = (
        "lower right",
        "lower left",
        "upper left",
        "upper right",
        "lower center",
        "center right",
        "center left",
    )
    best_loc = None
    best_score: tuple[bool, float, int] | None = None
    for cand in candidates:
        leg.set_loc(cand)
        fig.canvas.draw()
        lbox = leg.get_window_extent(renderer)
        s_ov = _sig_overlap(lbox)
        score = (s_ov > 0.0, s_ov, _data_hits(lbox))
        if best_score is None or score < best_score:
            best_score = score
            best_loc = cand
    if best_loc is not None:
        leg.set_loc(best_loc)
        fig.canvas.draw()


def draw_significance_interval_bars(
    ax: plt.Axes,
    intervals: Sequence[dict[str, object]],
    *,
    y_top: float = 0.96,
    y_step: float = 0.04,
    linewidth: float = 1.50,
) -> list[plt.Line2D]:
    """Draw PLOT_PARAMETERS.md §2.3 significance interval bars inside top of ax."""
    if not intervals:
        return []
    max_row = max(int(item.get("row", 0)) for item in intervals)
    y_low_bar = y_top - max_row * y_step
    target_data_top = max(0.75, y_low_bar - 0.05)

    # Reserve top headroom on linear y-axes so data curves/ribbons stay clear of bars.
    if ax.get_yscale() == "linear":
        y0, y1 = ax.get_ylim()
        span = y1 - y0
        if span > 0:
            ymax_candidates: list[float] = []
            for ln in ax.lines:
                xd = np.asarray(ln.get_xdata(), dtype=float)
                yd = np.asarray(ln.get_ydata(), dtype=float)
                if xd.size > 2:
                    fin = yd[np.isfinite(yd)]
                    if fin.size:
                        ymax_candidates.append(float(np.max(fin)))
            for col in ax.collections:
                for path in col.get_paths():
                    if path.vertices.size:
                        ys = path.vertices[:, 1]
                        fin = ys[np.isfinite(ys)]
                        if fin.size:
                            ymax_candidates.append(float(np.max(fin)))
            if ymax_candidates:
                data_ymax = max(ymax_candidates)
                if data_ymax > y0 + target_data_top * span:
                    new_y1 = y0 + (data_ymax - y0) / target_data_top
                    ax.set_ylim(y0, new_y1)

    trans = ax.get_xaxis_transform()
    drawn: list[plt.Line2D] = []
    for item in intervals:
        row_idx = int(item.get("row", 0))
        y_frac = y_top - row_idx * y_step
        color = str(item.get("color", "#000000"))
        start = float(item["start"])
        end = float(item["end"])
        wraps = bool(item.get("wraps", False)) or (start > end)
        segments = ((start, 100.0), (0.0, end)) if wraps else ((start, end),)
        for x0, x1 in segments:
            if x1 > x0:
                (line_art,) = ax.plot(
                    [x0, x1],
                    [y_frac, y_frac],
                    transform=trans,
                    color=color,
                    linewidth=linewidth,
                    solid_capstyle="butt",
                    zorder=6,
                )
                drawn.append(line_art)
    return drawn


def finalize_pd_figure(
    fig: plt.Figure,
    *,
    gap_mm: float = 1.50,
    log_x_ticks: Sequence[int] | None = None,
    log_y_ticks: Sequence[int] | None = None,
    hide_minor_x: bool = False,
    hide_minor_y: bool = False,
    rotate_long_xticks: bool = False,
    sig_intervals: Sequence[dict[str, object]] | None = None,
) -> None:
    """Apply PLOT_PARAMETERS.md §1.3/§1.4/§2.3 post-layout calibration to a visualpaper figure."""
    axes = getattr(fig, "_vp_data_axes", None)
    if axes is None:
        return
    arr = np.atleast_2d(axes)
    nrows, ncols = arr.shape
    for i in range(nrows):
        for j in range(ncols):
            ax = arr[i, j]
            for sp in ax.spines.values():
                sp.set_linewidth(0.60)
                sp.set_color("#000000")
            ax.tick_params(
                direction="out",
                width=0.60,
                length=2.5,
                pad=1.0,
                labelsize=6.0,
                colors="#000000",
            )
            if log_x_ticks is not None:
                ax.set_xticks(log_x_ticks, labels=[str(t) for t in log_x_ticks])
                ax.tick_params(labelbottom=(i == nrows - 1))
            if log_y_ticks is not None:
                ax.set_yticks(log_y_ticks, labels=[str(t) for t in log_y_ticks])
                ax.tick_params(labelleft=(j == 0))
            if hide_minor_x or log_x_ticks is not None:
                ax.xaxis.set_minor_locator(NullLocator())
            if hide_minor_y or log_y_ticks is not None:
                ax.yaxis.set_minor_locator(NullLocator())
            if rotate_long_xticks and i == nrows - 1:
                tick_texts = [t.get_text() for t in ax.get_xticklabels() if t.get_text().strip()]
                if len(tick_texts) >= 4 or any(len(s) >= 7 for s in tick_texts):
                    for t in ax.get_xticklabels():
                        t.set_rotation(30)
                        t.set_ha("right")
            if sig_intervals:
                bar_artists = draw_significance_interval_bars(ax, sig_intervals)
                _relocate_legend_clear_of_bars(fig, ax, bar_artists)

    cbar = getattr(fig, "_vp_global_cbar", None)
    if cbar is not None:
        for sp in cbar.ax.spines.values():
            sp.set_linewidth(0.60)
            sp.set_color("#000000")
        cbar.ax.tick_params(
            direction="out",
            width=0.60,
            length=2.5,
            pad=1.0,
            labelsize=6.0,
            colors="#000000",
        )

    # Replace visualpaper's fixed-offset global labels with exact 1.50 mm edge-gap labels.
    x_text: str | None = None
    y_text: str | None = None
    z_text: str | None = None
    for txt in list(fig.texts):
        gid = txt.get_gid()
        if gid == "vp_global_xlabel":
            x_text = txt.get_text()
            txt.remove()
        elif gid == "vp_global_ylabel":
            y_text = txt.get_text()
            txt.remove()
        elif gid == "vp_global_zlabel":
            z_text = txt.get_text()
            txt.remove()

    if x_text or y_text:
        place_global_axis_labels_edge_gap(
            fig, arr, x_label=x_text, y_label=y_text, gap_mm=gap_mm, fontsize=7.0
        )
    if z_text and cbar is not None:
        place_colorbar_label_edge_gap(fig, cbar, z_text, gap_mm=gap_mm, fontsize=7.0)


def save_pdf(
    fig: plt.Figure,
    path: str | Path,
    *,
    pad_inches: float = 0.04,
    dpi: int = DPI,
) -> Path:
    """Export a figure as a 600 dpi transparent-ready vector PDF and close it."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches)
    finally:
        plt.close(fig)
    return out_path


# %% PD cohort configuration (aligned to PLOT_PARAMETERS.md)
value_col = "Value"
palette = list(NPG_PALETTE)
label_top_bg_color = TOP_STRIP_BG
label_right_bg_color = RIGHT_STRIP_BG
raw_mean_line_color = "#404040"
hline_color = "#404040"
label_text_color = "#000000"
label_fontweight = "bold"
panel_gap = (3.0, 3.0)
dpi = DPI
line_width = 1.0
stroke_width = 0.60
font_size = 7.0
tick_label_size = 6.0
grid = False
show_top_right_axes = False
transparent = True

ribbon_alpha = 0.30
legend_loc = "best"

band_shadows = {
    (2, 4): "#E5E5E540",    # delta (2-75 Hz med grid)
    (4, 8): "#CCCCCC40",    # theta
    (8, 13): "#B3B3B340",   # alpha
    (13, 20): "#9A9A9A40",  # beta_low
    (20, 35): "#81818140",  # beta_high
    (35, 75): "#68686840",  # gamma
}

band_shadows2 = {
    (4, 8): "#CCCCCC40",    # theta
    (8, 13): "#B3B3B340",   # alpha
    (13, 20): "#9A9A9A40",  # beta_low
    (20, 35): "#81818140",  # beta_high
    (35, 75): "#68686840",  # gamma
}

boxsize_base = (6, 25)
boxsize = (30, 25)
strip_top_height_mm = 4.5
strip_right_width_mm = 4.5
strip_pad_mm = 2.0
x_label_offset_mm = 5.0
y_label_offset_mm = 9.0
colorbar_width_mm = 3.0
colorbar_pad_mm = 2.0
cbar_label_offset_mm = 9.0


def save_fig(fig, save_path: str | Path):
    with plt.rc_context(rc_style()):
        fig.savefig(save_path, bbox_inches="tight", dpi=dpi)

def type_n_cfg(config_updated: dict, type_n: int) -> dict:
    
    if type_n <= 2: # only top strip
        config_updated.pop('strip_right_width_mm', None)
        config_updated.pop('label_right_bg_color', None)
    
    if type_n <= 1: # no strips and multiple panels
        config_updated.pop('strip_top_height_mm', None)
        config_updated.pop('strip_pad_mm', None)
        config_updated.pop('show_single_strip', None)
        config_updated.pop('label_fontsize', None)
        config_updated.pop('label_top_bg_color', None)
        config_updated.pop('label_text_color', None)
        config_updated.pop('label_fontweight', None)
        config_updated.pop('panel_gap', None)
    
    return config_updated


def trace_region_levels(series: pd.Series, levels: list[str] | None = None) -> list[str]:
    """Use the same region order for curves, strip keys and interval bars."""
    return list(levels) if levels is not None else sorted(series.dropna().astype(str).unique())


def _format_arrow_column(
    df: pd.DataFrame,
    col: str | None,
    levels: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str] | None]:
    """Replace ASCII '->' with '→' on a shallow copy when present in `col`."""
    df_out = df
    levels_out = levels
    if col is not None and col in df.columns:
        col_vals = df[col]
        if col_vals.astype(str).str.contains("->", regex=False).any():
            df_out = df.copy()
            df_out[col] = col_vals.map(
                lambda v: v.replace("->", "→") if isinstance(v, str) else v
            )
        if levels_out is not None:
            levels_out = [
                lv.replace("->", "→") if isinstance(lv, str) else lv
                for lv in levels_out
            ]
    return df_out, levels_out


def _top_strip_style_kwargs() -> dict[str, object]:
    """Return canonical PLOT_PARAMETERS.md top-strip style arguments."""
    return {
        "strip_top_height_mm": strip_top_height_mm,
        "strip_pad_mm": strip_pad_mm,
        "label_fontsize": font_size,
        "label_top_bg_color": label_top_bg_color,
        "label_text_color": label_text_color,
        "label_fontweight": label_fontweight,
    }

#%% label dict
RAW_YLABEL_TPL: Final[dict[str, str]] = {
    "aperiod-mean": "{prefix}{key}",
    "period-mean": "{prefix}Periodic {key}power (dB)",
    "raw-mean": "{prefix}Total {key}power (dB)",
    "burst-rate": "{prefix}arcsinh {key}burst rate (Hz)",
    "burst-duration": r"{prefix}$\log_{{10}}$ {key}burst duration (s)",
    "burst-occupancy": "{prefix}{key}burst occupancy (%)",
    "burst-occupation": "{prefix}{key}burst occupation",
    "burst-mean": r"{prefix}$\log_{{10}}$ {key}burst amplitude (threshold multiples)",
    "coh-mean": r"{prefix}Fisher z of $\sqrt{{{key}\mathrm{{coherence}}}}$",
    "imcoh_abs-mean": "{prefix}Fisher z of {key}|ImCoh|",
    "ciplv-mean": "{prefix}logit({key}ciPLV)",
    "wpli-mean": "{prefix}logit({key}wPLI)",
    "plv-mean": "{prefix}logit({key}PLV)",
    "pli-mean": "{prefix}logit({key}PLI)",
    "delta_net_gc-mean": "{prefix}{key}TRGC",
    "psi-mean": "{prefix}{key}PSI",
}

# %% Band dict (canonical lowercase Greek-prefix display text)
BAND_TPL = {
    "Delta": "δ ",
    "Theta": "θ ",
    "Alpha": "α ",
    "Beta": "β ",
    "Beta_low": "low-β ",
    "Beta_high": "high-β ",
    "Gamma": "γ ",
    "Exponent": "Exponent ",
    "Offset": "Offset ",
    "Floor": "Floor ",
    "Error_mae": "Error mae ",
    "Gof_rsquared": "Gof rsquared ",
}

#%% Prefix dict
PREFIX_TPL = {'raw': '', 'norm': 'Δ', 'percent': 'Δ%'}

#%% label format function
def format_label(param_type: str, *, prefix: str = "", key: str = "") -> str:
    try:
        tpl = RAW_YLABEL_TPL[param_type]
    except KeyError as e:
        raise KeyError(f"Unknown param_type: {param_type!r}") from e
    fmt_key = key.replace(" ", r"\ ") if param_type == "coh-mean" and key else key
    return tpl.format(prefix=prefix, key=fmt_key)

#%%  scalar plot config

scalar_cfg = {
    # --- data ---
    
    # --- roles ---
    'value_col': value_col,  

    # --- palettes ---
    'jitter_palette': palette,
    'fill_palette': palette,
    'outline_palette': palette,

    # --- visual style ---
    "font_family": FONT,
    "jitter_width": 0.32,
    "jitter_alpha": 0.90,
    "jitter_size": 4.0,
    "jitter_edge_color": "#222222",
    "jitter_edge_width": 0.35,
    "grid": grid,
    "dpi": dpi,
    "seed": 42,
    "show_top_right_axes": show_top_right_axes,

    # --- boxplot controls (PLOT_PARAMETERS.md §2.1) ---
    "show_box": True,
    "box_width": 0.54,
    "fill_alpha": 0.30,
    "whiskers": "tukey",

    # global outline styles (#333333 box/whisker/cap, #111111 median)
    "box_edge_color": "#333333",
    "box_edge_width": stroke_width,
    "median_color": "#111111",
    "median_linewidth": 0.70,
    "whisker_color": "#333333",
    "whisker_linewidth": stroke_width,
    "cap_linewidth": stroke_width,

    # outliers
    "outlier_marker": "o",
    "outlier_markersize": 0,

    # EMM line + capless vertical 95% CI + 2 pt dot (aligned with lfp_viz)
    "show_emm_line": True,
    "show_emm_ci": True,
    "show_raw_mean_line": False,
    "emm_line_width": 0.75,
    "emm_line_color": "#111111",
    "emm_line_style": "-",

    # Raw mean line (retained only if caller explicitly overrides show_raw_mean_line=True)
    "raw_mean_line_width": line_width,
    "raw_mean_line_color": raw_mean_line_color,
    "raw_mean_line_style": "--",

    # Error bar styling (thin vertical capless CI line + centered 2 pt circular mean marker)
    "error_bar_linewidth": 1.00,
    "error_bar_cap": 0.0,
    "error_bar_color": "#111111",
    "error_bar_marker": "o",
    "error_bar_marker_size": 2.0,
    "error_bar_marker_edge_width": 0.0,

    # --- vertical / horizontal references ---
    "horizontal_lines": [0],
    "hline_color": hline_color,
    "hline_style": ":",
    "hline_width": stroke_width,
    "hline_alpha": 0.60,

    # --- strips (top per column; right per row) — sizes RELATIVE TO PANEL ---
    'label_fontsize': font_size,
    'label_top_bg_color': label_top_bg_color,
    'label_right_bg_color': label_right_bg_color,
    'label_text_color': label_text_color,
    'label_fontweight': label_fontweight,
    
    'strip_top_height_mm': strip_top_height_mm,   
    'strip_right_width_mm': strip_right_width_mm,  
    'strip_pad_mm': strip_pad_mm,          
    'x_label_offset_mm': x_label_offset_mm,      
    'y_label_offset_mm': y_label_offset_mm,      
    
    # --- text sizes ---
    'title_fontsize': font_size,
    'axis_label_fontsize': font_size,
    'tick_label_fontsize': tick_label_size,

    # --- BOXSIZE-BASED GEOMETRY (deterministic) ---
    'include_global_label_margins': True,

    # absolute gaps between panels (inner-box to inner-box)
    'panel_gap': panel_gap,

    # --- Tukey bracket controls ---
    'show_brackets': True,
    'hide_ns': True,
    'y_start': 0.50,
    'y_end': 0.90,
    'y_step': 0.08,
    'bracket_height_frac': 0.0,
    'bracket_color': "#000000",
    'bracket_linewidth': stroke_width,
    'bracket_text_size': tick_label_size,

    # --- transparency ---
    'transparent': transparent,
}


#%% wrapper functions

def update_scalar_cfg(x_var, n, type_n):
    config_updated = scalar_cfg.copy()
    boxsize = (boxsize_base[0] * n, boxsize_base[1])
    config_updated["boxsize"] = boxsize

    config_updated["jitter_var"] = x_var
    config_updated["fill_var"] = x_var
    config_updated["outline_var"] = None

    config_updated = type_n_cfg(config_updated, type_n)
    return config_updated
    
def plot_scalar_wrapper(
    df: pd.DataFrame,
    df_type: str,
    save_dir: str | Path,
    param_type: str,
    bd: str,
    x_var: str,
    x_levels: list[str] | None = None,
    panel_var: str | None = None,
    facet_var: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    cfg_update: dict | None = None,
    fig_format: str = '.pdf',
) -> plt.Figure:
    
    n = len(df[x_var].unique())
    type_n = 1

    if facet_var is not None:
        type_n += 1
        if panel_var is None:
            raise ValueError("panel_var must be provided if facet_var is provided.")
        else:
            type_n += 1
            filebase = f'{x_var}-{panel_var}-{facet_var}'
    else:
        if panel_var is not None:
            type_n += 1
            filebase = f'{x_var}-{panel_var}'
        else:
            filebase = f'{x_var}'
    
    save_dir = Path(save_dir)
    emm = pd.read_csv(save_dir / f'{filebase}_emm.csv')
    tuk = pd.read_csv(save_dir / f'{filebase}_tukey.csv')   
    
    config_updated = update_scalar_cfg(x_var, n, type_n)
    if x_label is not None:
        config_updated['x_label'] = x_label
    else:
        config_updated['x_label'] = f'{x_var}'
    
    if y_label is not None:
        config_updated['y_label'] = y_label
    else:
        key = BAND_TPL[bd]
        prefix = PREFIX_TPL[df_type]
        y_label = format_label(param_type, prefix=prefix, key=key)
        config_updated['y_label'] = y_label

    if type_n == 1 and "Region" in df.columns:
        regions = df["Region"].dropna().astype(str).unique().tolist()
        if len(regions) == 1 and regions[0].strip():
            config_updated["top_strip_label"] = regions[0].strip().replace("->", "→")
            config_updated.update(_top_strip_style_kwargs())

    if cfg_update is not None:
        config_updated.update(cfg_update)
    
    with plt.rc_context(rc_style()):
        if type_n == 1:
            fig = vdf.plot_single_effect_scalar(
                df=df,
                emm=emm,
                tuk=tuk,
                x_var=x_var,
                x_levels=x_levels,
                **config_updated,
            )
        elif type_n == 2:
            fig = vdf.plot_double_interaction_scalar(
                df=df,
                emm=emm,
                tuk=tuk,
                x_var=x_var,
                x_levels=x_levels,
                panel_var=panel_var,
                **config_updated,
            )
        else:  # type_n == 3
            fig = vdf.plot_triple_interaction_scalar(
                df=df,
                emm=emm,
                tuk=tuk,
                x_var=x_var,
                x_levels=x_levels,
                panel_var=panel_var,
                facet_var=facet_var,
                **config_updated,
            )
        finalize_pd_figure(fig, hide_minor_x=True, rotate_long_xticks=True)
    save_path = save_dir / f'{filebase}_{df_type}{fig_format}'
    save_fig(fig, save_path)

    return fig

#%%  series plot config

series_cfg = {
    
    'value_col': value_col,  
            
    # figure / appearance
    'font_family': FONT,
    'line_palette': palette,
    'line_width': line_width,
    'ribbon_alpha': ribbon_alpha,
    'grid': grid,
    'dpi': dpi,
    'show_top_right_axes': show_top_right_axes,

    # horizontal / vertical references (apply to every panel)
    'vline_color': hline_color,
    'vline_style': ":",
    'vline_width': stroke_width,
    'vline_alpha': 0.60,
    'hline_color': hline_color,
    'hline_style': ":",
    'hline_width': stroke_width,
    'hline_alpha': 0.60,

    # --- strips (top per column; right per row) — sizes RELATIVE TO PANEL ---
    'label_fontsize': font_size,
    'label_top_bg_color': label_top_bg_color,
    'label_right_bg_color': label_right_bg_color,
    'label_text_color': label_text_color,
    'label_fontweight': label_fontweight,
    'strip_top_height_mm': strip_top_height_mm,
    'strip_right_width_mm': strip_right_width_mm,
    'strip_pad_mm': strip_pad_mm,
    'show_single_strip': True,
    'x_label_offset_mm': x_label_offset_mm,
    'y_label_offset_mm': y_label_offset_mm,

    # Legend controls
    'legend_loc': legend_loc,
    'legend_fontsize': font_size,
    'legend_framealpha': 0.90,

    # text sizes
    'title_fontsize': font_size,
    'axis_label_fontsize': font_size,
    'tick_label_fontsize': tick_label_size,

    # absolute gaps between panels (inner-box to inner-box)
    'boxsize': boxsize,
    'panel_gap': panel_gap,    # (gap_x, gap_y)

    # transparency
    'transparent': transparent,
}

series_spectral_cfg = {
    "x_log": True,
    "x_limits": [2, 75],
    "x_label": "Frequency (Hz)",
    "vertical_shadows": band_shadows,
    "vertical_lines": [4, 8, 13, 20, 35],
    **series_cfg,
}

series_spectral_cfg2 = {
    "x_log": True,
    "x_limits": [4, 75],
    "x_label": "Frequency (Hz)",
    "vertical_shadows": band_shadows2,
    "vertical_lines": [8, 13, 20, 35],
    **series_cfg,
}

series_section_spectral_cfg = {
    'med': series_spectral_cfg,
    'default': series_spectral_cfg2,
}

series_trace_cfg = {
    'x_log': False,
    **series_cfg,
}

series_cycle_trace_cfg = {
    'x_log': False,
    'x_limits': [0, 100],
    'x_label': 'Gait cycle (%)',
    'vertical_shadows': {
        (0, 5): "#B3B3B340",    
        (13, 23): "#B3B3B340",  
        (45, 55): "#B3B3B340",    
        (63, 73): "#B3B3B340",    
        (95, 100): "#B3B3B340",    
    },
    'vertical_lines': [18, 50, 68],
    **series_cfg,
}

series_turn_trace_cfg = {
    'x_log': False,
    'x_limits': [0, 2],
    'x_label': 'Time (s)',
    'vertical_shadows': {
        (0, 0.5): "#E5E5E540",    # BL
        (0.5, 1.0): "#CCCCCC40",  # ONS
        (1.0, 1.5): "#B3B3B340",     # SUS
        (1.5, 2.0): "#9A9A9A40",    # OFS
    },
    'vertical_lines': [0.5, 1, 1.5], 
    **series_cfg,
}

series_turn_stack_trace_cfg = {
    'x_log': False,
    'x_limits': [0, 100],
    'x_label': 'Turning time (%)',
    **series_cfg,
}

series_section_trace_cfg = {
    'cycle': series_cycle_trace_cfg,
    'turn': series_turn_trace_cfg,
    'turn_stack': series_turn_stack_trace_cfg,
    'default': series_trace_cfg,
}

#%% smooth trace function

def smooth_trace(df: pd.DataFrame) -> pd.DataFrame:
    from statsmodels.nonparametric.smoothers_lowess import lowess
    def apply_lowess(series, frac=0.05):
        x = np.arange(len(series))
        y = series.values
        smoothed = lowess(y, x, frac=frac, return_sorted=False)
        return pd.Series(smoothed, index=series.index)
    
    frac = 0.05
    df['Value'] = df["Value"].map(lambda s: apply_lowess(s, frac))
    return df

#%% update config functions

def update_series_spectral_cfg(type_n, section):
    
    config_updated = series_section_spectral_cfg.get(
        section, series_section_spectral_cfg['default']).copy()
    
    config_updated = type_n_cfg(config_updated, type_n)
    
    return config_updated

def update_series_trace_cfg(type_n, section):
    
    config_updated = series_section_trace_cfg.get(
        section, series_section_trace_cfg['default']).copy()
    
    config_updated = type_n_cfg(config_updated, type_n)
    
    return config_updated

DERIVE_TYPE = Literal["spectral", "trace"]

def plot_series_wrapper(
    df: pd.DataFrame,
    df_type: str,
    save_dir: str | Path,
    param_type: str,
    x_var: str,
    x_levels: list[str] | None = None,
    bd: str | None = None,
    panel_var: str | None = None,
    facet_var: str | None = None,
    derive_type: DERIVE_TYPE = 'spectral',
    section: str | None = None,
    sig_intervals: Sequence[dict[str, object]] | None = None,
    fig_format: str = '.pdf',
) -> plt.Figure:
    
    type_n = 1
    if facet_var is not None:
        type_n += 1
        if panel_var is None:
            raise ValueError("panel_var must be provided if facet_var is provided.")
        else:
            type_n += 1
            filebase = f'{x_var}-{panel_var}-{facet_var}'
    else:
        if panel_var is not None:
            type_n += 1
            filebase = f'{x_var}-{panel_var}'
        else:
            filebase = f'{x_var}'
    
    save_dir = Path(save_dir)
    
    if derive_type == 'spectral':
        config_updated = update_series_spectral_cfg(type_n, section)
    else:  # derive_type == 'trace'
        config_updated = update_series_trace_cfg(type_n, section)
        
    prefix = PREFIX_TPL[df_type]
    
    if bd is None:
        key = ''
    else:
        key = BAND_TPL[bd]
        
    y_label = format_label(param_type, prefix=prefix, key=key)
    config_updated['y_label'] = y_label
    
    if df_type == 'norm':
        config_updated['horizontal_lines'] = [0,]
            
    log_x_ticks: tuple[int, ...] | None = None
    if derive_type == "spectral":
        log_x_ticks = SPARSE_FREQ_TICKS_75 if section == "med" else (4, 8, 13, 35, 75)

    df_plot, x_levels_plot = df, x_levels
    if panel_var is not None:
        df_plot, _ = _format_arrow_column(df_plot, panel_var)
    if type_n == 1 and derive_type == "trace" and x_var == "Region" and x_var in df_plot.columns:
        df_plot, ordered_regions = _format_arrow_column(
            df_plot, x_var, trace_region_levels(df_plot[x_var], x_levels_plot)
        )
        if ordered_regions:
            x_levels_plot = ordered_regions
            config_updated["legend_loc"] = "none"
            config_updated.update(_top_strip_style_kwargs())
            if len(ordered_regions) == 1:
                config_updated["top_strip_legend_items"] = [(ordered_regions[0], None)]
            else:
                line_pal = config_updated.get("line_palette", palette)
                pal_list = list(line_pal) if isinstance(line_pal, (list, tuple)) else list(palette)
                config_updated["top_strip_legend_items"] = [
                    (lv, pal_list[idx % len(pal_list)])
                    for idx, lv in enumerate(ordered_regions)
                ]

    with plt.rc_context(rc_style()):
        if type_n == 1:
            fig = vdf.plot_single_effect_series(
                df=df_plot,
                x_var=x_var,
                x_levels=x_levels_plot,
                **config_updated,
            )
        elif type_n == 2:
            fig = vdf.plot_double_interaction_series(
                df=df_plot,
                x_var=x_var,
                x_levels=x_levels_plot,
                panel_var=panel_var,
                **config_updated,
            )
        else:  # type_n == 3
            fig = vdf.plot_triple_interaction_series(
                df=df_plot,
                x_var=x_var,
                x_levels=x_levels_plot,
                panel_var=panel_var,
                facet_var=facet_var,
                **config_updated,
            )
        finalize_pd_figure(
            fig,
            log_x_ticks=log_x_ticks,
            sig_intervals=sig_intervals,
        )

    save_path = save_dir / f'{filebase}_{df_type}{fig_format}'
    save_fig(fig, save_path)

    return fig

#%% correlaion plot config

#%% raw plot config

raw_cfg = {
    
    'value_col': value_col,  
    'mode': 'mean',

    # axis labels (figure-level when single_*_label=True)
    'y_label': 'Frequency (Hz)',

    # axes limits/scales
    'y_limits': [4, 75],
    'x_log': False,
    'y_log': True,
    
    # figure / appearance
    'font_family': FONT,
    'cmap': cm.vik,
    'vmode': 'sym',
    'grid': grid,
    'dpi': dpi,

    # vertical references (PLOT_PARAMETERS.md §2.5 cm.vik rule: #000000 alpha=0.40)
    'vline_color': "#000000",
    'vline_style': ":",
    'vline_width': stroke_width,
    'vline_alpha': 0.40,

    # horizontal references (apply to every panel)
    'horizontal_lines': [4, 8, 13, 20, 35],
    'hline_color': "#000000",
    'hline_style': ":",
    'hline_width': stroke_width,
    'hline_alpha': 0.40,
    
    # --- strips (top per column; right per row) — sizes RELATIVE TO PANEL ---
    'label_fontsize': font_size,
    'label_top_bg_color': label_top_bg_color,
    'label_right_bg_color': label_right_bg_color,
    'label_text_color': label_text_color,
    'label_fontweight': label_fontweight,
    'strip_top_height_mm': strip_top_height_mm,   
    'strip_right_width_mm': strip_right_width_mm,  
    'strip_pad_mm': strip_pad_mm,          
    'show_single_strip': True,
    'x_label_offset_mm': x_label_offset_mm,      
    'y_label_offset_mm': y_label_offset_mm,    
    'colorbar_width_mm': colorbar_width_mm,
    'colorbar_pad_mm': colorbar_pad_mm,
    'cbar_label_offset_mm': cbar_label_offset_mm,
    
    # text sizes
    'title_fontsize': font_size,
    'axis_label_fontsize': font_size,
    'tick_label_fontsize': tick_label_size,

    # absolute gaps between panels (inner-box to inner-box)
    'boxsize': boxsize,
    'panel_gap': panel_gap,    # (gap_x, gap_y)

    # transparency
    'transparent': transparent,
}


raw_turn_cfg = {
    'x_limits': [0, 2],
    'x_label': 'Time (s)',
    'vertical_lines': [0.5, 1, 1.5],
    **raw_cfg,
}

raw_turn_stack_cfg = {
    'x_limits': [0, 100],
    'x_label': 'Turning time (%)',
    'vertical_lines': [],
    **raw_cfg,
}

raw_cycle_cfg = {
    'x_limits': [0, 100],
    'x_label': 'Gait cycle (%)',
    'vertical_lines': [18, 50, 68],
    **raw_cfg,
}

raw_med_burst_example_cfg = {
    **raw_cfg,
    'colorbar_label': r'$\log_{10}(A_{\mathrm{burst}}/A_{\mathrm{threshold}})$',
    'x_limits': [0, 60],
    'x_label': 'Time (s)',
    'y_label': 'Band',
    'y_limits': None,
    'y_log': False,
    'horizontal_lines': None,
    'vertical_lines': None,
    'cmap': 'viridis',
    'vmode': 'auto',
    'nan_color': 'none',
}

raw_section_cfg = {
    'cycle': raw_cycle_cfg,
    'turn': raw_turn_cfg,
    'turn_stack': raw_turn_stack_cfg,
    'med_burst_example': raw_med_burst_example_cfg,
    'default': raw_cfg,
}

def update_raw_cfg(type_n, section):
    
    config_updated = raw_section_cfg.get(
        section, raw_section_cfg['default']).copy()
    
    config_updated = type_n_cfg(config_updated, type_n)
    
    return config_updated


def plot_raw_wrapper(
    df: pd.DataFrame,
    df_type: str,
    save_dir: str | Path,
    param_type: str,
    panel_var: str | None = None,
    panel_levels: list[str] | None = None,
    facet_var: str | None = None,
    section: str | None = None,
    filebase_override: str | None = None,
    fig_format: str = '.pdf',
) -> plt.Figure:
    
    type_n = 1
    if facet_var is not None:
        type_n += 1
        if panel_var is None:
            raise ValueError("panel_var must be provided if facet_var is provided.")
        else:
            type_n += 1
            filebase = f'{panel_var}-{facet_var}'
    else:
        if panel_var is not None:
            type_n += 1
            filebase = f'{panel_var}'
        else:
            filebase = 'All'

    if filebase_override is not None:
        filebase = filebase_override
    
    save_dir = Path(save_dir)

    config_updated = update_raw_cfg(type_n, section)
            
    prefix = PREFIX_TPL[df_type]
        
    config_updated.setdefault('colorbar_label', format_label(param_type, prefix=prefix, key=''))
    
            
    df_plot, panel_levels_plot = _format_arrow_column(df, panel_var, panel_levels)
    first_matrix = next(
        (cell for cell in df_plot[value_col] if isinstance(cell, pd.DataFrame) and not cell.empty),
        None,
    )
    if first_matrix is not None and pd.to_numeric(first_matrix.index, errors="coerce").isna().any():
        axis_label = "Parameter" if param_type == "aperiod-mean" else "Band"
        config_updated.update(y_label=axis_label, y_limits=None, y_log=False, horizontal_lines=None)
        df_plot = df_plot.copy()
        df_plot[value_col] = df_plot[value_col].map(
            lambda cell: cell.rename(index=BAND_DISPLAY_LABELS)
            if isinstance(cell, pd.DataFrame) else cell
        )
    log_y_ticks = (4, 8, 13, 20, 35, 75) if config_updated.get("y_log", False) else None
    with plt.rc_context(rc_style()):
        if type_n == 1:
            fig = vdf.plot_single_effect_df(
                df=df_plot,
                **config_updated,
            )
        elif type_n == 2:
            fig = vdf.plot_double_interaction_df(
                df=df_plot,
                panel_var=panel_var,
                panel_levels=panel_levels_plot,
                **config_updated,
            )
        else:  # type_n == 3
            fig = vdf.plot_triple_interaction_df(
                df=df_plot,
                panel_var=panel_var,
                panel_levels=panel_levels_plot,
                facet_var=facet_var,
                **config_updated,
            )
        finalize_pd_figure(
            fig,
            log_y_ticks=log_y_ticks,
            hide_minor_y=not bool(config_updated.get("y_log", False)),
        )

    save_path = save_dir / f'{filebase}_{df_type}{fig_format}'
    save_fig(fig, save_path)

    return fig
