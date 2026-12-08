"""Render Tier 1 overview and Tier 2 per-metric clinical Build Tensor comparison PDFs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np
import pandas as pd

from ..viz import defaults as pub
from ..viz import visualpaper as vp
from .clinical_build_tensor_benchmark import (
    DEFAULT_OUTPUT,
    RECORD_SPECS,
    SETTINGS,
    VENDOR_ORDER,
    lins_ccc,
)


FONT = pub.FONT
DPI = pub.DPI
FREQ_TICKS = (2, 5, 10, 20, 50, 75)
OVERVIEW_FREQ_TICKS = pub.SPARSE_FREQ_TICKS_75
BAND_SHADOWS_2_75 = pub.BAND_SHADOWS_2_75
BAND_BOUNDARY_HZ = pub.BAND_BOUNDARIES_HZ
VENDOR_COLORS = {
    "Medtronic": pub.NPG_PALETTE[0],
    "PINS": pub.NPG_PALETTE[1],
    "SceneRay": pub.NPG_PALETTE[2],
}
LTP_COLOR = pub.NPG_PALETTE[0]
COMP_COLOR = pub.NPG_PALETTE[3]
MASK_GRAY = "#BDBDBD"
SHADE_GRAY = "#E6E6E6"
TOP_STRIP_BG = pub.TOP_STRIP_BG
RIGHT_STRIP_BG = pub.RIGHT_STRIP_BG

OVERVIEW_MAE_PANELS = (
    ("raw_power", "Raw Power (dB)"),
    ("specparam_periodic", "Periodic power"),
    ("specparam_offset", "Offset"),
    ("specparam_exponent", "Exponent"),
    ("specparam_qc", "QC agree. (%)"),
    ("coh", "Coherence"),
    ("imcoh_abs", "|ImCoh|"),
    ("plv", "PLV"),
    ("ciplv", "ciPLV*"),
    ("pli", "PLI*"),
    ("wpli", "wPLI"),
    ("psi_beta_low", "PSI (low-β)"),
    ("psi_beta_high", "PSI (high-β)"),
    ("trgc", "TRGC"),
)

OVERVIEW_SCATTER_PANELS = (
    ("raw_power", "Raw Power (β, dB)"),
    ("specparam_periodic", "Periodic power (β)"),
    ("specparam_offset", "Offset"),
    ("specparam_exponent", "Exponent"),
    ("coh", "Coherence (β)"),
    ("imcoh_abs", "|ImCoh| (β)"),
    ("plv", "PLV (β)"),
    ("ciplv", "ciPLV* (β)"),
    ("pli", "PLI* (β)"),
    ("wpli", "wPLI (β)"),
    ("psi_beta", "PSI (β)"),
    ("trgc", "TRGC (β)"),
)

FREQ_METRICS = (
    ("raw_power", "Raw Power (dB)"),
    ("specparam_periodic", "Periodic power"),
    ("coh", "Coherence"),
    ("imcoh_abs", "|ImCoh|"),
    ("plv", "PLV"),
    ("ciplv", "ciPLV*"),
    ("pli", "PLI*"),
    ("wpli", "wPLI"),
    ("trgc", "TRGC"),
)


_style_axis = pub.style_1d_axis
_save_pdf = pub.save_pdf
_place_global_axis_labels_edge_gap = pub.place_global_axis_labels_edge_gap


def _apply_log_freq_axis(
    ax: plt.Axes, *, axis: str = "x", ticks: tuple[int, ...] = FREQ_TICKS
) -> None:
    pub.apply_log_freq_axis(
        ax,
        axis=axis,  # type: ignore[arg-type]
        xlim=(2.0, 75.0),
        ticks=ticks,
        show_xticklabels=True,
        show_band_shadows=False,
    )


def _top_legend_y(layout: dict[str, object], gap_mm: float = 2.0) -> float:
    fig_h_mm = float(layout["fig_h_in"]) * 25.4
    return 1.0 + gap_mm / fig_h_mm


def _add_cell_legend(ax_leg: plt.Axes, handles: list[object]) -> None:
    """Draw a PLOT_PARAMETERS-compliant legend centered inside an empty grid cell."""
    ax_leg.axis("off")
    leg = ax_leg.legend(
        handles=handles,
        loc="center",
        ncol=1,
        fontsize=7.0,
        frameon=True,
        framealpha=0.90,
        handlelength=1.2,
        handletextpad=0.4,
        borderpad=0.35,
        labelspacing=0.25,
    )
    pub.style_legend(leg)


def _draw_vendor_box(
    ax: plt.Axes,
    df: pd.DataFrame,
    value_col: str,
    *,
    ylabel: str | None = None,
    zero_floor: bool = True,
    y_limits: tuple[float, float] | None = None,
    y_ticks: tuple[float, ...] | None = None,
) -> None:
    rng = np.random.default_rng(20261205)
    positions = np.arange(len(VENDOR_ORDER), dtype=float)
    all_vals = []
    box_w = 0.54
    cap_half = 0.13  # 0.26 data units total width
    mean_half = 0.5 * 0.75 * box_w  # 75% of box width (0.405 total)
    for idx, vendor in enumerate(VENDOR_ORDER):
        vals = df.loc[df["vendor"] == vendor, value_col].dropna().to_numpy(dtype=float)
        color = VENDOR_COLORS[vendor]
        if vals.size == 0:
            continue
        all_vals.append(vals)
        rgba_fill = (*to_rgb(color), 0.30)
        bp = ax.boxplot(
            [vals],
            positions=[idx],
            widths=box_w,
            patch_artist=True,
            showfliers=False,
            whis=1.5,
            medianprops={
                "color": "#111111",
                "linewidth": 0.70,
                "solid_capstyle": "butt",
                "zorder": 5,
            },
            whiskerprops={"color": "#333333", "linewidth": 0.60, "zorder": 3},
            capprops={"color": "#333333", "linewidth": 0.60, "zorder": 3},
            boxprops={
                "facecolor": rgba_fill,
                "edgecolor": "#333333",
                "linewidth": 0.60,
                "zorder": 2,
            },
        )
        for cap in bp["caps"]:
            cap.set_xdata([idx - cap_half, idx + cap_half])
        mean_val = float(np.mean(vals))
        ax.plot(
            [idx - mean_half, idx + mean_half],
            [mean_val, mean_val],
            color="#111111",
            lw=1.00,
            solid_capstyle="butt",
            zorder=6,
        )
        jitter = rng.uniform(-0.16, 0.16, size=vals.size)
        ax.scatter(
            np.full(vals.size, idx) + jitter,
            vals,
            s=4.0,
            color=color,
            edgecolors="#222222",
            linewidths=0.35,
            zorder=4,
            alpha=0.90,
        )
    ax.set_xticks(positions, labels=["MDT", "PINS", "SR"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(-0.55, len(VENDOR_ORDER) - 0.45)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=7, color="#000000")
    if y_ticks is not None:
        ax.set_yticks(y_ticks)
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    if y_limits is not None:
        ax.set_ylim(*y_limits)
    elif all_vals:
        concat = np.concatenate(all_vals)
        ymax = float(np.nanmax(concat))
        ymin = float(np.nanmin(concat))
        if zero_floor:
            top = ymax * 1.15 if ymax > 0 else 1.0
            ax.set_ylim(0.0, top)
        else:
            pad = max(1e-6, 0.12 * (ymax - ymin))
            ax.set_ylim(ymin - pad, ymax + pad)
    _style_axis(ax)


def _vendor_box_legend_handles() -> list[Patch]:
    labels = {
        "Medtronic": "Medtronic (MDT)",
        "PINS": "PINS",
        "SceneRay": "SceneRay (SR)",
    }
    return [
        Patch(
            facecolor=(*to_rgb(VENDOR_COLORS[v]), 0.30),
            edgecolor="#333333",
            linewidth=0.60,
            label=labels[v],
        )
        for v in VENDOR_ORDER
    ]


def _render_overview_mae(
    df_units: pd.DataFrame, setting_id: str, setting_label: str, out_path: Path
) -> Path:
    sub_s = df_units[df_units["setting_id"] == setting_id]
    nrows, ncols = 3, 5
    fig, axes, _ = vp._init_box_figure(
        nrows=nrows,
        ncols=ncols,
        boxsize_mm=(18.0, 25.0),
        panel_gap_mm=(12.0, 13.0),
        strip_top_height_mm=4.5,
        strip_right_width_mm=0.0,
        strip_pad_mm=2.0,
        x_label_text="",
        y_label_text="",
        axis_label_fontsize=7,
        dpi=DPI,
        font_family=FONT,
        transparent=True,
    )
    for idx in range(nrows * ncols):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        if idx >= len(OVERVIEW_MAE_PANELS):
            continue
        key, title = OVERVIEW_MAE_PANELS[idx]
        if key == "specparam_qc":
            sub_m = sub_s[sub_s["metric"] == "specparam_periodic"]
            _draw_vendor_box(
                ax,
                sub_m,
                "specparam_qc_agree_pct",
                ylabel=None,
                zero_floor=False,
                y_limits=(0.0, 105.0),
                y_ticks=(0.0, 25.0, 50.0, 75.0, 100.0),
            )
        else:
            sub_m = sub_s[sub_s["metric"] == key]
            _draw_vendor_box(ax, sub_m, "tfr_mae", ylabel=None, zero_floor=True)
        vp._add_strips_mm(
            fig,
            np.array([[ax]]),
            col_labels=[title],
            label_fontsize=7,
            label_top_bg_color=TOP_STRIP_BG,
            label_fontweight="bold",
            strip_top_height_mm=4.5,
            strip_pad_mm=2.0,
        )

    _add_cell_legend(axes[-1, -1], _vendor_box_legend_handles())
    _place_global_axis_labels_edge_gap(
        fig,
        axes,
        x_label=None,
        y_label=f"Cross-tool MAE / QC agreement ({setting_label})",
        gap_mm=1.50,
        fontsize=7.0,
    )
    return _save_pdf(fig, out_path)


def _render_overview_beta_agreement(
    df_units: pd.DataFrame, setting_id: str, setting_label: str, out_path: Path
) -> Path:
    sub_s = df_units[df_units["setting_id"] == setting_id]
    nrows, ncols = 3, 4
    fig, axes, _ = vp._init_box_figure(
        nrows=nrows,
        ncols=ncols,
        boxsize_mm=(28.0, 23.0),
        panel_gap_mm=(15.5, 10.5),
        strip_top_height_mm=4.5,
        strip_right_width_mm=0.0,
        strip_pad_mm=2.0,
        x_label_text="",
        y_label_text="",
        axis_label_fontsize=7,
        dpi=DPI,
        font_family=FONT,
        transparent=True,
    )
    for idx, (key, title) in enumerate(OVERVIEW_SCATTER_PANELS):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        if key == "psi_beta":
            sub_m = sub_s[sub_s["metric"].isin(("psi_beta_low", "psi_beta_high"))]
        else:
            sub_m = sub_s[sub_s["metric"] == key]
        xs = sub_m["beta_comp_mean"].to_numpy(dtype=float)
        ys = sub_m["beta_ltp_mean"].to_numpy(dtype=float)
        valid = np.isfinite(xs) & np.isfinite(ys)
        if np.any(valid):
            lo = float(min(np.min(xs[valid]), np.min(ys[valid])))
            hi = float(max(np.max(xs[valid]), np.max(ys[valid])))
            span = max(hi - lo, 1e-4)
            pad = 0.08 * span
            lim = (lo - pad, hi + pad)
            ax.plot(lim, lim, color="#404040", lw=0.60, ls="--", alpha=0.60, zorder=1)
            for vendor in VENDOR_ORDER:
                sv = sub_m[sub_m["vendor"] == vendor]
                ax.scatter(
                    sv["beta_comp_mean"],
                    sv["beta_ltp_mean"],
                    s=7.0,
                    color=VENDOR_COLORS[vendor],
                    edgecolors="#222222",
                    linewidths=0.35,
                    alpha=0.90,
                    zorder=3,
                )
            ax.set_xlim(*lim)
            ax.set_ylim(*lim)
            xv, yv = xs[valid], ys[valid]
            r_val = float(np.corrcoef(xv, yv)[0, 1]) if xv.size >= 2 and np.std(xv) > 0 and np.std(yv) > 0 else np.nan
            ccc_val = lins_ccc(xv, yv)
            mae_val = float(np.mean(np.abs(yv - xv)))
            ax.text(
                0.04,
                0.96,
                f"r={r_val:.3f}\nCCC={ccc_val:.3f}\nMAE={mae_val:.3g}",
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=6.0,
                color="#000000",
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "#FFFFFF",
                    "edgecolor": "#CCCCCC",
                    "linewidth": 0.60,
                    "alpha": 0.90,
                },
            )
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        _style_axis(ax)
        vp._add_strips_mm(
            fig,
            np.array([[ax]]),
            col_labels=[title],
            label_fontsize=7,
            label_top_bg_color=TOP_STRIP_BG,
            label_fontweight="bold",
            strip_top_height_mm=4.5,
            strip_pad_mm=2.0,
        )

    scatter_handles = [
        Line2D(
            [0],
            [0],
            linestyle="none",
            marker="o",
            markersize=3.0,
            markerfacecolor=VENDOR_COLORS[v],
            markeredgecolor="#222222",
            markeredgewidth=0.35,
            label=v,
        )
        for v in VENDOR_ORDER
    ]
    scatter_handles.append(
        Line2D([0], [0], color="#404040", lw=0.60, ls="--", alpha=0.60, label="Identity (y = x)")
    )
    _place_global_axis_labels_edge_gap(
        fig,
        axes,
        x_label="Comparator (FieldTrip / Brainstorm*)",
        y_label=f"LFP-TensorPipe ({setting_label})",
        gap_mm=1.50,
        fontsize=7.0,
    )
    pub.place_bottom_legend(
        fig,
        axes,
        scatter_handles,
        ncol=4,
        fontsize=7.0,
        anchor_text_substr="Comparator (FieldTrip / Brainstorm*)",
    )
    return _save_pdf(fig, out_path)


def _plot_vendor_freq_mae_axis(
    ax: plt.Axes,
    sub_f: pd.DataFrame,
    ylabel: str | None = None,
    *,
    ticks: tuple[int, ...] = FREQ_TICKS,
    add_band_shadows: bool = True,
) -> None:
    if add_band_shadows:
        for lo, hi, rgba in BAND_SHADOWS_2_75:
            ax.axvspan(lo, hi, facecolor=vp._rgba_color(rgba), edgecolor="none", zorder=0)
        for boundary in BAND_BOUNDARY_HZ:
            ax.axvline(boundary, color="#404040", lw=0.60, ls=":", alpha=0.60, zorder=1)
    ymax = 0.0
    for vendor in VENDOR_ORDER:
        sv = sub_f[sub_f["vendor"] == vendor]
        if sv.empty:
            continue
        grp = sv.groupby("frequency_hz")["mae"]
        freqs = grp.median().index.to_numpy(dtype=float)
        med = grp.median().to_numpy(dtype=float)
        q25 = grp.quantile(0.25).to_numpy(dtype=float)
        q75 = grp.quantile(0.75).to_numpy(dtype=float)
        color = VENDOR_COLORS[vendor]
        ax.plot(freqs, med, color=color, lw=1.00, label=vendor, zorder=3)
        ax.fill_between(
            freqs, q25, q75, color=color, alpha=0.30, linewidth=0, edgecolor="none", zorder=2
        )
        ymax = max(ymax, float(np.nanmax(q75)))
    _apply_log_freq_axis(ax, axis="x", ticks=ticks)
    ax.set_ylim(0.0, ymax * 1.15 if ymax > 0 else 1.0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=7, color="#000000")
    _style_axis(ax)


def _render_overview_frequency_mae(
    df_freq: pd.DataFrame, setting_id: str, setting_label: str, out_path: Path
) -> Path:
    sub_s = df_freq[df_freq["setting_id"] == setting_id]
    nrows, ncols = 2, 5
    fig, axes, _ = vp._init_box_figure(
        nrows=nrows,
        ncols=ncols,
        boxsize_mm=(24.0, 25.0),
        panel_gap_mm=(12.2, 13.0),
        strip_top_height_mm=4.5,
        strip_right_width_mm=0.0,
        strip_pad_mm=2.0,
        x_label_text="",
        y_label_text="",
        axis_label_fontsize=7,
        dpi=DPI,
        font_family=FONT,
        transparent=True,
    )
    for idx in range(nrows * ncols):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        if idx >= len(FREQ_METRICS):
            continue
        key, title = FREQ_METRICS[idx]
        _plot_vendor_freq_mae_axis(
            ax,
            sub_s[sub_s["metric"] == key],
            ylabel=None,
            ticks=OVERVIEW_FREQ_TICKS,
            add_band_shadows=True,
        )
        vp._add_strips_mm(
            fig,
            np.array([[ax]]),
            col_labels=[title],
            label_fontsize=7,
            label_top_bg_color=TOP_STRIP_BG,
            label_fontweight="bold",
            strip_top_height_mm=4.5,
            strip_pad_mm=2.0,
        )

    line_handles = [Line2D([0], [0], color=VENDOR_COLORS[v], lw=1.00, label=v) for v in VENDOR_ORDER]
    _add_cell_legend(axes[-1, -1], line_handles)
    _place_global_axis_labels_edge_gap(
        fig,
        axes,
        x_label="Frequency (Hz)",
        y_label=f"MAE ({setting_label})",
        gap_mm=1.50,
        fontsize=7.0,
    )
    return _save_pdf(fig, out_path)


def _render_metric_tfr(
    archive: dict[str, np.ndarray],
    setting_id: str,
    metric: str,
    *,
    comp_label: str,
    metric_label: str,
    units: str,
    freqs: np.ndarray,
    signed_main: bool,
    unit_range: tuple[float, float] | None,
    out_path: Path,
) -> Path:
    nrows, ncols = len(RECORD_SPECS), 3
    fig, axes, layout = vp._init_box_figure(
        nrows=nrows,
        ncols=ncols,
        boxsize_mm=(30.0, 25.0),
        panel_gap_mm=(4.0, 6.0),
        strip_top_height_mm=4.5,
        strip_right_width_mm=4.5,
        strip_pad_mm=1.8,
        x_label_text="Time (s)",
        y_label_text="Frequency (Hz)",
        x_label_offset_mm=5.5,
        y_label_offset_mm=7.5,
        axis_label_fontsize=7,
        dpi=DPI,
        font_family=FONT,
        transparent=True,
    )
    plt.rcParams["pdf.fonttype"] = 42

    # Compute consistent color limits across all 6 records
    ltp_list, comp_list, diff_list = [], [], []
    for spec in RECORD_SPECS:
        l_arr = archive[f"{setting_id}__{spec.record_id}__{metric}__rep_ltp"]
        c_arr = archive[f"{setting_id}__{spec.record_id}__{metric}__rep_comp"]
        ltp_list.append(l_arr)
        comp_list.append(c_arr)
        diff_list.append(l_arr - c_arr)

    all_main = np.concatenate([a[np.isfinite(a)] for a in (*ltp_list, *comp_list)])
    all_diff = np.concatenate([a[np.isfinite(a)] for a in diff_list])
    if unit_range is not None:
        vmin, vmax = unit_range
    elif signed_main:
        bound = float(np.nanpercentile(np.abs(all_main), 98)) if all_main.size else 1.0
        bound = max(bound, 1e-4)
        vmin, vmax = -bound, bound
    else:
        vmin = float(np.nanpercentile(all_main, 2)) if all_main.size else 0.0
        vmax = float(np.nanpercentile(all_main, 98)) if all_main.size else 1.0
        if vmax <= vmin:
            vmax = vmin + 1.0
    diff_bound = float(np.nanpercentile(np.abs(all_diff), 99)) if all_diff.size else 1.0
    diff_bound = max(diff_bound, 1e-4)

    cmap_main = plt.get_cmap("RdBu_r" if signed_main else "viridis").copy()
    cmap_main.set_bad(MASK_GRAY)
    cmap_diff = plt.get_cmap("RdBu_r").copy()
    cmap_diff.set_bad(MASK_GRAY)

    mesh_main = None
    mesh_diff = None
    row_labels = []
    for r_i, spec in enumerate(RECORD_SPECS):
        times_s = archive[f"{setting_id}__{spec.record_id}__times_s"]
        row_labels.append(spec.record_id)
        for c_i, (arr, is_diff) in enumerate(((ltp_list[r_i], False), (comp_list[r_i], False), (diff_list[r_i], True))):
            ax = axes[r_i, c_i]
            if is_diff:
                mesh_diff = ax.pcolormesh(
                    times_s,
                    freqs,
                    arr,
                    shading="auto",
                    cmap=cmap_diff,
                    norm=TwoSlopeNorm(vmin=-diff_bound, vcenter=0.0, vmax=diff_bound),
                    rasterized=True,
                )
            else:
                norm_m = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax) if signed_main else None
                mesh_main = ax.pcolormesh(
                    times_s,
                    freqs,
                    arr,
                    shading="auto",
                    cmap=cmap_main,
                    vmin=None if signed_main else vmin,
                    vmax=None if signed_main else vmax,
                    norm=norm_m,
                    rasterized=True,
                )
            _apply_log_freq_axis(ax, axis="y")
            ax.set_xlim(float(times_s[0]), float(times_s[-1]))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            _style_axis(ax)
            if c_i > 0:
                ax.set_yticklabels([])

    col_labels = ["LFP-TensorPipe", comp_label, f"LFP-TensorPipe − {comp_label}"]
    vp._add_strips_mm(
        fig,
        axes,
        col_labels=col_labels,
        row_labels=row_labels,
        label_fontsize=7,
        label_top_bg_color=TOP_STRIP_BG,
        label_right_bg_color=RIGHT_STRIP_BG,
        label_fontweight="bold",
        strip_top_height_mm=4.5,
        strip_right_width_mm=4.5,
        strip_pad_mm=1.8,
    )
    vp._draw_global_labels_and_title(
        fig,
        layout,
        x_label="Time (s)",
        y_label="Frequency (Hz)",
        axis_label_fontsize=7,
        title=None,
        font_family=FONT,
    )

    # Two horizontal colorbars cleanly placed below the global "Time (s)" label
    fig_h_mm = float(layout["fig_h_in"]) * 25.4
    pos_l = axes[-1, 0].get_position()
    pos_m = axes[-1, 1].get_position()
    pos_r = axes[-1, 2].get_position()
    cb_h_mm = 2.6
    cb_h = cb_h_mm / fig_h_mm
    cb_y = pos_l.y0 - (12.0 + cb_h_mm) / fig_h_mm
    cax_main = fig.add_axes([pos_l.x0, cb_y, pos_m.x1 - pos_l.x0, cb_h])
    cb1 = fig.colorbar(mesh_main, cax=cax_main, orientation="horizontal")
    cb1.set_label(f"{metric_label} ({units})" if units != "unitless" else metric_label, fontsize=7)
    cb1.ax.tick_params(labelsize=6, width=0.60)
    cb1.outline.set_linewidth(0.60)

    cax_diff = fig.add_axes([pos_r.x0, cb_y, pos_r.width, cb_h])
    cb2 = fig.colorbar(mesh_diff, cax=cax_diff, orientation="horizontal")
    cb2.set_label(f"Difference ({units})" if units != "unitless" else "Difference", fontsize=7)
    cb2.ax.tick_params(labelsize=6, width=0.60)
    cb2.outline.set_linewidth(0.60)

    return _save_pdf(fig, out_path)


def _render_mean_spectrum(
    archive: dict[str, np.ndarray],
    setting_id: str,
    metric: str,
    *,
    comp_label: str,
    ylabel: str,
    freqs: np.ndarray,
    y_limits: tuple[float, float] | None,
    out_path: Path,
) -> Path:
    nrows, ncols = 2, 3
    fig, axes, layout = vp._init_box_figure(
        nrows=nrows,
        ncols=ncols,
        boxsize_mm=(30.0, 25.0),
        panel_gap_mm=(9.0, 12.0),
        strip_top_height_mm=4.5,
        strip_right_width_mm=0.0,
        strip_pad_mm=1.6,
        x_label_text="Frequency (Hz)",
        y_label_text=ylabel,
        x_label_offset_mm=5.5,
        y_label_offset_mm=8.5,
        axis_label_fontsize=7,
        dpi=DPI,
        font_family=FONT,
        transparent=True,
    )
    plt.rcParams["pdf.fonttype"] = 42
    for idx, spec in enumerate(RECORD_SPECS):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        m_l = archive[f"{setting_id}__{spec.record_id}__{metric}__mean_ltp"][0]
        m_c = archive[f"{setting_id}__{spec.record_id}__{metric}__mean_comp"][0]
        s_l = archive[f"{setting_id}__{spec.record_id}__{metric}__sd_ltp"][0]
        s_c = archive[f"{setting_id}__{spec.record_id}__{metric}__sd_comp"][0]
        ax.fill_between(freqs, m_l - s_l, m_l + s_l, color=LTP_COLOR, alpha=0.15, linewidth=0)
        ax.fill_between(freqs, m_c - s_c, m_c + s_c, color=COMP_COLOR, alpha=0.15, linewidth=0)
        ax.plot(freqs, m_l, color=LTP_COLOR, lw=1.00, label="LFP-TensorPipe")
        ax.plot(freqs, m_c, color=COMP_COLOR, lw=0.95, ls="--", label=comp_label)
        _apply_log_freq_axis(ax, axis="x")
        if y_limits is not None:
            ax.set_ylim(*y_limits)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        _style_axis(ax)
        unit_key = "rep_channel" if metric in ("raw_power", "specparam_periodic") else "rep_pair"
        unit_name = str(archive[f"{setting_id}__{spec.record_id}__{unit_key}"])
        vp._add_strips_mm(
            fig,
            np.array([[ax]]),
            col_labels=[f"{spec.record_id} ({unit_name})"],
            label_fontsize=7.0,
            label_top_bg_color=TOP_STRIP_BG,
            label_fontweight="bold",
            strip_top_height_mm=4.5,
            strip_pad_mm=1.6,
        )

    vp._draw_global_labels_and_title(
        fig,
        layout,
        x_label="Frequency (Hz)",
        y_label=ylabel,
        axis_label_fontsize=7,
        title=None,
        font_family=FONT,
    )
    handles = [
        Line2D([0], [0], color=LTP_COLOR, lw=1.00, label="LFP-TensorPipe"),
        Line2D([0], [0], color=COMP_COLOR, lw=0.95, ls="--", label=comp_label),
    ]
    leg = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, _top_legend_y(layout, 2.2)),
        ncol=2,
        fontsize=7.0,
        framealpha=0.90,
        handlelength=1.4,
        handletextpad=0.4,
        borderpad=0.35,
    )
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_edgecolor("#CCCCCC")
    leg.get_frame().set_linewidth(0.60)
    return _save_pdf(fig, out_path)


def _render_single_freq_mae(
    df_freq: pd.DataFrame, setting_id: str, metric: str, title: str, ylabel: str, out_path: Path
) -> Path:
    sub = df_freq[(df_freq["setting_id"] == setting_id) & (df_freq["metric"] == metric)]
    fig, axes, layout = vp._init_box_figure(
        nrows=1,
        ncols=1,
        boxsize_mm=(30.0, 25.0),
        panel_gap_mm=(0.0, 0.0),
        strip_top_height_mm=4.5,
        strip_right_width_mm=0.0,
        strip_pad_mm=1.8,
        x_label_text="Frequency (Hz)",
        y_label_text="",
        x_label_offset_mm=5.5,
        axis_label_fontsize=7,
        dpi=DPI,
        font_family=FONT,
        transparent=True,
    )
    plt.rcParams["pdf.fonttype"] = 42
    ax = axes[0, 0]
    _plot_vendor_freq_mae_axis(ax, sub, ylabel)
    vp._add_strips_mm(
        fig,
        axes,
        col_labels=[title],
        label_fontsize=7,
        label_top_bg_color=TOP_STRIP_BG,
        label_fontweight="bold",
        strip_top_height_mm=4.5,
        strip_pad_mm=1.8,
    )
    vp._draw_global_labels_and_title(
        fig,
        layout,
        x_label="Frequency (Hz)",
        y_label=None,
        axis_label_fontsize=7,
        title=None,
        font_family=FONT,
    )
    leg = ax.legend(loc="upper right", fontsize=7.0, framealpha=0.88, handlelength=1.1, borderpad=0.25)
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_edgecolor("#CCCCCC")
    leg.get_frame().set_linewidth(0.50)
    return _save_pdf(fig, out_path)


def _render_single_unit_mae(
    df_units: pd.DataFrame, setting_id: str, metric: str, title: str, ylabel: str, out_path: Path
) -> Path:
    sub = df_units[(df_units["setting_id"] == setting_id) & (df_units["metric"] == metric)]
    fig, axes, layout = vp._init_box_figure(
        nrows=1,
        ncols=1,
        boxsize_mm=(18.0, 25.0),
        panel_gap_mm=(0.0, 0.0),
        strip_top_height_mm=4.5,
        strip_right_width_mm=0.0,
        strip_pad_mm=1.8,
        x_label_text="Vendor",
        y_label_text="",
        x_label_offset_mm=5.5,
        axis_label_fontsize=7,
        dpi=DPI,
        font_family=FONT,
        transparent=True,
    )
    plt.rcParams["pdf.fonttype"] = 42
    ax = axes[0, 0]
    _draw_vendor_box(ax, sub, "tfr_mae", ylabel=ylabel, zero_floor=True)
    vp._add_strips_mm(
        fig,
        axes,
        col_labels=[title],
        label_fontsize=7,
        label_top_bg_color=TOP_STRIP_BG,
        label_fontweight="bold",
        strip_top_height_mm=4.5,
        strip_pad_mm=1.8,
    )
    vp._draw_global_labels_and_title(
        fig,
        layout,
        x_label="Vendor",
        y_label=None,
        axis_label_fontsize=7,
        title=None,
        font_family=FONT,
    )
    return _save_pdf(fig, out_path)


def _render_specparam_aperiodic(df_units: pd.DataFrame, setting_id: str, out_path: Path) -> Path:
    sub_s = df_units[df_units["setting_id"] == setting_id]
    fig, axes, layout = vp._init_box_figure(
        nrows=1,
        ncols=3,
        boxsize_mm=(18.0, 25.0),
        panel_gap_mm=(11.5, 0.0),
        strip_top_height_mm=4.5,
        strip_right_width_mm=0.0,
        strip_pad_mm=1.8,
        x_label_text="Vendor",
        y_label_text="",
        x_label_offset_mm=5.5,
        axis_label_fontsize=7,
        dpi=DPI,
        font_family=FONT,
        transparent=True,
    )
    plt.rcParams["pdf.fonttype"] = 42
    panels = (
        ("specparam_offset", "tfr_mae", "Offset MAE", "MAE (dB)", None),
        ("specparam_exponent", "tfr_mae", "Exponent MAE", "MAE", None),
        ("specparam_periodic", "specparam_qc_agree_pct", "QC Agreement", "Agreement (%)", (0.0, 105.0)),
    )
    for c_i, (m_key, col, title, ylabel, ylim) in enumerate(panels):
        ax = axes[0, c_i]
        _draw_vendor_box(
            ax,
            sub_s[sub_s["metric"] == m_key],
            col,
            ylabel=ylabel,
            zero_floor=ylim is None,
            y_limits=ylim,
        )
        vp._add_strips_mm(
            fig,
            np.array([[ax]]),
            col_labels=[title],
            label_fontsize=7,
            label_top_bg_color=TOP_STRIP_BG,
            label_fontweight="bold",
            strip_top_height_mm=4.5,
            strip_pad_mm=1.8,
        )
    vp._draw_global_labels_and_title(
        fig,
        layout,
        x_label="Vendor",
        y_label=None,
        axis_label_fontsize=7,
        title=None,
        font_family=FONT,
    )
    return _save_pdf(fig, out_path)


def _render_psi_timeseries(archive: dict[str, np.ndarray], setting_id: str, out_path: Path) -> Path:
    nrows, ncols = len(RECORD_SPECS), 2
    fig, axes, layout = vp._init_box_figure(
        nrows=nrows,
        ncols=ncols,
        boxsize_mm=(30.0, 20.0),
        panel_gap_mm=(8.5, 6.0),
        strip_top_height_mm=4.5,
        strip_right_width_mm=4.5,
        strip_pad_mm=1.8,
        x_label_text="Time (s)",
        y_label_text="PSI",
        x_label_offset_mm=5.5,
        y_label_offset_mm=9.0,
        axis_label_fontsize=7,
        dpi=DPI,
        font_family=FONT,
        transparent=True,
    )
    plt.rcParams["pdf.fonttype"] = 42
    row_labels = [spec.record_id for spec in RECORD_SPECS]
    for r_i, spec in enumerate(RECORD_SPECS):
        times_s = archive[f"{setting_id}__{spec.record_id}__times_s"]
        ltp = archive[f"{setting_id}__{spec.record_id}__psi__rep_ltp"]
        comp = archive[f"{setting_id}__{spec.record_id}__psi__rep_comp"]
        mask = archive[f"{setting_id}__{spec.record_id}__psi__rep_mask"].astype(bool)
        for b_i in range(2):
            ax = axes[r_i, b_i]
            ax.axhline(0.0, color="#666666", lw=0.45, ls=":", zorder=1)
            # Shade masked spans
            invalid = ~mask[b_i]
            edges = np.diff(np.r_[False, invalid, False].astype(int))
            for s_k, e_k in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                ax.axvspan(times_s[s_k], times_s[min(e_k, times_s.size - 1)], color=SHADE_GRAY, zorder=0)
            ax.plot(times_s, ltp[b_i], color=LTP_COLOR, lw=0.80, label="LFP-TensorPipe", zorder=3)
            ax.plot(times_s, comp[b_i], color=COMP_COLOR, lw=0.75, ls="--", label="FieldTrip", zorder=4)
            ax.set_xlim(float(times_s[0]), float(times_s[-1]))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            _style_axis(ax)

    vp._add_strips_mm(
        fig,
        axes,
        col_labels=["Low β (13–20 Hz)", "High β (20–35 Hz)"],
        row_labels=row_labels,
        label_fontsize=7,
        label_top_bg_color=TOP_STRIP_BG,
        label_right_bg_color=RIGHT_STRIP_BG,
        label_fontweight="bold",
        strip_top_height_mm=4.5,
        strip_right_width_mm=4.5,
        strip_pad_mm=1.8,
    )
    vp._draw_global_labels_and_title(
        fig,
        layout,
        x_label="Time (s)",
        y_label="PSI",
        axis_label_fontsize=7,
        title=None,
        font_family=FONT,
    )
    handles = [
        Line2D([0], [0], color=LTP_COLOR, lw=0.90, label="LFP-TensorPipe"),
        Line2D([0], [0], color=COMP_COLOR, lw=0.85, ls="--", label="FieldTrip"),
        Patch(facecolor=SHADE_GRAY, edgecolor="none", label="Masked (BAD/EDGE)"),
    ]
    leg = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, _top_legend_y(layout, 2.2)),
        ncol=3,
        fontsize=7.0,
        framealpha=0.90,
        handlelength=1.4,
        handletextpad=0.4,
        borderpad=0.35,
    )
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_edgecolor("#CCCCCC")
    leg.get_frame().set_linewidth(0.60)
    return _save_pdf(fig, out_path)


def _render_psi_pair_mae(df_units: pd.DataFrame, setting_id: str, out_path: Path) -> Path:
    sub_s = df_units[df_units["setting_id"] == setting_id]
    fig, axes, layout = vp._init_box_figure(
        nrows=1,
        ncols=3,
        boxsize_mm=(18.0, 25.0),
        panel_gap_mm=(11.5, 0.0),
        strip_top_height_mm=4.5,
        strip_right_width_mm=0.0,
        strip_pad_mm=1.8,
        x_label_text="Vendor",
        y_label_text="",
        x_label_offset_mm=5.5,
        axis_label_fontsize=7,
        dpi=DPI,
        font_family=FONT,
        transparent=True,
    )
    plt.rcParams["pdf.fonttype"] = 42
    panels = (
        ("psi_beta_low", "tfr_mae", "Low β MAE", "MAE", None),
        ("psi_beta_high", "tfr_mae", "High β MAE", "MAE", None),
        ("psi_beta_low", "dir_sign_agree_pct", "Low β Sign Agree.", "Agreement (%)", (0.0, 105.0)),
    )
    for c_i, (m_key, col, title, ylabel, ylim) in enumerate(panels):
        ax = axes[0, c_i]
        _draw_vendor_box(
            ax,
            sub_s[sub_s["metric"] == m_key],
            col,
            ylabel=ylabel,
            zero_floor=ylim is None,
            y_limits=ylim,
        )
        vp._add_strips_mm(
            fig,
            np.array([[ax]]),
            col_labels=[title],
            label_fontsize=7,
            label_top_bg_color=TOP_STRIP_BG,
            label_fontweight="bold",
            strip_top_height_mm=4.5,
            strip_pad_mm=1.8,
        )
    vp._draw_global_labels_and_title(
        fig,
        layout,
        x_label="Vendor",
        y_label=None,
        axis_label_fontsize=7,
        title=None,
        font_family=FONT,
    )
    return _save_pdf(fig, out_path)


def render_overview_setting(
    archive_root: Path,
    setting_id: str,
    figures_root: Path | None = None,
) -> list[Path]:
    """Render the three Tier 1 overview PDFs for one kernel setting."""
    setting = next((s for s in SETTINGS if s.setting_id == setting_id), None)
    if setting is None:
        raise ValueError(f"Unknown clinical setting_id: {setting_id!r}")
    table_dir = archive_root / "tables"
    ov_dir = (figures_root or (archive_root / "figures")) / "overview"
    df_units = pd.read_csv(table_dir / "clinical_channel_pair_scores.csv")
    df_freq = pd.read_csv(table_dir / "clinical_frequency_mae.csv")
    with plt.rc_context(pub.rc_style()):
        return [
            _render_overview_mae(
                df_units, setting.setting_id, setting.label, ov_dir / f"clinical_overview_mae_{setting.setting_id}.pdf"
            ),
            _render_overview_beta_agreement(
                df_units,
                setting.setting_id,
                setting.label,
                ov_dir / f"clinical_overview_beta_agreement_{setting.setting_id}.pdf",
            ),
            _render_overview_frequency_mae(
                df_freq,
                setting.setting_id,
                setting.label,
                ov_dir / f"clinical_overview_frequency_mae_{setting.setting_id}.pdf",
            ),
        ]


def render(
    archive_root: Path, figures_root: Path | None = None, *, overview_only: bool = False
) -> list[Path]:
    """Render Tier 1 overview (and optionally Tier 2 per-metric) clinical figures."""
    data_dir = archive_root / "data"
    table_dir = archive_root / "tables"
    fig_root = figures_root or (archive_root / "figures")
    df_units = pd.read_csv(table_dir / "clinical_channel_pair_scores.csv")
    df_freq = pd.read_csv(table_dir / "clinical_frequency_mae.csv")

    archive: dict[str, np.ndarray] = {}
    freqs_main = np.array([])
    freqs_sp = np.array([])
    if not overview_only:
        with np.load(data_dir / "clinical_paired_surfaces.npz", allow_pickle=True) as source:
            archive = {key: source[key] for key in source.files}
        freqs_main = archive["frequencies_main_hz"]
        freqs_sp = archive["frequencies_specparam_hz"]
    paths: list[Path] = []

    with plt.rc_context(pub.rc_style()):
        for setting in SETTINGS:
            sid = setting.setting_id
            bs_label = "Brainstorm" if setting.method == "morlet" else "FT DPSS + BS"

            # Tier 1: Overview
            ov_dir = fig_root / "overview"
            paths.append(
                _render_overview_mae(
                    df_units, sid, setting.label, ov_dir / f"clinical_overview_mae_{sid}.pdf"
                )
            )
            paths.append(
                _render_overview_beta_agreement(
                    df_units,
                    sid,
                    setting.label,
                    ov_dir / f"clinical_overview_beta_agreement_{sid}.pdf",
                )
            )
            paths.append(
                _render_overview_frequency_mae(
                    df_freq,
                    sid,
                    setting.label,
                    ov_dir / f"clinical_overview_frequency_mae_{sid}.pdf",
                )
            )
            if overview_only:
                continue

            # Tier 2: Raw Power
            rp_dir = fig_root / "raw_power"
            paths.append(
                _render_metric_tfr(
                    archive, sid, "raw_power",
                    comp_label="FieldTrip", metric_label="PSD", units="dB re 1 µV²/Hz",
                    freqs=freqs_main, signed_main=False, unit_range=None,
                    out_path=rp_dir / f"raw_power_tfr_{sid}.pdf",
                )
            )
            paths.append(
                _render_mean_spectrum(
                    archive, sid, "raw_power",
                    comp_label="FieldTrip", ylabel="PSD (dB re 1 µV²/Hz)",
                    freqs=freqs_main, y_limits=None,
                    out_path=rp_dir / f"raw_power_mean_psd_{sid}.pdf",
                )
            )
            paths.append(
                _render_single_freq_mae(
                    df_freq, sid, "raw_power", f"Raw Power ({setting.label})", "MAE (dB)",
                    rp_dir / f"raw_power_frequency_mae_{sid}.pdf",
                )
            )
            paths.append(
                _render_single_unit_mae(
                    df_units, sid, "raw_power", f"Raw Power ({setting.label})", "MAE (dB)",
                    rp_dir / f"raw_power_channel_mae_{sid}.pdf",
                )
            )

            # Tier 2: SpecParam (fixed)
            sp_dir = fig_root / "specparam"
            paths.append(
                _render_metric_tfr(
                    archive, sid, "specparam_periodic",
                    comp_label="FieldTrip", metric_label="Periodic power", units="dB",
                    freqs=freqs_sp, signed_main=False, unit_range=None,
                    out_path=sp_dir / f"specparam_fixed_periodic_tfr_{sid}.pdf",
                )
            )
            paths.append(
                _render_mean_spectrum(
                    archive, sid, "specparam_periodic",
                    comp_label="FieldTrip", ylabel="Periodic power (dB)",
                    freqs=freqs_sp, y_limits=None,
                    out_path=sp_dir / f"specparam_fixed_mean_periodic_{sid}.pdf",
                )
            )
            paths.append(
                _render_specparam_aperiodic(
                    df_units, sid, sp_dir / f"specparam_fixed_aperiodic_{sid}.pdf"
                )
            )
            paths.append(
                _render_single_freq_mae(
                    df_freq, sid, "specparam_periodic", f"SpecParam Periodic ({setting.label})", "MAE (dB)",
                    sp_dir / f"specparam_fixed_frequency_mae_{sid}.pdf",
                )
            )
            paths.append(
                _render_single_unit_mae(
                    df_units, sid, "specparam_periodic", f"SpecParam Periodic ({setting.label})", "MAE (dB)",
                    sp_dir / f"specparam_fixed_channel_mae_{sid}.pdf",
                )
            )

            # Tier 2: Connectivity (7 frequency-resolved metrics + PSI)
            conn_dir = fig_root / "connectivity"
            conn_specs = (
                ("coh", "Coherence", "FieldTrip", False, (0.0, 1.0)),
                ("imcoh_abs", "|ImCoh|", "FieldTrip", False, (0.0, 1.0)),
                ("plv", "PLV", "FieldTrip", False, (0.0, 1.0)),
                ("ciplv", "ciPLV", bs_label, False, (0.0, 1.0)),
                ("pli", "PLI", bs_label, False, (0.0, 1.0)),
                ("wpli", "wPLI", "FieldTrip", False, (0.0, 1.0)),
                ("trgc", "TRGC", "FieldTrip", True, None),
            )
            for m_key, m_label, c_label, signed, u_range in conn_specs:
                m_dir = conn_dir / m_key
                paths.append(
                    _render_metric_tfr(
                        archive, sid, m_key,
                        comp_label=c_label, metric_label=m_label, units="unitless",
                        freqs=freqs_main, signed_main=signed, unit_range=u_range,
                        out_path=m_dir / f"{m_key}_tfr_{sid}.pdf",
                    )
                )
                paths.append(
                    _render_mean_spectrum(
                        archive, sid, m_key,
                        comp_label=c_label, ylabel=m_label,
                        freqs=freqs_main, y_limits=(0.0, 1.0) if not signed else None,
                        out_path=m_dir / f"{m_key}_mean_spectrum_{sid}.pdf",
                    )
                )
                paths.append(
                    _render_single_freq_mae(
                        df_freq, sid, m_key, f"{m_label} ({setting.label})", "MAE",
                        m_dir / f"{m_key}_frequency_mae_{sid}.pdf",
                    )
                )
                paths.append(
                    _render_single_unit_mae(
                        df_units, sid, m_key, f"{m_label} ({setting.label})", "MAE",
                        m_dir / f"{m_key}_pair_mae_{sid}.pdf",
                    )
                )

            psi_dir = conn_dir / "psi"
            paths.append(_render_psi_timeseries(archive, sid, psi_dir / f"psi_timeseries_{sid}.pdf"))
            paths.append(_render_psi_pair_mae(df_units, sid, psi_dir / f"psi_pair_mae_{sid}.pdf"))

    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--overview-only", action="store_true")
    args = parser.parse_args()
    rendered = render(
        args.archive.resolve(),
        args.output.resolve() if args.output else None,
        overview_only=args.overview_only,
    )
    print(f"Rendered {len(rendered)} publication PDFs.", flush=True)


if __name__ == "__main__":
    main()
