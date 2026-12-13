"""Render the clinical overviews for Figures 6A and S21–S23."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np
import pandas as pd

from ..viz import defaults as pub
from ..viz import visualpaper as vp
from .clinical_build_tensor_benchmark import (
    DEFAULT_OUTPUT,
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
TOP_STRIP_BG = pub.TOP_STRIP_BG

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


def render(
    archive_root: Path,
    figures_root: Path | None = None,
    *,
    setting_id: str | None = None,
) -> list[Path]:
    """Render the three clinical overview panels for each selected kernel."""
    settings = [s for s in SETTINGS if setting_id is None or s.setting_id == setting_id]
    if not settings:
        raise ValueError(f"Unknown clinical setting_id: {setting_id!r}")
    table_dir = archive_root / "tables"
    ov_dir = (figures_root or (archive_root / "figures")) / "overview"
    df_units = pd.read_csv(table_dir / "clinical_channel_pair_scores.csv")
    df_freq = pd.read_csv(table_dir / "clinical_frequency_mae.csv")
    paths = []
    with plt.rc_context(pub.rc_style()):
        for setting in settings:
            paths.extend([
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
            ])
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    rendered = render(
        args.archive.resolve(),
        args.output.resolve() if args.output else None,
    )
    print(f"Rendered {len(rendered)} publication PDFs.", flush=True)


if __name__ == "__main__":
    main()
