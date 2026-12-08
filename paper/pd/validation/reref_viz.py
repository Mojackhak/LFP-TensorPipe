"""Publication-grade figures for the multi-reference DBS LFP re-referencing study.

Reads tidy CSV tables produced by ``paper.pd.validation.reref_stats`` and renders
eight transparent vector PDF figures strictly compliant with
``paper/pd/PLOT_PARAMETERS.md`` (fixed millimeter ``visualpaper`` layout,
Arial Unicode MS 6-7 pt, ordered NPG palette, opaque facet strips, full 6-band
shading, calibrated 1.50 mm axis-label spacing, <= 190 mm width, 600 DPI):
- ``fig1_preproc_burden_and_floor.pdf`` through ``fig6_burst_stability.pdf`` (Supp. Figs. S15–S17)
- ``fig6_reref_spectral_summary.pdf`` and ``fig6_reref_connectivity_summary.pdf`` (Main Fig. 6B-C)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from ..viz import defaults as pub
from ..viz import visualpaper as vp
from .reref_stats import DEFAULT_OUTPUT_DIR, MONTAGE_ORDER, NATIVE_SIX_BANDS, SUBJECTS

FONT = pub.FONT
DPI = pub.DPI
TOP_STRIP_BG = pub.TOP_STRIP_BG
RIGHT_STRIP_BG = pub.RIGHT_STRIP_BG
NPG_PALETTE = pub.NPG_PALETTE[:7]
BAND_SHADOWS_2_75 = pub.BAND_SHADOWS_2_75
BAND_BOUNDARIES_HZ = pub.BAND_BOUNDARIES_HZ
SPARSE_FREQ_TICKS_75 = pub.SPARSE_FREQ_TICKS_75

MONTAGE_LABELS = {
    "direct": "Direct",
    "far_bip": "Far→Bip",
    "case_bip": "Case→Bip",
    "far_orig": "Far Orig",
    "case_orig": "Case Orig",
}

MONTAGE_COLORS = {
    montage: NPG_PALETTE[idx] for idx, montage in enumerate(MONTAGE_ORDER)
}

COMP_ORDER = ("test_retest_direct", "far_bip_vs_direct", "case_bip_vs_direct")
COMP_LABELS = {
    "test_retest_direct": "Direct\nretest",
    "far_bip_vs_direct": "Far→Bip\nvs Direct",
    "case_bip_vs_direct": "Case→Bip\nvs Direct",
}
COMP_COLORS = {
    "test_retest_direct": NPG_PALETTE[0],
    "far_bip_vs_direct": NPG_PALETTE[1],
    "case_bip_vs_direct": NPG_PALETTE[2],
}

BAND_SHORT_LABELS = {
    key: pub.BAND_DISPLAY_LABELS[key] for key in NATIVE_SIX_BANDS
}

UNDIRECTED_DISPLAY = (
    ("coherence", "Coherence"),
    ("imcoh_abs", "|ImCoh|"),
    ("plv", "PLV"),
    ("ciplv", "ciPLV"),
    ("pli", "PLI"),
    ("wpli", "wPLI"),
)
UNDIRECTED_SUPP_DISPLAY = (
    ("plv", "PLV"),
    ("pli", "PLI"),
    ("ciplv", "ciPLV"),
    ("wpli", "wPLI"),
)

_rc_style = pub.rc_style
_style_1d_axis = pub.style_1d_axis
_add_opaque_top_strip = pub.add_opaque_top_strip
_add_opaque_right_strip = pub.add_opaque_right_strip
_place_global_axis_labels_edge_gap = pub.place_global_axis_labels_edge_gap
_place_per_axis_ylabel_edge_gap = pub.place_per_axis_ylabel_edge_gap
_place_row_xlabel_edge_gap = pub.place_per_axis_xlabel_edge_gap
_style_legend = pub.style_legend
_place_bottom_legend = pub.place_bottom_legend
_save_pdf = pub.save_pdf


def _apply_log_freq_75(
    ax: plt.Axes,
    *,
    show_band_shadows: bool = True,
    show_xticklabels: bool = True,
) -> None:
    pub.apply_log_freq_axis(
        ax,
        axis="x",
        xlim=(2.0, 75.0),
        ticks=SPARSE_FREQ_TICKS_75,
        show_xticklabels=show_xticklabels,
        show_band_shadows=show_band_shadows,
        band_shadows=BAND_SHADOWS_2_75,
        boundaries_hz=BAND_BOUNDARIES_HZ,
    )


def _draw_grouped_box_scatter(
    ax: plt.Axes,
    df: pd.DataFrame,
    *,
    group_col: str,
    value_col: str,
    order: Sequence[str],
    labels: dict[str, str],
    colors: dict[str, str],
    vendor_col: str | None = "vendor",
    ecg_col: str | None = None,
    y_limits: tuple[float, float] | None = None,
    zero_floor: bool = False,
    rotate_xticks: float = 0.0,
    show_xticklabels: bool = True,
    box_w: float = 0.54,
    cap_w: float = 0.26,
    point_size: float = 4.0,
    seed: int = 20261205,
) -> None:
    """Draw PLOT_PARAMETERS Section 2.1 Tukey boxplots (median + 75% mean + dots)."""
    rng = np.random.default_rng(seed)
    positions = np.arange(len(order), dtype=float)
    all_vals: list[np.ndarray] = []

    for idx, key in enumerate(order):
        sub = df[df[group_col] == key].dropna(subset=[value_col])
        vals = sub[value_col].to_numpy(dtype=float)
        if vals.size == 0:
            continue
        all_vals.append(vals)
        color = colors[key]
        mean_val = float(np.mean(vals))
        med_val = float(np.median(vals))
        mean_half = 0.5 * 0.75 * box_w

        if vals.size >= 3:
            q1, q3 = np.percentile(vals, [25.0, 75.0])
            iqr = q3 - q1
            lo_c = vals[vals >= q1 - 1.5 * iqr]
            hi_c = vals[vals <= q3 + 1.5 * iqr]
            whis_lo = float(np.min(lo_c)) if lo_c.size else float(q1)
            whis_hi = float(np.max(hi_c)) if hi_c.size else float(q3)
            ax.add_patch(
                Rectangle(
                    (idx - box_w / 2.0, q1),
                    box_w,
                    max(q3 - q1, 0.0),
                    facecolor=to_rgba(color, 0.30),
                    edgecolor="#333333",
                    linewidth=0.60,
                    zorder=1,
                )
            )
            ax.plot([idx, idx], [whis_lo, q1], color="#333333", lw=0.60, zorder=3)
            ax.plot([idx, idx], [q3, whis_hi], color="#333333", lw=0.60, zorder=3)
            ax.plot(
                [idx - cap_w / 2.0, idx + cap_w / 2.0],
                [whis_lo, whis_lo],
                color="#333333",
                lw=0.60,
                zorder=3,
            )
            ax.plot(
                [idx - cap_w / 2.0, idx + cap_w / 2.0],
                [whis_hi, whis_hi],
                color="#333333",
                lw=0.60,
                zorder=3,
            )

        jitter = rng.uniform(-0.15, 0.15, size=vals.size)
        for j_i, (_, row) in enumerate(sub.iterrows()):
            val = float(row[value_col])
            is_pins = bool(vendor_col and row.get(vendor_col) == "PINS")
            marker = "s" if is_pins else "o"
            sz = point_size
            lw = 0.35
            if ecg_col and bool(row.get(ecg_col)):
                marker = "^"
                sz = point_size * 1.45
                lw = 0.45
            ax.scatter(
                idx + jitter[j_i],
                val,
                s=sz,
                marker=marker,
                facecolor=color,
                edgecolor="#222222",
                linewidth=lw,
                zorder=4,
                alpha=0.90,
                clip_on=False,
            )

        # Median 100% width 0.70 pt (zorder=5)
        ax.plot(
            [idx - box_w / 2.0, idx + box_w / 2.0],
            [med_val, med_val],
            color="#111111",
            lw=0.70,
            solid_capstyle="butt",
            zorder=5,
        )
        # Mean 75% centered width 1.00 pt (zorder=6)
        ax.plot(
            [idx - mean_half, idx + mean_half],
            [mean_val, mean_val],
            color="#111111",
            lw=1.00,
            solid_capstyle="butt",
            zorder=6,
        )

    ax.set_xticks(positions)
    if show_xticklabels:
        ax.set_xticklabels([labels[k] for k in order])
        if rotate_xticks:
            for tick in ax.get_xticklabels():
                tick.set_rotation(rotate_xticks)
                tick.set_ha("right")
                tick.set_rotation_mode("anchor")
    else:
        ax.set_xticklabels([])
    ax.set_xlim(-0.55, len(order) - 0.45)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    if y_limits is not None:
        ax.set_ylim(*y_limits)
    elif all_vals:
        concat = np.concatenate(all_vals)
        ymin, ymax = float(np.nanmin(concat)), float(np.nanmax(concat))
        span = max(ymax - ymin, 1e-3)
        if zero_floor:
            ax.set_ylim(-0.04 * max(ymax, span), ymax + 0.14 * max(ymax, span))
        else:
            ax.set_ylim(ymin - 0.12 * span, ymax + 0.14 * span)
    _style_1d_axis(ax)


# ---------------------------------------------------------------------------
# Supplementary Figs. S15–S17 full 7-figure re-referencing suite
# ---------------------------------------------------------------------------

def render_fig1_preproc_burden_and_floor(
    df_qc: pd.DataFrame, out_path: Path
) -> Path:
    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=1,
            ncols=2,
            boxsize_mm=(36.0, 26.0),
            panel_gap_mm=(22.0, 10.0),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)

        _draw_grouped_box_scatter(
            axes[0, 0],
            df_qc,
            group_col="montage_group",
            value_col="bad_pct",
            order=MONTAGE_ORDER,
            labels=MONTAGE_LABELS,
            colors=MONTAGE_COLORS,
            ecg_col="ecg_svd_applied",
            zero_floor=True,
            rotate_xticks=25,
        )
        _draw_grouped_box_scatter(
            axes[0, 1],
            df_qc,
            group_col="montage_group",
            value_col="hf_floor_55_75_db_mean",
            order=MONTAGE_ORDER,
            labels=MONTAGE_LABELS,
            colors=MONTAGE_COLORS,
            rotate_xticks=25,
        )
        _add_opaque_top_strip(fig, axes[0, 0], "BAD & ECG-SVD burden")
        _add_opaque_top_strip(fig, axes[0, 1], "55–75 Hz noise floor")
        _place_per_axis_ylabel_edge_gap(fig, axes[0, 0], "BAD masked duration (%)")
        _place_per_axis_ylabel_edge_gap(fig, axes[0, 1], "55–75 Hz power\n(dB re 1 µV²/Hz)")

        handles = [
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="#666666", markeredgecolor="#222222", markeredgewidth=0.35, markersize=3.2, label="SceneRay (no SVD)"),
            Line2D([], [], marker="s", linestyle="none", markerfacecolor="#666666", markeredgecolor="#222222", markeredgewidth=0.35, markersize=3.2, label="PINS4 (no SVD)"),
            Line2D([], [], marker="^", linestyle="none", markerfacecolor="#666666", markeredgecolor="#222222", markeredgewidth=0.45, markersize=3.8, label="ECG SVD required"),
        ]
        _place_bottom_legend(fig, axes, handles, ncol=3, fontsize=7.0)
        return _save_pdf(fig, out_path)


def render_fig2_spectral_profiles(
    df_spec: pd.DataFrame, df_curves: pd.DataFrame, out_path: Path
) -> Path:
    plot_subjects = tuple(s for s in SUBJECTS if s != "sub-PINS4") + ("sub-PINS4",)
    peak_channels: dict[str, str] = {}
    for sub in plot_subjects:
        sub_direct = (
            df_spec[(df_spec["subject"] == sub) & (df_spec["montage_group"] == "direct")]
            .groupby("channel")["raw_beta_db"]
            .mean()
        )
        peak_channels[sub] = str(sub_direct.idxmax())

    bipolar_plot_order = ("direct", "far_bip", "case_bip")
    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=len(plot_subjects),
            boxsize_mm=(28.0, 22.0),
            panel_gap_mm=(10.0, 5.5),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)

        for c_i, sub in enumerate(plot_subjects):
            ch = peak_channels[sub]
            short_sub = sub.replace("sub-", "").replace("Sceneray", "SceneRay")
            sub_c = df_curves[(df_curves["subject"] == sub) & (df_curves["channel"] == ch)]

            for r_i, val_col in enumerate(("raw_power_db", "periodic_db")):
                ax = axes[r_i, c_i]
                _style_1d_axis(ax)
                _apply_log_freq_75(ax, show_band_shadows=True, show_xticklabels=(r_i == 1))
                for montage in bipolar_plot_order:
                    m_df = sub_c[sub_c["montage_group"] == montage]
                    if m_df.empty:
                        continue
                    grouped = m_df.groupby("freq_hz")[val_col]
                    freqs = grouped.mean().index.to_numpy(dtype=float)
                    mean_v = grouped.mean().to_numpy(dtype=float)
                    color = MONTAGE_COLORS[montage]
                    ax.plot(freqs, mean_v, color=color, linewidth=1.00, zorder=3)
                    if m_df["record"].nunique() >= 2:
                        lo_v = grouped.min().to_numpy(dtype=float)
                        hi_v = grouped.max().to_numpy(dtype=float)
                        ax.fill_between(freqs, lo_v, hi_v, color=color, alpha=0.20, edgecolor="none", zorder=2)
                if r_i == 1:
                    ax.set_ylim(bottom=0.0)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
                if r_i == 0:
                    _add_opaque_top_strip(fig, ax, f"{short_sub} ({ch})")
                if c_i == len(plot_subjects) - 1:
                    _add_opaque_right_strip(fig, ax, "Raw Power" if r_i == 0 else "Periodic")

        _place_per_axis_ylabel_edge_gap(fig, axes[0, 0], "Raw Power (dB)")
        _place_per_axis_ylabel_edge_gap(fig, axes[1, 0], "Periodic power (dB)")
        _place_global_axis_labels_edge_gap(fig, axes, x_label="Frequency (Hz)")

        handles = [
            Line2D([], [], color=MONTAGE_COLORS[m], linewidth=1.10, label=MONTAGE_LABELS[m])
            for m in bipolar_plot_order
        ]
        _place_bottom_legend(fig, axes, handles, ncol=3, anchor_text_substr="Frequency (Hz)")
        return _save_pdf(fig, out_path)


def render_fig3_spectral_agreement(
    df_bip_spec: pd.DataFrame, df_ranking: pd.DataFrame, out_path: Path
) -> Path:
    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=3,
            boxsize_mm=(29.0, 24.0),
            panel_gap_mm=(17.0, 12.5),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)

        sub_cmp = df_bip_spec[df_bip_spec["comparison_type"].isin(COMP_ORDER)]
        panels = (
            (0, 0, "raw_r_4_40", "Pearson r (4–40 Hz)", "Raw PSD r (4–40 Hz)", (0.0, 1.06)),
            (0, 1, "per_r_4_40", "Pearson r (4–40 Hz)", "Periodic r (4–40 Hz)", (-0.42, 1.08)),
            (0, 2, "raw_delta_hf_55_75_db", "Δ Power (dB)", "55–75 Hz floor shift", None),
            (1, 0, "raw_delta_beta_db", "Δ Raw β (dB)", "Raw β shift (13–35 Hz)", None),
            (1, 1, "per_delta_beta_db", "Δ Periodic β (dB)", "Periodic β shift", None),
        )

        for r_i, c_i, col, ylabel, title, ylim in panels:
            ax = axes[r_i, c_i]
            _draw_grouped_box_scatter(
                ax,
                sub_cmp,
                group_col="comparison_type",
                value_col=col,
                order=COMP_ORDER,
                labels=COMP_LABELS,
                colors=COMP_COLORS,
                y_limits=ylim,
                show_xticklabels=(r_i == 1),
            )
            if col in {"per_r_4_40", "raw_delta_hf_55_75_db", "raw_delta_beta_db", "per_delta_beta_db"}:
                ax.axhline(0.0, color="#404040", linestyle=":", linewidth=0.60, alpha=0.60, zorder=0)
            if col == "raw_delta_hf_55_75_db":
                ax.axhline(3.01, color="#E64B35", linestyle="--", linewidth=0.65, alpha=0.80, zorder=1)
                ax.text(-0.46, 3.35, "+3.01 dB", color="#E64B35", fontsize=6.0, ha="left", va="bottom", fontfamily=FONT)
            _add_opaque_top_strip(fig, ax, title)
            _place_per_axis_ylabel_edge_gap(fig, ax, ylabel)

        # Bottom-right: Channel Beta Rank Spearman rho + Top-1 agreement badges
        ax_rk = axes[1, 2]
        rk_beta = df_ranking[
            (df_ranking["feature"] == "raw_beta_db")
            & (df_ranking["comparison_type"].isin(COMP_ORDER))
        ]
        _draw_grouped_box_scatter(
            ax_rk,
            rk_beta,
            group_col="comparison_type",
            value_col="spearman_rho",
            order=COMP_ORDER,
            labels=COMP_LABELS,
            colors=COMP_COLORS,
            y_limits=(-0.12, 1.12),
            show_xticklabels=True,
        )
        ax_rk.axhline(0.0, color="#404040", linestyle=":", linewidth=0.60, alpha=0.60, zorder=0)
        for idx, comp in enumerate(COMP_ORDER):
            c_sub = rk_beta[rk_beta["comparison_type"] == comp]
            if not c_sub.empty:
                matches = int(c_sub["top1_match"].sum())
                total = int(len(c_sub))
                ax_rk.text(idx, 0.24, f"Top-1\n{matches}/{total}", fontsize=6.0, ha="center", va="center", color="#111111", fontfamily=FONT)
        _add_opaque_top_strip(fig, ax_rk, "β contact ranking")
        _place_per_axis_ylabel_edge_gap(fig, ax_rk, "Spearman ρ")

        handles = [
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="#666666", markeredgecolor="#222222", markeredgewidth=0.35, markersize=3.2, label="SceneRay (n = 3)"),
            Line2D([], [], marker="s", linestyle="none", markerfacecolor="#666666", markeredgecolor="#222222", markeredgewidth=0.35, markersize=3.2, label="PINS4 (n = 1)"),
            Line2D([], [], color="#E64B35", linestyle="--", linewidth=0.80, label="2× noise (+3.01 dB)"),
        ]
        _place_bottom_legend(fig, axes, handles, ncol=3, fontsize=7.0)
        return _save_pdf(fig, out_path)


def render_fig3_spectral_floor_and_agreement(
    df_qc: pd.DataFrame, df_bip_spec: pd.DataFrame, out_path: Path
) -> Path:
    """1×4 deduplicated quantitative spectral row for Supp. Fig. S16B (omits Fig. 6B panels)."""
    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=1,
            ncols=4,
            boxsize_mm=(28.0, 23.0),
            panel_gap_mm=(15.5, 4.0),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)

        # Panel 0: Absolute 55–75 Hz noise floor across all 5 montages
        _draw_grouped_box_scatter(
            axes[0, 0],
            df_qc,
            group_col="montage_group",
            value_col="hf_floor_55_75_db_mean",
            order=MONTAGE_ORDER,
            labels=MONTAGE_LABELS,
            colors=MONTAGE_COLORS,
            rotate_xticks=30,
            point_size=3.6,
        )
        _add_opaque_top_strip(fig, axes[0, 0], "55–75 Hz noise floor")
        _place_per_axis_ylabel_edge_gap(
            fig, axes[0, 0], "55–75 Hz power\n(dB re 1 µV²/Hz)"
        )

        # Panels 1–3: Remaining paired agreement metrics not shown in Main Fig. 6B
        sub_cmp = df_bip_spec[df_bip_spec["comparison_type"].isin(COMP_ORDER)]
        cmp_specs = (
            (1, "raw_r_4_40", "Pearson r (4–40 Hz)", "Raw PSD r (4–40 Hz)", (0.0, 1.06), False),
            (2, "per_r_4_40", "Pearson r (4–40 Hz)", "Periodic r (4–40 Hz)", (-0.42, 1.08), True),
            (3, "raw_delta_beta_db", "Δ Raw β (dB)", "Raw β shift", None, True),
        )
        for c_i, col, ylabel, title, ylim, zero_ref in cmp_specs:
            ax = axes[0, c_i]
            _draw_grouped_box_scatter(
                ax,
                sub_cmp,
                group_col="comparison_type",
                value_col=col,
                order=COMP_ORDER,
                labels=COMP_LABELS,
                colors=COMP_COLORS,
                y_limits=ylim,
                show_xticklabels=True,
                point_size=3.6,
            )
            if zero_ref:
                ax.axhline(0.0, color="#404040", linestyle=":", linewidth=0.60, alpha=0.60, zorder=0)
            _add_opaque_top_strip(fig, ax, title)
            _place_per_axis_ylabel_edge_gap(fig, ax, ylabel)

        handles = [
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="#666666", markeredgecolor="#222222", markeredgewidth=0.35, markersize=3.2, label="SceneRay (n = 3)"),
            Line2D([], [], marker="s", linestyle="none", markerfacecolor="#666666", markeredgecolor="#222222", markeredgewidth=0.35, markersize=3.2, label="PINS4 (n = 1)"),
        ]
        _place_bottom_legend(fig, axes, handles, ncol=2, fontsize=7.0)
        return _save_pdf(fig, out_path)


def render_fig4_connectivity_reference_and_zerolag(
    df_conn_pair: pd.DataFrame, out_path: Path
) -> Path:
    """2×4 deduplicated undirected beta connectivity for Supp. Fig. S17A (omits Fig. 6C Coh/|ImCoh|)."""
    beta_df = df_conn_pair[df_conn_pair["band"] == "beta"]
    rec_scope = (
        beta_df.groupby(["subject", "vendor", "record", "montage_group", "pair_scope"])[
            [m for m, _ in UNDIRECTED_SUPP_DISPLAY]
        ]
        .mean()
        .reset_index()
    )

    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=len(UNDIRECTED_SUPP_DISPLAY),
            boxsize_mm=(26.0, 22.0),
            panel_gap_mm=(10.5, 5.5),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)

        scopes = (("cross_hemi", "Cross-Hemi"), ("within_hemi", "Within-Hemi"))
        for r_i, (scope_key, scope_label) in enumerate(scopes):
            s_df = rec_scope[rec_scope["pair_scope"] == scope_key]
            for c_i, (mkey, mlabel) in enumerate(UNDIRECTED_SUPP_DISPLAY):
                ax = axes[r_i, c_i]
                _draw_grouped_box_scatter(
                    ax,
                    s_df,
                    group_col="montage_group",
                    value_col=mkey,
                    order=MONTAGE_ORDER,
                    labels=MONTAGE_LABELS,
                    colors=MONTAGE_COLORS,
                    zero_floor=True,
                    rotate_xticks=30,
                    show_xticklabels=(r_i == 1),
                    point_size=3.4,
                )
                if r_i == 0:
                    _add_opaque_top_strip(fig, ax, mlabel)
                if c_i == len(UNDIRECTED_SUPP_DISPLAY) - 1:
                    _add_opaque_right_strip(fig, ax, scope_label)

        _place_global_axis_labels_edge_gap(fig, axes, y_label="β connectivity")

        handles = [
            Patch(facecolor=to_rgba(MONTAGE_COLORS[m], 0.30), edgecolor="#333333", linewidth=0.60, label=MONTAGE_LABELS[m])
            for m in MONTAGE_ORDER
        ] + [
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="#666666", markeredgecolor="#222222", markeredgewidth=0.35, markersize=3.0, label="SceneRay"),
            Line2D([], [], marker="s", linestyle="none", markerfacecolor="#666666", markeredgecolor="#222222", markeredgewidth=0.35, markersize=3.0, label="PINS4"),
        ]
        _place_bottom_legend(fig, axes, handles, ncol=7, fontsize=7.0, columnspacing=0.65)
        return _save_pdf(fig, out_path)


def render_fig5_conn_spectra(
    df_conn_spec: pd.DataFrame,
    out_path: Path,
) -> Path:
    """2×2 pooled all-4-subject connectivity spectra (2–75 Hz) for Supp. Fig. S18A."""
    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=2,
            boxsize_mm=(44.0, 22.0),
            panel_gap_mm=(14.0, 5.5),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)

        scopes = (("cross_hemi", "Cross-Hemi"), ("within_hemi", "Within-Hemi"))
        metrics = (("coherence", "Coherence"), ("imcoh_abs", "|ImCoh|"))
        for r_i, (scope, scope_label) in enumerate(scopes):
            sub_s = df_conn_spec[df_conn_spec["pair_scope"] == scope]
            for c_i, (metric, mlabel) in enumerate(metrics):
                ax = axes[r_i, c_i]
                _style_1d_axis(ax)
                _apply_log_freq_75(ax, show_band_shadows=True, show_xticklabels=(r_i == 1))
                for montage in MONTAGE_ORDER:
                    m_df = sub_s[sub_s["montage_group"] == montage]
                    if m_df.empty:
                        continue
                    grp = m_df.groupby("freq_hz")[metric]
                    freqs = grp.mean().index.to_numpy(dtype=float)
                    mean_v = grp.mean().to_numpy(dtype=float)
                    color = MONTAGE_COLORS[montage]
                    ls = "--" if montage.endswith("_orig") else "-"
                    ax.plot(freqs, mean_v, color=color, linestyle=ls, linewidth=1.00, zorder=3)
                    if len(m_df[["subject", "record"]].drop_duplicates()) >= 2:
                        sem_v = grp.sem().to_numpy(dtype=float)
                        ax.fill_between(
                            freqs,
                            np.maximum(mean_v - sem_v, 0.0),
                            mean_v + sem_v,
                            color=color,
                            alpha=0.20,
                            edgecolor="none",
                            zorder=2,
                        )
                ax.set_ylim(bottom=0.0)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
                if r_i == 0:
                    _add_opaque_top_strip(fig, ax, mlabel)
                if c_i == len(metrics) - 1:
                    _add_opaque_right_strip(fig, ax, scope_label)

        for c_i, (_, mlabel) in enumerate(metrics):
            _place_per_axis_ylabel_edge_gap(fig, [axes[0, c_i], axes[1, c_i]], mlabel)

        _place_row_xlabel_edge_gap(fig, list(axes[1, :]), "Frequency (Hz)")
        handles = [
            Line2D(
                [],
                [],
                color=MONTAGE_COLORS[m],
                linestyle="--" if m.endswith("_orig") else "-",
                linewidth=1.10,
                label=MONTAGE_LABELS[m],
            )
            for m in MONTAGE_ORDER
        ]
        _place_bottom_legend(
            fig, axes, handles, ncol=5, fontsize=7.0, anchor_text_substr="Frequency (Hz)"
        )
        return _save_pdf(fig, out_path)


def render_fig5_psi_directed(
    df_conn_pair: pd.DataFrame,
    df_bip_conn: pd.DataFrame,
    out_path: Path,
) -> Path:
    """1×4 directed PSI band stability and sign agreement for Supp. Fig. S16C."""
    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=1,
            ncols=4,
            boxsize_mm=(28.0, 23.0),
            panel_gap_mm=(14.0, 4.0),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)

        psi_pair = df_conn_pair[df_conn_pair["band"].isin(NATIVE_SIX_BANDS)]
        x_bands = np.arange(len(NATIVE_SIX_BANDS), dtype=float)
        band_tick_labels = [BAND_SHORT_LABELS[b] for b in NATIVE_SIX_BANDS]

        for c_i, (scope, title) in enumerate(
            (("cross_hemi", "Cross-Hemi |PSI|"), ("within_hemi", "Within-Hemi |PSI|"))
        ):
            ax = axes[0, c_i]
            _style_1d_axis(ax)
            sub_p = psi_pair[psi_pair["pair_scope"] == scope]
            for montage in MONTAGE_ORDER:
                m_df = sub_p[sub_p["montage_group"] == montage]
                if m_df.empty:
                    continue
                rec_band = m_df.groupby(["subject", "record", "band"])["psi_abs"].mean().reset_index()
                means = [float(rec_band.loc[rec_band["band"] == b, "psi_abs"].mean()) for b in NATIVE_SIX_BANDS]
                sems = [
                    float(rec_band.loc[rec_band["band"] == b, "psi_abs"].sem())
                    if (rec_band["band"] == b).sum() > 1
                    else 0.0
                    for b in NATIVE_SIX_BANDS
                ]
                ls = "--" if montage.endswith("_orig") else "-"
                ax.errorbar(
                    x_bands,
                    means,
                    yerr=sems,
                    color=MONTAGE_COLORS[montage],
                    linestyle=ls,
                    marker="o",
                    markersize=2.6,
                    markeredgecolor="#222222",
                    markeredgewidth=0.35,
                    linewidth=1.00,
                    capsize=1.6,
                    elinewidth=0.60,
                )
            ax.set_xlim(-0.45, len(NATIVE_SIX_BANDS) - 0.55)
            ax.set_xticks(x_bands)
            ax.set_xticklabels(band_tick_labels, rotation=30, ha="right", rotation_mode="anchor")
            ax.set_ylim(bottom=0.0)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            _add_opaque_top_strip(fig, ax, title)
            _place_per_axis_ylabel_edge_gap(fig, ax, "Mean |PSI|")

        psi_cmp = df_bip_conn[
            (df_bip_conn["metric"] == "psi")
            & (df_bip_conn["pair_scope"] == "within_hemi")
            & (df_bip_conn["comparison_type"].isin(COMP_ORDER))
            & (df_bip_conn["band"].isin(NATIVE_SIX_BANDS))
        ]
        for c_i, (col, ylabel, title, ylim) in enumerate(
            (
                ("mae", "PSI MAE", "Within-Hemi PSI MAE", None),
                ("sign_agreement_pct", "Sign match (%)", "Within-Hemi PSI sign", (0.0, 108.0)),
            ),
            start=2,
        ):
            ax = axes[0, c_i]
            _style_1d_axis(ax)
            for comp in COMP_ORDER:
                c_df = psi_cmp[psi_cmp["comparison_type"] == comp]
                if c_df.empty:
                    continue
                means = [float(c_df.loc[c_df["band"] == b, col].mean()) for b in NATIVE_SIX_BANDS]
                sems = [
                    float(c_df.loc[c_df["band"] == b, col].sem())
                    if (c_df["band"] == b).sum() > 1
                    else 0.0
                    for b in NATIVE_SIX_BANDS
                ]
                ax.errorbar(
                    x_bands,
                    means,
                    yerr=sems,
                    color=COMP_COLORS[comp],
                    marker="o",
                    markersize=2.6,
                    markeredgecolor="#222222",
                    markeredgewidth=0.35,
                    linewidth=1.00,
                    capsize=1.6,
                    elinewidth=0.60,
                )
            if col == "sign_agreement_pct":
                ax.axhline(50.0, color="#404040", linestyle=":", linewidth=0.60, alpha=0.60)
            ax.set_xlim(-0.45, len(NATIVE_SIX_BANDS) - 0.55)
            ax.set_xticks(x_bands)
            ax.set_xticklabels(band_tick_labels, rotation=30, ha="right", rotation_mode="anchor")
            if ylim is not None:
                ax.set_ylim(*ylim)
            else:
                ax.set_ylim(bottom=0.0)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            _add_opaque_top_strip(fig, ax, title)
            _place_per_axis_ylabel_edge_gap(fig, ax, ylabel)

        _place_row_xlabel_edge_gap(fig, list(axes[0, :]), "Frequency band")
        handles = [
            Line2D(
                [],
                [],
                color=MONTAGE_COLORS[m],
                linestyle="--" if m.endswith("_orig") else "-",
                linewidth=1.10,
                label=MONTAGE_LABELS[m],
            )
            for m in MONTAGE_ORDER
        ] + [
            Line2D(
                [],
                [],
                color=COMP_COLORS[c],
                marker="o",
                markersize=2.8,
                markeredgecolor="#222222",
                markeredgewidth=0.35,
                linewidth=1.00,
                label=COMP_LABELS[c].replace("\n", " "),
            )
            for c in COMP_ORDER
        ]
        _place_bottom_legend(
            fig, axes, handles, ncol=4, fontsize=7.0, anchor_text_substr="Frequency band"
        )
        return _save_pdf(fig, out_path)


def render_fig6_burst_stability(df_burst: pd.DataFrame, out_path: Path) -> Path:
    rec_burst = (
        df_burst[df_burst["band"].isin(["beta_low", "beta_high"])]
        .groupby(["subject", "vendor", "record", "montage_group", "band"])[
            ["burst_rate_per_min", "mean_duration_ms", "occupancy_pct"]
        ]
        .mean()
        .reset_index()
    )
    rec_burst["burst_rate_hz"] = rec_burst["burst_rate_per_min"] / 60.0

    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=3,
            boxsize_mm=(28.0, 23.0),
            panel_gap_mm=(16.5, 6.0),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)

        bands = (("beta_low", "low-β"), ("beta_high", "high-β"))
        cols = (
            ("burst_rate_hz", "Burst rate (Hz)", "Burst rate"),
            ("mean_duration_ms", "Mean duration (ms)", "Burst duration"),
            ("occupancy_pct", "Occupancy (%)", "Burst occupancy"),
        )
        for r_i, (band_key, band_label) in enumerate(bands):
            b_df = rec_burst[rec_burst["band"] == band_key]
            for c_i, (metric_col, _, col_title) in enumerate(cols):
                ax = axes[r_i, c_i]
                _draw_grouped_box_scatter(
                    ax,
                    b_df,
                    group_col="montage_group",
                    value_col=metric_col,
                    order=MONTAGE_ORDER,
                    labels=MONTAGE_LABELS,
                    colors=MONTAGE_COLORS,
                    zero_floor=False,
                    rotate_xticks=30,
                    show_xticklabels=(r_i == 1),
                )
                if r_i == 0:
                    _add_opaque_top_strip(fig, ax, col_title)
                if c_i == len(cols) - 1:
                    _add_opaque_right_strip(fig, ax, band_label)

        for c_i, (_, ylabel, _) in enumerate(cols):
            _place_per_axis_ylabel_edge_gap(fig, [axes[0, c_i], axes[1, c_i]], ylabel)

        handles = [
            Patch(facecolor=to_rgba(MONTAGE_COLORS[m], 0.30), edgecolor="#333333", linewidth=0.60, label=MONTAGE_LABELS[m])
            for m in MONTAGE_ORDER
        ] + [
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="#666666", markeredgecolor="#222222", markeredgewidth=0.35, markersize=3.0, label="SceneRay"),
            Line2D([], [], marker="s", linestyle="none", markerfacecolor="#666666", markeredgecolor="#222222", markeredgewidth=0.35, markersize=3.0, label="PINS4"),
        ]
        _place_bottom_legend(fig, axes, handles, ncol=4, fontsize=7.0)
        return _save_pdf(fig, out_path)


# ---------------------------------------------------------------------------
# Main Fig. 6B-C Compact 1:1 Homogeneous Panels (<= 186 mm wide)
# ---------------------------------------------------------------------------

def render_fig6_main_spectral_summary(
    df_qc: pd.DataFrame,
    df_bip_spec: pd.DataFrame,
    df_ranking: pd.DataFrame,
    out_path: Path,
) -> Path:
    """2×2 homogeneous boxplots for Main Fig. 6B–E (left 2×2): Case disadvantage & Far->Bip vs Direct."""
    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=2,
            boxsize_mm=(28.0, 22.0),
            panel_gap_mm=(15.0, 15.8),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)

        # Panel B (0, 0): BAD & ECG-SVD burden across all 5 montages
        ax_b = axes[0, 0]
        _draw_grouped_box_scatter(
            ax_b,
            df_qc,
            group_col="montage_group",
            value_col="bad_pct",
            order=MONTAGE_ORDER,
            labels=MONTAGE_LABELS,
            colors=MONTAGE_COLORS,
            ecg_col="ecg_svd_applied",
            y_limits=(-1.8, 46.5),
            rotate_xticks=30,
            point_size=3.6,
        )
        ax_b.set_yticks([0.0, 10.0, 20.0, 30.0, 40.0])
        for idx, montage in enumerate(MONTAGE_ORDER):
            m_sub = df_qc[df_qc["montage_group"] == montage]
            if not m_sub.empty:
                n_svd = int(m_sub["ecg_svd_applied"].astype(bool).sum())
                total = int(len(m_sub))
                ax_b.text(
                    idx,
                    40.8,
                    f"SVD\n{n_svd}/{total}",
                    fontsize=6.0,
                    ha="center",
                    va="center",
                    color="#111111",
                    fontfamily=FONT,
                )
        _add_opaque_top_strip(fig, ax_b, "BAD & ECG-SVD")
        _place_per_axis_ylabel_edge_gap(fig, ax_b, "BAD duration (%)")

        # Panel C (0, 1): 55-75 Hz floor shift (Direct retest / Far->Bip / Case->Bip vs Direct)
        ax_c = axes[0, 1]
        sub_cmp = df_bip_spec[df_bip_spec["comparison_type"].isin(COMP_ORDER)]
        _draw_grouped_box_scatter(
            ax_c,
            sub_cmp,
            group_col="comparison_type",
            value_col="raw_delta_hf_55_75_db",
            order=COMP_ORDER,
            labels=COMP_LABELS,
            colors=COMP_COLORS,
            point_size=3.6,
        )
        ax_c.axhline(0.0, color="#404040", linestyle=":", linewidth=0.60, alpha=0.60, zorder=0)
        ax_c.axhline(3.01, color="#E64B35", linestyle="--", linewidth=0.65, alpha=0.80, zorder=1)
        ax_c.text(-0.46, 3.35, "+3.01 dB", color="#E64B35", fontsize=6.0, ha="left", va="bottom", fontfamily=FONT)
        _add_opaque_top_strip(fig, ax_c, "55–75 Hz floor shift")
        _place_per_axis_ylabel_edge_gap(fig, ax_c, "Δ Floor (dB)")

        # Panel D (1, 0): SpecParam periodic beta shift
        ax_d = axes[1, 0]
        _draw_grouped_box_scatter(
            ax_d,
            sub_cmp,
            group_col="comparison_type",
            value_col="per_delta_beta_db",
            order=COMP_ORDER,
            labels=COMP_LABELS,
            colors=COMP_COLORS,
            point_size=3.6,
        )
        ax_d.axhline(0.0, color="#404040", linestyle=":", linewidth=0.60, alpha=0.60, zorder=0)
        _add_opaque_top_strip(fig, ax_d, "Periodic β shift")
        _place_per_axis_ylabel_edge_gap(fig, ax_d, "Δ Periodic β (dB)")

        # Panel E (1, 1): Beta contact ranking Spearman rho + Top-1 badges
        ax_e = axes[1, 1]
        rk_beta = df_ranking[
            (df_ranking["feature"] == "raw_beta_db")
            & (df_ranking["comparison_type"].isin(COMP_ORDER))
        ]
        _draw_grouped_box_scatter(
            ax_e,
            rk_beta,
            group_col="comparison_type",
            value_col="spearman_rho",
            order=COMP_ORDER,
            labels=COMP_LABELS,
            colors=COMP_COLORS,
            y_limits=(-0.12, 1.12),
            point_size=3.6,
        )
        ax_e.axhline(0.0, color="#404040", linestyle=":", linewidth=0.60, alpha=0.60, zorder=0)
        for idx, comp in enumerate(COMP_ORDER):
            c_sub = rk_beta[rk_beta["comparison_type"] == comp]
            if not c_sub.empty:
                matches = int(c_sub["top1_match"].sum())
                total = int(len(c_sub))
                ax_e.text(idx, 0.24, f"Top-1\n{matches}/{total}", fontsize=6.0, ha="center", va="center", color="#111111", fontfamily=FONT)
        _add_opaque_top_strip(fig, ax_e, "β contact ranking")
        _place_per_axis_ylabel_edge_gap(fig, ax_e, "Spearman ρ")

        handles = [
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="#666666", markeredgecolor="#222222", markeredgewidth=0.35, markersize=3.0, label="SceneRay (n = 3)"),
            Line2D([], [], marker="s", linestyle="none", markerfacecolor="#666666", markeredgecolor="#222222", markeredgewidth=0.35, markersize=3.0, label="PINS4 (n = 1)"),
            Line2D([], [], marker="^", linestyle="none", markerfacecolor="#666666", markeredgecolor="#222222", markeredgewidth=0.45, markersize=3.6, label="ECG SVD required"),
            Line2D([], [], color="#E64B35", linestyle="--", linewidth=0.80, label="2× noise (+3.01 dB)"),
        ]
        _place_bottom_legend(fig, axes, handles, ncol=2, fontsize=7.0)
        return _save_pdf(fig, out_path)


def render_fig6_main_connectivity_summary(
    df_conn_pair: pd.DataFrame, out_path: Path
) -> Path:
    """2×2 homogeneous boxplots for Main Fig. 6F (right 2×2): Coh / |ImCoh| × Cross / Within."""
    beta_df = df_conn_pair[df_conn_pair["band"] == "beta"]
    rec_scope = (
        beta_df.groupby(["subject", "vendor", "record", "montage_group", "pair_scope"])[
            ["coherence", "imcoh_abs"]
        ]
        .mean()
        .reset_index()
    )

    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=2,
            boxsize_mm=(27.5, 25.4),
            panel_gap_mm=(11.0, 5.5),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)

        scopes = (("cross_hemi", "Cross-Hemi"), ("within_hemi", "Within-Hemi"))
        metrics = (("coherence", "Coherence"), ("imcoh_abs", "|ImCoh|"))
        for r_i, (scope_key, scope_label) in enumerate(scopes):
            s_df = rec_scope[rec_scope["pair_scope"] == scope_key]
            for c_i, (metric_col, mlabel) in enumerate(metrics):
                ax = axes[r_i, c_i]
                _draw_grouped_box_scatter(
                    ax,
                    s_df,
                    group_col="montage_group",
                    value_col=metric_col,
                    order=MONTAGE_ORDER,
                    labels=MONTAGE_LABELS,
                    colors=MONTAGE_COLORS,
                    zero_floor=True,
                    rotate_xticks=30,
                    show_xticklabels=(r_i == 1),
                    point_size=3.6,
                )
                if r_i == 0:
                    _add_opaque_top_strip(fig, ax, mlabel)
                if c_i == len(metrics) - 1:
                    _add_opaque_right_strip(fig, ax, scope_label)

        _place_global_axis_labels_edge_gap(fig, axes, y_label="β connectivity")

        handles = [
            Patch(facecolor=to_rgba(MONTAGE_COLORS[m], 0.30), edgecolor="#333333", linewidth=0.60, label=MONTAGE_LABELS[m])
            for m in MONTAGE_ORDER
        ] + [
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="#666666", markeredgecolor="#222222", markeredgewidth=0.35, markersize=3.0, label="SceneRay"),
            Line2D([], [], marker="s", linestyle="none", markerfacecolor="#666666", markeredgecolor="#222222", markeredgewidth=0.35, markersize=3.0, label="PINS4"),
        ]
        _place_bottom_legend(fig, axes, handles, ncol=4, fontsize=7.0, columnspacing=0.65)
        return _save_pdf(fig, out_path)


def render_all(summary_dir: Path) -> list[Path]:
    tables_dir = summary_dir / "tables"
    figures_dir = summary_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_qc = pd.read_csv(tables_dir / "record_qc_summary.csv")
    df_spec = pd.read_csv(tables_dir / "channel_spectral_profiles.csv")
    df_curves = pd.read_csv(tables_dir / "channel_psd_curves.csv")
    df_bip_spec = pd.read_csv(tables_dir / "bipolar_spectral_agreement.csv")
    df_ranking = pd.read_csv(tables_dir / "channel_ranking_agreement.csv")
    df_conn_pair = pd.read_csv(tables_dir / "pair_connectivity_summary.csv")
    df_conn_spec = pd.read_csv(tables_dir / "pair_connectivity_spectra.csv")
    df_bip_conn = pd.read_csv(tables_dir / "bipolar_connectivity_agreement.csv")
    df_burst = pd.read_csv(tables_dir / "burst_summary.csv")

    return [
        render_fig1_preproc_burden_and_floor(
            df_qc, figures_dir / "fig1_preproc_burden_and_floor.pdf"
        ),
        render_fig2_spectral_profiles(
            df_spec, df_curves, figures_dir / "fig2_spectral_profiles_and_specparam.pdf"
        ),
        render_fig3_spectral_agreement(
            df_bip_spec, df_ranking, figures_dir / "fig3_spectral_agreement_and_ranking.pdf"
        ),
        render_fig3_spectral_floor_and_agreement(
            df_qc, df_bip_spec, figures_dir / "fig3_spectral_floor_and_agreement.pdf"
        ),
        render_fig4_connectivity_reference_and_zerolag(
            df_conn_pair, figures_dir / "fig4_connectivity_reference_and_zerolag.pdf"
        ),
        render_fig5_conn_spectra(
            df_conn_spec, figures_dir / "fig5_connectivity_spectra.pdf"
        ),
        render_fig5_psi_directed(
            df_conn_pair, df_bip_conn, figures_dir / "fig5_psi_directed.pdf"
        ),
        render_fig6_burst_stability(
            df_burst, figures_dir / "fig6_burst_stability.pdf"
        ),
        render_fig6_main_spectral_summary(
            df_qc,
            df_bip_spec,
            df_ranking,
            figures_dir / "fig6_reref_spectral_summary.pdf",
        ),
        render_fig6_main_connectivity_summary(
            df_conn_pair,
            figures_dir / "fig6_reref_connectivity_summary.pdf",
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render publication PDF figures for the multi-reference validation."
    )
    parser.add_argument(
        "--summary-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Benchmark archive directory containing tables/ and receiving figures/.",
    )
    args = parser.parse_args()
    paths = render_all(args.summary_dir)
    for path in paths:
        print(f"Rendered {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
