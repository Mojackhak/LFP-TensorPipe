"""Decoupled visualpaper rendering engine and CLI for Sync benchmark figures."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import pickle
from typing import Any

import matplotlib as mpl
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper.pd.validation.sync_config import (
    SyncVizConfig,
    atomic_write_csv,
    guard_planned_outputs,
    load_sync_viz_config,
)
from paper.pd.validation.sync_stats import CONTRACT_CHECK_ORDER
from paper.pd.viz import visualpaper as vp

_MODE_LABELS: dict[str, str] = {
    "lag_only": "Offset only",
    "lag_and_sfreq": "Offset + Drift",
}

_SERIES_LABEL_ALIASES: dict[str, str] = {
    "Lag only": "Offset only",
    "Lag + sfreq": "Offset + Drift",
}

_ESTIMATOR_LABELS: dict[str, str] = {
    "ols": "OLS",
    "median": "Median (Theil–Sen)",
    "reweighted_lts": "Reweighted-LTS",
}

_PATHWAY_LABELS: dict[str, str] = {
    "waveform_audio": "Waveform + Audio",
    "annotations_csv": "Annotations + CSV",
}

_CHECK_LABELS: dict[str, str] = {
    "pos_lag_trim": "Pos trim",
    "neg_lag_pad_bad": "Neg pad+BAD",
    "first_samp_meas_date": "first_samp",
    "subsample_quantization": "Sub-sample",
    "immutability_lowpass": "Immut.+LP",
    "marker_seed_filter": "Seed filter",
}


def _format_sfreq_label(value: float) -> str:
    return f"{float(value):g} Hz"


def _common_series_kwargs(
    config: SyncVizConfig, *, boxsize_override: Sequence[float] | None = None
) -> dict[str, Any]:
    style = config.style
    geom = style["geometry_mm"]
    strips = style["strips"]
    font = style["font"]
    lw = style["line_width_pt"]
    axes = style["axes"]
    legend = style["legend"]
    boxsize = (
        (float(boxsize_override[0]), float(boxsize_override[1]))
        if boxsize_override is not None
        else config.boxsize_mm
    )
    return {
        "value_col": "Value",
        "font_family": font["family"],
        "line_width": lw["mean"],
        "grid": axes["grid"],
        "show_top_right_axes": axes["show_top_right_spines"],
        "hline_color": "#404040",
        "hline_style": ":",
        "hline_width": lw["reference"],
        "hline_alpha": 0.65,
        "vline_color": "#404040",
        "vline_style": ":",
        "vline_width": lw["reference"],
        "vline_alpha": 0.65,
        "label_fontsize": font["strip_pt"],
        "label_top_bg_color": strips["top_background"],
        "label_right_bg_color": strips["right_background"],
        "label_text_color": strips["text_color"],
        "label_fontweight": strips["font_weight"],
        "strip_top_height_mm": geom["strip_top_height"],
        "strip_right_width_mm": geom["strip_right_width"],
        "strip_pad_mm": geom["strip_pad"],
        "x_label_offset_mm": geom["x_label_offset"],
        "y_label_offset_mm": geom["y_label_offset"],
        "title_fontsize": font["axis_pt"],
        "axis_label_fontsize": font["axis_pt"],
        "tick_label_fontsize": font["tick_pt"],
        "legend_loc": legend["location"] if legend["show"] else "none",
        "legend_framealpha": legend["frame_alpha"],
        "legend_fontsize": font["legend_pt"],
        "boxsize": boxsize,
        "panel_gap": config.panel_gap_mm,
        "transparent": style["transparent"],
        "dpi": style["dpi"],
    }


def _style_data_axes_spines(
    fig: plt.Figure, *, n_data_axes: int, spine_width: float, legend_frame: bool
) -> None:
    for ax in fig.axes[:n_data_axes]:
        for spine in ax.spines.values():
            spine.set_linewidth(spine_width)
        ax.tick_params(width=spine_width)
    if fig.legends:
        legend = fig.legends[0]
        legend.set_frame_on(legend_frame)
        if legend_frame:
            frame = legend.get_frame()
            frame.set_linewidth(spine_width)
            frame.set_edgecolor("#CCCCCC")


def _load_manifest_artifacts(config: SyncVizConfig) -> dict[str, Path]:
    if not config.outputs_manifest.exists():
        raise FileNotFoundError(
            f"Compute outputs manifest not found: {config.outputs_manifest}"
        )
    manifest = pd.read_csv(config.outputs_manifest)
    required = {"ArtifactKey", "Path", "Status"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(
            f"Outputs manifest missing required columns {sorted(missing)}: {config.outputs_manifest}"
        )
    artifacts: dict[str, Path] = {}
    for _, row in manifest.iterrows():
        if str(row["Status"]) != "ok":
            continue
        raw_path = Path(str(row["Path"]))
        resolved = raw_path if raw_path.is_absolute() else (config.benchmark_root / raw_path)
        artifacts[str(row["ArtifactKey"])] = resolved
    return artifacts


def _add_contour_labels(
    ax: plt.Axes,
    cs: Any,
    *,
    active_levels: Sequence[float],
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    color: str,
    fontsize: float,
) -> None:
    """Place crisp non-overlapping contour labels for each active level."""
    x0, x1 = x_limits
    y0, y1 = y_limits
    dx_span = max(x1 - x0, 1e-12)
    dy_span = max(y1 - y0, 1e-12)

    placed_uv: list[tuple[float, float]] = []
    inline_pts: list[tuple[float, float]] = []
    edge_labels: list[tuple[float, float, float, bool, bool]] = []
    # Process highest levels first so interior contours claim central positions
    # and tighter low-error contours stagger cleanly along open segments.
    level_items = list(zip(active_levels, cs.allsegs))
    for lv, segs in reversed(level_items):
        if not segs:
            continue
        verts = max(segs, key=len)
        if len(verts) < 2:
            continue
        u = (verts[:, 0] - x0) / dx_span
        v = (verts[:, 1] - y0) / dy_span

        du = np.gradient(u)
        dv = np.gradient(v)
        norm = np.hypot(du, dv)
        norm = np.where(norm > 1e-12, norm, 1.0)
        tu = np.abs(du / norm)
        tv = np.abs(dv / norm)

        # Approximate rotated label half-extents in normalized panel coordinates.
        hx = 0.09 * tu + 0.035 * tv
        hy = 0.09 * tv + 0.035 * tu
        edge_margin = np.minimum.reduce(
            [u - hx, 1.0 - u - hx, v - hy, 1.0 - v - hy]
        )

        # Detect tight low-error contours that hug the bottom or left axis spine
        # and anchor them near their widest corridor below/left of the next contour.
        max_v = float(np.max(v))
        max_u = float(np.max(u))
        hugs_bottom = max_v < 0.12
        hugs_left = max_u < 0.12

        if hugs_bottom:
            idx = int(np.argmin(np.abs(u - 0.055)))
            bx, by = float(verts[idx, 0]), float(verts[idx, 1])
            placed_uv.append((float(u[idx]), float(v[idx])))
            edge_labels.append((float(lv), bx, by, True, False))
            continue
        if hugs_left:
            idx = int(np.argmin(np.abs(v - 0.055)))
            bx, by = float(verts[idx, 0]), float(verts[idx, 1])
            placed_uv.append((float(u[idx]), float(v[idx])))
            edge_labels.append((float(lv), bx, by, False, True))
            continue

        score = edge_margin.copy()
        if placed_uv:
            dists = np.min(
                np.stack(
                    [np.hypot(u - pu, v - pv) for pu, pv in placed_uv],
                    axis=0,
                ),
                axis=0,
            )
            score = score + np.where(
                dists >= 0.22, 0.20 * np.minimum(dists, 0.45), dists - 1.5
            )

        best_idx = int(np.argmax(score))
        bu, bv = float(u[best_idx]), float(v[best_idx])
        bx, by = float(verts[best_idx, 0]), float(verts[best_idx, 1])
        placed_uv.append((bu, bv))
        inline_pts.append((bx, by))

    if inline_pts:
        ax.clabel(
            cs,
            levels=list(active_levels),
            inline=True,
            inline_spacing=1.5,
            fmt=lambda val: f"{val:g} ms",
            fontsize=fontsize,
            colors=color,
            manual=inline_pts,
        )

    for lv, bx, by, near_bottom, near_left in edge_labels:
        if near_bottom:
            ax.text(
                bx,
                by + 0.004 * dy_span,
                f"{lv:g} ms",
                color=color,
                fontsize=max(4.0, fontsize - 0.4),
                ha="left",
                va="bottom",
                rotation=0.0,
                zorder=4,
            )
        elif near_left:
            ax.text(
                bx + 0.004 * dx_span,
                by,
                f"{lv:g} ms",
                color=color,
                fontsize=max(4.0, fontsize - 0.4),
                ha="left",
                va="bottom",
                rotation=90.0,
                zorder=4,
            )


def _render_smooth_heatmap_grid(
    *,
    grid_df: pd.DataFrame,
    panel_col: str,
    facet_col: str,
    panel_levels: list[str],
    facet_levels: list[str],
    x_col: str,
    y_col: str,
    x_label: str,
    y_label: str,
    fig_spec: Mapping[str, Any],
    config: SyncVizConfig,
) -> tuple[plt.Figure, int, int]:
    """Shared smooth 100x100 viridis log-scale heatmap renderer via visualpaper."""
    hm = config.style["heatmap"]
    geom = config.style["geometry_mm"]
    strips = config.style["strips"]
    font = config.style["font"]
    lw = config.style["line_width_pt"]

    eps = float(hm["log_eps_ms"])
    ticks_ms = [float(v) for v in hm["colorbar_ticks_ms"]]
    contour_levels_ms = [float(v) for v in hm["contour_levels_ms"]]
    boxsize_override = fig_spec.get("boxsize")
    boxsize = (
        (float(boxsize_override[0]), float(boxsize_override[1]))
        if boxsize_override is not None
        else config.boxsize_mm
    )

    nested_rows: list[dict[str, Any]] = []
    raw_mats: dict[tuple[str, str], pd.DataFrame] = {}
    all_log_vals: list[np.ndarray] = []

    for f_lv in facet_levels:
        for p_lv in panel_levels:
            sub = grid_df[(grid_df[facet_col] == f_lv) & (grid_df[panel_col] == p_lv)]
            if sub.empty:
                continue
            piv_ms = sub.pivot(
                index=y_col, columns=x_col, values="MaxAlignErrMs_Median"
            ).sort_index(axis=0).sort_index(axis=1)
            raw_mats[(f_lv, p_lv)] = piv_ms
            piv_log = np.log10(np.maximum(piv_ms.to_numpy(dtype=float), 0.0) + eps)
            all_log_vals.append(piv_log.ravel())
            nested_rows.append(
                {
                    panel_col: p_lv,
                    facet_col: f_lv,
                    "Value": pd.DataFrame(
                        piv_log, index=piv_ms.index, columns=piv_ms.columns
                    ),
                }
            )

    if not nested_rows:
        raise ValueError(f"No heatmap grid data available for figure {fig_spec['id']!r}.")

    nested_df = pd.DataFrame(nested_rows)
    flat_log = np.concatenate(all_log_vals)
    vmin = min(float(np.nanmin(flat_log)), math.log10(min(ticks_ms) + eps))
    vmax = max(float(np.nanmax(flat_log)), math.log10(max(ticks_ms) + eps))

    x_vals = sorted(grid_df[x_col].astype(float).unique().tolist())
    y_vals = sorted(grid_df[y_col].astype(float).unique().tolist())

    fig = vp.plot_triple_interaction_df(
        df=nested_df,
        panel_var=panel_col,
        facet_var=facet_col,
        panel_levels=panel_levels,
        facet_levels=facet_levels,
        value_col="Value",
        mode="mean",
        x_label=x_label,
        y_label=y_label,
        x_limits=(float(x_vals[0]), float(x_vals[-1])),
        y_limits=(float(y_vals[0]), float(y_vals[-1])),
        x_log=False,
        y_log=False,
        font_family=hm.get("font_family", font["family"]),
        cmap=hm["cmap"],
        vmin=vmin,
        vmax=vmax,
        vmode="manual",
        dpi=config.style["dpi"],
        grid=False,
        boxsize=boxsize,
        panel_gap=config.panel_gap_mm,
        x_label_offset_mm=geom["x_label_offset"],
        y_label_offset_mm=geom["y_label_offset"] + 2.0,
        cbar_label_offset_mm=hm["cbar_label_offset_mm"],
        label_fontsize=font["strip_pt"],
        label_top_bg_color=hm.get("top_strip_background", strips["top_background"]),
        label_right_bg_color=hm.get("right_strip_background", strips["right_background"]),
        label_text_color=strips["text_color"],
        label_fontweight=strips["font_weight"],
        strip_top_height_mm=geom["strip_top_height"],
        strip_right_width_mm=geom["strip_right_width"],
        strip_pad_mm=geom["strip_pad"],
        title_fontsize=font["axis_pt"],
        axis_label_fontsize=font["axis_pt"],
        tick_label_fontsize=font["tick_pt"],
        colorbar_label="Median max alignment error (ms)",
        colorbar_width_mm=hm["colorbar_width_mm"],
        colorbar_pad_mm=hm["colorbar_pad_mm"],
        transparent=config.style["transparent"],
    )

    nrows = len(facet_levels)
    ncols = len(panel_levels)
    n_data_axes = nrows * ncols
    x_lim = (float(x_vals[0]), float(x_vals[-1]))
    y_lim = (float(y_vals[0]), float(y_vals[-1]))
    contour_label_pt = max(4.5, float(font["annot_pt"]) - 0.8)
    for i, f_lv in enumerate(facet_levels):
        for j, p_lv in enumerate(panel_levels):
            ax = fig.axes[i * ncols + j]
            # Rasterize only the pcolormesh QuadMesh at 600 DPI to prevent
            # PDF vector anti-aliasing hairline seams while keeping axes/text vector.
            for coll in ax.collections:
                coll.set_rasterized(True)
            for spine in ax.spines.values():
                spine.set_linewidth(lw["default"])
            ax.tick_params(width=lw["default"])
            mat = raw_mats.get((f_lv, p_lv))
            if mat is not None and contour_levels_ms:
                z_ms = mat.to_numpy(dtype=float)
                z_min, z_max = float(np.nanmin(z_ms)), float(np.nanmax(z_ms))
                active_levels = [lv for lv in contour_levels_ms if z_min < lv < z_max]
                if active_levels:
                    cs = ax.contour(
                        mat.columns.to_numpy(dtype=float),
                        mat.index.to_numpy(dtype=float),
                        z_ms,
                        levels=active_levels,
                        colors=hm["contour_color"],
                        linewidths=hm["contour_linewidth_pt"],
                        alpha=0.85,
                        zorder=3,
                    )
                    _add_contour_labels(
                        ax,
                        cs,
                        active_levels=active_levels,
                        x_limits=x_lim,
                        y_limits=y_lim,
                        color=hm["contour_color"],
                        fontsize=contour_label_pt,
                    )

    # Set clean true-ms colorbar ticks on the global colorbar axis (last axis in figure).
    cbar_ax = fig.axes[-1]
    for coll in cbar_ax.collections:
        coll.set_rasterized(True)
    visible_ticks_ms = [
        v for v in ticks_ms if vmin - 1e-6 <= math.log10(v + eps) <= vmax + 1e-6
    ]
    if visible_ticks_ms:
        cbar_ax.set_yticks([math.log10(v + eps) for v in visible_ticks_ms])
        cbar_ax.set_yticklabels([f"{v:g}" for v in visible_ticks_ms])
    for spine in cbar_ax.spines.values():
        spine.set_linewidth(lw["default"])
    cbar_ax.tick_params(width=lw["default"])

    return fig, n_data_axes, len(grid_df)


def render_drift_heatmap(
    s2_grid_df: pd.DataFrame,
    fig_spec: Mapping[str, Any],
    config: SyncVizConfig,
) -> tuple[plt.Figure, int, int]:
    """Render paper S2 2x4 smooth 100x100 heatmap (x = Drift ppm, y = Duration s)."""
    df = s2_grid_df.copy()
    df["ModeLabel"] = df["Mode"].map(lambda m: _MODE_LABELS.get(str(m), str(m)))
    mode_levels = [
        lbl for lbl in ("Offset only", "Offset + Drift") if lbl in set(df["ModeLabel"])
    ]
    scenario_levels = list(pd.unique(df["Scenario"].astype(str)))
    return _render_smooth_heatmap_grid(
        grid_df=df,
        panel_col="Scenario",
        facet_col="ModeLabel",
        panel_levels=scenario_levels,
        facet_levels=mode_levels,
        x_col="DriftPpm",
        y_col="DurationS",
        x_label="Clock drift (ppm)",
        y_label="Recording duration (s)",
        fig_spec=fig_spec,
        config=config,
    )


def render_estimator_comparison_heatmap(
    t1_grid_df: pd.DataFrame,
    fig_spec: Mapping[str, Any],
    config: SyncVizConfig,
) -> tuple[plt.Figure, int, int]:
    """Render tutorial-only 3x2 smooth 100x100 heatmap (x = Duration s, y = Drift ppm)."""
    df = t1_grid_df.copy()
    df["ModeLabel"] = df["Mode"].map(lambda m: _MODE_LABELS.get(str(m), str(m)))
    df["EstimatorLabel"] = df["Estimator"].map(
        lambda e: _ESTIMATOR_LABELS.get(str(e), str(e))
    )
    est_levels = [
        lbl
        for lbl in ("OLS", "Median (Theil–Sen)", "Reweighted-LTS")
        if lbl in set(df["EstimatorLabel"])
    ]
    mode_levels = [
        lbl for lbl in ("Offset only", "Offset + Drift") if lbl in set(df["ModeLabel"])
    ]
    return _render_smooth_heatmap_grid(
        grid_df=df,
        panel_col="EstimatorLabel",
        facet_col="ModeLabel",
        panel_levels=est_levels,
        facet_levels=mode_levels,
        x_col="DurationS",
        y_col="DriftPpm",
        x_label="Recording duration (s)",
        y_label="Clock drift (ppm)",
        fig_spec=fig_spec,
        config=config,
    )


def render_e2e_traces(
    traces_df: pd.DataFrame,
    fig_spec: Mapping[str, Any],
    config: SyncVizConfig,
) -> tuple[plt.Figure, int, int]:
    """Render S1 representative head-boundary, late-transient, and beta-PSD traces."""
    if traces_df.empty:
        raise ValueError("S1 representative traces table is empty.")

    df = traces_df.copy()
    df["Series"] = df["Series"].astype(str).map(
        lambda s: _SERIES_LABEL_ALIASES.get(s, s)
    )
    lag_levels = list(pd.unique(df["LagCase"].astype(str)))
    view_levels = list(pd.unique(df["SignalView"].astype(str)))
    preferred_series = ("Ground truth", "Unsynced", "Offset only", "Offset + Drift")
    present_series = set(df["Series"].astype(str))
    series_levels = [s for s in preferred_series if s in present_series]

    palette = config.style["palette"]
    line_palette = {
        "Ground truth": "#222222",
        "Unsynced": "#8C8C8C",
        "Offset only": palette[0],
        "Offset + Drift": palette[1],
    }

    shadow_color = config.style["bad_padding_shadow"]
    v_shadows: dict[tuple[str, str], dict[tuple[float, float], str]] = {}
    for _, row in df.iterrows():
        spans = row.get("BadPaddingSpans")
        if spans:
            key = (str(row["SignalView"]), str(row["LagCase"]))
            v_shadows[key] = {(float(s), float(e)): shadow_color for s, e in spans}

    v_lines: dict[str, list[float]] = {}
    for view in view_levels:
        if view.startswith("Late transient") or view.startswith("Beta PSD"):
            sub = df[
                (df["SignalView"] == view)
                & (df["Series"] == "Ground truth")
            ]
            if not sub.empty:
                s0 = sub["Value"].iloc[0]
                v_lines[view] = [float(s0.index[int(np.argmax(s0.to_numpy()))])]

    kwargs = _common_series_kwargs(config, boxsize_override=fig_spec.get("boxsize"))
    kwargs.update(
        {
            "x_label": "Time (s) / Frequency (Hz)",
            "y_label": "LFP (µV) / PSD (dB)",
            "line_palette": line_palette,
            "show_ribbon": False,
            "vertical_shadows": v_shadows or None,
            "vertical_lines": v_lines or None,
            "sharex": False,
            "sharey": "row",
            "n_grid": None,
            "panel_gap": (
                max(config.panel_gap_mm[0], 6.0),
                max(config.panel_gap_mm[1], 6.0),
            ),
        }
    )

    fig = vp.plot_triple_interaction_series(
        df=df,
        x_var="Series",
        panel_var="LagCase",
        facet_var="SignalView",
        x_levels=series_levels,
        panel_levels=lag_levels,
        facet_levels=view_levels,
        **kwargs,
    )
    n_panels = len(lag_levels) * len(view_levels)
    _style_data_axes_spines(
        fig,
        n_data_axes=n_panels,
        spine_width=config.style["line_width_pt"]["default"],
        legend_frame=config.style["legend"]["frame"],
    )
    return fig, n_panels, len(df)


def _compact_contract_cell_text(row: pd.Series) -> str:
    if str(row["Status"]) != "Pass":
        return "FAIL"
    check = str(row["Check"])
    if check == "marker_seed_filter":
        return "2/2"
    val = float(row["MaxResidual"])
    if check == "subsample_quantization":
        return f"{val:.1f}"
    if val == 0.0:
        return "0"
    if val < 1e-6:
        return "<1µ"
    return f"{val:.0e}"


def render_contract_matrix(
    contract_df: pd.DataFrame,
    fig_spec: Mapping[str, Any],
    config: SyncVizConfig,
) -> tuple[plt.Figure, int, int]:
    """Render S3 deterministic Pass/Fail contract matrix via visualpaper."""
    if contract_df.empty:
        raise ValueError("S3 contract table is empty.")

    df = contract_df.copy()
    sfreq_vals = sorted(df["NominalSfreqHz"].astype(float).unique().tolist())
    sfreq_levels = [_format_sfreq_label(v) for v in sfreq_vals]
    df["NominalSfreq"] = df["NominalSfreqHz"].map(_format_sfreq_label)
    df["PathwayLabel"] = df["Pathway"].map(
        lambda p: _PATHWAY_LABELS.get(str(p), str(p))
    )
    df["CheckLabel"] = df["Check"].map(lambda c: _CHECK_LABELS.get(str(c), str(c)))
    df["StatusCode"] = df["Status"].map(lambda s: 1.0 if str(s) == "Pass" else 0.0)
    df["CompactAnnot"] = df.apply(_compact_contract_cell_text, axis=1)

    check_levels = [
        _CHECK_LABELS[c] for c in CONTRACT_CHECK_ORDER if c in set(df["Check"])
    ]
    pathway_levels = [
        lbl
        for lbl in ("Waveform + Audio", "Annotations + CSV")
        if lbl in set(df["PathwayLabel"])
    ]
    y_levels = [s for s in ("Positive", "Negative") if s in set(df["LagSign"])]

    status_palette = config.style["status_palette"]
    cmap = ListedColormap([status_palette["Fail"], status_palette["Pass"]])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], ncolors=2)
    legend_items = [
        ("Pass", status_palette["Pass"]),
        ("Fail", status_palette["Fail"]),
    ]

    geom = config.style["geometry_mm"]
    strips = config.style["strips"]
    font = config.style["font"]
    boxsize_override = fig_spec.get("boxsize")
    boxsize = (
        (float(boxsize_override[0]), float(boxsize_override[1]))
        if boxsize_override is not None
        else config.boxsize_mm
    )

    fig = vp.plot_faceted_matrix_grid(
        df=df,
        x_var="CheckLabel",
        y_var="LagSign",
        value_col="StatusCode",
        annot_col="CompactAnnot",
        panel_var="NominalSfreq",
        facet_var="PathwayLabel",
        x_levels=check_levels,
        y_levels=y_levels,
        panel_levels=sfreq_levels,
        facet_levels=pathway_levels,
        x_label="Contract check",
        y_label="Lag direction",
        xtick_rotation=35.0,
        font_family=font["family"],
        cmap=cmap,
        norm=norm,
        annot_fontsize=font["annot_pt"],
        annot_color="white",
        annot_fontweight="bold",
        label_fontsize=font["strip_pt"],
        label_top_bg_color=strips["top_background"],
        label_right_bg_color=strips["right_background"],
        label_text_color=strips["text_color"],
        label_fontweight=strips["font_weight"],
        strip_top_height_mm=geom["strip_top_height"],
        strip_right_width_mm=geom["strip_right_width"],
        strip_pad_mm=geom["strip_pad"],
        title_fontsize=font["axis_pt"],
        axis_label_fontsize=font["axis_pt"],
        tick_label_fontsize=font["tick_pt"],
        legend_items=legend_items,
        legend_loc=config.style["legend"]["location"]
        if config.style["legend"]["show"]
        else "none",
        legend_fontsize=font["legend_pt"],
        boxsize=boxsize,
        panel_gap=config.panel_gap_mm,
        x_label_offset_mm=geom["x_label_offset"] + 8.0,
        y_label_offset_mm=geom["y_label_offset"] + 4.0,
        dpi=config.style["dpi"],
        transparent=config.style["transparent"],
    )
    return fig, len(sfreq_levels) * len(pathway_levels), len(df)


def _select_figures(config: SyncVizConfig, scope: str) -> list[dict[str, Any]]:
    if scope == "all":
        return list(config.figures)
    selected = [
        spec for spec in config.figures if str(spec.get("scope", "paper")) == scope
    ]
    if not selected:
        raise ValueError(f"No configured figures match scope={scope!r}.")
    return selected


def run_sync_viz(
    config: SyncVizConfig,
    *,
    scope: str = "all",
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Validate inputs and render configured Sync benchmark figures."""
    selected_figures = _select_figures(config, scope)
    artifacts = _load_manifest_artifacts(config)
    required_by_kind = {
        "drift_heatmap": "s2_heatmap_grid",
        "e2e_traces": "e2e_traces",
        "contract_matrix": "contracts",
        "estimator_comparison_heatmap": "t1_estimator_heatmap_grid",
    }
    needed_keys = sorted(
        {required_by_kind[str(spec["kind"])] for spec in selected_figures}
    )
    missing_artifacts = [
        key for key in needed_keys if key not in artifacts or not artifacts[key].exists()
    ]
    if missing_artifacts:
        raise FileNotFoundError(
            f"Missing required benchmark artifacts in manifest: {missing_artifacts}"
        )

    planned_paths: list[Path] = []
    for fig_spec in selected_figures:
        planned_paths.extend(config.figure_output_paths(str(fig_spec["id"])))
    planned_paths.extend([config.figures_manifest_path, config.coverage_manifest_path])

    summary: dict[str, Any] = {
        "visualization_id": config.visualization_id,
        "scope": scope,
        "outputs_manifest": str(config.outputs_manifest),
        "boxsize_mm": list(config.boxsize_mm),
        "planned_figures": [str(spec["id"]) for spec in selected_figures],
        "planned_outputs": [str(path) for path in planned_paths],
        "writes": 0,
    }
    if dry_run:
        return summary

    guard_planned_outputs(planned_paths, overwrite=overwrite)
    config.output_root.mkdir(parents=True, exist_ok=True)
    config.manifest_root.mkdir(parents=True, exist_ok=True)

    loaded_tables: dict[str, pd.DataFrame] = {}
    for key in needed_keys:
        art_path = artifacts[key]
        if art_path.suffix == ".pkl":
            with art_path.open("rb") as handle:
                loaded_tables[key] = pickle.load(handle)
        else:
            loaded_tables[key] = pd.read_csv(art_path)

    figure_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    written_files = 0
    dpi = int(config.style["dpi"])

    for fig_spec in selected_figures:
        fig_id = str(fig_spec["id"])
        fig_kind = str(fig_spec["kind"])
        if fig_kind == "drift_heatmap":
            fig, n_panels, rows_used = render_drift_heatmap(
                loaded_tables["s2_heatmap_grid"], fig_spec, config
            )
        elif fig_kind == "estimator_comparison_heatmap":
            fig, n_panels, rows_used = render_estimator_comparison_heatmap(
                loaded_tables["t1_estimator_heatmap_grid"], fig_spec, config
            )
        elif fig_kind == "e2e_traces":
            fig, n_panels, rows_used = render_e2e_traces(
                loaded_tables["e2e_traces"], fig_spec, config
            )
        elif fig_kind == "contract_matrix":
            fig, n_panels, rows_used = render_contract_matrix(
                loaded_tables["contracts"], fig_spec, config
            )
        else:
            raise ValueError(f"Unsupported figure kind: {fig_kind!r}")

        out_paths = config.figure_output_paths(fig_id)
        try:
            for out_path in out_paths:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                # Do not pass transparent=True to savefig: visualpaper already sets
                # figure/data-axes transparency while keeping top/right strips opaque.
                fig.savefig(
                    out_path,
                    format=out_path.suffix.lstrip("."),
                    dpi=dpi,
                    bbox_inches="tight",
                )
                written_files += 1
                figure_rows.append(
                    {
                        "VisualizationID": config.visualization_id,
                        "FigureID": fig_id,
                        "Scope": str(fig_spec.get("scope", "paper")),
                        "Kind": fig_kind,
                        "Format": out_path.suffix.lstrip("."),
                        "Path": str(out_path),
                        "Status": "ok",
                    }
                )
        finally:
            plt.close(fig)

        boxsize_override = fig_spec.get("boxsize")
        used_box = (
            f"{float(boxsize_override[0]):g}x{float(boxsize_override[1]):g}"
            if boxsize_override is not None
            else f"{config.boxsize_mm[0]:g}x{config.boxsize_mm[1]:g}"
        )
        coverage_rows.append(
            {
                "VisualizationID": config.visualization_id,
                "FigureID": fig_id,
                "Scope": str(fig_spec.get("scope", "paper")),
                "Kind": fig_kind,
                "PanelCount": n_panels,
                "RowsUsed": rows_used,
                "BoxsizeMm": used_box,
            }
        )

    atomic_write_csv(pd.DataFrame(figure_rows), config.figures_manifest_path)
    atomic_write_csv(pd.DataFrame(coverage_rows), config.coverage_manifest_path)
    summary["writes"] = written_files + 2
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render configured Sync benchmark figures using visualpaper."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--scope", choices=("all", "paper", "tutorial"), default="all"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    mpl.use("Agg")
    args = build_parser().parse_args(argv)
    config = load_sync_viz_config(args.config)
    result = run_sync_viz(
        config,
        scope=args.scope,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
