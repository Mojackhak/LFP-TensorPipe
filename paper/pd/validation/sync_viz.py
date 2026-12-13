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
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper.pd.validation.sync_config import (
    SyncVizConfig,
    atomic_write_csv,
    guard_planned_outputs,
    DEFAULT_ROOT,
    sync_viz_config,
)
from paper.pd.validation.sync_stats import CONTRACT_CHECK_ORDER
from paper.pd.viz import defaults as pub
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
                fontsize=max(6.0, fontsize),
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
                fontsize=max(6.0, fontsize),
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
    contour_label_pt = max(6.0, float(font["annot_pt"]))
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
    """Render the S2 drift grid for Figure S9A with drift in ppm and duration in s."""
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


def render_sync_drift_panel(sync_root: Path) -> Path:
    """Render Figure S9A from S2 alone, leaving other figures and manifests untouched."""
    config = sync_viz_config(sync_root)
    spec = next(s for s in config.figures if s["id"] == "drift_heatmap_main")
    grid = pd.read_csv(_load_manifest_artifacts(config)["s2_heatmap_grid"])
    fig, _, _ = render_drift_heatmap(grid, spec, config)
    (path,) = config.figure_output_paths(spec["id"])
    return pub.save_pdf(fig, path, pad_inches=0.1, dpi=config.style["dpi"])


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
    requested_views = fig_spec.get("signal_views")
    if requested_views is not None:
        view_levels = [str(v) for v in requested_views]
        df = df[df["SignalView"].astype(str).isin(view_levels)].copy()
        if df.empty:
            raise ValueError(f"No S1 trace rows match signal_views={view_levels!r}.")
    else:
        view_levels = list(pd.unique(df["SignalView"].astype(str)))
    df["Series"] = df["Series"].astype(str).map(
        lambda s: _SERIES_LABEL_ALIASES.get(s, s)
    )
    lag_levels = list(pd.unique(df["LagCase"].astype(str)))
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

    x_label = str(fig_spec.get("x_label", "Time (s) / Frequency (Hz)"))
    y_label = str(fig_spec.get("y_label", "LFP (µV) / PSD (dB)"))
    requested_legend_loc = fig_spec.get("legend_loc")
    use_pub_bottom_legend = requested_legend_loc == "outside_bottom"

    kwargs = _common_series_kwargs(config, boxsize_override=fig_spec.get("boxsize"))
    kwargs.update(
        {
            "x_label": x_label,
            "y_label": y_label,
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
    if use_pub_bottom_legend:
        kwargs["legend_loc"] = "none"
    elif requested_legend_loc is not None:
        kwargs["legend_loc"] = str(requested_legend_loc)
    if "legend_ncol" in fig_spec and not use_pub_bottom_legend:
        kwargs["legend_ncol"] = int(fig_spec["legend_ncol"])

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
    if use_pub_bottom_legend and config.style["legend"]["show"]:
        data_axes = np.asarray(fig.axes[:n_panels], dtype=object).reshape(
            len(view_levels), len(lag_levels)
        )
        handles = [
            Line2D(
                [],
                [],
                color=line_palette[s],
                linewidth=config.style["line_width_pt"]["mean"],
                label=s,
            )
            for s in series_levels
        ]
        pub.place_bottom_legend(
            fig,
            data_axes,
            handles,
            ncol=int(fig_spec.get("legend_ncol", 2)),
            fontsize=config.style["font"]["legend_pt"],
            anchor_text_substr=x_label,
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


def _fit_dual_beta_peaks_hz(
    sig_2d: np.ndarray, sfreq_hz: float, nperseg: int
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Fit 1/f + dual-beta (16/25 Hz) Gaussian peak centers from a fixed-window Welch PSD."""
    from scipy.optimize import curve_fit
    from scipy.signal import welch

    nfft = 1 << int(math.ceil(math.log2(max(nperseg * 8, 16384))))
    freqs, pxx = welch(sig_2d, fs=float(sfreq_hz), nperseg=nperseg, nfft=nfft, axis=-1)
    psd_mean = np.mean(pxx, axis=0)
    mask = (freqs >= 4.0) & (freqs <= 45.0)
    fm = freqs[mask]
    pm = np.log10(np.maximum(psd_mean[mask], 1e-30))

    def _model(
        fr: np.ndarray,
        a: float,
        b: float,
        c1: float,
        w1: float,
        h1: float,
        c2: float,
        w2: float,
        h2: float,
    ) -> np.ndarray:
        return (
            a
            - b * np.log10(fr)
            + h1 * np.exp(-0.5 * ((fr - c1) / w1) ** 2)
            + h2 * np.exp(-0.5 * ((fr - c2) / w2) ** 2)
        )

    p0 = [float(np.median(pm)) + 1.5, 1.5, 16.0, 2.0, 0.8, 25.0, 2.5, 0.6]
    popt, _ = curve_fit(_model, fm, pm, p0=p0, maxfev=10000)
    return float(popt[2]), float(popt[5]), freqs, psd_mean


def render_dual_beta_sync_panels(sync_root: Path) -> dict[str, Any]:
    """Evaluate Base-LFP dual-beta (16/25 Hz) peak recovery across all 168 S1 sync runs.

    Exports ``sync_s1_dual_beta_peak_errors.csv`` and two independent PLOT_PARAMETERS.md
    panels (``Supp. Fig. S9B`` dual-beta PSD and ``Supp. Fig. S9C`` peak frequency error).
    """
    from matplotlib.ticker import MaxNLocator
    import mne
    from scipy.signal import welch

    from lfptensorpipe.ground_truth.base_lfp import BaseLfpSpec, generate_base_lfp
    from lfptensorpipe.ground_truth.common import derive_rng
    from lfptensorpipe.io.sync.core import build_synced_raw
    from lfptensorpipe.io.sync.models import SyncEstimate

    e2e_df = pd.read_csv(sync_root / "sync_e2e_recovery.csv")
    fig_dir = sync_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    peaks_spec = ((16.0, 2.0, 0.8), (25.0, 2.5, 0.6))

    # 1) Evaluate all 168 archived S1 sync runs on deterministic Base-LFP time-domain inputs
    waveform_cache: dict[tuple[float, float, str], np.ndarray] = {}
    records: list[dict[str, Any]] = []
    for _, row in e2e_df.iterrows():
        sf_nom = float(row["NominalSfreqHz"])
        sf_true = float(row["TrueSfreqHz"])
        sf_est = float(row["EstimatedSfreqHz"])
        lag_est = float(row["EstimatedLagS"])
        mode = str(row["Mode"])
        drift = float(row["DriftPpm"])
        lag_sign = str(row["LagSign"])
        key = (sf_nom, drift, lag_sign)
        if key not in waveform_cache:
            spec = BaseLfpSpec(
                sfreq=sf_true,
                channels=8,
                rms_uv=8.0,
                exponent=1.5,
                peaks=peaks_spec,
            )
            rng = derive_rng(20261129, "s1_dual_beta", sf_nom, drift, lag_sign)
            waveform_cache[key] = generate_base_lfp(spec, 180.0, rng)
        data = waveform_cache[key]
        info = mne.create_info([f"ch{i}" for i in range(8)], sfreq=sf_nom, ch_types="dbs")
        raw = mne.io.RawArray(data, info, verbose=False)
        est = SyncEstimate(
            lag_s=lag_est,
            sfreq_before_hz=sf_nom,
            sfreq_after_hz=sf_est if mode == "lag_and_sfreq" else sf_nom,
            pair_count=int(row["PairCount"]),
            correct_sfreq=(mode == "lag_and_sfreq"),
            rmse_ms=float(row["FitRmseMs"]),
            r2=float(row["FitR2"]),
            intercept_samples=float(row["ShiftSamples"]),
            deltas_before_sync_s=(),
        )
        synced = build_synced_raw(raw, est)
        sig = synced.get_data()
        if lag_est < 0.0:
            pad = int(round(abs(lag_est) * float(synced.info["sfreq"]))) + 10
            sig = sig[:, pad:]
        nperseg = int(round(4.0 * sf_nom))
        c1_t, c2_t, _, _ = _fit_dual_beta_peaks_hz(sig, sf_true, nperseg)
        c1_s, c2_s, _, _ = _fit_dual_beta_peaks_hz(sig, float(synced.info["sfreq"]), nperseg)
        records.append(
            {
                "NominalSfreqHz": sf_nom,
                "DriftPpm": drift,
                "AbsDriftPpm": abs(drift),
                "Mode": mode,
                "Pathway": str(row["Pathway"]),
                "LagSign": lag_sign,
                "TrueLowBetaHz": c1_t,
                "SyncedLowBetaHz": c1_s,
                "ErrLowBetaHz": abs(c1_s - c1_t),
                "TrueHighBetaHz": c2_t,
                "SyncedHighBetaHz": c2_s,
                "ErrHighBetaHz": abs(c2_s - c2_t),
            }
        )
    err_df = pd.DataFrame(records)
    csv_out = sync_root / "sync_s1_dual_beta_peak_errors.csv"
    atomic_write_csv(err_df, csv_out)

    # 2) Panel B: Smooth 20-seed Base-LFP dual-beta PSD at 500 Hz, +5000 ppm
    rep_rows = e2e_df[
        (e2e_df["NominalSfreqHz"] == 500.0)
        & (e2e_df["DriftPpm"] == 5000.0)
        & (e2e_df["LagSign"] == "Positive")
        & (e2e_df["Pathway"] == "waveform_audio")
    ]
    sf_nom_rep = 500.0
    sf_true_rep = float(rep_rows["TrueSfreqHz"].iloc[0])
    est_by_mode: dict[str, SyncEstimate] = {}
    for _, r in rep_rows.iterrows():
        m = str(r["Mode"])
        est_by_mode[m] = SyncEstimate(
            lag_s=float(r["EstimatedLagS"]),
            sfreq_before_hz=sf_nom_rep,
            sfreq_after_hz=float(r["EstimatedSfreqHz"]) if m == "lag_and_sfreq" else sf_nom_rep,
            pair_count=int(r["PairCount"]),
            correct_sfreq=(m == "lag_and_sfreq"),
            rmse_ms=float(r["FitRmseMs"]),
            r2=float(r["FitR2"]),
            intercept_samples=float(r["ShiftSamples"]),
            deltas_before_sync_s=(),
        )

    n_seeds = 20
    nperseg_rep = 2000
    nfft_rep = 8192
    psd_curves: dict[str, list[np.ndarray]] = {"lag_only": [], "lag_and_sfreq": []}
    freq_axes: dict[str, np.ndarray] = {}
    spec_rep = BaseLfpSpec(
        sfreq=sf_true_rep, channels=8, rms_uv=8.0, exponent=1.5, peaks=peaks_spec
    )
    info_rep = mne.create_info([f"ch{i}" for i in range(8)], sfreq=sf_nom_rep, ch_types="dbs")
    for seed_i in range(n_seeds):
        rng = derive_rng(20261129, "s1_dual_beta_psd", seed_i)
        data = generate_base_lfp(spec_rep, 180.0, rng)
        raw = mne.io.RawArray(data, info_rep, verbose=False)
        for m in ("lag_only", "lag_and_sfreq"):
            synced = build_synced_raw(raw, est_by_mode[m])
            f_m, pxx_m = welch(
                synced.get_data(),
                fs=float(synced.info["sfreq"]),
                nperseg=nperseg_rep,
                nfft=nfft_rep,
                axis=-1,
            )
            freq_axes[m] = f_m
            psd_curves[m].append(10.0 * np.log10(np.maximum(pxx_m.mean(axis=0) * 1e12, 1e-30)))

    spec_truth = BaseLfpSpec(
        sfreq=500.0, channels=1, rms_uv=8.0, exponent=1.5, peaks=peaks_spec
    )
    f_truth = np.geomspace(2.0, 75.0, 600)
    psd_truth_db = 10.0 * np.log10(np.maximum(spec_truth.psd(f_truth) * 1e12, 1e-30))

    psd_out = fig_dir / "validation-sync-validation_figure-dual_beta_psd.pdf"
    with plt.rc_context(pub.rc_style()):
        fig_b, axes_b, _ = vp._init_box_figure(
            nrows=1,
            ncols=1,
            boxsize_mm=(62.0, 28.0),
            panel_gap_mm=(4.0, 4.0),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=pub.FONT,
            dpi=pub.DPI,
            include_global_label_margins=False,
        )
        fig_b.patch.set_alpha(0.0)
        ax_b = axes_b[0, 0]
        pub.style_1d_axis(ax_b)
        pub.apply_log_freq_axis(
            ax_b,
            axis="x",
            xlim=(2.0, 75.0),
            ticks=pub.SPARSE_FREQ_TICKS_75,
            show_xticklabels=True,
            show_band_shadows=True,
        )
        for mode, col, lbl, z in (
            ("lag_only", pub.NPG_PALETTE[0], "Offset only (5000 ppm)", 3),
            ("lag_and_sfreq", pub.NPG_PALETTE[1], "Offset + Drift (5000 ppm)", 4),
        ):
            arr = np.vstack(psd_curves[mode])
            f_m = freq_axes[mode]
            sel = (f_m >= 2.0) & (f_m <= 75.0)
            mu = arr[:, sel].mean(axis=0)
            sem = arr[:, sel].std(axis=0, ddof=1) / math.sqrt(n_seeds)
            ax_b.fill_between(
                f_m[sel], mu - sem, mu + sem, facecolor=col, alpha=0.20, edgecolor="none", zorder=z - 1
            )
            ax_b.plot(f_m[sel], mu, color=col, lw=1.00, label=lbl, zorder=z)
        ax_b.plot(
            f_truth,
            psd_truth_db,
            color="#222222",
            ls="--",
            lw=0.80,
            label="Analytic Base-LFP truth",
            zorder=5,
        )
        for pk_hz, pk_lbl in ((16.0, "16 Hz"), (25.0, "25 Hz")):
            pk_db = float(10.0 * np.log10(spec_truth.psd(pk_hz) * 1e12))
            ax_b.plot(
                [pk_hz, pk_hz],
                [-24.0, pk_db],
                color="#555555",
                ls=":",
                lw=0.55,
                alpha=0.55,
                zorder=1,
            )
            ax_b.text(
                pk_hz,
                pk_db + 1.8,
                pk_lbl,
                ha="center",
                va="bottom",
                fontsize=6.0,
                color="#222222",
                fontfamily=pub.FONT,
            )
        ax_b.set_ylim(-24.0, 14.0)
        ax_b.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        leg_b = ax_b.legend(
            loc="lower left",
            fontsize=7.0,
            frameon=True,
            handlelength=1.2,
            handletextpad=0.35,
            borderpad=0.26,
            labelspacing=0.20,
        )
        pub.style_legend(leg_b)
        pub.add_opaque_top_strip(fig_b, ax_b, "Dual-β Base-LFP spectrum")
        pub.place_global_axis_labels_edge_gap(
            fig_b, axes_b, x_label="Frequency (Hz)", y_label="PSD (dB re 1 µV²/Hz)"
        )
        pub.save_pdf(fig_b, psd_out)

    # 3) Panel C: 16 / 25 Hz peak frequency error vs clock drift (0-5000 ppm, all 168 runs)
    shift_out = fig_dir / "validation-sync-validation_figure-dual_beta_peak_shift.pdf"
    drift_levels = sorted(err_df["AbsDriftPpm"].unique().tolist())
    with plt.rc_context(pub.rc_style()):
        fig_c, axes_c, _ = vp._init_box_figure(
            nrows=1,
            ncols=1,
            boxsize_mm=(62.0, 28.0),
            panel_gap_mm=(4.0, 4.0),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=pub.FONT,
            dpi=pub.DPI,
            include_global_label_margins=False,
        )
        fig_c.patch.set_alpha(0.0)
        ax_c = axes_c[0, 0]
        pub.style_1d_axis(ax_c)

        series_specs = (
            ("lag_only", "ErrHighBetaHz", pub.NPG_PALETTE[0], "-", "o", "Offset only (25 Hz)", 3),
            ("lag_only", "ErrLowBetaHz", pub.NPG_PALETTE[0], "--", "s", "Offset only (16 Hz)", 3),
            ("lag_and_sfreq", "ErrHighBetaHz", pub.NPG_PALETTE[1], "-", "o", "Offset + Drift (25 Hz)", 4),
            ("lag_and_sfreq", "ErrLowBetaHz", pub.NPG_PALETTE[3], "--", "s", "Offset + Drift (16 Hz)", 5),
        )
        for mode, col_name, color, ls, marker, label, z in series_specs:
            sub_m = err_df[err_df["Mode"] == mode]
            meds, lo_err, hi_err = [], [], []
            for d_val in drift_levels:
                vals = sub_m.loc[sub_m["AbsDriftPpm"] == d_val, col_name].to_numpy(dtype=float)
                med = float(np.median(vals))
                meds.append(med)
                lo_err.append(med - float(np.min(vals)))
                hi_err.append(float(np.max(vals)) - med)
            ax_c.errorbar(
                drift_levels,
                meds,
                yerr=[lo_err, hi_err],
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=3.0,
                markeredgecolor="#222222",
                markeredgewidth=0.35,
                linewidth=1.00,
                capsize=1.8,
                elinewidth=0.60,
                label=label,
                zorder=z,
            )

        max_sync_16 = float(err_df.loc[err_df["Mode"] == "lag_and_sfreq", "ErrLowBetaHz"].max())
        max_sync_25 = float(err_df.loc[err_df["Mode"] == "lag_and_sfreq", "ErrHighBetaHz"].max())
        max_off_16 = float(err_df.loc[err_df["Mode"] == "lag_only", "ErrLowBetaHz"].max())
        max_off_25 = float(err_df.loc[err_df["Mode"] == "lag_only", "ErrHighBetaHz"].max())

        ax_c.text(
            4950.0,
            0.009,
            f"Offset + Drift max ≤ {max(max_sync_16, max_sync_25):.4f} Hz",
            ha="right",
            va="bottom",
            fontsize=6.0,
            color=pub.NPG_PALETTE[3],
            fontfamily=pub.FONT,
        )
        ax_c.set_xlim(-180.0, 5200.0)
        ax_c.set_xticks((0, 1000, 2000, 3000, 4000, 5000))
        ax_c.set_ylim(-0.005, 0.155)
        ax_c.set_yticks((0.0, 0.04, 0.08, 0.12))
        leg_c = ax_c.legend(
            loc="upper left",
            fontsize=7.0,
            frameon=True,
            handlelength=1.25,
            handletextpad=0.35,
            borderpad=0.25,
            labelspacing=0.18,
        )
        pub.style_legend(leg_c)
        pub.add_opaque_top_strip(fig_c, ax_c, "Beta peak frequency error")
        pub.place_global_axis_labels_edge_gap(
            fig_c, axes_c, x_label="Clock drift (ppm)", y_label="Peak freq. error |Δf| (Hz)"
        )
        pub.save_pdf(fig_c, shift_out)

    return {
        "csv": str(csv_out),
        "psd_pdf": str(psd_out),
        "shift_pdf": str(shift_out),
        "offset_drift_max_16hz": max_sync_16,
        "offset_drift_max_25hz": max_sync_25,
        "offset_only_max_16hz": max_off_16,
        "offset_only_max_25hz": max_off_25,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render configured Sync benchmark figures using visualpaper."
    )
    parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--scope", choices=("all", "paper", "tutorial"), default="all"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    mpl.use("Agg")
    args = build_parser().parse_args(argv)
    config = sync_viz_config(args.benchmark_root)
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
