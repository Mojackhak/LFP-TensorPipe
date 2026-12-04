"""Publication-ready visualizations for Layer 3 cross-vendor import validation.

All figures are built on ``paper.pd.viz.visualpaper`` using deterministic
millimeter ``boxsize`` panel geometry and ``top``/``right`` facet strips so
they match the typography and layout of the PD manuscript figures.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper.pd.validation.import_stats import (
    CONTRACT_CHECKS,
    VENDOR_ORDER,
    ImportBenchmarkBundle,
    aggregate_contract_matrix_by_subject,
)
from paper.pd.viz import defaults as cfg
from paper.pd.viz import visualpaper as vp

_STATUS_COLORS: tuple[tuple[str, str], ...] = (
    ("Unsupported / N/A", "#D9D9D9"),
    ("Fail", "#E66101"),
    ("Policy diff", "#FDB863"),
    ("Pass", "#1B9E77"),
)

_EXTENDED_PALETTE: tuple[str, ...] = (
    *cfg.palette,
    "#1B9E77",
    "#666666",
    "#A6761D",
    "#E7298A",
    "#1F78B4",
)


def _palette_dict(levels: Sequence[str], *, ref_label: str | None = None) -> dict[str, str]:
    """Map an arbitrary number of categorical levels to deterministic publication colors."""
    cmap: dict[str, str] = {}
    color_idx = 0
    for lv in levels:
        if ref_label is not None and lv == ref_label:
            cmap[lv] = "#222222"
            continue
        if lv.endswith(" − Ref"):
            base = lv.removesuffix(" − Ref")
            if base in cmap:
                cmap[lv] = cmap[base]
                continue
        cmap[lv] = _EXTENDED_PALETTE[color_idx % len(_EXTENDED_PALETTE)]
        color_idx += 1
    return cmap

_LOG_ERROR_METRICS: frozenset[str] = frozenset(
    {"MaxAbsErrUv", "RmseUv", "OneMinusR", "ValidSeqMaxAbsErrUv"}
)


def _metric_label(metric: str) -> str:
    labels: dict[str, str] = {
        "MaxAbsErrUv": r"$\log_{10}(\max|\Delta V|+\varepsilon)$",
        "RmseUv": r"$\log_{10}(\mathrm{RMSE}+\varepsilon)$",
        "ValidSeqMaxAbsErrUv": r"$\log_{10}(\max|\Delta V_{\mathrm{seq}}|+\varepsilon)$",
        "ScaleRatio": "Scale ratio",
        "GapIoU": "Gap IoU",
        "OneMinusR": r"$\log_{10}(1-r+\varepsilon)$",
    }
    return labels.get(metric, metric)


def _shorten_record_label(name: str) -> str:
    text = str(name)
    text = text.replace("Report_Json_Session_Report_", "")
    if text.startswith("EEGRealTime_"):
        parts = text.split("_")
        if len(parts) >= 4:
            ts = parts[3]
            ts_short = ts[11:] if len(ts) >= 19 else ts
            return f"{parts[1]}_{parts[2]}_{ts_short}"
    return text


def _ordered_present(values: pd.Series, preferred: Sequence[str]) -> list[str]:
    present = set(values.dropna().astype(str).tolist())
    ordered = [v for v in preferred if v in present]
    for v in pd.unique(values.dropna().astype(str)):
        if v not in ordered:
            ordered.append(v)
    return ordered


def plot_import_contract_matrix(
    contract_df: pd.DataFrame,
    *,
    mode: str = "summary",
    aggregate_sceneray_by: str | None = "subject",
    panel_var: str = "Vendor",
    facet_var: str | None = None,
    x_var: str = "Check",
    y_var: str | None = None,
    panel_levels: Sequence[str] | None = None,
    facet_levels: Sequence[str] | None = None,
    x_levels: Sequence[str] = CONTRACT_CHECKS,
    boxsize: tuple[float, float] | None = None,
    panel_gap: tuple[float, float] | None = None,
    xtick_rotation: float = 35.0,
    title: str | None = None,
    save_path: str | Path | None = None,
    **kwargs: Any,
) -> plt.Figure:
    """Plot the cross-vendor import compliance matrix with ``boxsize`` + top/right strips.

    - ``mode="summary"``: ``top strip = Vendor``, rows = ``Comparator``, columns = ``Check``,
      colored by pass fraction (0–1) with ``k/n`` annotations.
    - ``mode="record"``: ``top strip = Vendor``, ``right strip = Comparator``,
      rows = ``Record``, columns = ``Check``, colored by discrete status
      (Pass / Policy diff / Fail / Unsupported). When ``aggregate_sceneray_by="subject"``,
      collapses the 61 SceneRay recordings into 15 subject rows (``sub-001``–``sub-015``).
    """
    if contract_df.empty:
        raise ValueError("contract_df is empty; cannot plot import contract matrix.")

    plot_df = (
        aggregate_contract_matrix_by_subject(contract_df, vendor="SceneRay")
        if (mode == "record" and aggregate_sceneray_by == "subject")
        else contract_df.copy()
    )
    if mode == "record" and "Record" in plot_df.columns:
        plot_df["Record"] = plot_df["Record"].map(_shorten_record_label)

    p_levels = (
        list(panel_levels)
        if panel_levels is not None
        else _ordered_present(plot_df[panel_var], VENDOR_ORDER)
    )
    resolved_y = y_var or ("Comparator" if mode == "summary" else "Record")
    resolved_facet = facet_var if facet_var is not None else (
        None if mode == "summary" else "Comparator"
    )
    f_levels = (
        list(facet_levels)
        if facet_levels is not None
        else (
            _ordered_present(plot_df[resolved_facet], ())
            if resolved_facet is not None
            else None
        )
    )

    if mode == "record":
        cmap_obj = mpl.colors.ListedColormap([color for _, color in _STATUS_COLORS])
        norm_obj: mpl.colors.Normalize | None = mpl.colors.BoundaryNorm(
            [-0.5, 0.5, 1.5, 2.5, 3.5], cmap_obj.N
        )
        colorbar_width_mm = 0.0
        legend_items = list(_STATUS_COLORS)
        legend_loc = "outside_right"
        vmin, vmax = 0.0, 3.0
        resolved_boxsize = boxsize or (34.0, 44.0)
        resolved_gap = panel_gap or (32.0 if len(p_levels) > 1 else 4.0, 4.0)
        annot_fs = max(5.0, cfg.tick_label_size - 1.5)
        tick_fs = max(5.5, cfg.tick_label_size - 1.0)
        y_off = cfg.y_label_offset_mm + 24.0
    elif mode == "summary":
        cmap_obj = plt.get_cmap("YlGn")
        norm_obj = None
        colorbar_width_mm = cfg.colorbar_width_mm
        legend_items = None
        legend_loc = "none"
        vmin, vmax = 0.0, 1.0
        resolved_boxsize = boxsize or (36.0, 24.0)
        resolved_gap = panel_gap or (24.0 if len(p_levels) > 1 else 3.5, 3.5)
        annot_fs = cfg.tick_label_size
        tick_fs = cfg.tick_label_size
        y_off = cfg.y_label_offset_mm + 12.0
    else:
        raise ValueError(f"Unsupported mode {mode!r}. Expected 'summary' or 'record'.")

    plot_cfg: dict[str, Any] = {
        "x_var": x_var,
        "y_var": resolved_y,
        "value_col": "Value",
        "annot_col": "Label",
        "panel_var": panel_var,
        "facet_var": resolved_facet,
        "x_levels": list(x_levels),
        "panel_levels": p_levels,
        "facet_levels": f_levels,
        "drop_empty_y": True,
        "x_label": "Verification check",
        "y_label": resolved_y,
        "xtick_rotation": xtick_rotation,
        "title": title,
        "cmap": cmap_obj,
        "norm": norm_obj,
        "vmin": vmin,
        "vmax": vmax,
        "annot_fontsize": annot_fs,
        "label_fontsize": cfg.font_size,
        "label_top_bg_color": cfg.label_top_bg_color,
        "label_right_bg_color": cfg.label_right_bg_color,
        "label_text_color": cfg.label_text_color,
        "label_fontweight": cfg.label_fontweight,
        "strip_top_height_mm": cfg.strip_top_height_mm,
        "strip_right_width_mm": cfg.strip_right_width_mm,
        "strip_pad_mm": cfg.strip_pad_mm,
        "axis_label_fontsize": cfg.font_size,
        "tick_label_fontsize": tick_fs,
        "title_fontsize": cfg.font_size,
        "colorbar_label": "Pass rate" if mode == "summary" else None,
        "colorbar_width_mm": colorbar_width_mm,
        "colorbar_pad_mm": cfg.colorbar_pad_mm,
        "cbar_label_offset_mm": cfg.cbar_label_offset_mm,
        "legend_items": legend_items,
        "legend_loc": legend_loc,
        "legend_fontsize": cfg.tick_label_size,
        "boxsize": resolved_boxsize,
        "panel_gap": resolved_gap,
        "x_label_offset_mm": cfg.x_label_offset_mm + 8.0,
        "y_label_offset_mm": y_off,
        "dpi": cfg.dpi,
        "transparent": cfg.transparent,
    }
    plot_cfg.update(kwargs)

    fig = vp.plot_faceted_matrix_grid(plot_df, **plot_cfg)
    if save_path is not None:
        cfg.save_fig(fig, save_path)
    return fig


def plot_import_error_distributions(
    channel_df: pd.DataFrame,
    *,
    metrics: Sequence[str] = ("MaxAbsErrUv", "RmseUv", "ScaleRatio", "GapIoU"),
    log_error_floor: float = 1e-9,
    atol_uv: float = 1e-3,
    x_var: str = "Comparator",
    panel_var: str = "Vendor",
    facet_var: str = "Metric",
    panel_levels: Sequence[str] | None = None,
    boxsize: tuple[float, float] = (34.0, 26.0),
    panel_gap: tuple[float, float] = (4.0, 4.0),
    xtick_rotation: float = 30.0,
    title: str | None = None,
    save_path: str | Path | None = None,
    **kwargs: Any,
) -> plt.Figure:
    """Plot channel-level numerical accuracy and gap agreement across vendors and tools.

    Uses ``visualpaper.plot_triple_interaction_scalar`` (or double interaction if a
    single metric is selected) with ``top strip = Vendor``, ``right strip = Metric``,
    independent per-row y-scales (``sharey="row"``), and vendor-specific x-ticks
    (``drop_empty_x=True``).
    """
    if channel_df.empty:
        raise ValueError("channel_df is empty; cannot plot import error distributions.")

    ok_df = channel_df[channel_df["Status"] == "ok"].copy()
    if ok_df.empty:
        raise ValueError("No valid ('ok') rows in channel_df to plot.")

    long_rows: list[pd.DataFrame] = []
    metric_order: list[str] = []
    hlines_by_metric: dict[str, list[float]] = {}

    for metric in metrics:
        if metric not in ok_df.columns:
            continue
        label = _metric_label(metric)
        metric_order.append(label)
        vals = pd.to_numeric(ok_df[metric], errors="coerce")
        if metric in _LOG_ERROR_METRICS:
            transformed = np.log10(np.clip(vals.to_numpy(dtype=float), 0.0, None) + log_error_floor)
            floor_y = float(np.log10(log_error_floor))
            if metric == "OneMinusR":
                hlines_by_metric[label] = [floor_y]
            else:
                hlines_by_metric[label] = [floor_y, float(np.log10(atol_uv + log_error_floor))]
        elif metric in {"ScaleRatio", "GapIoU"}:
            transformed = vals.to_numpy(dtype=float)
            hlines_by_metric[label] = [1.0]
        else:
            transformed = vals.to_numpy(dtype=float)
            hlines_by_metric[label] = []

        part = ok_df[[panel_var, x_var]].copy()
        part[facet_var] = label
        part["Value"] = transformed
        long_rows.append(part)

    if not long_rows:
        raise ValueError(f"None of the requested metrics {list(metrics)} exist in channel_df.")

    df_long = pd.concat(long_rows, ignore_index=True)
    p_levels = (
        list(panel_levels)
        if panel_levels is not None
        else _ordered_present(df_long[panel_var], VENDOR_ORDER)
    )
    x_levels = _ordered_present(df_long[x_var], ())
    x_palette = _palette_dict(x_levels)

    base_cfg: dict[str, Any] = {
        "value_col": "Value",
        "jitter_var": x_var,
        "fill_var": x_var,
        "outline_var": x_var,
        "jitter_palette": x_palette,
        "fill_palette": x_palette,
        "outline_palette": x_palette,
        "jitter_width": 0.22,
        "jitter_alpha": 0.85,
        "jitter_size": 4.0,
        "show_box": True,
        "box_width": 0.50,
        "fill_alpha": 0.30,
        "whiskers": "tukey",
        "box_edge_width": cfg.line_width,
        "median_linewidth": cfg.line_width,
        "whisker_linewidth": cfg.line_width,
        "cap_linewidth": cfg.line_width,
        "outlier_markersize": 0,
        "show_emm_line": False,
        "show_emm_ci": False,
        "show_raw_mean_line": False,
        "show_brackets": False,
        "horizontal_lines": hlines_by_metric,
        "hline_color": "#404040",
        "hline_style": ":",
        "hline_width": cfg.line_width,
        "hline_alpha": 0.5,
        "label_fontsize": cfg.font_size,
        "label_top_bg_color": cfg.label_top_bg_color,
        "label_right_bg_color": cfg.label_right_bg_color,
        "label_text_color": cfg.label_text_color,
        "label_fontweight": cfg.label_fontweight,
        "strip_top_height_mm": cfg.strip_top_height_mm,
        "strip_right_width_mm": cfg.strip_right_width_mm,
        "strip_pad_mm": cfg.strip_pad_mm,
        "x_label_offset_mm": cfg.x_label_offset_mm + 14.0,
        "y_label_offset_mm": cfg.y_label_offset_mm,
        "title_fontsize": cfg.font_size,
        "axis_label_fontsize": cfg.font_size,
        "tick_label_fontsize": cfg.tick_label_size,
        "xtick_rotation": xtick_rotation,
        "show_top_right_axes": cfg.show_top_right_axes,
        "grid": cfg.grid,
        "dpi": cfg.dpi,
        "transparent": cfg.transparent,
        "boxsize": boxsize,
        "panel_gap": panel_gap,
        "x_label": x_var,
        "y_label": "Value",
        "title": title,
        "sharex": "col",
        "sharey": "row",
        "drop_empty_x": True,
    }
    base_cfg.update(kwargs)

    if len(metric_order) == 1:
        base_cfg.pop("strip_right_width_mm", None)
        base_cfg.pop("label_right_bg_color", None)
        base_cfg["y_label"] = metric_order[0]
        base_cfg["horizontal_lines"] = hlines_by_metric.get(metric_order[0])
        fig = vp.plot_double_interaction_scalar(
            df=df_long,
            emm=None,
            tuk=None,
            x_var=x_var,
            panel_var=panel_var,
            x_levels=x_levels,
            panel_levels=p_levels,
            **base_cfg,
        )
    else:
        fig = vp.plot_triple_interaction_scalar(
            df=df_long,
            emm=None,
            tuk=None,
            x_var=x_var,
            panel_var=panel_var,
            facet_var=facet_var,
            x_levels=x_levels,
            panel_levels=p_levels,
            facet_levels=metric_order,
            **base_cfg,
        )

    if save_path is not None:
        cfg.save_fig(fig, save_path)
    return fig


def _select_representative_traces(
    trace_df: pd.DataFrame,
    *,
    panel_var: str,
    panel_levels: Sequence[str],
    comparator_by_vendor: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Select one representative ``(Record, Comparator)`` per panel when multiple exist."""
    selected: list[pd.DataFrame] = []
    for p_lv in panel_levels:
        sub = trace_df[trace_df[panel_var] == p_lv]
        if sub.empty:
            continue
        if comparator_by_vendor is not None and p_lv in comparator_by_vendor:
            comp_sub = sub[sub["Comparator"] == comparator_by_vendor[p_lv]]
            if not comp_sub.empty:
                sub = comp_sub
        # Prefer a recording that actually contains a gap span in the extracted window.
        if "GapSpans" in sub.columns:
            has_gap = sub["GapSpans"].map(lambda spans: bool(spans))
            if has_gap.any():
                first_pair = sub.loc[has_gap, ["Record", "Comparator"]].iloc[0]
            else:
                first_pair = sub[["Record", "Comparator"]].iloc[0]
        else:
            first_pair = sub[["Record", "Comparator"]].iloc[0]
        chosen = sub[
            (sub["Record"] == first_pair["Record"])
            & (sub["Comparator"] == first_pair["Comparator"])
        ]
        selected.append(chosen)
    return pd.concat(selected, ignore_index=True) if selected else trace_df.iloc[0:0]


def plot_import_gap_traces(
    trace_df: pd.DataFrame,
    *,
    panel_var: str = "Vendor",
    facet_var: str = "Layer",
    x_var: str = "Series",
    panel_levels: Sequence[str] | None = None,
    facet_levels: Sequence[str] = ("Waveform (µV)", "Residual (µV)"),
    comparator_by_vendor: Mapping[str, str] | None = None,
    gap_shadow_color: str = "#F2000E26",
    boxsize: tuple[float, float] = (38.0, 22.0),
    panel_gap: tuple[float, float] = (15.0, 4.0),
    title: str | None = None,
    save_path: str | Path | None = None,
    **kwargs: Any,
) -> plt.Figure:
    """Plot representative packet-loss window waveforms and residuals across vendors.

    Uses ``visualpaper.plot_triple_interaction_series`` with ``top strip = Vendor``,
    ``right strip = Layer`` (``Waveform (µV)`` vs ``Residual (µV)``), raw sample
    rendering (``n_grid=None``), independent per-row y-scales (``sharey="row"``),
    and per-panel ``BAD_gap`` vertical shading.
    """
    if trace_df.empty:
        raise ValueError("trace_df is empty; cannot plot representative gap traces.")

    p_levels = (
        list(panel_levels)
        if panel_levels is not None
        else _ordered_present(trace_df[panel_var], VENDOR_ORDER)
    )
    rep_df = _select_representative_traces(
        trace_df,
        panel_var=panel_var,
        panel_levels=p_levels,
        comparator_by_vendor=comparator_by_vendor,
    )
    if rep_df.empty:
        raise ValueError("No representative traces matched the requested panel_levels.")

    f_levels = _ordered_present(rep_df[facet_var], facet_levels)
    s_levels = _ordered_present(rep_df[x_var], ("LFP-TensorPipe",))
    line_palette = _palette_dict(s_levels, ref_label="LFP-TensorPipe")

    v_shadows_by_panel: dict[str, dict[tuple[float, float], str]] = {}
    if "GapSpans" in rep_df.columns:
        for p_lv in p_levels:
            sub = rep_df[rep_df[panel_var] == p_lv]
            if sub.empty:
                continue
            spans = sub["GapSpans"].iloc[0]
            if spans:
                v_shadows_by_panel[p_lv] = {
                    (float(s), float(e)): gap_shadow_color for s, e in spans
                }

    # Prevent matplotlib from zooming into ~1e-13 floating-point noise on exact-match residuals.
    y_limits_by_cell: dict[tuple[str, str], tuple[float, float]] = {}
    for p_lv in p_levels:
        res_sub = rep_df[(rep_df[panel_var] == p_lv) & (rep_df[facet_var] == "Residual (µV)")]
        if res_sub.empty:
            continue
        arrs = [
            np.asarray(s, dtype=float)
            for s in res_sub["Value"].tolist()
            if isinstance(s, pd.Series)
        ]
        if arrs:
            flat = np.concatenate(arrs)
            finite = flat[np.isfinite(flat)]
            if finite.size > 0 and float(np.max(np.abs(finite))) < 1e-6:
                y_limits_by_cell[("Residual (µV)", p_lv)] = (-0.05, 0.05)

    series_cfg: dict[str, Any] = {
        "value_col": "Value",
        "x_label": "Time in window (s)",
        "y_label": "Amplitude (µV)",
        "line_palette": line_palette,
        "line_width": cfg.line_width,
        "show_ribbon": False,
        "grid": cfg.grid,
        "dpi": cfg.dpi,
        "show_top_right_axes": cfg.show_top_right_axes,
        "horizontal_lines": {"Residual (µV)": [0.0]},
        "y_limits": y_limits_by_cell or None,
        "hline_color": cfg.hline_color,
        "hline_style": ":",
        "hline_width": cfg.line_width,
        "hline_alpha": 0.5,
        "vertical_shadows": v_shadows_by_panel if v_shadows_by_panel else None,
        "label_fontsize": cfg.font_size,
        "label_top_bg_color": cfg.label_top_bg_color,
        "label_right_bg_color": cfg.label_right_bg_color,
        "label_text_color": cfg.label_text_color,
        "label_fontweight": cfg.label_fontweight,
        "strip_top_height_mm": cfg.strip_top_height_mm,
        "strip_right_width_mm": cfg.strip_right_width_mm,
        "strip_pad_mm": cfg.strip_pad_mm,
        "x_label_offset_mm": cfg.x_label_offset_mm,
        "y_label_offset_mm": cfg.y_label_offset_mm,
        "legend_loc": cfg.legend_loc,
        "legend_fontsize": cfg.tick_label_size,
        "title_fontsize": cfg.font_size,
        "axis_label_fontsize": cfg.font_size,
        "tick_label_fontsize": cfg.tick_label_size,
        "boxsize": boxsize,
        "panel_gap": panel_gap,
        "transparent": cfg.transparent,
        "title": title,
        "sharex": "col",
        "sharey": False,
        "n_grid": None,
    }
    series_cfg.update(kwargs)

    if len(f_levels) == 1:
        series_cfg.pop("strip_right_width_mm", None)
        series_cfg.pop("label_right_bg_color", None)
        fig = vp.plot_double_interaction_series(
            df=rep_df,
            x_var=x_var,
            panel_var=panel_var,
            x_levels=s_levels,
            panel_levels=p_levels,
            **series_cfg,
        )
    else:
        fig = vp.plot_triple_interaction_series(
            df=rep_df,
            x_var=x_var,
            panel_var=panel_var,
            facet_var=facet_var,
            x_levels=s_levels,
            panel_levels=p_levels,
            facet_levels=f_levels,
            **series_cfg,
        )

    if save_path is not None:
        cfg.save_fig(fig, save_path)
    return fig


def plot_import_validation_suite(
    bundle: ImportBenchmarkBundle,
    save_dir: str | Path,
    *,
    fig_format: str = ".pdf",
    include_record_matrix: bool = True,
    aggregate_sceneray_by: str | None = "subject",
    atol_uv: float = 1e-3,
) -> dict[str, Path]:
    """Render and save the full set of Layer 3 cross-vendor import validation figures."""
    out_dir = Path(save_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    if not bundle.contract_summary_df.empty:
        p = out_dir / f"import_contract_summary{fig_format}"
        fig = plot_import_contract_matrix(
            bundle.contract_summary_df, mode="summary", save_path=p
        )
        plt.close(fig)
        saved["contract_summary"] = p

    if include_record_matrix and not bundle.contract_record_df.empty:
        p = out_dir / f"import_contract_records{fig_format}"
        fig = plot_import_contract_matrix(
            bundle.contract_record_df,
            mode="record",
            aggregate_sceneray_by=aggregate_sceneray_by,
            save_path=p,
        )
        plt.close(fig)
        saved["contract_records"] = p

    if not bundle.channel_df.empty and (bundle.channel_df["Status"] == "ok").any():
        p = out_dir / f"import_error_distributions{fig_format}"
        fig = plot_import_error_distributions(
            bundle.channel_df, atol_uv=atol_uv, save_path=p
        )
        plt.close(fig)
        saved["error_distributions"] = p

    if not bundle.trace_df.empty:
        p = out_dir / f"import_gap_traces{fig_format}"
        fig = plot_import_gap_traces(bundle.trace_df, save_path=p)
        plt.close(fig)
        saved["gap_traces"] = p

    return saved
