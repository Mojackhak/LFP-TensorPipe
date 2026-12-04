"""Boundary YAML loaders and I/O helpers for the Sync ground-truth benchmark."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import tempfile
from typing import Any

import pandas as pd
import yaml

VALID_PATHWAYS: tuple[str, ...] = ("waveform_audio", "annotations_csv")
VALID_MODES: tuple[str, ...] = ("lag_only", "lag_and_sfreq")
VALID_ESTIMATORS: tuple[str, ...] = ("ols", "median", "reweighted_lts")
VALID_STAGES: tuple[str, ...] = ("all", "paper", "s1", "s2", "s3", "t1")
VALID_FIGURE_KINDS: tuple[str, ...] = (
    "drift_heatmap",
    "e2e_traces",
    "contract_matrix",
    "estimator_comparison_heatmap",
)
VALID_OUTPUT_FORMATS: tuple[str, ...] = ("pdf", "png", "svg")
REQUIRED_TABLE_KEYS: tuple[str, ...] = (
    "contracts",
    "e2e_recovery",
    "e2e_traces",
    "s2_heatmap_grid",
    "s2_equivalence_audit",
    "t1_estimator_heatmap_grid",
    "t1_estimator_summary",
    "t1_equivalence_audit",
)


@dataclass(frozen=True, slots=True)
class SyncBenchmarkConfig:
    """Validated compute configuration for the Sync ground-truth benchmark."""

    config_path: Path
    benchmark_id: str
    kind: str
    seed: int
    output_root: Path
    manifest_root: Path
    s1_e2e: dict[str, Any]
    s2_heatmap: dict[str, Any]
    s3_contracts: dict[str, Any]
    t1_estimator_comparison: dict[str, Any]
    tables: dict[str, str]
    gt_stems: dict[str, str]
    workbook: str
    outputs_manifest_name: str
    execution: dict[str, Any]

    def table_path(self, key: str) -> Path:
        return self.output_root / self.tables[key]

    @property
    def workbook_path(self) -> Path:
        return self.output_root / self.workbook

    @property
    def outputs_manifest_path(self) -> Path:
        return self.manifest_root / self.outputs_manifest_name


@dataclass(frozen=True, slots=True)
class SyncVizConfig:
    """Validated visualization configuration for Sync benchmark figures."""

    config_path: Path
    visualization_id: str
    kind: str
    benchmark_root: Path
    outputs_manifest: Path
    output_root: Path
    manifest_root: Path
    figures: tuple[dict[str, Any], ...]
    style: dict[str, Any]
    outputs: dict[str, Any]
    manifests: dict[str, str]
    execution: dict[str, Any]

    @property
    def boxsize_mm(self) -> tuple[float, float]:
        geom = self.style["geometry_mm"]
        return (float(geom["panel_width"]), float(geom["panel_height"]))

    @property
    def panel_gap_mm(self) -> tuple[float, float]:
        gap = self.style["geometry_mm"]["panel_gap"]
        return (float(gap[0]), float(gap[1]))

    @property
    def figures_manifest_path(self) -> Path:
        return self.manifest_root / self.manifests["figures"]

    @property
    def coverage_manifest_path(self) -> Path:
        return self.manifest_root / self.manifests["coverage"]

    def figure_output_paths(self, figure_id: str) -> list[Path]:
        fmt = str(self.outputs["format"])
        template = str(self.outputs["filename_template"])
        paths = [
            self.output_root
            / template.format(
                VisualizationID=self.visualization_id,
                FigureID=figure_id,
                Format=fmt,
            )
        ]
        if bool(self.outputs["formal_png"]) and fmt != "png":
            paths.append(
                self.output_root
                / template.format(
                    VisualizationID=self.visualization_id,
                    FigureID=figure_id,
                    Format="png",
                )
            )
        return paths


def _load_yaml_mapping(path: Path) -> Mapping[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, Mapping):
        raise TypeError(f"Configuration root must be a YAML mapping: {resolved}")
    return loaded


def _require_mapping(parent: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = parent.get(key)
    if not isinstance(value, Mapping):
        raise TypeError(f"Configuration key {key!r} must be a mapping.")
    return value


def _require_str(parent: Mapping[str, Any], key: str) -> str:
    value = parent.get(key)
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"Configuration key {key!r} must be a non-empty string.")
    return value.strip()


def _require_bool(parent: Mapping[str, Any], key: str) -> bool:
    value = parent.get(key)
    if not isinstance(value, bool):
        raise TypeError(f"Configuration key {key!r} must be a boolean.")
    return value


def _require_int(
    parent: Mapping[str, Any], key: str, *, min_value: int | None = None
) -> int:
    value = parent.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Configuration key {key!r} must be an integer.")
    if min_value is not None and value < min_value:
        raise ValueError(f"Configuration key {key!r} must be >= {min_value}.")
    return value


def _require_float(
    parent: Mapping[str, Any],
    key: str,
    *,
    min_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    value = parent.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Configuration key {key!r} must be numeric.")
    result = float(value)
    if strictly_positive and result <= 0.0:
        raise ValueError(f"Configuration key {key!r} must be > 0.")
    if min_value is not None and result < min_value:
        raise ValueError(f"Configuration key {key!r} must be >= {min_value}.")
    return result


def _require_float_list(
    parent: Mapping[str, Any],
    key: str,
    *,
    min_value: float | None = None,
    strictly_positive: bool = False,
) -> list[float]:
    raw = parent.get(key)
    if not isinstance(raw, list) or not raw:
        raise TypeError(f"Configuration key {key!r} must be a non-empty numeric list.")
    values: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(f"All items in {key!r} must be numeric.")
        val = float(item)
        if strictly_positive and val <= 0.0:
            raise ValueError(f"All items in {key!r} must be > 0.")
        if min_value is not None and val < min_value:
            raise ValueError(f"All items in {key!r} must be >= {min_value}.")
        values.append(val)
    return values


def _require_choices(
    parent: Mapping[str, Any], key: str, allowed: Sequence[str]
) -> list[str]:
    raw = parent.get(key)
    if not isinstance(raw, list) or not raw:
        raise TypeError(f"Configuration key {key!r} must be a non-empty string list.")
    allowed_set = set(allowed)
    values: list[str] = []
    for item in raw:
        if not isinstance(item, str) or item not in allowed_set:
            raise ValueError(
                f"Invalid value {item!r} in {key!r}; expected subset of {list(allowed)}."
            )
        values.append(item)
    return values


def _resolve_path(raw: str, base_dir: Path) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()


def load_sync_benchmark_config(path: str | Path) -> SyncBenchmarkConfig:
    """Load and validate a Sync benchmark compute YAML configuration."""
    config_path = Path(path).expanduser().resolve()
    data = _load_yaml_mapping(config_path)

    benchmark = _require_mapping(data, "benchmark")
    benchmark_id = _require_str(benchmark, "id")
    kind = _require_str(benchmark, "kind")
    if kind != "sync_benchmark":
        raise ValueError(f"Unsupported benchmark.kind: {kind!r}")
    seed = _require_int(benchmark, "seed", min_value=0)

    paths = _require_mapping(data, "paths")
    output_root = _resolve_path(_require_str(paths, "output_root"), config_path.parent)
    manifest_root = _resolve_path(
        _require_str(paths, "manifest_root"), config_path.parent
    )

    modules = _require_mapping(data, "modules")
    s1_raw = _require_mapping(modules, "s1_e2e")
    s1_nominal = _require_float_list(s1_raw, "nominal_sfreq_hz", strictly_positive=True)
    s1_drifts = _require_float_list(s1_raw, "drift_ppm")
    s1_rep_sfreq = _require_float(
        s1_raw, "representative_sfreq_hz", strictly_positive=True
    )
    s1_rep_drift = _require_float(s1_raw, "representative_drift_ppm")
    if s1_rep_sfreq not in s1_nominal:
        raise ValueError("s1_e2e.representative_sfreq_hz must be in nominal_sfreq_hz.")
    if s1_rep_drift not in s1_drifts:
        raise ValueError("s1_e2e.representative_drift_ppm must be in drift_ppm.")
    s1_e2e = {
        "enabled": _require_bool(s1_raw, "enabled"),
        "duration_s": _require_float(s1_raw, "duration_s", strictly_positive=True),
        "nominal_sfreq_hz": s1_nominal,
        "true_lags_s": _require_float_list(s1_raw, "true_lags_s"),
        "drift_ppm": s1_drifts,
        "beta_freq_hz": _require_float(s1_raw, "beta_freq_hz", strictly_positive=True),
        "audio_sfreq_hz": _require_int(s1_raw, "audio_sfreq_hz", min_value=1000),
        "marker_count": _require_int(s1_raw, "marker_count", min_value=2),
        "pathways": _require_choices(s1_raw, "pathways", VALID_PATHWAYS),
        "modes": _require_choices(s1_raw, "modes", VALID_MODES),
        "representative_sfreq_hz": s1_rep_sfreq,
        "representative_drift_ppm": s1_rep_drift,
    }

    s2_raw = _require_mapping(modules, "s2_heatmap")
    raw_scenarios = s2_raw.get("scenarios")
    if not isinstance(raw_scenarios, list) or not raw_scenarios:
        raise TypeError("s2_heatmap.scenarios must be a non-empty list.")
    parsed_scenarios: list[dict[str, Any]] = []
    for item in raw_scenarios:
        if not isinstance(item, Mapping):
            raise TypeError("Each item in s2_heatmap.scenarios must be a mapping.")
        span = _require_float(item, "span_coverage", strictly_positive=True)
        if span > 1.0:
            raise ValueError("s2_heatmap scenario span_coverage must lie in (0, 1].")
        parsed_scenarios.append(
            {
                "label": _require_str(item, "label"),
                "jitter_ms": _require_float(item, "jitter_ms", min_value=0.0),
                "span_coverage": span,
            }
        )
    s2_heatmap = {
        "enabled": _require_bool(s2_raw, "enabled"),
        "nominal_sfreq_hz": _require_float(
            s2_raw, "nominal_sfreq_hz", strictly_positive=True
        ),
        "base_lag_s": _require_float(s2_raw, "base_lag_s"),
        "marker_count": _require_int(s2_raw, "marker_count", min_value=2),
        "edge_margin_frac": _require_float(s2_raw, "edge_margin_frac", min_value=0.0),
        "replicates": _require_int(s2_raw, "replicates", min_value=1),
        "drift_min_ppm": _require_float(s2_raw, "drift_min_ppm", min_value=0.0),
        "drift_max_ppm": _require_float(s2_raw, "drift_max_ppm", min_value=0.0),
        "drift_steps": _require_int(s2_raw, "drift_steps", min_value=2),
        "duration_min_s": _require_float(s2_raw, "duration_min_s", strictly_positive=True),
        "duration_max_s": _require_float(s2_raw, "duration_max_s", strictly_positive=True),
        "duration_steps": _require_int(s2_raw, "duration_steps", min_value=2),
        "audit_cells": _require_int(s2_raw, "audit_cells", min_value=1),
        "modes": _require_choices(s2_raw, "modes", VALID_MODES),
        "scenarios": parsed_scenarios,
    }

    s3_raw = _require_mapping(modules, "s3_contracts")
    s3_contracts = {
        "enabled": _require_bool(s3_raw, "enabled"),
        "nominal_sfreq_hz": _require_float_list(
            s3_raw, "nominal_sfreq_hz", strictly_positive=True
        ),
        "fractional_shift_steps": _require_int(
            s3_raw, "fractional_shift_steps", min_value=2
        ),
    }

    t1_raw = _require_mapping(modules, "t1_estimator_comparison")
    outlier_range = _require_float_list(t1_raw, "outlier_range_ms", min_value=0.0)
    if len(outlier_range) != 2 or outlier_range[1] < outlier_range[0]:
        raise ValueError(
            "t1_estimator_comparison.outlier_range_ms must be [low_ms, high_ms] with high >= low."
        )
    t1_span = _require_float(t1_raw, "span_coverage", strictly_positive=True)
    if t1_span > 1.0:
        raise ValueError("t1_estimator_comparison.span_coverage must lie in (0, 1].")
    t1_estimator_comparison = {
        "enabled": _require_bool(t1_raw, "enabled"),
        "nominal_sfreq_hz": _require_float(
            t1_raw, "nominal_sfreq_hz", strictly_positive=True
        ),
        "base_lag_s": _require_float(t1_raw, "base_lag_s"),
        "marker_count": _require_int(t1_raw, "marker_count", min_value=4),
        "edge_margin_frac": _require_float(t1_raw, "edge_margin_frac", min_value=0.0),
        "span_coverage": t1_span,
        "jitter_ms": _require_float(t1_raw, "jitter_ms", min_value=0.0),
        "outlier_range_ms": [outlier_range[0], outlier_range[1]],
        "replicates": _require_int(t1_raw, "replicates", min_value=1),
        "duration_min_s": _require_float(t1_raw, "duration_min_s", strictly_positive=True),
        "duration_max_s": _require_float(t1_raw, "duration_max_s", strictly_positive=True),
        "duration_steps": _require_int(t1_raw, "duration_steps", min_value=2),
        "drift_min_ppm": _require_float(t1_raw, "drift_min_ppm", min_value=0.0),
        "drift_max_ppm": _require_float(t1_raw, "drift_max_ppm", min_value=0.0),
        "drift_steps": _require_int(t1_raw, "drift_steps", min_value=2),
        "audit_cells_per_combo": _require_int(
            t1_raw, "audit_cells_per_combo", min_value=1
        ),
        "modes": _require_choices(t1_raw, "modes", VALID_MODES),
        "estimators": _require_choices(t1_raw, "estimators", VALID_ESTIMATORS),
    }

    outputs = _require_mapping(data, "outputs")
    tables_raw = _require_mapping(outputs, "tables")
    tables = {key: _require_str(tables_raw, key) for key in REQUIRED_TABLE_KEYS}
    gt_stems_raw = _require_mapping(outputs, "gt_stems")
    gt_stems = {
        "s2_heatmap": _require_str(gt_stems_raw, "s2_heatmap"),
        "t1_estimator_comparison": _require_str(gt_stems_raw, "t1_estimator_comparison"),
    }
    workbook = _require_str(outputs, "workbook")

    manifests = _require_mapping(data, "manifests")
    outputs_manifest_name = _require_str(manifests, "outputs")

    execution_raw = _require_mapping(data, "execution")
    execution = {
        "on_error": _require_str(execution_raw, "on_error"),
        "retry": _require_bool(execution_raw, "retry"),
        "cache": _require_bool(execution_raw, "cache"),
        "resume": _require_bool(execution_raw, "resume"),
    }

    return SyncBenchmarkConfig(
        config_path=config_path,
        benchmark_id=benchmark_id,
        kind=kind,
        seed=seed,
        output_root=output_root,
        manifest_root=manifest_root,
        s1_e2e=s1_e2e,
        s2_heatmap=s2_heatmap,
        s3_contracts=s3_contracts,
        t1_estimator_comparison=t1_estimator_comparison,
        tables=tables,
        gt_stems=gt_stems,
        workbook=workbook,
        outputs_manifest_name=outputs_manifest_name,
        execution=execution,
    )


def load_sync_viz_config(path: str | Path) -> SyncVizConfig:
    """Load and validate a Sync benchmark visualization YAML configuration."""
    config_path = Path(path).expanduser().resolve()
    data = _load_yaml_mapping(config_path)

    viz = _require_mapping(data, "visualization")
    visualization_id = _require_str(viz, "id")
    kind = _require_str(viz, "kind")
    if kind != "sync_validation":
        raise ValueError(f"Unsupported visualization.kind: {kind!r}")

    paths = _require_mapping(data, "paths")
    benchmark_root = _resolve_path(
        _require_str(paths, "benchmark_root"), config_path.parent
    )
    outputs_manifest = _resolve_path(
        _require_str(paths, "outputs_manifest"), config_path.parent
    )
    output_root = _resolve_path(_require_str(paths, "output_root"), config_path.parent)
    manifest_root = _resolve_path(
        _require_str(paths, "manifest_root"), config_path.parent
    )

    raw_figures = data.get("figures")
    if not isinstance(raw_figures, list) or not raw_figures:
        raise TypeError("Configuration key 'figures' must be a non-empty list.")
    figures: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in raw_figures:
        if not isinstance(item, Mapping):
            raise TypeError("Each entry in 'figures' must be a mapping.")
        fig_id = _require_str(item, "id")
        if fig_id in seen_ids:
            raise ValueError(f"Duplicate figure id in visualization config: {fig_id!r}")
        seen_ids.add(fig_id)
        fig_kind = _require_str(item, "kind")
        if fig_kind not in VALID_FIGURE_KINDS:
            raise ValueError(
                f"Unsupported figure kind {fig_kind!r}; expected one of {list(VALID_FIGURE_KINDS)}."
            )
        fig_entry = dict(item)
        fig_entry["id"] = fig_id
        fig_entry["kind"] = fig_kind
        figures.append(fig_entry)

    style_raw = _require_mapping(data, "style")
    palette = style_raw.get("palette")
    if (
        not isinstance(palette, list)
        or not palette
        or not all(isinstance(c, str) and c for c in palette)
    ):
        raise TypeError("style.palette must be a non-empty list of color strings.")
    status_palette_raw = _require_mapping(style_raw, "status_palette")
    status_palette = {
        "Pass": _require_str(status_palette_raw, "Pass"),
        "Fail": _require_str(status_palette_raw, "Fail"),
    }
    bad_padding_shadow = _require_str(style_raw, "bad_padding_shadow")

    hm_raw = _require_mapping(style_raw, "heatmap")
    heatmap = {
        "cmap": _require_str(hm_raw, "cmap"),
        "log_eps_ms": _require_float(hm_raw, "log_eps_ms", strictly_positive=True),
        "colorbar_ticks_ms": _require_float_list(
            hm_raw, "colorbar_ticks_ms", strictly_positive=True
        ),
        "contour_levels_ms": _require_float_list(
            hm_raw, "contour_levels_ms", strictly_positive=True
        ),
        "contour_color": _require_str(hm_raw, "contour_color"),
        "contour_linewidth_pt": _require_float(
            hm_raw, "contour_linewidth_pt", strictly_positive=True
        ),
        "colorbar_width_mm": _require_float(
            hm_raw, "colorbar_width_mm", strictly_positive=True
        ),
        "colorbar_pad_mm": _require_float(hm_raw, "colorbar_pad_mm", min_value=0.0),
        "cbar_label_offset_mm": _require_float(
            hm_raw, "cbar_label_offset_mm", min_value=0.0
        ),
    }
    for key in ("font_family", "top_strip_background", "right_strip_background"):
        if key in hm_raw:
            heatmap[key] = _require_str(hm_raw, key)

    font_raw = _require_mapping(style_raw, "font")
    font = {
        "family": _require_str(font_raw, "family"),
        "axis_pt": _require_float(font_raw, "axis_pt", strictly_positive=True),
        "strip_pt": _require_float(font_raw, "strip_pt", strictly_positive=True),
        "tick_pt": _require_float(font_raw, "tick_pt", strictly_positive=True),
        "legend_pt": _require_float(font_raw, "legend_pt", strictly_positive=True),
        "annot_pt": _require_float(font_raw, "annot_pt", strictly_positive=True),
    }

    lw_raw = _require_mapping(style_raw, "line_width_pt")
    line_width_pt = {
        "default": _require_float(lw_raw, "default", strictly_positive=True),
        "mean": _require_float(lw_raw, "mean", strictly_positive=True),
        "reference": _require_float(lw_raw, "reference", strictly_positive=True),
    }

    geom_raw = _require_mapping(style_raw, "geometry_mm")
    panel_gap = _require_float_list(geom_raw, "panel_gap", min_value=0.0)
    if len(panel_gap) != 2:
        raise ValueError("style.geometry_mm.panel_gap must have exactly 2 values.")
    geometry_mm = {
        "panel_width": _require_float(geom_raw, "panel_width", strictly_positive=True),
        "panel_height": _require_float(
            geom_raw, "panel_height", strictly_positive=True
        ),
        "panel_gap": [panel_gap[0], panel_gap[1]],
        "strip_top_height": _require_float(
            geom_raw, "strip_top_height", strictly_positive=True
        ),
        "strip_right_width": _require_float(
            geom_raw, "strip_right_width", strictly_positive=True
        ),
        "strip_pad": _require_float(geom_raw, "strip_pad", min_value=0.0),
        "x_label_offset": _require_float(geom_raw, "x_label_offset", min_value=0.0),
        "y_label_offset": _require_float(geom_raw, "y_label_offset", min_value=0.0),
    }

    strips_raw = _require_mapping(style_raw, "strips")
    strips = {
        "top_background": _require_str(strips_raw, "top_background"),
        "right_background": _require_str(strips_raw, "right_background"),
        "text_color": _require_str(strips_raw, "text_color"),
        "font_weight": _require_str(strips_raw, "font_weight"),
    }

    axes_raw = _require_mapping(style_raw, "axes")
    axes = {
        "grid": _require_bool(axes_raw, "grid"),
        "show_top_right_spines": _require_bool(axes_raw, "show_top_right_spines"),
    }

    legend_raw = _require_mapping(style_raw, "legend")
    legend = {
        "show": _require_bool(legend_raw, "show"),
        "location": _require_str(legend_raw, "location"),
        "frame": _require_bool(legend_raw, "frame"),
        "frame_alpha": _require_float(legend_raw, "frame_alpha", min_value=0.0),
    }

    style = {
        "palette": list(palette),
        "status_palette": status_palette,
        "bad_padding_shadow": bad_padding_shadow,
        "heatmap": heatmap,
        "font": font,
        "line_width_pt": line_width_pt,
        "geometry_mm": geometry_mm,
        "strips": strips,
        "axes": axes,
        "legend": legend,
        "transparent": _require_bool(style_raw, "transparent"),
        "dpi": _require_int(style_raw, "dpi", min_value=72),
    }

    outputs_raw = _require_mapping(data, "outputs")
    fmt = _require_str(outputs_raw, "format").lower()
    if fmt not in VALID_OUTPUT_FORMATS:
        raise ValueError(
            f"Unsupported outputs.format {fmt!r}; expected one of {list(VALID_OUTPUT_FORMATS)}."
        )
    outputs = {
        "format": fmt,
        "formal_png": _require_bool(outputs_raw, "formal_png"),
        "filename_template": _require_str(outputs_raw, "filename_template"),
    }

    manifests_raw = _require_mapping(data, "manifests")
    manifests = {
        "figures": _require_str(manifests_raw, "figures"),
        "coverage": _require_str(manifests_raw, "coverage"),
    }

    execution_raw = _require_mapping(data, "execution")
    execution = {
        "on_error": _require_str(execution_raw, "on_error"),
        "retry": _require_bool(execution_raw, "retry"),
        "cache": _require_bool(execution_raw, "cache"),
        "resume": _require_bool(execution_raw, "resume"),
    }

    return SyncVizConfig(
        config_path=config_path,
        visualization_id=visualization_id,
        kind=kind,
        benchmark_root=benchmark_root,
        outputs_manifest=outputs_manifest,
        output_root=output_root,
        manifest_root=manifest_root,
        figures=tuple(figures),
        style=style,
        outputs=outputs,
        manifests=manifests,
        execution=execution,
    )


def trash_existing_paths(paths: Sequence[Path]) -> None:
    """Move existing output files to the OS Trash before replacement."""
    existing = [path for path in paths if path.exists()]
    if not existing:
        return
    trash_bin = shutil.which("trash")
    if trash_bin is None:
        raise RuntimeError(
            "Cannot overwrite existing outputs safely because the 'trash' utility is unavailable."
        )
    subprocess.run(
        [trash_bin, *[str(path) for path in existing]],
        check=True,
    )


def guard_planned_outputs(paths: Sequence[Path], *, overwrite: bool) -> None:
    """Enforce overwrite protection and Trash preservation for planned output files."""
    existing = [path for path in paths if path.exists()]
    if not existing:
        return
    if not overwrite:
        raise FileExistsError(
            f"Planned output exists; pass --overwrite to replace it: {existing[0]}"
        )
    trash_existing_paths(existing)


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Atomically write a DataFrame to CSV via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def atomic_write_pickle(obj: Any, path: Path) -> None:
    """Atomically serialize a Python object to pickle via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with tmp_path.open("wb") as handle:
            pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
