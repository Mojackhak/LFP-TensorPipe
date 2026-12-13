"""Python protocols and file I/O for the Sync ground-truth benchmark."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import tempfile
from typing import Any

import pandas as pd

DEFAULT_ROOT = Path("build/benchmarks/sync_validation")
VALID_STAGES: tuple[str, ...] = ("all", "paper", "s1", "s2", "s3", "t1")


@dataclass(frozen=True, slots=True)
class SyncBenchmarkConfig:
    """Compute configuration for the Sync ground-truth benchmark."""

    benchmark_id: str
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
    """Visualization configuration for Sync benchmark figures."""

    visualization_id: str
    benchmark_root: Path
    outputs_manifest: Path
    output_root: Path
    manifest_root: Path
    figures: tuple[dict[str, Any], ...]
    style: dict[str, Any]
    outputs: dict[str, Any]
    manifests: dict[str, str]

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


def sync_benchmark_config(output_root: Path = DEFAULT_ROOT) -> SyncBenchmarkConfig:
    """Construct the S1–S3 and tutorial experiments with independent settings."""
    root = output_root.resolve()
    return SyncBenchmarkConfig(
        output_root=root,
        manifest_root=root / "manifest",
        benchmark_id="sync-ground-truth",
        seed=20261129,
        s1_e2e={
            "enabled": True,
            "duration_s": 180.0,
            "nominal_sfreq_hz": [250.0, 418.4, 500.0],
            "true_lags_s": [3.427, -2.185],
            "drift_ppm": [0.0, -200.0, 200.0, -1000.0, 1000.0, -5000.0, 5000.0],
            "beta_freq_hz": 20.0,
            "audio_sfreq_hz": 48000,
            "marker_count": 8,
            "pathways": ["waveform_audio", "annotations_csv"],
            "modes": ["lag_only", "lag_and_sfreq"],
            "representative_sfreq_hz": 418.4,
            "representative_drift_ppm": 5000.0,
        },
        s2_heatmap={
            "enabled": True,
            "nominal_sfreq_hz": 500.0,
            "base_lag_s": 3.0,
            "marker_count": 8,
            "edge_margin_frac": 0.05,
            "replicates": 200,
            "drift_min_ppm": 0.0,
            "drift_max_ppm": 5000.0,
            "drift_steps": 100,
            "duration_min_s": 30.0,
            "duration_max_s": 600.0,
            "duration_steps": 100,
            "audit_cells": 500,
            "modes": ["lag_only", "lag_and_sfreq"],
            "scenarios": [
                {"label": "σ = 0 ms | Span 20%", "jitter_ms": 0.0, "span_coverage": 0.2},
                {"label": "σ = 0 ms | Span 90%", "jitter_ms": 0.0, "span_coverage": 0.9},
                {"label": "σ = 10 ms | Span 20%", "jitter_ms": 10.0, "span_coverage": 0.2},
                {"label": "σ = 10 ms | Span 90%", "jitter_ms": 10.0, "span_coverage": 0.9},
            ],
        },
        s3_contracts={
            "enabled": True,
            "nominal_sfreq_hz": [250.0, 418.4, 500.0],
            "fractional_shift_steps": 20,
        },
        t1_estimator_comparison={
            "enabled": True,
            "nominal_sfreq_hz": 500.0,
            "base_lag_s": 3.0,
            "marker_count": 8,
            "edge_margin_frac": 0.05,
            "span_coverage": 0.9,
            "jitter_ms": 2.0,
            "outlier_range_ms": [100.0, 250.0],
            "replicates": 200,
            "duration_min_s": 30.0,
            "duration_max_s": 600.0,
            "duration_steps": 100,
            "drift_min_ppm": 0.0,
            "drift_max_ppm": 5000.0,
            "drift_steps": 100,
            "audit_cells_per_combo": 50,
            "modes": ["lag_only", "lag_and_sfreq"],
            "estimators": ["ols", "median", "reweighted_lts"],
        },
        tables={
            "contracts": "sync_contract_checks.csv",
            "e2e_recovery": "sync_e2e_recovery.csv",
            "e2e_traces": "sync_e2e_traces.pkl",
            "s2_heatmap_grid": "sync_s2_heatmap_grid.csv",
            "s2_equivalence_audit": "sync_s2_equivalence_audit.csv",
            "t1_estimator_heatmap_grid": "sync_t1_estimator_heatmap_grid.csv",
            "t1_estimator_summary": "sync_t1_estimator_summary.csv",
            "t1_equivalence_audit": "sync_t1_equivalence_audit.csv",
        },
        gt_stems={
            "s2_heatmap": "sync_s2_ground_truth",
            "t1_estimator_comparison": "sync_t1_ground_truth",
        },
        workbook="sync_benchmark_summary.xlsx",
        outputs_manifest_name="outputs.csv",
    )


def sync_viz_config(benchmark_root: Path = DEFAULT_ROOT) -> SyncVizConfig:
    """Use the same benchmark manifest for the figure specs and standalone plots."""
    root = benchmark_root.resolve()
    out = root / "figures"
    return SyncVizConfig(
        benchmark_root=root,
        output_root=out,
        manifest_root=out / "manifest",
        outputs_manifest=root / "manifest" / "outputs.csv",
        visualization_id="sync-validation",
        figures=(
            {
                "id": "drift_heatmap_main",
                "kind": "drift_heatmap",
                "scope": "paper",
                "panel_var": "Scenario",
                "facet_var": "Mode",
            },
            {
                "id": "e2e_traces_time",
                "kind": "e2e_traces",
                "scope": "paper",
                "panel_var": "LagCase",
                "facet_var": "SignalView",
                "signal_views": ["Head boundary (0–5 s)", "Late transient (165 s)"],
                "x_label": "Time (s)",
                "y_label": "LFP (µV)",
                "legend_loc": "outside_bottom",
                "legend_ncol": 2,
            },
            {
                "id": "e2e_traces_psd",
                "kind": "e2e_traces",
                "scope": "paper",
                "panel_var": "LagCase",
                "facet_var": "SignalView",
                "signal_views": ["Beta PSD (19.6–20.4 Hz)"],
                "x_label": "Frequency (Hz)",
                "y_label": "PSD (dB)",
                "legend_loc": "outside_bottom",
                "legend_ncol": 2,
            },
            {
                "id": "contract_matrix",
                "kind": "contract_matrix",
                "scope": "paper",
                "panel_var": "NominalSfreq",
                "facet_var": "Pathway",
            },
            {
                "id": "estimator_comparison_heatmap",
                "kind": "estimator_comparison_heatmap",
                "scope": "tutorial",
                "panel_var": "Estimator",
                "facet_var": "Mode",
            },
        ),
        style={
            "palette": ["#F2000E", "#0E6AAF", "#0CA228", "#E87000", "#884392"],
            "status_palette": {"Pass": "#1B9E77", "Fail": "#E66101"},
            "bad_padding_shadow": "#F2000E26",
            "heatmap": {
                "cmap": "viridis",
                "log_eps_ms": 0.01,
                "colorbar_ticks_ms": [1.0, 5.0, 10.0, 50.0, 100.0, 500.0, 2000.0],
                "contour_levels_ms": [5.0, 20.0, 100.0],
                "contour_color": "white",
                "contour_linewidth_pt": 0.6,
                "colorbar_width_mm": 3.0,
                "colorbar_pad_mm": 2.0,
                "cbar_label_offset_mm": 8.0,
                "font_family": "Arial Unicode MS",
                "top_strip_background": "#D7E3E0",
                "right_strip_background": "#E3DCCF",
            },
            "font": {
                "family": "Arial",
                "axis_pt": 7.0,
                "strip_pt": 7.0,
                "tick_pt": 6.0,
                "legend_pt": 7.0,
                "annot_pt": 6.0,
            },
            "line_width_pt": {"default": 0.6, "mean": 1.0, "reference": 0.6},
            "geometry_mm": {
                "panel_width": 30.0,
                "panel_height": 25.0,
                "panel_gap": [3.0, 3.0],
                "strip_top_height": 4.5,
                "strip_right_width": 4.5,
                "strip_pad": 2.0,
                "x_label_offset": 5.0,
                "y_label_offset": 7.0,
            },
            "strips": {
                "top_background": "#E3DCCF",
                "right_background": "#D7E3E0",
                "text_color": "black",
                "font_weight": "bold",
            },
            "axes": {"grid": False, "show_top_right_spines": False},
            "legend": {"show": True, "location": "best", "frame": True, "frame_alpha": 0.9},
            "transparent": True,
            "dpi": 600,
        },
        outputs={
            "format": "pdf",
            "formal_png": False,
            "filename_template": "validation-{VisualizationID}_figure-{FigureID}.{Format}",
        },
        manifests={"figures": "figures.csv", "coverage": "coverage.csv"},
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
