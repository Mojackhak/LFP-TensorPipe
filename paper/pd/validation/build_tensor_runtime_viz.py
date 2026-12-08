"""Render Build Tensor 60 s runtime benchmark PDFs following PLOT_PARAMETERS.md."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from ..viz import visualpaper as vp

NPG_COLORS = ("#E64B35", "#4DBBD5", "#00A087", "#3C5488")

DEFAULT_BENCHMARK_ROOT = Path(
    "/Volumes/VAL/pd/summary/benchmarks/build_tensor/mac_mini_macos/60s"
)
DEFAULT_OUTPUT_DIR = Path(
    "/Volumes/VAL/pd/summary/benchmarks/build_tensor/mac_mini_macos/figures"
)

DPI = 600
TOP_STRIP_STYLE = {
    "strip_top_height_mm": 4.5,
    "strip_pad_mm": 2.0,
    "label_fontsize": 7,
    "label_fontweight": "bold",
    "label_top_bg_color": "#D7E3E0",
    "label_text_color": "black",
}
RC_STYLE = {
    "font.family": "Arial Unicode MS",
    "font.size": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
    "axes.unicode_minus": False,
}


@dataclass(frozen=True)
class MetricRowSpec:
    label: str
    family: str
    selection: str
    spectral_method: str | None = "morlet"
    burst_method: str | None = None
    fit_mode: str | None = None
    selected_channels: int | None = None
    selected_pairs: int | None = None
    bands: str | None = None
    gc_lags: int | None = None
    emphasize: bool = False


FAMILY_COLORS = {
    "Local": NPG_COLORS[0],
    "Undirected": NPG_COLORS[1],
    "Directed": NPG_COLORS[2],
    "Combined": NPG_COLORS[3],
}

METRIC_ROWS: tuple[MetricRowSpec, ...] = (
    MetricRowSpec("Raw Power", "Local", "raw_power", selected_channels=8),
    MetricRowSpec(
        "Burst (Hilbert)",
        "Local",
        "burst",
        spectral_method=None,
        burst_method="hilbert",
        selected_channels=8,
        bands="beta",
    ),
    MetricRowSpec(
        "SpecParam (fixed)",
        "Local",
        "periodic_aperiodic",
        fit_mode="fixed",
        selected_channels=8,
    ),
    MetricRowSpec(
        "SpecParam (knee)",
        "Local",
        "periodic_aperiodic",
        fit_mode="knee",
        selected_channels=8,
    ),
    MetricRowSpec(
        "SpecParam (fixed floor)",
        "Local",
        "periodic_aperiodic",
        fit_mode="fixed_floor",
        selected_channels=8,
    ),
    MetricRowSpec("Coherence", "Undirected", "coherence", selected_pairs=6),
    MetricRowSpec("|ImCoh|", "Undirected", "imcoh_abs", selected_pairs=6),
    MetricRowSpec("PLV", "Undirected", "plv", selected_pairs=6),
    MetricRowSpec("ciPLV", "Undirected", "ciplv", selected_pairs=6),
    MetricRowSpec("PLI", "Undirected", "pli", selected_pairs=6),
    MetricRowSpec("wPLI", "Undirected", "wpli", selected_pairs=6),
    MetricRowSpec(
        "All 6 undirected",
        "Undirected",
        "undirected",
        selected_pairs=6,
        emphasize=True,
    ),
    MetricRowSpec("PSI", "Directed", "psi", selected_pairs=6, bands="beta"),
    MetricRowSpec("TRGC", "Directed", "trgc", selected_pairs=6, gc_lags=20),
    MetricRowSpec(
        "All 11 (fixed)",
        "Combined",
        "all",
        burst_method="hilbert",
        fit_mode="fixed",
        selected_channels=8,
        selected_pairs=6,
        bands="beta",
        gc_lags=20,
        emphasize=True,
    ),
    MetricRowSpec(
        "All 11 (fixed floor)",
        "Combined",
        "all",
        burst_method="hilbert",
        fit_mode="fixed_floor",
        selected_channels=8,
        selected_pairs=6,
        bands="beta",
        gc_lags=20,
        emphasize=True,
    ),
)


def _load_runs(benchmark_root: Path) -> pd.DataFrame:
    single = pd.read_csv(benchmark_root / "single_runs.csv")
    group = pd.read_csv(benchmark_root / "group_runs.csv")
    frame = pd.concat([single, group], ignore_index=True)
    frame = frame.loc[frame["status"] == "ok"].copy()
    frame["time_resolution_num"] = pd.to_numeric(
        frame["time_resolution_s"], errors="coerce"
    )
    return frame


def _select_elapsed(
    df: pd.DataFrame,
    *,
    selection: str,
    sfreq_hz: int = 500,
    slots: int = 9,
    spectral_method: str | None = "morlet",
    burst_method: str | None = None,
    time_resolution_s: float | None = 0.5,
    requested_hop_s: float | None = 0.1,
    freq_step_hz: float | None = 1.0,
    selected_channels: int | None = None,
    selected_pairs: int | None = None,
    bands: str | None = None,
    fit_mode: str | None = None,
    gc_lags: int | None = None,
) -> np.ndarray:
    mask = (
        (df["selection"] == selection)
        & (df["sfreq_hz"] == sfreq_hz)
        & (df["slots"] == slots)
    )
    if spectral_method is None:
        mask &= df["spectral_method"].isna()
    else:
        mask &= df["spectral_method"] == spectral_method
    if burst_method is None:
        mask &= df["burst_method"].isna()
    else:
        mask &= df["burst_method"] == burst_method
    if time_resolution_s is None:
        mask &= df["time_resolution_num"].isna()
    else:
        mask &= np.isclose(df["time_resolution_num"], time_resolution_s)
    if requested_hop_s is None:
        mask &= df["requested_hop_s"].isna()
    else:
        mask &= np.isclose(df["requested_hop_s"], requested_hop_s)
    if freq_step_hz is None:
        mask &= df["freq_step_hz"].isna()
    else:
        mask &= np.isclose(df["freq_step_hz"], freq_step_hz)
    if selected_channels is None:
        mask &= df["selected_channels"].isna()
    else:
        mask &= df["selected_channels"] == selected_channels
    if selected_pairs is None:
        mask &= df["selected_pairs"].isna()
    else:
        mask &= df["selected_pairs"] == selected_pairs
    if bands is None:
        mask &= df["bands"].isna()
    else:
        mask &= df["bands"] == bands
    if fit_mode is None:
        mask &= df["fit_mode"].isna()
    else:
        mask &= df["fit_mode"] == fit_mode
    if gc_lags is None:
        mask &= df["gc_lags"].isna()
    else:
        mask &= df["gc_lags"] == gc_lags

    matched = df.loc[mask].sort_values("repeat")
    cases = matched["case"].unique().tolist()
    if len(cases) != 1 or len(matched) != 3:
        raise ValueError(
            f"Expected 1 case with 3 repeats for selection={selection!r}, "
            f"slots={slots}, fit_mode={fit_mode!r}; found cases={cases}, n={len(matched)}."
        )
    return matched["elapsed_s"].to_numpy(dtype=float)


def _setup_axes(ax: plt.Axes) -> plt.Axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.60)
    ax.spines["bottom"].set_linewidth(0.60)
    ax.tick_params(length=2.0, width=0.60, pad=1.2, labelsize=6)
    ax.grid(False)
    return ax


def _style_legend(legend) -> None:
    legend.set_zorder(10)
    frame = legend.get_frame()
    frame.set_facecolor("white")
    frame.set_edgecolor("#CCCCCC")
    frame.set_linewidth(0.60)


def _new_mm_figure(width_mm: float, height_mm: float):
    fig = plt.figure(figsize=(vp._mm_to_in(width_mm), vp._mm_to_in(height_mm)))
    fig.patch.set_alpha(0.0)

    def add_box(x_mm: float, y_mm: float, w_mm: float, h_mm: float) -> plt.Axes:
        return fig.add_axes(
            [
                x_mm / width_mm,
                y_mm / height_mm,
                w_mm / width_mm,
                h_mm / height_mm,
            ],
            facecolor="none",
        )

    return fig, add_box


def _save_pdf(fig: plt.Figure, destination: Path) -> Path:
    try:
        fig.savefig(
            destination,
            format="pdf",
            dpi=DPI,
            facecolor="none",
            bbox_inches="tight",
            pad_inches=vp._mm_to_in(1.0),
        )
    finally:
        plt.close(fig)
    return destination


def _render_metrics_panel(df: pd.DataFrame, destination: Path) -> Path:
    box_w_mm = 96.0
    box_h_mm = 25.0
    left_mm = 11.0
    bottom_mm = 18.0
    right_mm = 3.0
    top_mm = 9.0
    fig, add_box = _new_mm_figure(
        left_mm + box_w_mm + right_mm, bottom_mm + box_h_mm + top_mm
    )
    ax = _setup_axes(add_box(left_mm, bottom_mm, box_w_mm, box_h_mm))

    positions: list[float] = []
    x_cursor = 0.0
    prev_family: str | None = None
    for spec in METRIC_ROWS:
        if prev_family is not None and spec.family != prev_family:
            x_cursor += 0.55
        positions.append(x_cursor)
        x_cursor += 1.0
        prev_family = spec.family

    repeat_offsets = np.array([-0.14, 0.0, 0.14])
    for x_pos, spec in zip(positions, METRIC_ROWS, strict=True):
        is_burst = spec.selection == "burst"
        values = _select_elapsed(
            df,
            selection=spec.selection,
            spectral_method=spec.spectral_method,
            burst_method=spec.burst_method,
            time_resolution_s=None if is_burst else 0.5,
            requested_hop_s=None if is_burst else 0.1,
            freq_step_hz=None if is_burst else 1.0,
            selected_channels=spec.selected_channels,
            selected_pairs=spec.selected_pairs,
            bands=spec.bands,
            fit_mode=spec.fit_mode,
            gc_lags=spec.gc_lags,
        )
        med = float(np.median(values))
        color = FAMILY_COLORS[spec.family]
        fill_alpha = 0.40 if spec.emphasize else 0.25
        ax.bar(
            x_pos,
            med,
            width=0.68,
            color=to_rgba(color, fill_alpha),
            edgecolor=color,
            linewidth=0.60,
            zorder=2,
        )
        ax.scatter(
            x_pos + repeat_offsets,
            values,
            s=4.0,
            color=color,
            edgecolors="none",
            alpha=0.90,
            zorder=3,
        )
        ax.text(
            x_pos,
            max(float(np.max(values)), med) + 0.65,
            f"{med:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.0,
            color="#222222",
        )

    ax.set_xticks(positions)
    tick_labels = ax.set_xticklabels(
        [spec.label for spec in METRIC_ROWS],
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    for label, spec in zip(tick_labels, METRIC_ROWS, strict=True):
        if spec.emphasize:
            label.set_fontweight("bold")
    ax.set_xlim(positions[0] - 0.65, positions[-1] + 0.65)
    ax.set_ylim(0.0, 28.0)
    ax.set_yticks((0, 5, 10, 15, 20, 25))
    ax.set_ylabel("Wall time (s)", labelpad=4.0)

    handles = [
        Patch(
            facecolor=to_rgba(color, 0.25),
            edgecolor=color,
            linewidth=0.60,
            label=family,
        )
        for family, color in FAMILY_COLORS.items()
    ]
    legend = ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.97),
        ncol=4,
        fontsize=7,
        frameon=True,
        framealpha=0.90,
        handlelength=1.0,
        handletextpad=0.35,
        columnspacing=0.9,
        borderpad=0.30,
    )
    _style_legend(legend)

    vp._add_strips_mm(
        fig,
        np.array([[ax]]),
        col_labels=["Metric runtime (60 s, 75% CPU)"],
        **TOP_STRIP_STYLE,
    )
    return _save_pdf(fig, destination)


def _render_cpu_scaling_panel(df: pd.DataFrame, destination: Path) -> Path:
    box_w_mm = 30.0
    box_h_mm = 25.0
    left_mm = 11.0
    bottom_mm = 10.0
    right_mm = 4.0
    top_mm = 9.0
    fig, add_box = _new_mm_figure(
        left_mm + box_w_mm + right_mm, bottom_mm + box_h_mm + top_mm
    )
    ax = _setup_axes(add_box(left_mm, bottom_mm, box_w_mm, box_h_mm))

    slots_grid = (1, 3, 6, 9, 12)
    series_specs = (
        (
            "All 11 (fixed)",
            dict(
                selection="all",
                burst_method="hilbert",
                fit_mode="fixed",
                selected_channels=8,
                selected_pairs=6,
                bands="beta",
                gc_lags=20,
            ),
        ),
        ("TRGC", dict(selection="trgc", selected_pairs=6, gc_lags=20)),
        ("All 6 undirected", dict(selection="undirected", selected_pairs=6)),
        ("PSI", dict(selection="psi", selected_pairs=6, bands="beta")),
    )

    ax.axvline(9, color="#404040", linewidth=0.60, linestyle=":", alpha=0.60, zorder=1)
    for idx, (label, kwargs) in enumerate(series_specs):
        color = NPG_COLORS[idx]
        medians = []
        for slot in slots_grid:
            vals = _select_elapsed(df, slots=slot, **kwargs)
            medians.append(float(np.median(vals)))
            ax.scatter(
                np.full(len(vals), slot, dtype=float),
                vals,
                s=3.5,
                color=color,
                edgecolors="none",
                alpha=0.55,
                zorder=2,
            )
        ax.plot(
            slots_grid,
            medians,
            color=color,
            linewidth=1.00,
            marker="o",
            markersize=2.6,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.35,
            label=label,
            zorder=3,
        )

    ax.set_xlim(0.2, 12.8)
    ax.set_xticks(slots_grid)
    ax.set_ylim(0.0, 84.0)
    ax.set_yticks((0, 20, 40, 60, 80))
    ax.set_xlabel("CPU slots (12-core host)", labelpad=3.0)
    ax.set_ylabel("Wall time (s)", labelpad=4.0)

    legend = ax.legend(
        loc="upper right",
        fontsize=7,
        frameon=True,
        framealpha=0.90,
        handlelength=1.2,
        handletextpad=0.35,
        borderpad=0.30,
        labelspacing=0.22,
    )
    _style_legend(legend)

    vp._add_strips_mm(
        fig,
        np.array([[ax]]),
        col_labels=["CPU scaling"],
        **TOP_STRIP_STYLE,
    )
    return _save_pdf(fig, destination)


def _render_parameter_scaling_panel(df: pd.DataFrame, destination: Path) -> Path:
    widths_mm: Sequence[float] = (30.0, 25.0, 25.0, 28.5)
    gap_mm = 3.0
    box_h_mm = 25.0
    left_mm = 11.0
    bottom_mm = 10.0
    right_mm = 3.0
    top_mm = 9.0
    total_w_mm = left_mm + sum(widths_mm) + gap_mm * (len(widths_mm) - 1) + right_mm
    fig, add_box = _new_mm_figure(total_w_mm, bottom_mm + box_h_mm + top_mm)

    metrics = (
        ("TRGC", "trgc", dict(selected_pairs=6, gc_lags=20)),
        (
            "SpecParam (fixed)",
            "periodic_aperiodic",
            dict(selected_channels=8, fit_mode="fixed"),
        ),
        ("Coherence", "coherence", dict(selected_pairs=6)),
    )

    facets = (
        (
            "Hop (s)",
            (
                ("0.1", dict(requested_hop_s=0.1)),
                ("0.05", dict(requested_hop_s=0.05)),
                ("0.025", dict(requested_hop_s=0.025)),
            ),
        ),
        (
            "Freq. step (Hz)",
            (
                ("1.0", dict(freq_step_hz=1.0)),
                ("0.5", dict(freq_step_hz=0.5)),
            ),
        ),
        (
            "Method",
            (
                ("Morlet", dict(spectral_method="morlet")),
                ("Multitaper", dict(spectral_method="multitaper")),
            ),
        ),
        (
            "Sample rate (Hz)",
            (
                ("250", dict(sfreq_hz=250)),
                ("500", dict(sfreq_hz=500)),
            ),
        ),
    )

    bar_width = 0.24
    bar_offsets = (-0.26, 0.0, 0.26)
    repeat_jitter = np.array([-0.05, 0.0, 0.05])
    axes: list[plt.Axes] = []
    x_cursor = left_mm

    for col_idx, ((strip_title, levels), width_mm) in enumerate(
        zip(facets, widths_mm, strict=True)
    ):
        ax = _setup_axes(add_box(x_cursor, bottom_mm, width_mm, box_h_mm))
        axes.append(ax)
        x_cursor += width_mm + gap_mm

        x_positions = np.arange(len(levels), dtype=float)
        for level_idx, (_, override) in enumerate(levels):
            for metric_idx, (metric_label, selection, base_kwargs) in enumerate(metrics):
                query = dict(base_kwargs)
                query.update(override)
                vals = _select_elapsed(df, selection=selection, **query)
                med = float(np.median(vals))
                color = NPG_COLORS[metric_idx]
                center = x_positions[level_idx] + bar_offsets[metric_idx]
                ax.bar(
                    center,
                    med,
                    width=bar_width,
                    color=to_rgba(color, 0.25),
                    edgecolor=color,
                    linewidth=0.60,
                    label=metric_label if (col_idx == 3 and level_idx == 0) else None,
                    zorder=2,
                )
                ax.scatter(
                    center + repeat_jitter,
                    vals,
                    s=3.5,
                    color=color,
                    edgecolors="none",
                    alpha=0.88,
                    zorder=3,
                )

        ax.set_xlim(-0.55, len(levels) - 0.45)
        ax.set_xticks(x_positions)
        ax.set_xticklabels([lvl_label for lvl_label, _ in levels])
        ax.set_ylim(0.0, 45.0)
        ax.set_yticks((0, 10, 20, 30, 40))
        if col_idx == 0:
            ax.set_ylabel("Wall time (s)", labelpad=4.0)
        else:
            ax.tick_params(axis="y", labelleft=False)

    legend = axes[-1].legend(
        loc="upper right",
        fontsize=7,
        frameon=True,
        framealpha=0.90,
        handlelength=1.0,
        handletextpad=0.35,
        borderpad=0.30,
        labelspacing=0.22,
    )
    _style_legend(legend)

    vp._add_strips_mm(
        fig,
        np.array([axes]),
        col_labels=[title for title, _ in facets],
        **TOP_STRIP_STYLE,
    )
    return _save_pdf(fig, destination)


def render(benchmark_root: Path, output_dir: Path) -> list[Path]:
    df = _load_runs(benchmark_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(RC_STYLE):
        return [
            _render_metrics_panel(df, output_dir / "runtime_metrics_60s.pdf"),
            _render_cpu_scaling_panel(df, output_dir / "runtime_cpu_scaling.pdf"),
            _render_parameter_scaling_panel(
                df, output_dir / "runtime_parameter_scaling.pdf"
            ),
        ]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK_ROOT,
        help="Path to the 60 s Build Tensor benchmark directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for exported transparent vector PDF panels.",
    )
    args = parser.parse_args(argv)
    for path in render(args.benchmark, args.output):
        print(path)


if __name__ == "__main__":
    main()
