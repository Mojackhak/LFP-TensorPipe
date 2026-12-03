"""Render Periodic smoothing boxplots from the SpecParam seed metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from ..viz import visualpaper as vp
from .spectral_paths import SPECPARAM_ARCHIVE
from .specparam_benchmark import CONDITIONS, PERIODIC_SMOOTHING_CASES, SEED_COUNT, SMOOTHING
from .specparam_smoothing_seed import (
    METRICS, RATE_METRICS, RECOVERY_METRICS, SEED_METRICS_TABLE, SHAPE_TIMING_METRICS,
)
from .specparam_steady import SMOOTHING_COLORS
from .specparam_viz import FONT, RIGHT_STRIP_COLOR
from .spectral_viz import DPI, TOP_STRIP_STYLE, _save_pdf, _setting_label


LABELS = {
    "within_seed_prefit_error_sd_db": "Within-seed\nprefit SD (dB)",
    "steady_mae_db": "Full-band MAE\n(dB)",
    "beta_mae_db": "Beta MAE\n(dB)",
    "dual_peak_rate": "Dual-peak hit\n(%)",
    "qc_retained_fraction": "QC retained\n(%)",
    "mean_width_bias_hz": "Peak width bias\n(Hz)",
    "mean_valley_depth_loss_db": "Valley depth loss\n(dB)",
    "t50_bias_s": "$t_{50}$ bias\n(s)",
    "broadening_10_90_s": "10–90%\nbroadening (s)",
}


def _axis_limits(frame):
    limits = {}
    for metric in METRICS:
        values = frame[metric].dropna()
        lower, upper = values.min(), values.max()
        if metric in SHAPE_TIMING_METRICS:
            lower, upper = min(lower, 0.), max(upper, 0.)
        pad = 0.06 * (upper - lower) if upper > lower else 0.1
        limits[metric] = (lower - pad, upper + pad)
    return limits


def _metric_boxplot(axis, frame, metric, limits, jitter):
    groups = [frame.loc[frame["smoothing"] == label, ["seed", metric]].dropna() for label in SMOOTHING]
    positions = np.arange(len(groups))
    boxes = axis.boxplot(
        [group[metric].to_numpy() for group in groups], positions=positions, widths=0.55, whis=1.5,
        showfliers=False, patch_artist=True, manage_ticks=False,
        medianprops={"linewidth": 0.60}, boxprops={"linewidth": 0.60},
        capprops={"linewidth": 0.60}, whiskerprops={"linewidth": 0.60},
    )
    for index, (color, group) in enumerate(zip(SMOOTHING_COLORS, groups, strict=True)):
        boxes["boxes"][index].set_facecolor(to_rgba(color, 0.25))
        boxes["boxes"][index].set_edgecolor(color)
        boxes["medians"][index].set_color(color)
        for handle in (*boxes["whiskers"][2 * index:2 * index + 2], *boxes["caps"][2 * index:2 * index + 2]):
            handle.set_color(color)
        seed = group["seed"].to_numpy(dtype=int)
        axis.scatter(index + jitter[seed - 1], group[metric], color=color, alpha=0.72,
                     s=5, linewidths=0, zorder=3)
    if metric in SHAPE_TIMING_METRICS:
        axis.axhline(0, color="#000000", linestyle="--", lw=0.60, zorder=0)
    axis.set_xlim(-0.5, len(groups) - 0.5)
    axis.set_xticks(positions, ["" if len(group) == SEED_COUNT else f"n={len(group)}" for group in groups])
    axis.set_ylim(*limits[metric])
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=metric in RATE_METRICS))
    axis.tick_params(width=0.60, labelsize=6)
    axis.tick_params(axis="x", labelsize=5.5)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_linewidth(0.60)


def _figure(frame, metrics, limits, conditions, path):
    fig, axes, layout = vp._init_box_figure(
        nrows=len(conditions), ncols=len(metrics), boxsize_mm=(6 * len(SMOOTHING), 25.),
        panel_gap_mm=(7., 5.), strip_top_height_mm=6.5, strip_right_width_mm=4.5,
        strip_pad_mm=2., axis_label_fontsize=7, dpi=DPI, font_family=FONT, transparent=True,
    )
    jitter = np.linspace(-0.18, 0.18, SEED_COUNT)
    for panels, (_, duration, _) in zip(axes, conditions, strict=True):
        window = frame.loc[frame["resolution_s"] == duration]
        for axis, metric in zip(panels, metrics, strict=True):
            _metric_boxplot(axis, window, metric, limits, jitter)
    vp._add_strips_mm(
        fig, axes, col_labels=[LABELS[metric] for metric in metrics],
        row_labels=[_setting_label(*condition) for condition in conditions],
        label_right_bg_color=RIGHT_STRIP_COLOR, strip_right_width_mm=4.5,
        **(TOP_STRIP_STYLE | {"strip_top_height_mm": 6.5}),
    )
    handles = [
        Patch(facecolor=to_rgba(color, 0.25), edgecolor=color, linewidth=0.60, label=label)
        for color, label in zip(SMOOTHING_COLORS, SMOOTHING, strict=True)
    ]
    left, bottom, right, _ = layout["rect"]
    fig.legend(
        handles=handles, bbox_to_anchor=((left + right) / 2, bottom - 5.5 / (25.4 * fig.get_figheight())),
        loc="upper center", ncol=len(handles), fontsize=6, frameon=False, title=conditions[0][0].title(),
        title_fontsize=6, columnspacing=1.3, handlelength=1.25,
    )
    _save_pdf(fig, path)


def render(table: Path, output: Path) -> list[Path]:
    frame = pd.read_csv(table)
    frame[list(RATE_METRICS)] *= 100
    limits = _axis_limits(frame)
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context({
        "pdf.fonttype": 42, "font.family": FONT, "savefig.facecolor": "none",
        "savefig.edgecolor": "none", "savefig.transparent": False,
    }):
        for method in ("morlet", "multitaper"):
            data = frame.loc[frame["method"] == method]
            windows = set(data["resolution_s"])
            conditions = [CONDITIONS[case] for case in PERIODIC_SMOOTHING_CASES
                          if CONDITIONS[case][0] == method and CONDITIONS[case][1] in windows]
            for suffix, metrics in (("recovery", RECOVERY_METRICS), ("shape_timing", SHAPE_TIMING_METRICS)):
                path = output / f"spectral_periodic_smoothing_{method}_seed_{suffix}.pdf"
                _figure(data, metrics, limits, conditions, path)
                paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path)
    parser.add_argument(
        "--output", type=Path, default=SPECPARAM_ARCHIVE / "figures",
        help="PDF directory (default: %(default)s)",
    )
    args = parser.parse_args()
    for path in render(args.tables / SEED_METRICS_TABLE, args.output):
        print(path)


if __name__ == "__main__":
    main()
