"""Render the eight S3 aperiodic parameter-difference figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from ..viz import visualpaper as vp
from .spectral_paths import SPECPARAM_ARCHIVE
from .spectral_s3 import ABLATION_CASES, CONDITIONS, MODES, SEED_COUNT, SMOOTHING
from .spectral_s3_aperiodic import APERIODIC_ARCHIVE, DISPLAY_PARAMETERS, PARAMETERS
from .spectral_s3_steady import SMOOTHING_COLORS
from .spectral_viz import DPI, TOP_STRIP_STYLE, _save_pdf, _setting_label


FONT = "Arial Unicode MS"
PARAMETER_LABELS = {
    "offset": "Offset error (dB)",
    "exponent": "Exponent error",
    "knee": "Knee k error",
    "knee_frequency": "Knee freq. error (Hz)",
    "floor": "Floor error (µV²/Hz)",
}
MODE_LIMITS = {
    "fixed": {"offset": 10., "exponent": 0.6},
    "knee": {"offset": 40., "exponent": 2.5, "knee": 1e6, "knee_frequency": 25.},
    "fixed_floor": {"offset": 10., "exponent": 1., "floor": 0.04},
}


def _excursion_midpoints(times, outside):
    edges = np.flatnonzero(np.diff(np.r_[False, outside, False]))
    return times[(edges[::2] + edges[1::2] - 1) // 2]


def _difference_figure(path, times, sampled, means, sems, counts, parameters, facets,
                       comparisons, limits, transition, *, legend_title=None):
    indices = [PARAMETERS.index(name) for name in parameters]
    column_labels = [PARAMETER_LABELS[name] for name in parameters]
    knee_scale = 1.0
    if "knee" in parameters and limits["knee"] >= 1e5:
        knee_order = int(np.floor(np.log10(limits["knee"])))
        knee_scale = 10.0 ** knee_order
        column_labels[parameters.index("knee")] += rf" ($\times 10^{{{knee_order}}}$)"
    fig, axes, layout = vp._init_box_figure(
        nrows=len(facets), ncols=len(parameters) + 1, boxsize_mm=(30., 25.),
        panel_gap_mm=(8., 3.), strip_top_height_mm=4.5, strip_right_width_mm=4.5,
        strip_pad_mm=2.0, x_label_text="Time (s)", y_label_text="",
        x_label_offset_mm=5.0, y_label_offset_mm=7.0, axis_label_fontsize=7,
        dpi=DPI, font_family=FONT, transparent=True,
    )
    shades = SMOOTHING_COLORS[:len(comparisons)]
    offset_id = PARAMETERS.index("offset")
    knee_frequency_id = PARAMETERS.index("knee_frequency")
    distinct_coverage = "knee_frequency" in parameters and np.any(counts[:, knee_frequency_id] != counts[:, offset_id])
    compare_handles = []
    has_overflow = False
    transition_center = np.mean(transition)
    for row, panels in enumerate(axes):
        native = sampled[row]
        t = times[native]
        masked_transition = (t >= transition[0]) & (t <= transition[1])
        for column, (name, parameter) in enumerate(zip(parameters, indices, strict=True)):
            axis = panels[column]
            limit = limits[name]
            axis.axhline(0, color="#555555", lw=0.50, ls=":", zorder=1)
            for index, (label, color) in enumerate(zip(comparisons, shades, strict=True)):
                mean = means[row, index, parameter, native]
                sem = sems[row, index, parameter, native]
                visible = np.isfinite(mean) & (np.abs(mean) <= limit)
                line, = axis.plot(t, np.where(visible, mean, np.nan), color=color, lw=0.8,
                                  label=label.replace(" - ", " − "), zorder=3)
                low = np.maximum(mean - sem, -limit)
                high = np.minimum(mean + sem, limit)
                axis.fill_between(t, low, high, where=low <= high, color=color, alpha=0.18, linewidth=0)
                isolated = visible & ~np.r_[False, visible[:-1]] & ~np.r_[visible[1:], False]
                axis.plot(t[isolated], mean[isolated], ls="none", marker="o", markersize=2,
                          color=color, zorder=3)
                for direction, marker in ((1, "^"), (-1, "v")):
                    positions = _excursion_midpoints(t, np.isfinite(mean) & (direction * mean > limit))
                    if positions.size:
                        has_overflow = True
                        axis.plot(positions, np.full(positions.size, direction * limit),
                                  ls="none", marker=marker, markersize=2.6, markeredgewidth=0,
                                  color=color, clip_on=False, zorder=4)
                if (row, column) == (0, 0):
                    compare_handles.append(line)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
            if name == "knee" and knee_scale != 1.0:
                axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / knee_scale:g}"))
            axis.set_ylim(-limit, limit)
            if name == "knee":
                row_means = means[row, :, parameter, native]
                finite = row_means[np.isfinite(row_means)]
                if finite.size:
                    outside = np.mean(np.abs(finite) > limit)
                    axis.text(0.97, 0.88, f"{outside:.1%} outside", transform=axis.transAxes,
                              ha="right", va="top", fontsize=5.5)
        coverage = panels[-1]
        offset_count = counts[row, offset_id, native]
        coverage.step(t, np.where(masked_transition, np.nan, offset_count),
                      color="#404040", lw=0.85, where="mid", clip_on=False)
        if distinct_coverage:
            derived = counts[row, knee_frequency_id, native]
            coverage.step(t, np.where(masked_transition, np.nan, derived),
                          color="#999999", ls="--", lw=0.8, where="mid", clip_on=False)
        coverage.set_ylim(0, SEED_COUNT)
        coverage.set_yticks([0, 10, 20])
        for axis in panels:
            axis.axvline(transition_center, color="#000000", lw=0.60, ls="--", zorder=2)
            axis.set_xlim(times[[0, -1]])
            axis.set_xticks([30, 60, 90])
            axis.tick_params(width=0.60, labelsize=6, bottom=row == len(facets) - 1,
                             labelbottom=row == len(facets) - 1)
            for side in ("top", "right"):
                axis.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                axis.spines[side].set_linewidth(0.60)
    vp._add_strips_mm(
        fig, axes, col_labels=[*column_labels, "Valid seeds"],
        row_labels=facets, label_right_bg_color="#E3DCCF", strip_right_width_mm=4.5,
        **TOP_STRIP_STYLE,
    )
    vp._draw_global_labels_and_title(fig, layout, x_label="Time (s)", y_label=None,
                                    axis_label_fontsize=7, title=None, font_family=FONT)
    x_label = next(item for item in fig.texts if item.get_text() == "Time (s)")
    legend_y = x_label.get_position()[1] - 3.7 / (25.4 * fig.get_figheight())
    if has_overflow:
        compare_handles.append(Line2D([], [], color="#404040", ls="none", marker="^",
                                      markersize=3, label="Out-of-range mean"))
    if distinct_coverage:
        compare_handles.extend((
            Line2D([], [], color="#404040", lw=0.85, label="Native parameter counts"),
            Line2D([], [], color="#999999", lw=0.8, ls="--", label="Knee frequency counts"),
        ))
    fig.legend(handles=compare_handles, bbox_to_anchor=(x_label.get_position()[0], legend_y),
               loc="upper center", ncol=min(4, len(compare_handles)), fontsize=6, frameon=False,
               columnspacing=1.4, handlelength=1.7, title=legend_title, title_fontsize=6)
    _save_pdf(fig, path)


def render(archive_path: Path, output: Path) -> list[Path]:
    with np.load(archive_path) as archive:
        times, sampled, transition = (archive[name] for name in ("times_s", "sampled", "transition_s"))
        means, sems, counts = (archive[f"baseline_{name}"] for name in ("mean", "sem", "counts"))
        smooth_mean, smooth_sem, smooth_count = (archive[f"smoothing_{name}"] for name in ("mean", "sem", "counts"))
        methods = archive["methods"]
        comparisons = archive["comparisons"].tolist()
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context({"pdf.fonttype": 42, "font.family": FONT, "savefig.facecolor": "none",
                         "savefig.edgecolor": "none", "savefig.transparent": False}):
        for index, mode in enumerate(MODES):
            group = comparisons[:1] if mode == "fixed_floor" else comparisons
            for method in ("morlet", "multitaper"):
                cases = np.flatnonzero(methods == method)
                facets = [_setting_label(*CONDITIONS[case]) for case in cases]
                path = output / f"spectral_aperiodic_{mode}_{method}_difference.pdf"
                _difference_figure(
                    path, times, sampled[cases], means[index, cases, :len(group)], sems[index, cases, :len(group)],
                    counts[index, cases], DISPLAY_PARAMETERS[mode], facets, group, MODE_LIMITS[mode], transition,
                )
                paths.append(path)
        for index, case in enumerate(ABLATION_CASES):
            method = CONDITIONS[case][0]
            path = output / f"spectral_aperiodic_smoothing_{method}_difference.pdf"
            _difference_figure(
                path, times, sampled[case][None], smooth_mean[index][None], smooth_sem[index][None],
                smooth_count[index][None], DISPLAY_PARAMETERS["fixed"], [_setting_label(*CONDITIONS[case])],
                SMOOTHING, MODE_LIMITS["fixed"], transition, legend_title="LFP-TensorPipe − truth",
            )
            paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "--output", type=Path, default=SPECPARAM_ARCHIVE / "figures",
        help="PDF directory (default: %(default)s)",
    )
    args = parser.parse_args()
    for path in render(args.data / APERIODIC_ARCHIVE, args.output):
        print(path)


if __name__ == "__main__":
    main()
