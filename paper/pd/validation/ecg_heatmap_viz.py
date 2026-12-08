"""Export the three ECG parameter heatmaps from a completed cell table."""

import argparse
from itertools import accumulate
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from cmcrameri import cm
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextPath

from .ecg_heatmap_stats import AXES, WAVEFORMS


CELL_MM = 2.5
PANEL_WIDTH, PANEL_HEIGHT = 8 * CELL_MM, 4 * CELL_MM
CANVAS_WIDTH, CANVAS_HEIGHT = 200.0, 74.0
GRID_X = 22.25
LABEL_GAP_MM = 1.2
PAGE_MARGIN_MM = 0.90
PANEL_GAPS = [
    1.2 if previous == current else 2.0
    for (_, _, previous), (_, _, current) in zip(WAVEFORMS, WAVEFORMS[1:])
]
PANEL_LEFT = tuple(accumulate((PANEL_WIDTH + gap for gap in PANEL_GAPS), initial=GRID_X))
GRID_RIGHT = PANEL_LEFT[-1] + PANEL_WIDTH
ROW_BOTTOM = (45.0, 32.0, 19.0)
STRIP_SIZE = 4.5
RIGHT_STRIP_WIDTH = 5.2
RIGHT_STRIP_X = GRID_RIGHT + 1.2
COLORBAR_X, COLORBAR_WIDTH = RIGHT_STRIP_X + RIGHT_STRIP_WIDTH + 1.0, 3.0
AMPLITUDE_Y = ROW_BOTTOM[0] + PANEL_HEIGHT + 2.0
GROUP_Y = AMPLITUDE_Y + STRIP_SIZE + 1.0
TOP_COLOR, RIGHT_COLOR, NA_COLOR = "#D7E3E0", "#E3DCCF", "#D9D9D9"

GROUPS = ((0, 0), (1, 2), (3, 4), (5, 6))
METHOD_LABELS = {
    "template": ("Template", "Minimum R-peak height (SD)", "Window (ms)"),
    "svd": ("SVD", "Minimum R-peak height (SD)", "SVD rank"),
    "perceive": ("Perceive", "Template crop threshold (µV)", "RR pass fraction"),
}
METRICS = ("r_peak_f1", "qrs_atten_db", "beta_reduction_db")
STRIP_LABELS = ("R-peak\nF1", "QRS\natten.", "β error\nreduct.")
COLORBAR_UNITS = ("", "dB", "dB")
GRID_KEYS = ("method", "scenario", "amplitude_uv", "y_index", "x_index")


def read_grid(table):
    cells = pd.read_csv(table, float_precision="round_trip").set_index(list(GRID_KEYS))
    expected = pd.MultiIndex.from_tuples([
        (method, scenario, amplitude, row, col)
        for method, (x_values, y_values) in AXES.items()
        for scenario, amplitude, _ in WAVEFORMS
        for row in range(len(y_values))
        for col in range(len(x_values))
    ], names=GRID_KEYS)
    if not cells.index.is_unique or len(cells) != len(expected) or not expected.isin(cells.index).all():
        raise ValueError("The figure cell table does not match the requested parameter grid.")
    values = cells.loc[expected, list(METRICS)]
    clean = values.index.get_level_values("amplitude_uv") == 0
    if not values.loc[clean, list(METRICS[:2])].isna().all().all():
        raise ValueError("Clean input must have undefined F1 and QRS attenuation.")
    if not np.isfinite(values.loc[~clean]).all().all() or not np.isfinite(values[METRICS[2]]).all():
        raise ValueError("The figure cell table contains missing or nonfinite applicable scores.")
    if not values.loc[~clean, METRICS[0]].between(0, 1).all():
        raise ValueError("F1 must be in [0, 1].")
    return values.sort_index()


def shared_scales(values):
    qrs = np.ceil(max(1, values[METRICS[1]].abs().max()))
    loss = np.ceil(max(1, -values[METRICS[2]].min()))
    gain = np.ceil(max(1, values[METRICS[2]].max()))
    return (
        (mpl.colormaps["viridis"], Normalize(0, 1), (0, 0.5, 1)),
        (cm.vik, TwoSlopeNorm(0, -qrs, qrs), (-qrs, 0, qrs)),
        (cm.vik, TwoSlopeNorm(0, -loss, gain), (-loss, 0, gain)),
    )


def axes_mm(fig, left, bottom, width, height):
    return fig.add_axes([left / CANVAS_WIDTH, bottom / CANVAS_HEIGHT, width / CANVAS_WIDTH, height / CANVAS_HEIGHT])


def text_mm(fig, x, y, label, **style):
    fig.text(x / CANVAS_WIDTH, y / CANVAS_HEIGHT, label, **style)


def strip(fig, left, bottom, width, height, label, color, rotation=0):
    ax = axes_mm(fig, left, bottom, width, height)
    ax.set_axis_off()
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="none", transform=ax.transAxes))
    if rotation == -90:
        font = FontProperties(size=7, weight="bold")
        mm_per_point = 25.4 / 72
        line_gap_mm = 0.38
        lines = label.splitlines()
        glyphs = [TextPath((0, 0), line, prop=font).get_extents() for line in lines]
        ink_width = sum(glyph.height for glyph in glyphs) * mm_per_point
        edge = left + (width - ink_width - line_gap_mm) / 2
        # After clockwise rotation the second line sits to the left of the first.
        for line, glyph in zip(reversed(lines), reversed(glyphs)):
            text_mm(
                fig, edge - glyph.ymin * mm_per_point,
                bottom + height / 2 + (glyph.xmin + glyph.xmax) * mm_per_point / 2,
                line, fontproperties=font, ha="left", va="baseline",
                rotation=rotation, rotation_mode="anchor",
            )
            edge += glyph.height * mm_per_point + line_gap_mm
        return
    ax.text(
        0.5, 0.5, label, transform=ax.transAxes, ha="center", va="center",
        fontsize=7, fontweight="bold",
    )


def panel(fig, col, row, matrix, x_values, y_values, cmap, norm):
    left = PANEL_LEFT[col]
    ax = axes_mm(fig, left, ROW_BOTTOM[row], PANEL_WIDTH, PANEL_HEIGHT)
    nx, ny = len(x_values), len(y_values)
    if col == 0 and row < 2:
        ax.add_patch(Rectangle((0, 0), nx, ny, facecolor=NA_COLOR, edgecolor="none"))
        ax.text(
            0.5, 0.5, "N/A", transform=ax.transAxes, ha="center", va="center",
            fontsize=6, color="#555555", zorder=4,
            bbox={"facecolor": NA_COLOR, "edgecolor": "none", "pad": 0.8},
        )
    else:
        ax.pcolormesh(np.arange(nx + 1), np.arange(ny + 1), matrix, cmap=cmap, norm=norm)
    ax.set_xlim(0, nx)
    ax.set_ylim(ny, 0)
    ax.vlines(np.arange(1, nx), 0, ny, color="black", linewidth=0.60, alpha=0.90)
    ax.hlines(np.arange(1, ny), 0, nx, color="black", linewidth=0.60, alpha=0.90)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    ax.set_xticks(np.arange(nx) + 0.5, x_values, rotation=90)
    ax.set_yticks(np.arange(ny) + 0.5, y_values)
    ax.tick_params(
        axis="y", left=col == 0, labelleft=col == 0, right=False,
        labelsize=6, length=2, width=1, pad=1,
    )
    ax.tick_params(
        axis="x", bottom=row == 2, labelbottom=row == 2, top=False,
        labelsize=6, length=2, width=1, pad=1,
    )
    return ax


def colorbar(fig, row, cmap, norm, ticks):
    ax = axes_mm(fig, COLORBAR_X, ROW_BOTTOM[row], COLORBAR_WIDTH, PANEL_HEIGHT)
    bar = ColorbarBase(ax, cmap=cmap, norm=norm, ticks=ticks, orientation="vertical", ticklocation="right")
    ax.set_title(COLORBAR_UNITS[row], fontsize=6, pad=1.5)
    bar.set_ticklabels([f"{tick:g}" for tick in ticks])
    bar.ax.tick_params(labelsize=6, length=1.05, width=0.60, pad=0.65)
    bar.outline.set_linewidth(0.60)
    bar.solids.set_edgecolor("face")
    bar.solids.set_rasterized(False)


def render_method(method, values, scales, output):
    title, x_label, y_label = METHOD_LABELS[method]
    x_values, y_values = AXES[method]
    fig = Figure(figsize=(CANVAS_WIDTH / 25.4, CANVAS_HEIGHT / 25.4), dpi=600)
    canvas = FigureCanvasAgg(fig)
    for start, stop in GROUPS:
        left = PANEL_LEFT[start]
        right = PANEL_LEFT[stop] + PANEL_WIDTH
        strip(fig, left, GROUP_Y, right - left, STRIP_SIZE, WAVEFORMS[start][2], TOP_COLOR)

    for col, (_, amplitude, _) in enumerate(WAVEFORMS):
        left = PANEL_LEFT[col]
        strip(fig, left, AMPLITUDE_Y, PANEL_WIDTH, STRIP_SIZE, f"{amplitude} uV", TOP_COLOR)

    panels = []
    for row, (metric, (cmap, norm, ticks)) in enumerate(zip(METRICS, scales)):
        for col, (scenario, amplitude, _) in enumerate(WAVEFORMS):
            matrix = values.loc[(method, scenario, amplitude), metric].to_numpy().reshape(len(y_values), len(x_values))
            panels.append(panel(fig, col, row, matrix, x_values, y_values, cmap, norm))
        strip(fig, RIGHT_STRIP_X, ROW_BOTTOM[row], RIGHT_STRIP_WIDTH, PANEL_HEIGHT, STRIP_LABELS[row], RIGHT_COLOR, -90)
        colorbar(fig, row, cmap, norm, ticks)

    text_mm(fig, GRID_X - 1.6, GROUP_Y + STRIP_SIZE / 2, title,
            fontsize=7, fontfamily="Arial", fontweight="bold", ha="right", va="center")
    grid_center = (ROW_BOTTOM[0] + PANEL_HEIGHT + ROW_BOTTOM[-1]) / 2
    canvas.draw()
    renderer = canvas.get_renderer()
    pixels_per_mm = fig.dpi / 25.4
    mm_per_point = 25.4 / 72

    def leading_edge_mm(tick):
        return TextPath((0, 0), tick.get_text(), prop=tick.get_fontproperties()).get_extents().xmin * mm_per_point

    # The leading edge of a 90 degree x tick is its bottom edge on the page.
    tick_bottom = min(
        tick.get_window_extent(renderer).ymin / pixels_per_mm + leading_edge_mm(tick)
        for ax in panels for tick in ax.get_xticklabels()
    )
    tick_left = min(
        tick.get_window_extent(renderer).xmin / pixels_per_mm + leading_edge_mm(tick)
        for ax in panels for tick in ax.get_yticklabels()
    )
    title_font = FontProperties(size=7)
    x_outline = TextPath((0, 0), x_label, prop=title_font).get_extents()
    y_outline = TextPath((0, 0), y_label, prop=title_font).get_extents()
    x_center = (GRID_X + GRID_RIGHT) / 2
    text_mm(
        fig, x_center - (x_outline.xmin + x_outline.xmax) * mm_per_point / 2,
        tick_bottom - LABEL_GAP_MM - x_outline.ymax * mm_per_point,
        x_label, fontproperties=title_font, ha="left", va="baseline",
    )
    text_mm(
        fig, tick_left - LABEL_GAP_MM + y_outline.ymin * mm_per_point,
        grid_center - (y_outline.xmin + y_outline.xmax) * mm_per_point / 2,
        y_label, fontproperties=title_font, rotation=90, rotation_mode="anchor",
        ha="left", va="baseline",
    )

    target = output / f"ecg_{method}_heatmap.pdf"
    with target.open("xb") as stream:
        fig.savefig(
            stream, format="pdf", dpi=600, transparent=True,
            bbox_inches="tight", pad_inches=PAGE_MARGIN_MM / 25.4,
            metadata={
                "Title": f"{title} ECG parameter heatmap",
                "Subject": "R-peak F1, QRS attenuation (dB), and beta error reduction (dB)",
            },
        )
    print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    values = read_grid(args.table)
    scales = shared_scales(values)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({
        "font.family": "Arial Unicode MS", "font.size": 6,
        "pdf.fonttype": 42, "axes.unicode_minus": False,
    }):
        for method in METHOD_LABELS:
            render_method(method, values, scales, args.output_dir)


if __name__ == "__main__":
    main()
