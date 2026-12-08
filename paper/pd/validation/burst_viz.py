"""Render PLOT_PARAMETERS.md-compliant waveform and statistical PDFs for Burst B4."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator, NullLocator
import mne
import numpy as np
import pandas as pd
import yaml

from ..viz import defaults as pub
from .burst_benchmark import METHOD_LABELS

FIGURE_ID = "burst_detection_snr_transition"
WAVEFORM_ID = "burst_waveform_truth"
GROUPS = ("A", "B", "C")
TITLES = (
    "Event F1",
    "Dur. bias (ms)",
    "Short transients (count/5)",
    "Occ. bias (pp)",
)
METRICS = ("f1", "duration_bias_ms", "short_threshold_only_n", "occupancy_bias_pp")
COL_WIDTHS_MM = (18.0, 18.0, 36.0, 18.0)
ROW_HEIGHT_MM = 25.0
ROW_GAP_MM = 3.0
TOP_STRIP_H_MM = 4.5
RIGHT_STRIP_W_MM = 4.5
STRIP_PAD_MM = 2.0
BOX_W = 0.54
CAP_W = 0.26
MEAN_W = 0.75 * BOX_W


def _mm_to_in(mm: float) -> float:
    return mm / 25.4


def _draw_box(
    ax: plt.Axes,
    values: np.ndarray,
    position: float,
    color: str,
    offsets: np.ndarray,
    *,
    marker: str = "o",
) -> int:
    """Draw a canonical PLOT_PARAMETERS.md Section 2.1 Tukey boxplot with points."""
    arr = np.asarray(values, dtype=float)
    keep = np.isfinite(arr)
    vals = arr[keep]
    if vals.size == 0:
        return 0

    q1, med, q3 = np.percentile(vals, [25.0, 50.0, 75.0])
    iqr = q3 - q1
    lo_c = vals[vals >= q1 - 1.5 * iqr]
    hi_c = vals[vals <= q3 + 1.5 * iqr]
    whis_lo = float(np.min(lo_c)) if lo_c.size else float(q1)
    whis_hi = float(np.max(hi_c)) if hi_c.size else float(q3)
    mean_val = float(np.mean(vals))

    # Box fill (zorder=1) separate from outline (zorder=3) so paired lines sit at zorder=2.
    ax.add_patch(
        Rectangle(
            (position - BOX_W / 2.0, q1),
            BOX_W,
            max(q3 - q1, 0.0),
            facecolor=to_rgba(color, 0.30),
            edgecolor="none",
            zorder=1,
        )
    )
    ax.add_patch(
        Rectangle(
            (position - BOX_W / 2.0, q1),
            BOX_W,
            max(q3 - q1, 0.0),
            facecolor="none",
            edgecolor="#333333",
            linewidth=0.60,
            zorder=3,
        )
    )
    ax.plot([position, position], [whis_lo, q1], color="#333333", lw=0.60, zorder=3)
    ax.plot([position, position], [q3, whis_hi], color="#333333", lw=0.60, zorder=3)
    ax.plot(
        [position - CAP_W / 2.0, position + CAP_W / 2.0],
        [whis_lo, whis_lo],
        color="#333333",
        lw=0.60,
        zorder=3,
    )
    ax.plot(
        [position - CAP_W / 2.0, position + CAP_W / 2.0],
        [whis_hi, whis_hi],
        color="#333333",
        lw=0.60,
        zorder=3,
    )
    ax.scatter(
        position + offsets[keep],
        vals,
        s=4.0,
        marker=marker,
        facecolor=color,
        edgecolor="#222222",
        linewidth=0.35,
        alpha=0.90,
        zorder=4,
        clip_on=False,
    )
    ax.plot(
        [position - BOX_W / 2.0, position + BOX_W / 2.0],
        [med, med],
        color="#111111",
        lw=0.70,
        solid_capstyle="butt",
        zorder=5,
    )
    ax.plot(
        [position - MEAN_W / 2.0, position + MEAN_W / 2.0],
        [mean_val, mean_val],
        color="#111111",
        lw=1.00,
        solid_capstyle="butt",
        zorder=6,
    )
    return int(vals.size)


def _measure_col_ytick_widths_mm(
    limits: tuple[tuple[float, float], ...],
    ticks_by_col: tuple[tuple[float, ...], ...],
) -> list[float]:
    """Measure rendered y-tick label widths (mm) per column for §1.5 dynamic gaps."""
    probe = plt.figure(figsize=(2.0, 2.0), dpi=pub.DPI)
    ax = probe.add_axes([0.3, 0.1, 0.5, 0.8])
    pub.style_1d_axis(ax)
    widths_mm: list[float] = []
    try:
        for lim, ticks in zip(limits, ticks_by_col, strict=True):
            ax.set_ylim(*lim)
            ax.set_yticks(ticks)
            probe.canvas.draw()
            renderer = probe.canvas.get_renderer()
            bboxes = pub.visible_inbounds_tick_bboxes(ax, "y", renderer)
            max_px = max((bb.width for bb in bboxes), default=0.0)
            widths_mm.append(max_px / float(probe.dpi) * 25.4)
    finally:
        plt.close(probe)
    return widths_mm


def _configure_metric_panel(
    ax: plt.Axes,
    frames: list[pd.DataFrame],
    paired: pd.DataFrame,
    column: int,
    last_row: bool,
    limits: tuple[float, float],
    yticks: tuple[float, ...],
    unpaired_offsets: np.ndarray,
    paired_offsets: np.ndarray,
) -> None:
    pub.style_1d_axis(ax)
    ax.set_ylim(*limits)
    ax.set_yticks(yticks)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())

    if column in (1, 3):
        ax.axhline(0.0, color="#404040", linewidth=0.60, linestyle=":", alpha=0.60, zorder=0)

    if column == 2:
        ax.set_xlim(-0.55, 5.55)
        ax.set_xticks(range(6))
        ax.set_xticklabels(["T", "G", "T", "G", "T", "G"] if last_row else [])
        for sep in (1.5, 3.5):
            ax.axvline(
                sep,
                color="#404040",
                linewidth=0.45,
                linestyle=":",
                alpha=0.35,
                zorder=0,
            )
        for grp_idx, (frame, color) in enumerate(
            zip(frames, pub.NPG_PALETTE[:3], strict=False)
        ):
            pos_thr = 2.0 * grp_idx
            pos_gate = pos_thr + 1.0
            y_thr = frame["short_threshold_only_n"].to_numpy(dtype=float)
            y_gate = frame["short_gated_n"].to_numpy(dtype=float)
            both = np.isfinite(y_thr) & np.isfinite(y_gate)
            for idx_i in np.flatnonzero(both):
                dx = float(paired_offsets[idx_i])
                ax.plot(
                    [pos_thr + dx, pos_gate + dx],
                    [y_thr[idx_i], y_gate[idx_i]],
                    color="#777777",
                    linewidth=0.45,
                    alpha=0.70,
                    zorder=2,
                )
            _draw_box(ax, y_thr, pos_thr, color, paired_offsets, marker="o")
            _draw_box(ax, y_gate, pos_gate, color, paired_offsets, marker="s")
        return

    ax.set_xlim(-0.55, 2.55)
    ax.set_xticks((0, 1, 2))
    ax.set_xticklabels(GROUPS if last_row else [])
    for pos, (frame, color) in enumerate(
        zip(frames, pub.NPG_PALETTE[:3], strict=False)
    ):
        values = frame[METRICS[column]].to_numpy(dtype=float)
        count = _draw_box(ax, values, float(pos), color, unpaired_offsets, marker="o")
        if count != len(unpaired_offsets):
            ax.text(
                pos,
                0.98,
                f"n={count}",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=6.0,
                color="#000000",
                fontfamily=pub.FONT,
            )

    if column == 3:
        changes = paired[["fixed_p75_change_pp", "recalculated_p75_change_pp"]].median()
        ax.text(
            0.05,
            0.96,
            f"B\u2212A {changes.iloc[0]:+.1f}\nC\u2212A {changes.iloc[1]:+.1f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.0,
            color="#000000",
            fontfamily=pub.FONT,
        )


def _render_waveform(data: Path, seed: int, panel_width_mm: float) -> plt.Figure:
    """Render example 120 s waveform and 16 Hz ground-truth intervals."""
    folder = data / f"seed-{seed:02d}"
    raw = mne.io.read_raw_fif(
        folder / "ground_truth.fif", preload=True, verbose="ERROR"
    )
    events = pd.read_csv(folder / "events.csv")

    left_margin_mm = 16.0
    right_margin_mm = 4.0
    bottom_margin_mm = 9.0
    truth_h_mm = 4.0
    trace_gap_mm = 2.5
    trace_h_mm = 19.0
    top_margin_mm = 6.5

    fig_w_mm = left_margin_mm + panel_width_mm + right_margin_mm
    fig_h_mm = (
        bottom_margin_mm + truth_h_mm + trace_gap_mm + trace_h_mm + top_margin_mm
    )
    fig = plt.figure(figsize=(_mm_to_in(fig_w_mm), _mm_to_in(fig_h_mm)), dpi=pub.DPI)
    fig.patch.set_alpha(0.0)

    def _add_mm(x: float, y: float, w: float, h: float) -> plt.Axes:
        return fig.add_axes(
            [x / fig_w_mm, y / fig_h_mm, w / fig_w_mm, h / fig_h_mm],
            facecolor="none",
        )

    trace_y = bottom_margin_mm + truth_h_mm + trace_gap_mm
    ax = _add_mm(left_margin_mm, trace_y, panel_width_mm, trace_h_mm)
    pub.style_1d_axis(ax)
    ax.plot(raw.times, raw.get_data()[0] * 1e6, color="#242424", linewidth=0.38)
    ax.set_xlim(0.0, 120.0)
    ax.set_xticks([])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.axvline(60.0, color="#404040", linewidth=0.60, linestyle="--", alpha=0.60)
    for offset, label in ((0.25, "+6 dB"), (0.75, "+14 dB")):
        ax.text(
            offset,
            1.08,
            label,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color="#000000",
            fontfamily=pub.FONT,
        )

    truth_ax = _add_mm(left_margin_mm, bottom_margin_mm, panel_width_mm, truth_h_mm)
    pub.style_1d_axis(truth_ax)
    truth_ax.spines["left"].set_visible(False)
    truth_ax.tick_params(axis="y", left=False, labelleft=False)
    truth = events.loc[events.event_class == "burst"]
    truth_ax.broken_barh(
        list(zip(truth.onset_s, truth.duration_s, strict=True)),
        (0.0, 1.0),
        color="#414141",
        linewidth=0.0,
    )
    truth_ax.axvline(60.0, color="#404040", linewidth=0.60, linestyle="--", alpha=0.60)
    truth_ax.set_xlim(0.0, 120.0)
    truth_ax.set_ylim(0.0, 1.0)
    truth_ax.set_xticks((0, 30, 60, 90, 120))
    truth_ax.xaxis.set_minor_locator(NullLocator())
    truth_ax.text(
        -1.5 / panel_width_mm,
        0.5,
        "16 Hz truth",
        transform=truth_ax.transAxes,
        ha="right",
        va="center",
        fontsize=7.0,
        color="#000000",
        fontfamily=pub.FONT,
    )

    pub.place_per_axis_ylabel_edge_gap(fig, ax, "LFP (\u00b5V)", gap_mm=1.50, fontsize=7.0)
    pub.place_per_axis_xlabel_edge_gap(fig, truth_ax, "Time (s)", gap_mm=1.50, fontsize=7.0)
    return fig


def render(root: Path) -> tuple[Path, Path]:
    """Render the example truth trace and the 4x4 statistical grid separately."""
    data = root / "data"
    scores = pd.read_csv(data / "seed_scores.csv")
    paired = pd.read_csv(data / "paired_occupancy.csv")
    seeds = sorted(yaml.safe_load((data / "config.yaml").read_text())["replicates"])
    groups = scores.sort_values("seed").groupby(["method", "comparison"])
    expected = {(method, group) for method in METHOD_LABELS for group in GROUPS}
    if set(groups.groups) != expected or any(
        frame.seed.tolist() != seeds for _, frame in groups
    ):
        raise ValueError("Each plot group requires one score per declared paired seed.")

    limits = (
        (-0.04, 1.05),
        (-190.0, 345.0),
        (-0.35, 5.35),
        (-6.0, 39.0),
    )
    ticks_by_col = (
        (0.0, 0.5, 1.0),
        (-150.0, 0.0, 150.0, 300.0),
        (0.0, 1.0, 2.0, 3.0, 4.0, 5.0),
        (0.0, 10.0, 20.0, 30.0),
    )

    n_seeds = len(seeds)
    rng = np.random.default_rng(42)
    unpaired_offsets = rng.permutation(np.linspace(-0.16, 0.16, n_seeds))
    paired_offsets = rng.permutation(np.linspace(-0.14, 0.14, n_seeds))

    with plt.rc_context(pub.rc_style()):
        ytick_w_mm = _measure_col_ytick_widths_mm(limits, ticks_by_col)
        tick_overhead_mm = (2.5 + 1.0) * 25.4 / 72.0  # tick length + pad
        col_gaps_mm = [ytick_w_mm[j] + tick_overhead_mm + 3.0 for j in range(1, 4)]

        left_margin_mm = ytick_w_mm[0] + tick_overhead_mm + 3.0
        col_lefts_mm = [left_margin_mm]
        for j in range(3):
            col_lefts_mm.append(col_lefts_mm[-1] + COL_WIDTHS_MM[j] + col_gaps_mm[j])

        grid_right_mm = (
            col_lefts_mm[-1] + COL_WIDTHS_MM[-1] + STRIP_PAD_MM + RIGHT_STRIP_W_MM
        )
        grid_span_mm = grid_right_mm - left_margin_mm
        right_margin_mm = 3.0
        bottom_margin_mm = 21.0
        top_margin_mm = STRIP_PAD_MM + TOP_STRIP_H_MM + 2.5

        grid_h_mm = 4 * ROW_HEIGHT_MM + 3 * ROW_GAP_MM
        fig_w_mm = grid_right_mm + right_margin_mm
        fig_h_mm = bottom_margin_mm + grid_h_mm + top_margin_mm

        fig = plt.figure(figsize=(_mm_to_in(fig_w_mm), _mm_to_in(fig_h_mm)), dpi=pub.DPI)
        fig.patch.set_alpha(0.0)
        axes = np.empty((4, 4), dtype=object)

        for row, method in enumerate(METHOD_LABELS):
            frames = [groups.get_group((method, group)) for group in GROUPS]
            contrasts = paired.loc[paired.method == method]
            y_mm = bottom_margin_mm + (3 - row) * (ROW_HEIGHT_MM + ROW_GAP_MM)
            for col, width_mm in enumerate(COL_WIDTHS_MM):
                ax = fig.add_axes(
                    [
                        col_lefts_mm[col] / fig_w_mm,
                        y_mm / fig_h_mm,
                        width_mm / fig_w_mm,
                        ROW_HEIGHT_MM / fig_h_mm,
                    ],
                    facecolor="none",
                )
                axes[row, col] = ax
                _configure_metric_panel(
                    ax,
                    frames,
                    contrasts,
                    col,
                    row == 3,
                    limits[col],
                    ticks_by_col[col],
                    unpaired_offsets,
                    paired_offsets,
                )

        for col, title in enumerate(TITLES):
            pub.add_opaque_top_strip(
                fig,
                axes[0, col],
                title,
                height_mm=TOP_STRIP_H_MM,
                pad_mm=STRIP_PAD_MM,
            )
        for row, label in enumerate(METHOD_LABELS.values()):
            pub.add_opaque_right_strip(
                fig,
                axes[row, 3],
                label,
                width_mm=RIGHT_STRIP_W_MM,
                pad_mm=STRIP_PAD_MM,
            )

        # Place second-tier A / B / C group labels beneath T / G ticks on Column 2.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        px_per_mm = float(fig.dpi) / 25.4
        fig_h_px = float(fig.bbox.height)
        fig_w_px = float(fig.bbox.width)

        ax_short = axes[3, 2]
        short_tick_bbs = pub.visible_inbounds_tick_bboxes(ax_short, "x", renderer)
        tier2_y_px = min(bb.y0 for bb in short_tick_bbs) - 1.1 * px_per_mm
        tier2_texts = []
        for grp_idx, grp_label in enumerate(GROUPS):
            x_data = 2.0 * grp_idx + 0.5
            x_disp, _ = ax_short.transData.transform((x_data, 0.0))
            t_grp = fig.text(
                x_disp / fig_w_px,
                tier2_y_px / fig_h_px,
                grp_label,
                ha="center",
                va="top",
                fontsize=6.0,
                color="#000000",
                fontfamily=pub.FONT,
            )
            tier2_texts.append(t_grp)

        # Unified single framed bottom legend (column-major fill for ncol=3 -> 2 rows).
        fig.canvas.draw()
        bottom_candidates = [
            bb.y0
            for ax in axes[3, :]
            for bb in pub.visible_inbounds_tick_bboxes(ax, "x", renderer)
        ]
        bottom_candidates.extend(
            t.get_window_extent(renderer).y0 for t in tier2_texts
        )
        leg_top_y = (min(bottom_candidates) - 2.4 * px_per_mm) / fig_h_px
        grid_cx = (left_margin_mm + 0.5 * grid_span_mm) / fig_w_mm

        patch_a = Patch(
            facecolor=to_rgba(pub.NPG_PALETTE[0], 0.30),
            edgecolor="#333333",
            linewidth=0.60,
            label="A: +6 dB, first-half P75",
        )
        patch_b = Patch(
            facecolor=to_rgba(pub.NPG_PALETTE[1], 0.30),
            edgecolor="#333333",
            linewidth=0.60,
            label="B: +14 dB, first-half P75",
        )
        patch_c = Patch(
            facecolor=to_rgba(pub.NPG_PALETTE[2], 0.30),
            edgecolor="#333333",
            linewidth=0.60,
            label="C: +14 dB, second-half P75",
        )
        marker_thr = Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=3.2,
            markerfacecolor="#888888",
            markeredgecolor="#222222",
            markeredgewidth=0.35,
            label="T: Threshold only",
        )
        marker_gate = Line2D(
            [],
            [],
            marker="s",
            linestyle="none",
            markersize=3.2,
            markerfacecolor="#888888",
            markeredgecolor="#222222",
            markeredgewidth=0.35,
            label="G: Threshold + 2-cycle gate",
        )
        spacer = Line2D([], [], linestyle="none", marker="none", label="")

        leg = fig.legend(
            handles=[patch_a, marker_thr, patch_b, marker_gate, patch_c, spacer],
            loc="upper center",
            bbox_to_anchor=(grid_cx, leg_top_y),
            ncol=3,
            fontsize=7.0,
            frameon=True,
            handlelength=1.2,
            handletextpad=0.4,
            borderpad=0.35,
            labelspacing=0.30,
            columnspacing=1.0,
        )
        pub.style_legend(leg)

        waveform = _render_waveform(data, seeds[0], grid_span_mm)
        output_dir = root / "figures"
        output_dir.mkdir(exist_ok=True)
        waveform_path = pub.save_pdf(waveform, output_dir / f"{WAVEFORM_ID}.pdf")
        statistics_path = pub.save_pdf(fig, output_dir / f"{FIGURE_ID}.pdf")
    return waveform_path, statistics_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    for path in render(args.root):
        print(path)


if __name__ == "__main__":
    main()
