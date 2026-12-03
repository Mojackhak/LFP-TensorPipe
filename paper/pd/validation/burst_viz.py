"""Render separate waveform and statistical PDFs for Burst B4."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import mne
import numpy as np
import pandas as pd
import yaml

from ..viz import visualpaper as vp
from .burst_benchmark import METHOD_LABELS
from .spectral_stats import NPG_COLORS

FIGURE_ID = "burst_detection_snr_transition"
WAVEFORM_ID = "burst_waveform_truth"
GROUPS = ("A", "B", "C")
TITLES = (
    "Event F1",
    "Duration bias\n(ms)",
    "Short transients (count/5)",
    "Occupancy bias\n(pp)",
)
METRICS = ("f1", "duration_bias_ms", "short_threshold_only_n", "occupancy_bias_pp")


def _box(ax, values, position, color, jitter, *, hollow=False, width=0.52):
    keep = np.isfinite(values)
    ax.boxplot(
        values[keep],
        positions=[position],
        widths=width,
        manage_ticks=False,
        patch_artist=True,
        whis=1.5,
        showfliers=False,
        boxprops={
            "facecolor": "none" if hollow else to_rgba(color, 0.25),
            "edgecolor": color,
            "linewidth": 0.60,
        },
        medianprops={"color": color, "linewidth": 0.60},
        whiskerprops={"color": color, "linewidth": 0.60},
        capprops={"color": color, "linewidth": 0.60},
    )
    ax.scatter(
        position + jitter[keep],
        values[keep],
        s=4,
        linewidths=0.36,
        facecolors="none" if hollow else color,
        edgecolors=color,
        alpha=0.78,
        zorder=3,
    )
    return int(keep.sum())


def _setup_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(0.60)
    ax.tick_params(length=2, width=0.60, pad=1.2)
    return ax


def _figure_axes(page_height_mm):
    page_width_mm = 140.0
    fig = plt.figure(
        figsize=(vp._mm_to_in(page_width_mm), vp._mm_to_in(page_height_mm))
    )
    fig.patch.set_alpha(0.0)

    def axis(x, y, width, height):
        return fig.add_axes(
            [
                x / page_width_mm,
                y / page_height_mm,
                width / page_width_mm,
                height / page_height_mm,
            ],
            facecolor="none",
        )

    return fig, axis


def _waveform(axis, data, seed):
    folder = data / f"seed-{seed:02d}"
    raw = mne.io.read_raw_fif(
        folder / "ground_truth.fif", preload=True, verbose="ERROR"
    )
    events = pd.read_csv(folder / "events.csv")
    ax = _setup_axes(axis(12.5, 17.5, 117, 19))
    ax.plot(raw.times, raw.get_data()[0] * 1e6, color="#242424", linewidth=0.38)
    ax.set_xlim(0, 120)
    ax.set_ylabel("LFP (µV)", labelpad=3)
    ax.set_xticks([])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.axvline(60, color="#464646", linewidth=0.60, linestyle="--")
    for offset, label in ((0.25, "+6 dB"), (0.75, "+14 dB")):
        ax.text(offset, 1.12, label, transform=ax.transAxes, ha="center", va="bottom")

    truth_ax = _setup_axes(axis(12.5, 10.5, 117, 4))
    truth = events.loc[events.event_class == "burst"]
    truth_ax.broken_barh(
        list(zip(truth.onset_s, truth.duration_s, strict=True)),
        (0, 1),
        color="#414141",
        linewidth=0,
    )
    truth_ax.axvline(60, color="#464646", linewidth=0.60, linestyle="--")
    truth_ax.set(xlim=(0, 120), ylim=(0, 1), yticks=[], xticks=(0, 30, 60, 90, 120))
    truth_ax.set_ylabel("16 Hz truth", rotation=0, ha="right", va="center", labelpad=0)
    truth_ax.set_xlabel("Time (s)", labelpad=1)
    truth_ax.spines["left"].set_visible(False)


def _signed_limits(values, *, top_pad):
    finite = values[np.isfinite(values)]
    extent = max(1.0, float(np.max(np.abs(finite), initial=0.0)))
    return -1.08 * extent, top_pad * extent


def _metric_panel(ax, groups, paired, column, last_row, limits, jitter):
    _setup_axes(ax)
    ax.set(xlim=(0.5, 3.5), ylim=limits, xticks=(1, 2, 3))
    ax.tick_params(axis="x", labelbottom=last_row)
    ax.set_xticklabels(GROUPS)
    if column in (1, 3):
        ax.axhline(0, color="#6B6B6B", linewidth=0.55, linestyle=":", zorder=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    elif column == 0:
        ax.set_yticks((0, 0.5, 1))
    else:
        ax.set_yticks(range(6))
    for position, (frame, color) in enumerate(
        zip(groups, NPG_COLORS, strict=True), start=1
    ):
        values = frame[METRICS[column]].to_numpy()
        if column == 2:
            _box(
                ax,
                values,
                position - 0.21,
                color,
                0.48 * jitter,
                hollow=True,
                width=0.33,
            )
            _box(
                ax,
                frame["short_gated_n"].to_numpy(),
                position + 0.21,
                color,
                0.48 * jitter,
                width=0.33,
            )
        else:
            count = _box(ax, values, position, color, jitter)
            if count != len(jitter):
                ax.text(
                    position,
                    0.98,
                    f"n={count}",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=5.5,
                )
    if column == 3:
        changes = paired[["fixed_p75_change_pp", "recalculated_p75_change_pp"]].median()
        ax.text(
            0.065,
            0.96,
            f"B-A {changes.iloc[0]:+z.1f}\nC-A {changes.iloc[1]:+z.1f}",
            transform=ax.transAxes,
            va="top",
            fontsize=6,
        )


def render(root: Path) -> tuple[Path, Path]:
    """Render the example truth trace and the four-by-four grid separately."""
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

    widths = (18.0, 18.0, 36.0, 18.0)
    left = np.r_[12.5, 12.5 + np.cumsum(np.asarray(widths[:-1]) + 9.0)]
    stats_height_mm = 143.0
    limits = (
        (-0.04, 1.04),
        _signed_limits(scores["duration_bias_ms"].to_numpy(), top_pad=1.08),
        (-0.35, 5.35),
        _signed_limits(scores["occupancy_bias_pp"].to_numpy(), top_pad=1.54),
    )
    jitter = np.random.default_rng(42).permutation(np.linspace(-0.17, 0.17, len(seeds)))
    with plt.rc_context(
        {
            "font.family": "Arial Unicode MS",
            "font.size": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    ):
        fig, axis = _figure_axes(stats_height_mm)
        axes = np.empty((4, 4), dtype=object)
        for row, method in enumerate(METHOD_LABELS):
            frames = [groups.get_group((method, group)) for group in GROUPS]
            contrasts = paired.loc[paired.method == method]
            for column, width in enumerate(widths):
                ax = axis(left[column], 20 + (3 - row) * 28, width, 25.0)
                axes[row, column] = ax
                _metric_panel(
                    ax, frames, contrasts, column, row == 3, limits[column], jitter
                )
        vp._add_strips_mm(
            fig,
            axes,
            col_labels=list(TITLES),
            row_labels=list(METHOD_LABELS.values()),
            strip_top_height_mm=6.8,
            strip_right_width_mm=4.5,
            strip_pad_mm=2,
            label_fontsize=7,
            label_top_bg_color="#D7E3E0",
            label_right_bg_color="#E3DCCF",
        )
        conditions = [
            Line2D(
                [],
                [],
                color=NPG_COLORS[0],
                linewidth=1,
                label="A  +6 dB, first-half P75",
            ),
            Line2D(
                [],
                [],
                color=NPG_COLORS[1],
                linewidth=1,
                label="B  +14 dB, first-half P75",
            ),
            Line2D(
                [],
                [],
                color=NPG_COLORS[2],
                linewidth=1,
                label="C  +14 dB, second-half P75",
            ),
        ]
        gate_pair = [
            Line2D(
                [],
                [],
                marker="o",
                color="#444444",
                markerfacecolor="none",
                markersize=3,
                linestyle="none",
                label="Threshold only",
            ),
            Line2D(
                [],
                [],
                marker="o",
                color="#444444",
                markersize=3,
                linestyle="none",
                label="Threshold + 2-cycle gate",
            ),
        ]
        fig.legend(
            handles=conditions,
            loc="lower center",
            bbox_to_anchor=(0.51, 7.6 / stats_height_mm),
            ncol=3,
            frameon=False,
            fontsize=6,
            columnspacing=1.2,
        )
        fig.legend(
            handles=gate_pair,
            loc="lower center",
            bbox_to_anchor=(0.51, 2.7 / stats_height_mm),
            ncol=2,
            frameon=False,
            fontsize=6,
            columnspacing=1.6,
        )
        waveform, waveform_axis = _figure_axes(43.0)
        _waveform(waveform_axis, data, seeds[0])
        output_dir = root / "figures"
        output_dir.mkdir(exist_ok=True)
        waveform_path = output_dir / f"{WAVEFORM_ID}.pdf"
        statistics_path = output_dir / f"{FIGURE_ID}.pdf"
        try:
            for figure, path in ((waveform, waveform_path), (fig, statistics_path)):
                with path.open("xb") as output:
                    figure.savefig(output, format="pdf", dpi=600, facecolor="none")
        finally:
            plt.close(waveform)
            plt.close(fig)
    return waveform_path, statistics_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    for path in render(args.root):
        print(path)


if __name__ == "__main__":
    main()
