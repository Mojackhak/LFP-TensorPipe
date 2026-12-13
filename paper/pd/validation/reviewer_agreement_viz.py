"""Render the four Figure S30 PDFs from a QC report and its private observations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from ..viz import defaults as pub
from ..viz import visualpaper as vp
from .reref_viz import _draw_grouped_box_scatter

RECORDINGS = {"sit": "Sit Off", "sit_medon": "Sit On", "gait": "Gait", "standing": "Stand"}
STATE = {"med": "Med · low-β", "motor": "Motor · high-β"}
FEATURE = {
    "mean": "periodic",
    "occupancy": "burst occ.",
    "rate": "burst rate",
    "duration": "burst dur.",
}
NOTE = dict(boxstyle="round,pad=0.2", fc="white", ec="#CCCCCC", alpha=0.9, lw=0.6)


def _figure(width, titles):
    fig, axes, _ = vp._init_box_figure(
        nrows=1,
        ncols=len(titles),
        boxsize_mm=(width, 25),
        panel_gap_mm=(15, 0),
        include_global_label_margins=False,
        font_family=pub.FONT,
        dpi=pub.DPI,
    )
    fig.patch.set_alpha(0)
    for ax, title in zip(axes[0], titles, strict=True):
        pub.style_1d_axis(ax)
        pub.add_opaque_top_strip(fig, ax, title)
    return fig, axes[0]


def _duration(summary, deltas):
    fig, (ax,) = _figure(36, ["BAD duration difference"])
    ax.axhline(0, ls=":", lw=0.6, color="#404040", alpha=0.6, zorder=0)
    records = pd.DataFrame(
        [(key, v) for key in RECORDINGS for v in deltas[key]], columns=["state", "seconds"]
    )
    _draw_grouped_box_scatter(
        ax,
        records,
        group_col="state",
        value_col="seconds",
        order=list(RECORDINGS),
        labels=RECORDINGS,
        colors=dict(zip(RECORDINGS, pub.NPG_PALETTE)),
        vendor_col=None,
        y_limits=(-5.5, 11.5),
        rotate_xticks=30,
        seed=20261210,
        jitter_width=0.16,
    )
    ax.set_yticks([-4, 0, 4, 8])
    text = (
        f"Median = {summary['median_delta_seconds']:.2f} s\n"
        f"{summary['equal_duration']}/{summary['records']} exact\n"
        f"Pooled Dice = {summary['pooled_dice']:.3f}\n"
        f"Median Dice = {summary['median_dice']:.3f}"
    )
    ax.text(
        0.96,
        0.95,
        text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        ma="left",
        fontsize=6,
        bbox=NOTE,
    )
    pub.place_global_axis_labels_edge_gap(
        fig, [ax], x_label="Recording type", y_label="Δ BAD duration (s)"
    )
    return fig


def _epochs(agreement):
    labels = ("cycle-l", "turn", "turn-stack")
    counts = np.array([agreement[k] for k in labels])
    # The pooled bar weights each decision equally, irrespective of trial type.
    hits, total = np.vstack((counts, counts.sum(axis=0))).T
    percentages = np.round(100 * hits / total, 2)
    fig, (ax,) = _figure(34, ["Epoch QC (A OR B OR C)"])
    ax.axhline(100, ls=":", lw=0.6, color="#404040", alpha=0.6, zorder=0)
    ax.bar(
        range(4),
        percentages,
        width=0.58,
        color=[to_rgba(c, 0.75) for c in pub.NPG_PALETTE[:4]],
        lw=0.6,
        edgecolor="#333333",
        zorder=3,
    )
    for i, height in enumerate(percentages):
        ax.text(i, height + 2.8, f"{hits[i]}/{total[i]}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(range(4), [*labels, "Pooled"], rotation=30, ha="right", rotation_mode="anchor")
    ax.set(xlim=(-0.55, 3.55), ylim=(0, 118), yticks=[0, 25, 50, 75, 100])
    pub.place_global_axis_labels_edge_gap(
        fig, [ax], x_label="Multi-epoch trial", y_label="Inclusion agreement (%)"
    )
    return fig


def _label(row):
    return f"{STATE[row['state']]} {FEATURE[row['reducer']]}"


def _contrasts(rows):
    fig, (ax,) = _figure(37, ["Primary Contrasts (rlmer)"])
    ax.axvline(0, ls=":", color="#404040", alpha=0.6, lw=0.6)
    ax.axvline(1.96, ls="--", color="#404040", alpha=0.55, lw=0.6)
    handles = []
    for j, who in enumerate(("A", "B")):
        marker = dict(
            color=pub.NPG_PALETTE[j], marker=("o", "s")[j], ms=(3, 2.8)[j], mec="#222222", mew=0.35
        )
        handles.append(Line2D([], [], **marker, lw=0.7, label=f"Reviewer {who}"))
        for i, row in enumerate(rows):
            point = row[who]
            z = point["z"]
            ax.errorbar(
                z,
                i + (-0.16 if j == 0 else 0.16),
                xerr=[[z - point["ci_low"]], [point["ci_high"] - z]],
                **marker,
                elinewidth=0.7,
                capsize=1.5,
            )
    ax.set_yticks(range(len(rows)), [_label(r) for r in rows])
    ax.set(ylim=(len(rows) - 0.4, -0.6), xlim=(-0.8, 11), xticks=range(0, 11, 2))
    pub.style_legend(
        ax.legend(
            handles=handles,
            loc="lower right",
            handlelength=1.2,
            handletextpad=0.35,
            borderpad=0.30,
            labelspacing=0.22,
        )
    )
    pub.place_per_axis_xlabel_edge_gap(fig, ax, "Standardized effect (z ± 95% CI)")
    return fig


def _endpoints(features, pairs):
    # Use the published axes, with a shared scale for the two raters in each plot.
    scales = {
        "med_mean": ((0, 11.2), [0, 3, 6, 9]),
        "med_occupancy": ((-1.5, 33.5), [0, 10, 20, 30]),
        "motor_mean": ((1.5, 10), [2, 4, 6, 8, 10]),
        "motor_occupancy": ((-2, 42), [0, 10, 20, 30, 40]),
    }
    titles = [_label(row) + (" (dB)" if row["reducer"] == "mean" else " (%)") for row in features]
    fig, axes = _figure(32, titles)
    for ax, row in zip(axes, features, strict=True):
        state, reducer = row["state"], row["reducer"]
        key = f"{state}_{reducer}"
        table = pd.DataFrame(pairs[key])
        limits, ticks = scales[key]
        ax.plot(limits, limits, ls="--", lw=0.6, color="#404040", alpha=0.6, zorder=0)
        phases = ("Off", "On") if state == "med" else ("Stand", "Walk")
        colors = pub.NPG_PALETTE[:2] if state == "med" else pub.NPG_PALETTE[2:4]
        for phase, color in zip(phases, colors, strict=True):
            group = table.loc[table.phase == phase]
            ax.scatter(
                group.A,
                group.B,
                s=8,
                color=color,
                edgecolors="#222222",
                linewidths=0.35,
                alpha=0.9,
                zorder=3,
            )
        ax.set(xlim=limits, ylim=limits, xticks=ticks, yticks=ticks)
        unit = "dB" if reducer == "mean" else "pp"
        text = f"r={row['r']:.3f}\nCCC={row['ccc']:.3f}\nMAE={row['mae']:.3g} {unit}"
        ax.text(0.04, 0.96, text, transform=ax.transAxes, va="top", fontsize=6, bbox=NOTE)
        if reducer == "mean":
            handles = [
                Line2D(
                    [], [], ls="none", marker="o", ms=3.2, mec="#222222", mew=0.35, color=c, label=p
                )
                for p, c in zip(phases, colors, strict=True)
            ]
            pub.style_legend(
                ax.legend(
                    handles=handles,
                    loc="lower right",
                    handlelength=1,
                    handletextpad=0.35,
                    borderpad=0.30,
                    labelspacing=0.20,
                )
            )
    pub.place_global_axis_labels_edge_gap(
        fig, axes, x_label="Reviewer A feature value", y_label="Reviewer B feature value"
    )
    return fig


def render(report, observations, output: Path) -> None:
    """Use saved QC statistics and their individual plotting values."""
    summary = report["bad_masks"]["excluding_inherited"]
    deltas = observations["bad_delta_s"]
    pairs = observations["stn_pairs"]
    if sum(len(deltas[k]) for k in RECORDINGS) != summary["records"]:
        raise ValueError("BAD duration counts differ from the QC report.")
    for row in report["stn_features"]:
        key = f"{row['state']}_{row['reducer']}"
        if len(pairs[key]["phase"]) != row["pairs"]:
            raise ValueError(f"Paired observation count differs for {key}.")
    output.mkdir(parents=True)
    with plt.rc_context(pub.rc_style()):
        pub.save_pdf(_duration(summary, deltas), output / "qc_bad_span_duration_diff.pdf")
        pub.save_pdf(_epochs(report["epoch_agree_total"]), output / "qc_epoch_agreement.pdf")
        pub.save_pdf(_contrasts(report["stn_contrasts"]), output / "qc_fig7_rlmer_forest.pdf")
        pub.save_pdf(
            _endpoints(report["stn_features"], pairs), output / "qc_primary_endpoints_scatter.pdf"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(
        json.loads(args.report.read_text()), json.loads(args.observations.read_text()), args.output
    )


if __name__ == "__main__":
    main()
