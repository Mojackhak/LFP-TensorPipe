"""Render the eight-channel F4 waveform equivalence errors by reference and seed."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

CHECKS = {
    "MNE": ("bp_notch_continuous", "isolated_no_annotations", "isolated_segments", "mne_spectrum_fit"),
    "CleanLine": ("cleanline_oracle",),
    "removePLI": ("removepli_oracle",),
}
PALETTE = {"MNE": "#E64B35", "CleanLine": "#4DBBD5", "removePLI": "#00A087"}
BOX_MM = (18, 25)


def read_errors(results: Path):
    table = pd.read_csv(results)
    eight_channels = table[table["channels"] == 8]
    if "replicate" not in eight_channels:
        eight_channels = eight_channels.assign(replicate=0)
    rows = []
    for replicate, seed_checks in eight_channels.groupby("replicate", sort=True):
        for reference, checks in CHECKS.items():
            selected = seed_checks[seed_checks["check"].isin(checks)]
            values = selected["max_abs_delta_v"].to_numpy(dtype=float)
            if (
                set(selected["check"]) != set(checks)
                or not np.isfinite(values).all()
                or (values < 0).any()
            ):
                raise ValueError(f"Invalid or missing eight-channel errors for seed {replicate}, {reference}.")
            rows.append({
                "replicate": replicate,
                "Reference": reference,
                "error_v": float(np.max(values)),
            })
    return pd.DataFrame(rows)


def plot_errors(errors):
    from paper.pd.viz.visualpaper import plot_single_effect_scalar

    labels = list(CHECKS)
    top_decade = int(np.ceil(np.log10(max(1e-14, 1.25 * errors.error_v.max()))))
    upper = 10.0 ** top_decade
    fig = plot_single_effect_scalar(
        errors,
        value_col="error_v",
        x_var="Reference",
        x_levels=labels,
        single_x_label=False,
        x_limits=(-0.35, 2.35),
        y_label="Max. abs. error (V)",
        y_limits=(-2e-19, upper),
        title=None,
        font_family="Arial Unicode MS",
        jitter_palette=PALETTE,
        jitter_width=0.42,
        jitter_alpha=0.75,
        jitter_size=4,
        fill_palette=PALETTE,
        outline_var="Reference",
        outline_palette=PALETTE,
        fill_alpha=0.25,
        box_width=0.54,
        box_edge_width=0.60,
        median_linewidth=0.60,
        whisker_linewidth=0.60,
        cap_linewidth=0.60,
        whiskers="tukey",
        outlier_markersize=0,
        grid=False,
        dpi=600,
        show_top_right_axes=False,
        show_box=True,
        show_emm_line=False,
        show_emm_ci=False,
        show_raw_mean_line=False,
        show_brackets=False,
        axis_label_fontsize=7,
        tick_label_fontsize=6,
        legend_loc="none",
        boxsize=BOX_MM,
        y_label_offset_mm=7,
        transparent=True,
    )
    ax = fig.axes[0]
    ax.set_xlabel("")
    ax.set_xticks(range(len(labels)), labels, rotation=65, ha="right", rotation_mode="anchor")
    ax.set_yscale("symlog", linthresh=1e-18, base=10)
    ax.set_ylim(-2e-19, upper)
    powers = range(-17, top_decade + 1)
    superscripts = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    ax.set_yticks(
        [0, *(10.0 ** index for index in powers)],
        ["0", *("10" + str(index).translate(superscripts) for index in powers)],
    )
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="both", which="major", width=0.60, labelsize=6)
    for spine in ax.spines.values():
        spine.set_linewidth(0.60)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    sys.path.insert(0, str(args.repo))
    errors = read_errors(args.results)
    fig = plot_errors(errors)
    fig.savefig(args.output, bbox_inches="tight", dpi=600)
    plt.close(fig)
    print(errors.groupby("Reference", sort=False).error_v.agg(["size", "median", "max"]).to_string())


if __name__ == "__main__":
    main()
