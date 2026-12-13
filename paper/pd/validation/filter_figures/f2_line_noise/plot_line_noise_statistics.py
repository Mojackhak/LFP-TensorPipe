"""Score and plot the descriptive 60 s F2 stationary-line comparison."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .plot_line_noise_panels import (
    SFREQ,
    TARGETS_HZ,
    apply_removepli_entered_frequency,
    calibrated_case,
)

PALETTE = {"Input": "#E64B35", "OFF": "#4DBBD5", "ON": "#00A087"}
METRICS = {
    "subtraction_rmse_uv": "Signal RMSE",
    "line_band_power_error_db": "Line-band error",
}


def score_seed(item, benchmark):
    from paper.pd.validation.filter_f2 import MODELS, apply_method, bandpower, rms, spectrum
    from paper.pd.validation.filter_io import raw_for

    case_id, replicate = item
    clean, injected, _ = calibrated_case(benchmark, case_id)
    contaminated = clean + injected
    raw = raw_for(contaminated, SFREQ)
    frequency = np.fft.rfftfreq(injected.shape[-1], d=1 / SFREQ)

    def target_powers(values):
        density = spectrum(values, SFREQ)
        return np.stack(
            [bandpower(density, frequency, hz - 1.5, hz + 1.5) for hz in TARGETS_HZ]
        )

    clean_power = target_powers(clean)

    def mean_absolute_power_error(values):
        error_db = 10 * np.log10(target_powers(values) / clean_power)
        return float(np.abs(error_db).mean())

    input_rmse = float(1e6 * rms(injected).mean())
    input_power_error = mean_absolute_power_error(contaminated)
    rows = []
    for model in MODELS:
        identity = {
            "case_id": case_id,
            "replicate": replicate,
            "model": model,
            "duration_s": 60,
            "scenario": "stationary_20",
            "clean_rms_uv": 8.0,
        }
        rows.append(
            {
                **identity,
                "setting": "Input",
                "subtraction_rmse_uv": input_rmse,
                "line_band_power_error_db": input_power_error,
            }
        )
        for setting in ("OFF", "ON"):
            if model == "removepli":
                filtered = apply_removepli_entered_frequency(raw, setting == "ON")
            else:
                filtered = apply_method(raw, f"{model}_{setting.lower()}", TARGETS_HZ)
            error = filtered - clean
            rows.append(
                {
                    **identity,
                    "setting": setting,
                    "subtraction_rmse_uv": float(1e6 * rms(error).mean()),
                    "line_band_power_error_db": mean_absolute_power_error(filtered),
                }
            )
    return rows


def score_ensemble(benchmark):
    manifest = pd.read_csv(benchmark / "manifest/external_inputs.csv")
    matches = manifest.loc[
        (manifest["stage"] == "f2")
        & (manifest["duration"] == 60)
        & (manifest["scenario"] == "stationary_20"),
        ["case_id", "replicate"],
    ].sort_values("replicate")
    if matches["replicate"].tolist() != list(range(20)):
        raise ValueError("F2 statistics require the 20 stationary +20 dB, 60 s cases.")
    items = list(matches.itertuples(index=False, name=None))
    worker = partial(score_seed, benchmark=benchmark)
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for completed, result in enumerate(pool.map(worker, items), 1):
            rows.extend(result)
            if completed % 5 == 0:
                print(f"Scored {completed}/{len(items)} F2 seeds.", flush=True)
    return pd.DataFrame(rows)


def plot_statistics(table):
    from matplotlib.ticker import MaxNLocator
    from paper.pd.viz.visualpaper import plot_triple_interaction_scalar
    from .plot_line_noise_grid import FACET_LABELS, FONT_FAMILY, add_column_labels

    facets = [label for name, label in FACET_LABELS.items() if name != "input"]
    melted = table.assign(facet=table["model"].map(FACET_LABELS)).melt(
        id_vars=["replicate", "facet", "setting"],
        value_vars=list(METRICS),
        var_name="metric",
        value_name="value",
    )
    melted["metric"] = melted["metric"].map(METRICS)
    rmse = table["subtraction_rmse_uv"]
    power_error = table["line_band_power_error_db"]
    ranges = {
        "Signal RMSE": (0, np.ceil(rmse.max() + 0.15)),
        "Line-band error": (-0.5, 5 * np.ceil((power_error.max() + 0.5) / 5)),
    }
    fig = plot_triple_interaction_scalar(
        melted,
        value_col="value",
        x_var="setting",
        panel_var="metric",
        facet_var="facet",
        x_levels=list(PALETTE),
        panel_levels=list(METRICS.values()),
        facet_levels=facets,
        single_x_label=False,
        single_y_label=False,
        y_limits=ranges,
        title=None,
        font_family=FONT_FAMILY,
        jitter_palette=PALETTE,
        fill_palette=PALETTE,
        outline_var="setting",
        outline_palette=PALETTE,
        jitter_width=0.36,
        jitter_alpha=0.75,
        jitter_size=4,
        box_width=0.52,
        fill_alpha=0.25,
        box_edge_width=0.60,
        median_linewidth=0.60,
        whisker_linewidth=0.60,
        cap_linewidth=0.60,
        outlier_markersize=0,
        whiskers="tukey",
        show_raw_mean_line=False,
        show_emm_line=False,
        show_emm_ci=False,
        show_brackets=False,
        grid=False,
        dpi=600,
        show_top_right_axes=False,
        axis_label_fontsize=7,
        tick_label_fontsize=6,
        label_fontsize=7,
        label_fontweight="bold",
        label_top_bg_color="#D7E3E0",
        label_right_bg_color="#E3DCCF",
        strip_top_height_mm=4.5,
        strip_right_width_mm=4.5,
        strip_pad_mm=2.0,
        legend_loc="none",
        boxsize=(18, 25),
        panel_gap=(12, 3),
        transparent=True,
        sharex="col",
        sharey="col",
    )
    nrows = len(facets)
    axes = np.asarray(fig.axes[:nrows * 2]).reshape(nrows, 2)
    for row, axs in enumerate(axes):
        bottom = row == nrows - 1
        for ax in axs:
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.tick_params(
                which="major", width=0.60, labelsize=6, bottom=bottom, labelbottom=bottom
            )
            for spine in ax.spines.values():
                spine.set_linewidth(0.60)
    for ax in axes[0]:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    add_column_labels(fig, axes, ("RMSE (µV)", "Absolute error vs Clean (dB)"))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    args.output.mkdir(parents=True, exist_ok=True)
    pdf = args.output / "line_noise_statistics.pdf"
    csv = args.output / "line_noise_statistics.csv"
    if pdf.exists() or csv.exists():
        raise FileExistsError("Choose an output directory without the F2 statistics files.")

    table = score_ensemble(args.benchmark)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plot_statistics(table)
    figure.savefig(pdf, bbox_inches="tight", dpi=600)
    plt.close(figure)
    table.to_csv(csv, index=False)


if __name__ == "__main__":
    main()
