"""Measure and render PSI leakage across the Connectivity masking phase sweep."""

from __future__ import annotations

import argparse
from itertools import chain
import json
import os
from pathlib import Path

from joblib import Parallel, delayed
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.ticker import MaxNLocator, NullLocator
import mne
import numpy as np
import pandas as pd

from lfptensorpipe.lfp.psi.grid import (
    _finalize_grid,
    _prepare_grid,
    _run_coherency_block,
)

from ..viz import visualpaper as vp
from .connectivity_masking_phases import (
    ARCHIVE,
    BAD_START,
    BAD_STOP,
    FREQUENCIES,
    PANEL_STYLE,
    TOLERANCE,
    clean_input,
    contaminated_input,
    raw_input,
    tick_width_offset,
)
from .connectivity_psi_viz import (
    BAND_LABELS,
    BAND_POSITIONS,
    _axis_style,
    _framed_legend,
)
from .connectivity_viz import COLORS
from .raw_power_masking_phases import (
    CONDITIONS,
    MIN_CYCLES,
    MT_P,
    SEED_ROOT,
    SEEDS,
    SFREQ,
)
from .spectral_viz import _save_pdf


BANDS = {"low_beta": (13.0, 20.0), "high_beta": (20.0, 35.0)}
PAIR = ("A", "B")
EXPECTED_RADII_S = dict(zip(CONDITIONS, (1.276, 21.236, 0.300, 5.000), strict=True))
CHANGE_LABEL = "Max. absolute PSI change"
SIDES = ("left", "right")


def psi_options(condition):
    method, window = CONDITIONS[condition]
    return dict(
        bands=BANDS,
        method=method,
        time_resolution_s=window,
        pairs=[PAIR],
        picks=list(PAIR),
        freqs=FREQUENCIES,
        hop_s=0.025,
        min_cycles=MIN_CYCLES,
        mt_min_cycles=MIN_CYCLES,
        mt_time_bandwidth_product=MT_P,
    )


def measure_psi(pool, raw, plan, tasks=None, reused=()):
    if tasks is None:
        tasks = plan["tasks"]
    blocks = pool(delayed(_run_coherency_block)(raw, **task) for task in tasks)
    tensor, _ = _finalize_grid(raw, plan, chain(reused, blocks))
    return tensor[0, 0]


def phase_work(plan, reference, recompute):
    """Reuse unchanged blocks and keep the native layout of all replayed blocks."""
    tasks, reused = [], []
    for task in plan["tasks"]:
        band, indices = task["band_index"], task["time_indices"]
        if recompute[band, indices].any():
            tasks.append(task)
        else:
            reused.append((band, indices, reference[band, indices][None, :]))
    return tasks, reused


def compute_condition(output, condition, signal, pool):
    options = psi_options(condition)
    reference_raw = raw_input(signal)
    off_plan, on_plan = (
        _prepare_grid(reference_raw, **options, mask_annotations=mask)
        for mask in (False, True)
    )
    metadata = off_plan["metadata"]
    params = metadata["params"]
    times = metadata["axes"]["time"]
    radii = np.asarray(params["band_support_radii_s"])
    np.testing.assert_array_equal(
        radii, np.full(len(BANDS), EXPECTED_RADII_S[condition])
    )
    support = params["frequency_support_by_band"]
    terms = [support[band]["n_adjacent_pairs_by_segment"][0] for band in BANDS]
    np.testing.assert_array_equal(terms, [5, 13])
    input_radii = np.array(
        [
            band["window_group_counts"][0]["input_epoch_radius_samples"]
            for band in params["coherency_params_by_band"].values()
        ]
    )[:, None]
    columns = np.arange(times.size)
    centers = np.rint(times * SFREQ).astype(int)
    first, stop = round(BAD_START * SFREQ), round(BAD_STOP * SFREQ)
    last = reference_raw.n_times - 1
    expected_radius_samples = round(EXPECTED_RADII_S[condition] * SFREQ)
    expected_start, expected_stop = (
        first - expected_radius_samples,
        stop + expected_radius_samples,
    )
    expected_bad = (centers >= expected_start) & (centers < expected_stop)
    expected_edge = (centers < expected_radius_samples) | (
        centers >= last - expected_radius_samples
    )
    expected_incomplete = (centers - input_radii < 0) | (centers + input_radii > last)

    clean_off = measure_psi(pool, reference_raw, off_plan)
    clean_on = measure_psi(pool, reference_raw, on_plan)
    incomplete, missing = np.isnan(clean_off), np.isnan(clean_on)
    np.testing.assert_array_equal(incomplete, expected_incomplete)
    np.testing.assert_array_equal(
        missing, expected_incomplete | expected_edge | expected_bad
    )
    retained = ~missing
    left = np.where(retained & (centers < first), columns, -1).max(axis=1)
    right = np.where(retained & (centers >= stop), columns, times.size).min(axis=1)
    if (left < 0).any() or (right == times.size).any():
        raise ValueError(f"Missing retained output next to BAD for {condition}.")
    rows = np.arange(len(BANDS))
    np.testing.assert_array_equal(
        missing[rows, left + 1] & missing[rows, right - 1], True
    )

    # Input epochs include both endpoints. Include adjacent retained centers in both modes.
    recompute = (centers + input_radii >= first) & (centers - input_radii < stop)
    recompute[rows, left] = recompute[rows, right] = True
    off_work = phase_work(off_plan, clean_off, recompute)
    on_work = phase_work(on_plan, clean_on, recompute)
    print(f"{condition}: measured reference in both modes.", flush=True)
    off_differences, on_differences, scores = [], [], []
    outside_bad = (centers < first) | (centers >= stop)
    for seed in SEEDS:
        contaminated = contaminated_input(signal, seed)
        raw = raw_input(contaminated)
        dirty_off = measure_psi(pool, raw, off_plan, *off_work)
        dirty_on = measure_psi(pool, raw, on_plan, *on_work)
        np.testing.assert_array_equal(np.isnan(dirty_off), incomplete)
        np.testing.assert_array_equal(np.isnan(dirty_on), missing)
        off_delta = np.abs(dirty_off - clean_off)
        on_delta = np.abs(dirty_on - clean_on)
        off_differences.append(off_delta)
        on_differences.append(on_delta)
        block = contaminated[0, first:stop] - signal[0, first:stop]
        scores.append(
            dict(
                phase_seed=int(seed),
                injected_rms_mv=1e3 * np.sqrt(np.mean(block**2)),
                injected_abs_peak_mv=1e3 * np.abs(block).max(),
                off_outside_bad_peak=np.nanmax(off_delta[:, outside_bad]),
                on_left_boundary_peak=on_delta[rows, left].max(),
                on_right_boundary_peak=on_delta[rows, right].max(),
                on_retained_peak=on_delta[retained].max(),
                on_retained_cells_above_tolerance=np.count_nonzero(
                    on_delta > TOLERANCE
                ),
            )
        )
        if seed % 5 == 0:
            print(f"{condition}: measured {seed} of {len(SEEDS)} phases.", flush=True)

    off_delta = np.stack(off_differences)
    on_delta = np.stack(on_differences)
    boundary = pd.DataFrame(
        {
            "band": list(BANDS),
            "low_hz": [edges[0] for edges in BANDS.values()],
            "high_hz": [edges[1] for edges in BANDS.values()],
            "adjacent_terms": terms,
            "mask_radius_s": radii,
            "predicted_mask_start_s": expected_start / SFREQ,
            "predicted_mask_stop_s": expected_stop / SFREQ,
        }
    )
    for side, kept, adjacent in (("left", left, left + 1), ("right", right, right - 1)):
        local = on_delta[:, rows, kept]
        boundary[f"{side}_mask_edge_s"] = (times[kept] + times[adjacent]) / 2
        boundary[f"{side}_retained_center_s"] = times[kept]
        boundary[f"{side}_max_abs_delta"] = local.max(axis=0)
        boundary[f"{side}_phase_seed"] = SEEDS[local.argmax(axis=0)]
    score_table = pd.DataFrame(scores)
    summary = dict(
        method=options["method"],
        target_time_resolution_s=options["time_resolution_s"],
        minimum_cycles=MIN_CYCLES,
        multitaper_p=MT_P if options["method"] == "multitaper" else None,
        duration_s=reference_raw.n_times / SFREQ,
        sample_rate_hz=SFREQ,
        effective_hop_s=params["hop_s_eff"],
        seed_root=SEED_ROOT,
        clean_seed=1,
        phase_count=len(SEEDS),
        directed_pair=list(PAIR),
        annotated_channel=PAIR[0],
        bad_interval_s=[BAD_START, BAD_STOP],
        time_centers=times.size,
        mask_radii_s=dict(zip(BANDS, radii.tolist(), strict=True)),
        off_incomplete_centers_by_band=dict(
            zip(BANDS, incomplete.sum(axis=1).tolist(), strict=True)
        ),
        on_annotation_only_missing_by_band=dict(
            zip(BANDS, (missing & ~incomplete).sum(axis=1).tolist(), strict=True)
        ),
        on_retained_centers_by_band=dict(
            zip(BANDS, retained.sum(axis=1).tolist(), strict=True)
        ),
        mask_mismatches_vs_expected=0,
        off_outside_bad_peak=float(score_table["off_outside_bad_peak"].max()),
        on_boundary_peak=float(
            boundary[["left_max_abs_delta", "right_max_abs_delta"]].to_numpy().max()
        ),
        on_retained_peak=float(score_table["on_retained_peak"].max()),
        on_retained_cells_above_tolerance=int(
            score_table["on_retained_cells_above_tolerance"].sum()
        ),
        tolerance=TOLERANCE,
    )
    dest = output / "data" / "psi" / condition
    dest.mkdir(parents=True, exist_ok=False)
    boundary.to_csv(dest / "boundary_by_band.csv", index=False)
    score_table.to_csv(dest / "phase_scores.csv", index=False)
    np.savez_compressed(
        dest / "phase_leakage.npz",
        time_s=times,
        bands=np.array(list(BANDS)),
        phase_seeds=SEEDS,
        clean_off=clean_off,
        clean_on=clean_on,
        off_abs_delta=off_delta,
        on_abs_delta=on_delta,
        off_incomplete=incomplete,
        observed_on_missing=missing,
    )
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


def compute(output, conditions, jobs):
    for condition in conditions:
        dest = output / "data" / "psi" / condition
        if dest.exists():
            raise FileExistsError(dest)
    with (
        mne.use_log_level("ERROR"),
        Parallel(n_jobs=jobs, return_as="generator", max_nbytes=None) as pool,
    ):
        signal = clean_input()
        for condition in conditions:
            compute_condition(output, condition, signal, pool)


def render_heatmap(frame, boundary, limits, time_ticks, ticks, path):
    labels = [f"{v:g}" for v in ticks]
    fig = vp.plot_single_effect_df(
        pd.DataFrame({"Value": [frame]}),
        **PANEL_STYLE,
        x_label="Time (s)",
        y_label="Band",
        x_limits=limits,
        y_limits=(-0.5, 1.5),
        y_label_offset_mm=7 + tick_width_offset(BAND_LABELS, "95"),
        colorbar_label=CHANGE_LABEL,
        colorbar_width_mm=3,
        colorbar_pad_mm=2,
        cbar_label_offset_mm=7.385 + tick_width_offset(labels, "100"),
        cmap=plt.get_cmap("viridis").with_extremes(bad="#EFEFEF"),
        vmode="manual",
        vmin=0,
        vmax=ticks[-1],
    )
    axis, colorbar = fig.axes
    mesh = axis.collections[0]
    mesh.set_norm(SymLogNorm(linthresh=0.001, linscale=0.35, vmin=0, vmax=ticks[-1]))
    mesh.set_rasterized(True)
    axis.axvspan(BAD_START, BAD_STOP, color="#D9DDDE", lw=0, zorder=3)
    if limits[1] - limits[0] == 7:
        axis.text(
            (BAD_START + BAD_STOP) / 2,
            0.5,
            "BAD",
            ha="center",
            va="center",
            fontsize=6,
            color="#343B42",
            zorder=4,
        )
    for side in SIDES:
        axis.stairs(
            boundary[f"{side}_mask_edge_s"],
            mesh.get_coordinates()[:, 0, 1],
            orientation="horizontal",
            baseline=None,
            fill=False,
            color="white",
            linestyle="--",
            linewidth=0.60,
            zorder=5,
        )
    axis.set_xticks(time_ticks)
    axis.set_yticks(BAND_POSITIONS, labels=BAND_LABELS)
    colorbar.set_yticks(ticks, labels=labels)
    colorbar.yaxis.set_minor_locator(NullLocator())
    for ax in fig.axes:
        _axis_style(ax)
    _save_pdf(fig, path, top_label="PSI")


def render_points(boundary, ticks, exponent, path):
    labels = [f"{v:g}" for v in ticks]
    power = str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    y_label = f"{CHANGE_LABEL}\n(×10{power})" if exponent else CHANGE_LABEL
    style = PANEL_STYLE
    layout = vp._compute_fig_layout_from_box_mm(
        nrows=1,
        ncols=1,
        boxsize_mm=style["boxsize"],
        x_label_text="Band",
        y_label_text=y_label,
        x_label_offset_mm=style["x_label_offset_mm"],
        y_label_offset_mm=5.82 + tick_width_offset(labels, "0"),
        axis_label_fontsize=style["axis_label_fontsize"],
        font_family=style["font_family"],
        dpi=style["dpi"],
    )
    fig, axis = plt.subplots(figsize=layout["figsize_in"], dpi=style["dpi"])
    left, bottom, right, top = layout["rect"]
    fig.subplots_adjust(left=left, bottom=bottom, right=right, top=top)
    fig.patch.set_alpha(0)
    axis.set_facecolor("none")
    axis.spines[["top", "right"]].set_visible(False)
    for side, offset, marker, color in zip(
        SIDES, (-0.10, 0.10), ("o", "s"), COLORS[:2], strict=True
    ):
        axis.plot(
            BAND_POSITIONS + offset,
            boundary[f"{side}_max_abs_delta"] / 10.0**exponent,
            marker=marker,
            markersize=3,
            linestyle="none",
            color=color,
            label=f"{side.capitalize()} edge",
        )
    axis.set_xlim(-0.45, 1.45)
    axis.set_ylim(-0.06 * ticks[-1], ticks[-1])
    axis.set_xticks(BAND_POSITIONS, labels=BAND_LABELS)
    axis.set_yticks(ticks, labels=labels)
    vp._draw_global_labels_and_title(
        fig,
        layout,
        x_label="Band",
        y_label=y_label,
        title=None,
        axis_label_fontsize=style["axis_label_fontsize"],
        font_family=style["font_family"],
    )
    fig.texts[-1].set_multialignment("center")
    _axis_style(axis)
    _framed_legend(axis, loc="upper left")
    _save_pdf(fig, path, top_label="PSI")


def render(output):
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    panels, off_peaks, on_peaks = {}, [], []
    for condition, (_, window) in CONDITIONS.items():
        heatmap = figures / f"psi_tfr_{condition}_mask_heatmap.pdf"
        points = figures / f"psi_band_{condition}_boundary_max_points.pdf"
        for path in (heatmap, points):
            if path.exists():
                raise FileExistsError(path)
        data = output / "data" / "psi" / condition
        boundary = pd.read_csv(data / "boundary_by_band.csv")
        limits, time_ticks = (
            ((57, 64), (58, 60, 62, 64))
            if window == 0.3
            else ((37, 84), (40, 50, 60, 70, 80))
        )
        with np.load(data / "phase_leakage.npz") as bundle:
            times = bundle["time_s"]
            values = bundle["off_abs_delta"].max(axis=0)
            np.testing.assert_array_equal(bundle["bands"], boundary["band"])
        choose = (times >= limits[0] - 0.05) & (times <= limits[1] + 0.05)
        frame = pd.DataFrame(
            values[:, choose], index=BAND_POSITIONS, columns=times[choose]
        )
        panels[condition] = frame, boundary, limits, time_ticks, heatmap, points
        off_peaks.append(
            np.nanmax(values[:, (times < BAD_START) | (times >= BAD_STOP)])
        )
        on_peaks.append(
            boundary[[f"{side}_max_abs_delta" for side in SIDES]].to_numpy().max()
        )

    heat_upper = MaxNLocator(nbins=4).tick_values(0, max(off_peaks))[-1]
    heat_ticks = [v for v in (0, 0.001, 0.01, 0.1, 1) if v <= heat_upper / 2.5] + [
        heat_upper
    ]
    peak = max(on_peaks) or TOLERANCE
    exponent = int(np.floor(np.log10(peak)))
    upper = max(peak, max(on_peaks) / 0.72) / 10.0**exponent
    point_ticks = MaxNLocator(nbins=4, min_n_ticks=3).tick_values(0, upper)
    with plt.rc_context(
        {
            "pdf.fonttype": 42,
            "font.family": PANEL_STYLE["font_family"],
            "savefig.transparent": False,
            "savefig.pad_inches": 0.025,
        }
    ):
        for frame, boundary, limits, time_ticks, heatmap, points in panels.values():
            render_heatmap(frame, boundary, limits, time_ticks, heat_ticks, heatmap)
            render_points(boundary, point_ticks, exponent, points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("compute")
    score.add_argument("--output", type=Path, default=ARCHIVE)
    score.add_argument("--condition", action="append", choices=tuple(CONDITIONS))
    score.add_argument("--jobs", type=int, default=min(12, os.cpu_count() or 1))
    plot = commands.add_parser("plot")
    plot.add_argument("--output", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.command == "compute":
        compute(args.output, args.condition or CONDITIONS, args.jobs)
    else:
        render(args.output)


if __name__ == "__main__":
    main()
