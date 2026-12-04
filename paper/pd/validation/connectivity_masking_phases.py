"""Score and plot connectivity leakage from paired broadband BAD annotations."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib import import_module
import json
import os
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.colors import SymLogNorm
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, NullLocator

from lfptensorpipe.app.tensor.connectivity_coordinator import (
    _assemble_blocks,
    _metric_from_shared,
    minimal_undirected_estimators,
)
from lfptensorpipe.app.tensor.runners.connectivity_trgc import _derive_trgc_tensor
from lfptensorpipe.ground_truth.base_lfp import BaseLfpSpec
from lfptensorpipe.ground_truth.connectivity import paired_waveforms
from lfptensorpipe.lfp.connectivity.grid import grid
from lfptensorpipe.lfp.runtime.tensor_helpers import (
    apply_dynamic_edge_mask_strict,
    connectivity_consumed_support_radii_seconds,
)
from lfptensorpipe.preproc.filter import add_head_tail_annotations

from ..viz import visualpaper as vp
from .connectivity_benchmark import _production_options
from .connectivity_trgc import ROUND_MS, TARGET_LAG_MS
from .connectivity_undirected import LABELS, METRICS
from .raw_power_masking_phases import (
    CONDITIONS,
    MIN_CYCLES,
    MT_P,
    SEED_ROOT,
    SEEDS,
    SFREQ,
    broadband_disturbance,
)
from .spectral_viz import FREQUENCY_TICKS, TOP_STRIP_STYLE

ARCHIVE = Path("/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/connectivity")
BAD_START, BAD_STOP = 60.0, 61.0
FREQUENCIES = np.arange(2.0, 96.0)
METRIC_LABELS = {"coherence": "Coherence", **LABELS, "trgc": "TRGC"}
TOLERANCE = 1e-6
NATIVE_BATCH = 64
PAIRS = [("A", "B"), ("B", "A")]
UNDIRECTED = ("coherence", *METRICS)
ESTIMATORS = minimal_undirected_estimators(list(UNDIRECTED))
_WORKER_RAWS = {}


def raw_input(signal):
    raw = mne.io.RawArray(
        signal, mne.create_info(["A", "B"], SFREQ, "dbs"), verbose=False
    )
    raw.set_annotations(
        mne.Annotations([BAD_START], [BAD_STOP - BAD_START], ["BAD"], ch_names=[["A"]])
    )
    return add_head_tail_annotations(raw, copy=False)[0]


def window_plan(raw, condition, directed):
    method, window = CONDITIONS[condition]
    options = _production_options(FREQUENCIES, method, window, MT_P, MIN_CYCLES, 0.025)
    del options["method"]
    if directed:
        options.update(
            pairs=PAIRS,
            ordered_pairs=True,
            multivariate=True,
            gc_lag_ms=TARGET_LAG_MS,
            group_by_samples=False,
            round_ms=ROUND_MS,
        )
        description, gc_meta = grid(
            raw, **options, method="gc", return_task_description=True
        )
        _, gc_tr_meta = grid(
            raw, **options, method="gc_tr", return_task_description=True
        )
        native_metadata = {"gc": gc_meta, "gc_tr": gc_tr_meta}
        meta = gc_meta
    else:
        description, native_metadata = grid(
            raw, **options, method=ESTIMATORS, return_task_description=True
        )
        meta = native_metadata["cohy"]
    times = meta["axes"]["time"]
    centers = np.rint(times * SFREQ).astype(int)
    feasible = np.zeros((FREQUENCIES.size, times.size), dtype=bool)
    for group in description["groups"]:
        outputs = group["output_frequency_indices"]
        feasible[np.ix_(outputs, group["valid_time_indices"])] = True
    radii = connectivity_consumed_support_radii_seconds(
        meta, sfreq=SFREQ, n_freqs=FREQUENCIES.size
    )
    if directed:
        # Both TRGC directions share the mask of the same channel pair.
        axes = meta["axes"] | {
            "channel": [("A", "B")],
            "shape": (1, 1, FREQUENCIES.size, times.size),
        }
        meta = meta | {"axes": axes}
    mask, _ = apply_dynamic_edge_mask_strict(
        raw=raw,
        tensor=np.ones((1, 1, FREQUENCIES.size, times.size)),
        metadata=meta,
        metric_label="TRGC" if directed else "Connectivity",
        freqs_lookup=FREQUENCIES.tolist(),
        radii_s=radii.tolist(),
    )
    mask = np.isnan(mask[0, 0])
    starts = np.rint((BAD_START - radii) * SFREQ).astype(int)
    stops = np.rint((BAD_STOP + radii) * SFREQ).astype(int)
    expected_bad = (centers >= starts[:, None]) & (centers < stops[:, None])
    columns = np.arange(times.size)
    retained = feasible & ~mask
    left = np.where(retained & (times < BAD_START), columns, -1).max(axis=1)
    right = np.where(retained & (times >= BAD_STOP), columns, times.size).min(axis=1)
    if (left < 0).any() or (right >= times.size).any():
        raise ValueError(f"No usable output next to BAD for {condition}.")
    actual_bad = mask & (columns > left[:, None]) & (columns < right[:, None])
    np.testing.assert_array_equal(actual_bad, expected_bad)

    return dict(
        description=description,
        native_metadata=native_metadata,
        options=options,
        times=times,
        centers=centers,
        feasible=feasible,
        mask=mask,
        bad=actual_bad,
        retained=retained,
        starts=starts,
        stops=stops,
        left=left,
        right=right,
    )


def contaminated_input(clean, seed):
    start, stop = round(BAD_START * SFREQ), round(BAD_STOP * SFREQ)
    dirty = clean.copy()
    dirty[0, start:stop] += broadband_disturbance(stop - start, int(seed))
    return dirty


def initialize_native_workers(clean):
    mne.set_log_level("ERROR")
    # Both the transform and Connectivity weights request identical DPSS tapers per epoch.
    # Keep their exact native values within the worker. Parent-process checks use MNE directly.
    tfr = import_module("mne.time_frequency.tfr")
    connectivity = import_module("mne_connectivity.spectral.time")
    tapers = lru_cache(maxsize=32)(tfr.dpss_windows)
    tfr.dpss_windows = connectivity.dpss_windows = tapers
    _WORKER_RAWS[0] = raw_input(clean)
    _WORKER_RAWS.update(
        {int(seed): raw_input(contaminated_input(clean, seed)) for seed in SEEDS}
    )


def native_grid(raw, options, method, **window_args):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"(divide by zero|invalid value) encountered in det",
            category=RuntimeWarning,
            module=r"numpy\.linalg\._linalg",
        )
        return grid(raw, **options, method=method, **window_args)


def native_task(task):
    seed, method, options, group_id, indices = task
    blocks, _ = native_grid(
        _WORKER_RAWS[seed],
        options,
        method,
        task_group_id=group_id,
        task_time_indices=indices,
        return_task_blocks=True,
    )
    return method, blocks


def metric_outputs(tensors, metadata, directed):
    if directed:
        trgc, _ = _derive_trgc_tensor(
            tensors["gc"],
            metadata["gc"],
            tensors["gc_tr"],
            metadata["gc_tr"],
            requested_pairs=[("A", "B")],
            compute_pairs=PAIRS,
        )
        return {"trgc": trgc[0, 0]}
    return {
        name: _metric_from_shared(name, tensors, metadata)[0][0, 0]
        for name in UNDIRECTED
    }


def estimate(pool, seed, plan, directed, reference=None):
    branches = ("gc", "gc_tr") if directed else (ESTIMATORS,)
    tasks = []
    computed = np.zeros_like(plan["feasible"])
    first, stop = round(BAD_START * SFREQ), round(BAD_STOP * SFREQ)
    for group in plan["description"]["groups"]:
        indices = group["valid_time_indices"]
        rows = group["output_frequency_indices"]
        if seed:
            radius = group["support_geometry"]["input_epoch_radius_samples"]
            centers = plan["centers"][indices]
            changed = indices[(centers + radius >= first) & (centers - radius < stop)]
            # Always recompute the immediately retained boundary windows.
            indices = np.union1d(
                changed, np.r_[plan["left"][rows], plan["right"][rows]]
            )
        computed[np.ix_(rows, indices)] = True
        for method in branches:
            tasks.extend(
                (
                    seed,
                    method,
                    plan["options"],
                    group["group_id"],
                    indices[start : start + NATIVE_BATCH],
                )
                for start in range(0, indices.size, NATIVE_BATCH)
            )
    results = {method: [] for method in branches}
    for method, blocks in pool.map(native_task, tasks):
        results[method].extend(blocks)
    tensors = {}
    for method, blocks in results.items():
        keys = (method,) if directed else method
        tensors.update(_assemble_blocks(plan["description"], keys, blocks))
    native = metric_outputs(tensors, plan["native_metadata"], directed)
    if reference is not None:
        # The remaining epochs contain exactly the same samples as the clean recording.
        native = {
            name: np.where(computed, values, reference[name])
            for name, values in native.items()
        }
    return native


def check_native(signal, plan, estimates, directed):
    """Check batch results and reused centers through direct, uncached native calls."""
    times = plan["times"]
    indices = np.unique(
        np.r_[
            np.searchsorted(times, (30.0, 60.5, 90.0)),
            plan["left"][[0, 18, -1]],
            plan["right"][[0, 18, -1]],
        ]
    )
    raw = raw_input(signal)
    options = plan["options"]
    if directed:
        gc, gc_meta = native_grid(raw, options, "gc", task_time_indices=indices)
        rev, rev_meta = native_grid(raw, options, "gc_tr", task_time_indices=indices)
        direct = metric_outputs(
            {"gc": gc, "gc_tr": rev}, {"gc": gc_meta, "gc_tr": rev_meta}, True
        )
    else:
        tensors, metadata = native_grid(
            raw, options, ESTIMATORS, task_time_indices=indices
        )
        direct = metric_outputs(tensors, metadata, False)
    for name, values in direct.items():
        np.testing.assert_array_equal(estimates[name][:, indices], values[:, indices])


def score_phase(state, clean, dirty, plan, seed):
    delta = np.abs(dirty - clean)
    better = np.isfinite(delta) & (
        ~np.isfinite(state["maximum"]) | (delta > state["maximum"])
    )
    state["maximum"][better] = delta[better]
    state["winner"][better] = seed
    rows = np.arange(FREQUENCIES.size)
    retained = np.where(plan["retained"], delta, np.nan)
    edges = np.stack([retained[rows, plan[side]] for side in ("left", "right")])
    state["boundary"].append(edges)
    state["scores"].append(
        {
            "phase_seed": seed,
            "off_left_margin_peak": np.nanmax(
                np.where(plan["bad"] & (plan["times"] < BAD_START), delta, np.nan)
            ),
            "off_right_margin_peak": np.nanmax(
                np.where(plan["bad"] & (plan["times"] >= BAD_STOP), delta, np.nan)
            ),
            "on_retained_peak": np.nanmax(retained),
            "on_retained_cells_above_tolerance": np.count_nonzero(retained > TOLERANCE),
            "estimator_missing_cells": np.count_nonzero(
                plan["feasible"] & ~np.isfinite(delta)
            ),
        }
    )


def save_results(output, condition, name, state, plan):
    data = output / "data" / name / condition
    data.mkdir(parents=True)
    boundary = pd.DataFrame({"frequency_hz": FREQUENCIES})
    for i, (side, endpoint, neighbor) in enumerate(
        (("left", "starts", 1), ("right", "stops", -1))
    ):
        col = plan[side]
        values = np.stack(state["boundary"])[:, i]
        boundary[f"{side}_expected_boundary_s"] = plan[endpoint] / SFREQ
        boundary[f"{side}_mask_edge_s"] = (
            plan["times"][col] + plan["times"][col + neighbor]
        ) / 2
        boundary[f"{side}_retained_center_s"] = plan["times"][col]
        boundary[f"{side}_max_abs_delta"] = np.max(values, axis=0)
        boundary[f"{side}_phase_seed"] = SEEDS[np.argmax(values, axis=0)]
    boundary.to_csv(data / "boundary_by_frequency.csv", index=False)
    scores = pd.DataFrame(state["scores"])
    scores.to_csv(data / "phase_scores.csv", index=False)
    np.savez_compressed(
        data / "phase_leakage.npz",
        frequency_hz=FREQUENCIES,
        time_s=plan["times"],
        off_max_abs_delta=state["maximum"],
        off_peak_phase_seed=state["winner"],
        annotation_mask=plan["mask"],
        feasible=plan["feasible"],
        phase_seeds=SEEDS,
    )
    summary = {
        "metric": name,
        "condition": condition,
        "pair": "A to B" if name == "trgc" else "A–B",
        "phase_count": len(SEEDS),
        "bad_interval_s": [BAD_START, BAD_STOP],
        "retained_cells_per_seed": int(plan["retained"].sum()),
        "annotation_mask_mismatch_cells": 0,
        "estimator": "Build Tensor production per-window Connectivity",
        "native_estimator_max_abs_probe_error": 0.0,
        "estimator_missing_cells": int(scores["estimator_missing_cells"].sum()),
        "off_margin_peak": float(
            scores[["off_left_margin_peak", "off_right_margin_peak"]].max().max()
        ),
        "on_boundary_peak": float(
            boundary[["left_max_abs_delta", "right_max_abs_delta"]].max().max()
        ),
        "on_retained_peak": float(scores["on_retained_peak"].max()),
        "on_retained_cells_above_tolerance": int(
            scores["on_retained_cells_above_tolerance"].sum()
        ),
        "tolerance": TOLERANCE,
    }
    (data / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"{condition} {name}: retained peak {summary['on_retained_peak']:.3g}",
        flush=True,
    )


def clean_input():
    spec = BaseLfpSpec(sfreq=SFREQ, channels=2, rms_uv=8.0)
    coupling = np.broadcast_to(np.array([0.6, 0.3])[:, None], (2, int(120 * SFREQ)))
    pair, _ = paired_waveforms(
        spec, seed_root=SEED_ROOT, seed=1, delay_samples=5, coupling=coupling
    )
    return pair[0]


def compute_condition(output, condition, clean, raw, directed, pool):
    plan = window_plan(raw, condition, directed)
    estimates = estimate(pool, 0, plan, directed)
    check_native(clean, plan, estimates, directed)
    states = {
        name: dict(
            maximum=np.full(values.shape, np.nan),
            winner=np.zeros(values.shape, dtype=np.uint8),
            boundary=[],
            scores=[],
        )
        for name, values in estimates.items()
    }
    pair_type = "TRGC" if directed else "undirected"
    for seed in SEEDS:
        contaminated = estimate(pool, int(seed), plan, directed, reference=estimates)
        if seed == 1:
            check_native(contaminated_input(clean, seed), plan, contaminated, directed)
        for name, state in states.items():
            score_phase(state, estimates[name], contaminated[name], plan, int(seed))
        if seed % 5 == 0:
            print(
                f"{condition}, {pair_type}: {seed} of {len(SEEDS)} phases", flush=True
            )
    for name, state in states.items():
        save_results(output, condition, name, state, plan)


def compute(output, selected, jobs):
    for condition in selected:
        for metric in METRIC_LABELS:
            if (output / "data" / metric / condition).exists():
                raise FileExistsError(output / "data" / metric / condition)
    clean = clean_input()
    with mne.use_log_level("ERROR"), ProcessPoolExecutor(
        max_workers=jobs,
        initializer=initialize_native_workers,
        initargs=(clean,),
    ) as pool:
        raw = raw_input(clean)
        for condition in selected:
            for directed in (False, True):
                compute_condition(output, condition, clean, raw, directed, pool)


PANEL_STYLE = dict(
    font_family="Arial Unicode MS",
    axis_label_fontsize=7,
    tick_label_fontsize=6,
    boxsize=(30, 25),
    x_label_offset_mm=5,
    title=None,
    grid=False,
    transparent=True,
    dpi=600,
)


def tick_width_offset(labels, reference):
    """Keep the Raw Power label gap when the widest tick string changes."""
    renderer = RendererAgg(1, 1, 72)
    font = FontProperties(family=PANEL_STYLE["font_family"], size=6)
    widths = [
        renderer.get_text_width_height_descent(label, font, False)[0]
        for label in [*labels, reference]
    ]
    return (max(widths[:-1]) - widths[-1]) * 25.4 / 72


def save_panel(fig, path, name):
    vp._add_strips_mm(
        fig,
        np.array([[fig.axes[0]]]),
        col_labels=[METRIC_LABELS[name]],
        **TOP_STRIP_STYLE,
    )
    strip = fig.axes[-1]
    strip.add_patch(
        Rectangle(
            (0, 0),
            1,
            1,
            transform=strip.transAxes,
            facecolor=strip.get_facecolor(),
            edgecolor="none",
            zorder=0,
        )
    )
    for axis in fig.axes:
        axis.tick_params(width=0.60, labelsize=6)
        for spine in axis.spines.values():
            spine.set_linewidth(0.60)
    fig.savefig(path, dpi=600, transparent=True, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def render_heatmap(name, condition, frame, boundary, upper, dest):
    _, window = CONDITIONS[condition]
    if window == 0.3:
        limits, time_ticks = (57, 64), (58, 60, 62, 64)
    else:
        limits, time_ticks = (37, 84), (40, 50, 60, 70, 80)
    ticks = [x for x in (0, 0.001, 0.01, 0.1, 1) if x < upper] + [upper]
    tick_labels = [f"{value:g}" for value in ticks]
    fig = vp.plot_single_effect_df(
        pd.DataFrame({"Value": [frame]}),
        **PANEL_STYLE,
        x_label="Time (s)",
        x_limits=limits,
        y_label="Frequency (Hz)",
        y_log=True,
        y_limits=(2, 95),
        y_label_offset_mm=7,
        colorbar_label="Max. absolute change",
        colorbar_width_mm=3,
        colorbar_pad_mm=2,
        cbar_label_offset_mm=7.385 + tick_width_offset(tick_labels, "100"),
        cmap=plt.get_cmap("viridis").with_extremes(bad="#EFEFEF"),
        vmode="manual",
        vmin=0,
        vmax=upper,
    )
    axis, colorbar = fig.axes
    mesh = axis.collections[0]
    mesh.set_norm(SymLogNorm(linthresh=0.001, linscale=0.35, vmin=0, vmax=upper))
    mesh.set_rasterized(True)
    band_edges = mesh.get_coordinates()[:, 0, 1]
    axis.axvspan(BAD_START, BAD_STOP, color="#D9DDDE", lw=0, zorder=3)
    if window == 0.3:
        axis.text(
            (BAD_START + BAD_STOP) / 2,
            14,
            "BAD",
            ha="center",
            va="center",
            fontsize=6,
            color="#343B42",
            zorder=4,
        )
    for side in ("left", "right"):
        axis.stairs(
            boundary[f"{side}_mask_edge_s"].to_numpy(),
            band_edges,
            orientation="horizontal",
            baseline=None,
            fill=False,
            color="white",
            linestyle="--",
            linewidth=0.60,
            zorder=5,
        )
    axis.set_xticks(time_ticks)
    axis.set_yticks(FREQUENCY_TICKS, labels=[str(freq) for freq in FREQUENCY_TICKS])
    axis.yaxis.set_minor_locator(NullLocator())
    colorbar.set_yticks(ticks, labels=tick_labels)
    colorbar.yaxis.set_minor_locator(NullLocator())
    save_panel(fig, dest, name)


def render_curve(name, boundary, ticks, exponent, dest):
    sides = ["Left edge", "Right edge"]
    values = [
        pd.Series(
            boundary[f"{side}_max_abs_delta"].to_numpy() / 10.0**exponent,
            index=boundary["frequency_hz"],
        )
        for side in ("left", "right")
    ]
    power = str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    y_label = f"Max. absolute change\n(×10{power})"
    tick_labels = [f"{value:g}" for value in ticks]
    fig = vp.plot_double_interaction_series(
        pd.DataFrame({"Side": sides, "Panel": "Boundary", "Value": values}),
        **PANEL_STYLE,
        value_col="Value",
        x_var="Side",
        x_levels=sides,
        panel_var="Panel",
        x_label="Frequency (Hz)",
        x_log=True,
        x_limits=(2, 95),
        y_label=y_label,
        y_limits=(0, ticks[-1]),
        y_ticks=ticks,
        y_tick_labels=tick_labels,
        y_label_offset_mm=5.82 + tick_width_offset(tick_labels, "0"),
        line_palette=["#E64B35", "#4DBBD5"],
        line_width=1.0,
        line_alpha=1,
        show_ribbon=False,
        show_top_right_axes=False,
        n_grid=None,
        strip_top_height_mm=0,
        strip_pad_mm=0,
        legend_loc="none",
    )
    axis = fig.axes[0]
    next(text for text in fig.texts if text.get_text() == y_label).set_multialignment(
        "center"
    )
    axis.set_xticks(FREQUENCY_TICKS, labels=[str(freq) for freq in FREQUENCY_TICKS])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.lines[1].set_linestyle("--")
    legend = axis.legend(
        axis.lines[:2],
        sides,
        loc="upper left",
        fontsize=6,
        borderaxespad=0.35,
        borderpad=0.30,
        handlelength=1.5,
        handletextpad=0.45,
        facecolor="white",
        fancybox=True,
        framealpha=0.90,
    )
    legend.get_frame().set_edgecolor("#CCCCCC")
    legend.get_frame().set_linewidth(0.60)
    save_panel(fig, dest, name)


def render(output):
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    with plt.rc_context(
        {"pdf.fonttype": 42, "font.family": PANEL_STYLE["font_family"]}
    ):
        for name in METRIC_LABELS:
            panels = {}
            for condition, (_, window) in CONDITIONS.items():
                data = output / "data" / name / condition
                boundary = pd.read_csv(data / "boundary_by_frequency.csv")
                with np.load(data / "phase_leakage.npz") as bundle:
                    times = bundle["time_s"]
                    lower, upper = (57, 64) if window == 0.3 else (37, 84)
                    choose = (times >= lower - 0.05) & (times <= upper + 0.05)
                    np.testing.assert_array_equal(
                        bundle["frequency_hz"], boundary["frequency_hz"]
                    )
                    frame = pd.DataFrame(
                        bundle["off_max_abs_delta"][:, choose],
                        index=bundle["frequency_hz"],
                        columns=times[choose],
                    )
                panels[condition] = frame, boundary
            off_peak = max(np.nanmax(frame.to_numpy()) for frame, _ in panels.values())
            heat_upper = (
                MaxNLocator(nbins=4).tick_values(0, off_peak)[-1]
                if name == "trgc"
                else 1.0
            )
            on_peak = max(
                table[["left_max_abs_delta", "right_max_abs_delta"]].to_numpy().max()
                for _, table in panels.values()
            )
            peak = on_peak if on_peak > 0 else TOLERANCE
            exponent = int(np.floor(np.log10(peak)))
            left_peak = max(
                table.loc[
                    table["frequency_hz"] <= 20,
                    ["left_max_abs_delta", "right_max_abs_delta"],
                ]
                .to_numpy()
                .max()
                for _, table in panels.values()
            )
            # Leave the upper-left box clear for the in-panel legend.
            upper = max(1.04 * peak, left_peak / 0.70)
            ticks = MaxNLocator(nbins=4, min_n_ticks=3).tick_values(
                0, upper / 10.0**exponent
            )
            for condition, (frame, boundary) in panels.items():
                stem = f"{name}_tfr_{condition}"
                render_heatmap(
                    name,
                    condition,
                    frame,
                    boundary,
                    heat_upper,
                    figures / f"{stem}_mask_heatmap.pdf",
                )
                render_curve(
                    name,
                    boundary,
                    ticks,
                    exponent,
                    figures / f"{stem}_boundary_max_curves.pdf",
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("compute", "plot"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--output", type=Path, default=ARCHIVE)
        if command == "compute":
            subparser.add_argument(
                "--condition", action="append", choices=tuple(CONDITIONS)
            )
            subparser.add_argument(
                "--jobs", type=int, default=min(12, os.cpu_count() or 1)
            )
    args = parser.parse_args()
    if args.command == "compute":
        compute(args.output, args.condition or CONDITIONS, args.jobs)
    else:
        render(args.output)


if __name__ == "__main__":
    main()
