"""Score BAD-boundary leakage with the four production Burst estimators."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from joblib import Parallel, delayed
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import mne
import numpy as np
import pandas as pd

from lfptensorpipe.app.path_resolver import PathResolver, RecordContext
from lfptensorpipe.app.preproc import service as preproc
from lfptensorpipe.app.tensor.paths import tensor_metric_tensor_path
from lfptensorpipe.app.tensor.runners.burst import run_burst_metric
from lfptensorpipe.ground_truth.burst import (
    BAND_HZ,
    BAND_NAME,
    CARRIER_HZ,
    CHANNEL,
    SFREQ,
)
from lfptensorpipe.io.burst_thresholds import load_burst_threshold_json
from lfptensorpipe.io.pkl_io import load_pkl
from lfptensorpipe.lfp.burst.grid import _band_magnitude, grid as burst_grid
from lfptensorpipe.lfp.burst.timeline import (
    MappedFragment,
    reduce_burst_scalars,
    sample_cell_edges,
)
from lfptensorpipe.lfp.mask.annotations import (
    annotation_sample_support_by_channel,
    valid_segments_from_annotation_support,
)

from ..viz import visualpaper as vp
from .burst_benchmark import DEFAULT_ROOT as BURST_ROOT, METHOD_LABELS, read_burst_protocol
from .connectivity_masking_phases import PANEL_STYLE, tick_width_offset
from .connectivity_viz import COLORS, _axis_style, _framed_legend
from .raw_power_masking_phases import (
    BAD_START,
    BAD_STOP,
    SEED_ROOT,
    SEEDS,
    broadband_disturbance,
)
from .spectral_viz import _save_pdf


ARCHIVE = Path("build/benchmarks/build_tensor/masking/burst")
DURATION_S = 120.0
BAD_FIRST, BAD_STOP_SAMPLE = round(BAD_START * SFREQ), round(BAD_STOP * SFREQ)
GUARD_SAMPLES = {
    "hilbert-iir": 169,
    "hilbert-fir": 121,
    "morlet": 215,
    "multitaper": 135,
}
MODES = (
    ("off", False, False),
    ("isolated", True, True),
)
MODE_KEYS = tuple(mode for mode, _, _ in MODES)
MODE_LABELS = ("OFF", "Mask + isolation")
PROBE_LIMITS_S = (57.0, 63.0)
PROBE_RAMP_S = 1.0
PROBE_PHASE_RAD = np.pi / 4
PLOT_LIMITS_S = (59, 62)


def archived_input(source, *, probe_peak_v=None):
    with mne.io.read_raw_fif(source / "ground_truth.fif", verbose="ERROR") as raw:
        np.testing.assert_equal(raw.info["sfreq"], SFREQ)
        np.testing.assert_equal(raw.n_times, round(DURATION_S * SFREQ))
        np.testing.assert_equal(raw.first_samp, 0)
        np.testing.assert_equal(raw.ch_names, [CHANNEL])
        signal = raw.get_data()[0]
        info, annotations = raw.info.copy(), raw.annotations.copy()
        times = raw.times
    events = pd.read_csv(source / "events.csv", float_precision="round_trip")
    start, stop = PROBE_LIMITS_S
    overlaps = (events["support_start_sample"] < stop * SFREQ) & (
        events["support_stop_sample"] > start * SFREQ
    )
    if overlaps.any():
        raise ValueError("The B4 probe interval overlaps an archived packet.")
    if probe_peak_v is None:
        low_snr = (events["half"] == "low_snr") & (events["event_class"] == "burst")
        probe_peak_v = float(events.loc[low_snr, "peak_amp_v"].iloc[0])
    fraction = np.clip(np.minimum(times - start, stop - times) / PROBE_RAMP_S, 0, 1)
    taper = (1 - np.cos(np.pi * fraction)) / 2
    signal += (
        probe_peak_v
        * taper
        * np.cos(2 * np.pi * CARRIER_HZ * (times - BAD_START) + PROBE_PHASE_RAD)
    )
    annotations.append(BAD_START, BAD_STOP - BAD_START, "BAD")
    return (signal, info, annotations), dict(
        frequency_hz=CARRIER_HZ,
        peak_amplitude_v=probe_peak_v,
        support_s=list(PROBE_LIMITS_S),
        plateau_s=[start + PROBE_RAMP_S, stop - PROBE_RAMP_S],
        ramp_s=PROBE_RAMP_S,
        phase_reference_s=BAD_START,
        phase_rad=PROBE_PHASE_RAD,
    )


def expected_support(n_samples, guard):
    if guard == 0:
        return np.ones(n_samples, dtype=bool)
    # Finish puts a point EDGE at the last source sample.
    sample = np.arange(n_samples)
    return (
        (sample >= guard)
        & (sample < n_samples - 1 - guard)
        & ((sample < BAD_FIRST - guard) | (sample >= BAD_STOP_SAMPLE + guard))
    )


def measure_pre_guard(raw, options):
    observed = []

    def record_magnitude(data, **params):
        samples = np.asarray(data).ravel().copy()
        envelope = _band_magnitude(data, **params)
        observed.append((samples, np.asarray(envelope).ravel().copy()))
        return envelope

    with patch(f"{burst_grid.__module__}._band_magnitude", new=record_magnitude):
        tensor, meta = burst_grid(raw, **options)
    params = meta["params"]
    spans = [(0, raw.n_times)]
    if params["boundary_isolated_filter_effective"]:
        excluded, points, _ = annotation_sample_support_by_channel(
            raw,
            channels=[CHANNEL],
            keep=options["edge_anno"],
            mode=params["edge_match"],
        )
        guard = params["edge_guard_samples_by_band"][0]
        spans = [
            (start, stop)
            for start, stop in valid_segments_from_annotation_support(
                excluded[0], points[0]
            )
            if stop - start > 2 * guard
        ]
    source = raw.get_data(picks=[CHANNEL])[0]
    pre_guard = np.full(raw.n_times, np.nan)
    for (start, stop), (samples, envelope) in zip(spans, observed, strict=True):
        np.testing.assert_array_equal(samples, source[start:stop])
        pre_guard[start:stop] = envelope
    return tensor, meta, pre_guard


def measure_mode(
    raw, context, method, options, threshold_path, threshold, config, mask, isolate
):
    source = preproc.rawdata_input_fif_path(context)
    source.parent.mkdir(parents=True)
    raw.save(source, fmt="double", verbose=False)
    for operation in (
        preproc.bootstrap_raw_step_from_rawdata,
        preproc.apply_finish_step,
    ):
        ok, message = operation(context)
        if not ok:
            raise RuntimeError(message)

    estimator = options.copy()
    step_hz = estimator.pop("freq_step_hz", 1.0)
    captured = []

    def observe_grid(raw, **grid_options):
        tensor, metadata, pre_guard = measure_pre_guard(raw, grid_options)
        captured.append(pre_guard)
        return tensor, metadata

    ok, message = run_burst_metric(
        context,
        low_freq=BAND_HZ[0],
        high_freq=BAND_HZ[1],
        step_hz=step_hz,
        mask_edge_effects=mask,
        bands=[{"name": BAND_NAME, "start": BAND_HZ[0], "end": BAND_HZ[1]}],
        selected_channels=[CHANNEL],
        boundary_isolated_filter=isolate,
        min_cycles=config.min_cycles,
        max_cycles=config.max_cycles,
        decim=1,
        thresholds=threshold,
        thresholds_source_path=str(threshold_path),
        notches=[],
        n_jobs=1,
        burst_grid_fn=observe_grid,
        **estimator,
    )
    if not ok:
        raise RuntimeError(message)
    output = load_pkl(tensor_metric_tensor_path(PathResolver(context), "burst"))
    meta = output["meta"]
    values = output["tensor"][0, 0, 0]
    np.testing.assert_array_equal(meta["axes"]["time"], raw.times)
    np.testing.assert_array_equal(meta["qc"]["thresholds"], threshold["values"])
    np.testing.assert_equal(
        meta["params"]["boundary_isolated_filter_effective"], isolate
    )
    guard = meta["params"]["edge_guard_samples_by_band"][0]
    np.testing.assert_equal(guard, GUARD_SAMPLES[method] if mask else 0)
    expected = expected_support(raw.n_times, guard)
    np.testing.assert_array_equal(np.isnan(values), ~expected)
    if not np.all(
        np.isfinite(values[expected])
        & ((values[expected] == 0) | (values[expected] > 1))
    ):
        raise ValueError("Burst output violates its native value semantics.")
    (pre_guard,) = captured
    accepted = values > 1
    np.testing.assert_array_equal(
        values[accepted], pre_guard[accepted] / threshold["values"][0][0]
    )
    return values, pre_guard


def measure_phase(
    clean_index, seed, waveform, method, threshold_path, threshold, config
):
    clean, info, annotations = waveform
    signal = clean.copy()
    if seed:
        signal[BAD_FIRST:BAD_STOP_SAMPLE] += broadband_disturbance(
            BAD_STOP_SAMPLE - BAD_FIRST, seed
        )
    raw = mne.io.RawArray(signal[None, :], info, verbose=False)
    raw.set_annotations(annotations)
    with TemporaryDirectory() as scratch, mne.use_log_level("ERROR"):
        measured = [
            measure_mode(
                raw,
                RecordContext(Path(scratch), "sub-synthetic", key),
                method,
                config.methods[method],
                threshold_path,
                threshold,
                config,
                mask,
                isolate,
            )
            for key, mask, isolate in MODES
        ]
    injection = signal[BAD_FIRST:BAD_STOP_SAMPLE] - clean[BAD_FIRST:BAD_STOP_SAMPLE]
    values, envelopes = zip(*measured, strict=True)
    return clean_index, seed, np.stack(values), np.stack(envelopes), injection


def write_edge_ensemble(folder, method, envelopes, clean_seeds, thresholds_v):
    first, last = (round(value * SFREQ) for value in PLOT_LIMITS_S)
    window = slice(first, last + 1)
    clean_off = envelopes[:, 0, 0, window]
    contaminated_on = envelopes[:, 1:, 1, window]
    ensemble = (
        np.abs(contaminated_on - clean_off[:, None, :]) / thresholds_v[:, None, None]
    )
    worst = np.fmax.reduce(ensemble, axis=(0, 1))
    guard = GUARD_SAMPLES[method]
    a, b = BAD_FIRST - first, BAD_STOP_SAMPLE - first
    by_side = {}
    for side, inner, outer in (
        ("left", slice(a - guard, a), slice(a - 2 * guard, a - guard)),
        ("right", slice(b, b + guard), slice(b + guard, b + 2 * guard)),
    ):
        by_side[side] = dict(
            guard_rms_p75=float(np.sqrt(np.mean(worst[inner] ** 2))),
            retained_window_rms_p75=float(np.sqrt(np.mean(worst[outer] ** 2))),
            guard_peak_p75=float(np.max(worst[inner])),
        )
    with (folder / "edge_guard.npz").open("xb") as stream:
        np.savez_compressed(
            stream,
            time_s=np.arange(first, last + 1) / SFREQ,
            clean_seeds=clean_seeds,
            phase_seeds=SEEDS,
            thresholds_v=thresholds_v,
            edge_error_p75=ensemble,
        )
    return by_side


def score_method(
    output,
    method,
    values,
    envelopes,
    injection,
    threshold_paths,
    estimator,
    clean_seeds,
    thresholds_v,
    config,
    probe,
    edge_results,
):
    clean, contaminated = values[:, 0], values[:, 1:]
    times = np.arange(clean.shape[-1]) / SFREQ
    edges = sample_cell_edges(times)
    support = np.isfinite(clean[0])
    common = np.isfinite(values).all(axis=(0, 1, 2))
    fragment = [MappedFragment(edges[0], edges[-1], edges[0], edges[-1], 0)]
    exposure = common.sum() / SFREQ
    left = int(np.flatnonzero(support[1] & (times < BAD_START))[-1])
    right = int(np.flatnonzero(support[1] & (times >= BAD_STOP))[0])
    guard_samples = GUARD_SAMPLES[method]
    within_guard = np.zeros(times.shape, dtype=bool)
    within_guard[left + 1 : BAD_FIRST] = True
    within_guard[BAD_STOP_SAMPLE:right] = True
    pre_guard = np.isfinite(envelopes).all(axis=(0, 1, 2))
    boundary_rows, scores = [], []
    for index, (mode, mask, _) in enumerate(MODES):
        guard = guard_samples if mask else 0
        boundary_rows.append(
            dict(
                mode=mode,
                guard_samples=guard,
                guard_s=guard / SFREQ,
                left_mask_edge_s=edges[left + 1] if mask else None,
                right_mask_edge_s=edges[right] if mask else None,
                left_retained_sample=left if mask else None,
                right_retained_sample=right if mask else None,
                left_retained_s=times[left] if mask else None,
                right_retained_s=times[right] if mask else None,
                valid_samples=int(support[index].sum()),
                valid_time_s=support[index].sum() / SFREQ,
                common_valid_time_s=exposure,
            )
        )
        for clean_index, (clean_seed, threshold_v) in enumerate(
            zip(clean_seeds, thresholds_v, strict=True)
        ):
            reference = clean[clean_index, index]
            baseline = reduce_burst_scalars(
                np.where(common, reference, np.nan), times, fragment, cell_edges=edges
            )
            np.testing.assert_allclose(
                baseline.valid_duration, exposure, rtol=0, atol=1e-12
            )
            for phase_index, seed in enumerate(SEEDS, start=1):
                signal = values[clean_index, phase_index, index]
                block = injection[clean_index, phase_index]
                state_diff = (signal > 1).astype(np.int8) - (reference > 1).astype(
                    np.int8
                )
                added = int(np.count_nonzero(common & (state_diff > 0)))
                lost = int(np.count_nonzero(common & (state_diff < 0)))
                measured = reduce_burst_scalars(
                    np.where(common, signal, np.nan), times, fragment, cell_edges=edges
                )
                np.testing.assert_allclose(
                    measured.valid_duration, exposure, rtol=0, atol=1e-12
                )
                delta = np.abs(signal - reference)
                leakage = (
                    np.abs(
                        envelopes[clean_index, phase_index, index]
                        - envelopes[clean_index, 0, index]
                    )
                    / threshold_v
                )
                scores.append(
                    dict(
                        mode=mode,
                        clean_seed=int(clean_seed),
                        phase_seed=int(seed),
                        injected_rms_mv=1e3 * np.sqrt(np.mean(block**2)),
                        injected_abs_peak_mv=1e3 * np.abs(block).max(),
                        common_valid_time_s=measured.valid_duration,
                        clean_burst_time_s=baseline.burst_duration,
                        dirty_burst_time_s=measured.burst_duration,
                        clean_occupancy_pct=baseline.occupancy,
                        dirty_occupancy_pct=measured.occupancy,
                        occupancy_change_pp=measured.occupancy - baseline.occupancy,
                        added_burst_samples=added,
                        lost_burst_samples=lost,
                        mismatch_pct=100 * (added + lost) / common.sum(),
                        left_state_delta=int(state_diff[left]),
                        right_state_delta=int(state_diff[right]),
                        left_native_abs_delta=delta[left],
                        right_native_abs_delta=delta[right],
                        retained_native_peak=delta[common].max(),
                        bad_peak_in_guard_p75=leakage[within_guard].max(),
                        bad_peak_outside_bad_p75=leakage[pre_guard].max(),
                        bad_peak_in_retained_p75=leakage[common].max(),
                    )
                )
    table = pd.DataFrame(scores)
    boundaries = pd.DataFrame(boundary_rows)
    stats = {}
    for mode, rows in table.groupby("mode", sort=False):
        stats[mode] = dict(
            max_mismatch_pct=float(rows["mismatch_pct"].max()),
            max_abs_occupancy_change_pp=float(rows["occupancy_change_pp"].abs().max()),
            max_boundary_native_abs_delta=float(
                rows[["left_native_abs_delta", "right_native_abs_delta"]]
                .to_numpy()
                .max()
            ),
            max_retained_native_abs_delta=float(rows["retained_native_peak"].max()),
            max_bad_in_guard_p75=float(rows["bad_peak_in_guard_p75"].max()),
            max_bad_outside_bad_p75=float(rows["bad_peak_outside_bad_p75"].max()),
            max_bad_in_retained_p75=float(rows["bad_peak_in_retained_p75"].max()),
            total_changed_samples=int(
                rows["added_burst_samples"].sum() + rows["lost_burst_samples"].sum()
            ),
        )
    summary = dict(
        method=method,
        estimator=estimator,
        band=BAND_NAME,
        band_hz=list(BAND_HZ),
        clean_records=[
            str(path.parents[1] / "ground_truth.fif") for path in threshold_paths
        ],
        probe=probe,
        threshold_sources=[str(path) for path in threshold_paths],
        thresholds_v=thresholds_v.tolist(),
        min_cycles=config.min_cycles,
        max_cycles=config.max_cycles,
        sample_rate_hz=SFREQ,
        duration_s=DURATION_S,
        bad_interval_s=[BAD_START, BAD_STOP],
        phase_seed_root=SEED_ROOT,
        clean_seed_count=len(clean_seeds),
        phase_count=len(SEEDS),
        pair_count=len(clean_seeds) * len(SEEDS),
        guard_samples=GUARD_SAMPLES[method],
        common_valid_samples=int(common.sum()),
        common_valid_time_s=exposure,
        clean_edge_error_by_side=edge_results,
        modes=stats,
    )
    dest = output / "data" / method
    table.to_csv(dest / "phase_scores.csv", index=False)
    boundaries.to_csv(dest / "boundaries.csv", index=False)
    np.savez_compressed(
        dest / "phase_leakage.npz",
        time_s=times,
        clean_seeds=clean_seeds,
        phase_seeds=SEEDS,
        thresholds_v=thresholds_v,
        modes=np.asarray(MODE_KEYS),
        clean=clean,
        contaminated=contaminated,
        clean_pre_guard_envelope=envelopes[:, 0],
        contaminated_pre_guard_envelope=envelopes[:, 1:],
        common_valid=common,
    )
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"{method}: {len(clean_seeds) * len(SEEDS)} pairs scored and archived.",
        flush=True,
    )


def compute(output, jobs, burst_root=BURST_ROOT):
    for method in METHOD_LABELS:
        dest = output / "data" / method
        if dest.exists():
            raise FileExistsError(dest)
    config = read_burst_protocol(burst_root / "data")
    clean_seeds = np.asarray(config.replicates, dtype=int)
    sources = [
        burst_root / "data" / f"seed-{seed:02d}" for seed in clean_seeds
    ]
    first_waveform, probe = archived_input(sources[0])
    waveforms = [first_waveform]
    for source in sources[1:]:
        waveform, _ = archived_input(source, probe_peak_v=probe["peak_amplitude_v"])
        waveforms.append(waveform)
    n_samples = first_waveform[0].size
    with Parallel(
        n_jobs=jobs, return_as="generator_unordered", max_nbytes=None
    ) as pool:
        for method in METHOD_LABELS:
            threshold_paths = [
                source / method / "thresholds.json" for source in sources
            ]
            thresholds = [load_burst_threshold_json(path) for path in threshold_paths]
            thresholds_v = np.asarray(
                [threshold["values"][0][0] for threshold in thresholds]
            )
            values = np.empty((len(clean_seeds), len(SEEDS) + 1, len(MODES), n_samples))
            envelopes = np.empty_like(values)
            injection = np.empty(
                (len(clean_seeds), len(SEEDS) + 1, BAD_STOP_SAMPLE - BAD_FIRST)
            )
            tasks = (
                delayed(measure_phase)(
                    clean_index,
                    int(seed),
                    waveform,
                    method,
                    threshold_path,
                    threshold,
                    config,
                )
                for clean_index, (waveform, threshold_path, threshold) in enumerate(
                    zip(waveforms, threshold_paths, thresholds, strict=True)
                )
                for seed in (0, *SEEDS)
            )
            for clean_index, seed, native, pre_guard, block in pool(tasks):
                values[clean_index, seed] = native
                envelopes[clean_index, seed] = pre_guard
                injection[clean_index, seed] = block
            print(
                f"{method}: production runs complete, scoring and compressing data.",
                flush=True,
            )
            folder = output / "data" / method
            folder.mkdir(parents=True, exist_ok=False)
            edge_results = write_edge_ensemble(
                folder, method, envelopes, clean_seeds, thresholds_v
            )
            score_method(
                output,
                method,
                values,
                envelopes,
                injection,
                threshold_paths,
                thresholds[0]["estimator"],
                clean_seeds,
                thresholds_v,
                config,
                probe,
                edge_results,
            )


def render_panel(times, traces, labels, boundary, ticks, method_label, y_label, path):
    style = PANEL_STYLE
    tick_labels = [f"{value:g}" for value in ticks]
    x_label = "Time (s)"
    layout = vp._compute_fig_layout_from_box_mm(
        nrows=1,
        ncols=1,
        boxsize_mm=style["boxsize"],
        x_label_text=x_label,
        y_label_text=y_label,
        x_label_offset_mm=style["x_label_offset_mm"],
        y_label_offset_mm=5.82 + tick_width_offset(tick_labels, "0"),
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
    left_edge, right_edge = boundary
    for start, stop in ((left_edge, BAD_START), (BAD_STOP, right_edge)):
        axis.axvspan(start, stop, color="#EAF1F2", linewidth=0, zorder=0)
    axis.axvspan(BAD_START, BAD_STOP, color="#D9DDDE", linewidth=0, zorder=0)
    for edge in boundary:
        axis.axvline(edge, color="#5E6970", linestyle="--", linewidth=0.60, zorder=1)
    axis.text(
        (BAD_START + BAD_STOP) / 2,
        0.12,
        "BAD",
        transform=axis.get_xaxis_transform(),
        ha="center",
        va="center",
        color="#343B42",
        fontsize=6,
    )
    for values, label, color, linestyle in zip(
        traces, labels, COLORS[: len(traces)], ("-", "--")[: len(traces)], strict=True
    ):
        axis.plot(
            times, values, color=color, linestyle=linestyle, linewidth=1, label=label
        )
    axis.set_xlim(*PLOT_LIMITS_S)
    axis.set_ylim(-0.04 * ticks[-1], ticks[-1])
    axis.set_xticks(range(PLOT_LIMITS_S[0], PLOT_LIMITS_S[1] + 1))
    axis.set_yticks(ticks, labels=tick_labels)
    vp._draw_global_labels_and_title(
        fig,
        layout,
        x_label=x_label,
        y_label=y_label,
        title=None,
        axis_label_fontsize=style["axis_label_fontsize"],
        font_family=style["font_family"],
    )
    fig.texts[-1].set_multialignment("center")
    _axis_style(axis)
    if len(labels) > 1:
        _framed_legend(axis, loc="upper left")
    _save_pdf(fig, path, top_label=method_label)


def render(output, *, edge_only=False):
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    edge_panels, leakage_panels = [], []
    for method, label in METHOD_LABELS.items():
        folder = output / "data" / method
        boundary = (
            pd.read_csv(folder / "boundaries.csv").set_index("mode").loc["isolated"]
        )
        edges = (boundary["left_mask_edge_s"], boundary["right_mask_edge_s"])
        edge_path = figures / f"burst_{method}_edge_guard.pdf"
        if edge_path.exists():
            raise FileExistsError(edge_path)
        with np.load(folder / "edge_guard.npz") as source:
            edge = np.fmax.reduce(source["edge_error_p75"], axis=(0, 1))
            edge_panels.append(
                (label, source["time_s"], edges, edge[None, :], edge_path)
            )
        if edge_only:
            continue
        leakage_path = figures / f"burst_{method}_bad_leakage.pdf"
        if leakage_path.exists():
            raise FileExistsError(leakage_path)
        with np.load(folder / "phase_leakage.npz") as source:
            np.testing.assert_array_equal(source["modes"], MODE_KEYS)
            times = source["time_s"]
            selected = (times >= PLOT_LIMITS_S[0]) & (times <= PLOT_LIMITS_S[1])
            times = times[selected]
            thresholds_v = source["thresholds_v"]
            clean = source["clean_pre_guard_envelope"][..., selected]
            contaminated = source["contaminated_pre_guard_envelope"][..., selected]
        leakage = np.fmax.reduce(
            np.abs(contaminated - clean[:, None, ...])
            / thresholds_v[:, None, None, None],
            axis=(0, 1),
        )
        leakage[:, (times >= BAD_START) & (times < BAD_STOP)] = np.nan
        leakage_panels.append((label, times, edges, leakage, leakage_path))

    locator = MaxNLocator(nbins=4, min_n_ticks=3)
    with plt.rc_context(
        {
            "pdf.fonttype": 42,
            "font.family": PANEL_STYLE["font_family"],
            "savefig.transparent": False,
            "savefig.pad_inches": 0.025,
        }
    ):
        for panels, labels, ylabel, scale, title_prefix in (
            (edge_panels, (None,), "Max. envelope error\n(× P75 thr.)", 1.04, "Edge guard"),
            (
                leakage_panels,
                MODE_LABELS,
                "Max. envelope difference\n(× P75 thr.)",
                1 / 0.72,
                "BAD leakage",
            ),
        ):
            if panels:
                ticks = locator.tick_values(
                    0, scale * max(np.nanmax(panel[3]) for panel in panels)
                )
                for label, times, edges, traces, path in panels:
                    render_panel(
                        times,
                        traces,
                        labels,
                        edges,
                        ticks,
                        f"{title_prefix} ({label})",
                        ylabel,
                        path,
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("compute")
    score.add_argument("--output", type=Path, default=ARCHIVE)
    score.add_argument("--burst-root", type=Path, default=BURST_ROOT)
    score.add_argument("--jobs", type=int, default=min(12, os.cpu_count() or 1))
    plot = commands.add_parser("plot")
    plot.add_argument("--output", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.command == "compute":
        compute(args.output, args.jobs, args.burst_root)
    else:
        render(args.output)


if __name__ == "__main__":
    main()
