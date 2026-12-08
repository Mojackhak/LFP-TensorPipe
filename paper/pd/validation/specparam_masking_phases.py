"""Measure BAD/EDGE leakage in the production Periodic and Aperiodic tensors."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from joblib import Parallel, delayed
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.ticker import MaxNLocator, NullLocator
import mne
import numpy as np
import pandas as pd

from lfptensorpipe.app.path_resolver import PathResolver, RecordContext
from lfptensorpipe.app.preproc import service as preproc
from lfptensorpipe.app.tensor.paths import tensor_metric_tensor_path
from lfptensorpipe.app.tensor.runners.periodic_aperiodic import (
    run_periodic_aperiodic_metric,
)
from lfptensorpipe.ground_truth.spectral import band_rms
from lfptensorpipe.io.pkl_io import load_pkl
from lfptensorpipe.lfp.tfr.decompose import decompose

from ..viz import visualpaper as vp
from .connectivity_masking_phases import PANEL_STYLE, tick_width_offset
from .connectivity_psi_viz import _axis_style, _framed_legend
from .connectivity_viz import COLORS
from .raw_power_masking_phases import (
    BAD_START,
    BAD_STOP,
    CONDITIONS,
    DURATION,
    MIN_CYCLES,
    MT_P,
    SEED_ROOT,
    SEEDS,
    SFREQ,
    TOLERANCE_DB,
    broadband_disturbance,
)
from .specparam_benchmark import (
    CALIBRATION_BAND_HZ,
    FIT_FREQUENCIES_HZ,
    FIT_SETTINGS,
    FREQUENCY_SMOOTH_SIGMA,
    INPUT_ARCHIVE,
    QC_THRESHOLD,
    RMS_TARGET_UV,
    SCORE_FREQUENCY_SLICE,
    TIME_SMOOTH_WINDOW,
)
from .spectral_paths import SPECPARAM_ARCHIVE
from .spectral_viz import FREQUENCY_TICKS, _save_pdf


ARCHIVE = Path("/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/specparam")
COMPONENTS = ("periodic", "aperiodic")
FIRST_SAMPLE = round(BAD_START * SFREQ)
STOP_SAMPLE = round(BAD_STOP * SFREQ)
HOP_S = 0.025
EFFECTIVE_HOP_S = 0.024
CHANGE_LABEL = "Max. spectral distortion"


def s3_reference():
    with np.load(SPECPARAM_ARCHIVE / "data" / INPUT_ARCHIVE) as archive:
        fixed = archive["modes"].tolist().index("fixed")
        signal = archive["voltages_v"][fixed, 0].copy()
        np.testing.assert_equal(archive["sample_rate_hz"].item(), SFREQ)
        np.testing.assert_equal(signal.size, round(DURATION * SFREQ))
        rms = float(1e6 * band_rms(signal, SFREQ, CALIBRATION_BAND_HZ))
        np.testing.assert_allclose(rms, RMS_TARGET_UV, rtol=0, atol=1e-10)
        reference = dict(
            source=INPUT_ARCHIVE,
            source_mode="fixed",
            clean_seed=1,
            duration_s=DURATION,
            sample_rate_hz=SFREQ,
            clean_rms_uv=rms,
            clean_voltage_gain=float(archive["seed_voltage_gains"][fixed, 0]),
            clean_transition_s=archive["transition_s"].tolist(),
            specparam_version=version("specparam"),
        )
    return signal, reference


def predicted_fit_mask(method, window_s, times):
    fmin = float(FIT_FREQUENCIES_HZ[0])
    if method == "morlet":
        tfr_radius = (
            5 * max(window_s / np.sqrt(2 * np.log(2)), MIN_CYCLES / (np.pi * fmin)) / 2
        )
    else:
        tfr_radius = max(window_s, MIN_CYCLES / fmin) / 2
    radius = tfr_radius + (TIME_SMOOTH_WINDOW // 2) * EFFECTIVE_HOP_S
    centers = np.rint(SFREQ * times).astype(int)
    start, stop = np.rint(
        SFREQ * np.array([BAD_START - radius, BAD_STOP + radius])
    ).astype(int)
    head, tail = np.rint(
        SFREQ * np.array([radius, DURATION - 1 / SFREQ - radius])
    ).astype(int)
    return (centers >= head) & (centers < tail) & (
        (centers < start) | (centers >= stop)
    ), radius


def measure_mode(raw, context, method, window_s, mask):
    observed = {}

    def capture_fit(power, frequencies, **options):
        # Retain the model input and raw QC while executing the native fit.
        options["report_dir"] = None
        result = decompose(power, frequencies, **options)
        params, meta = result[3:]
        qc_index = meta["axes"]["freq"].index("gof_rsquared")
        observed["fit_rsq"] = params[0, 0, qc_index].copy()
        observed["prefit_power"] = power[0, 0].copy()
        np.testing.assert_array_equal(frequencies, FIT_FREQUENCIES_HZ)
        return result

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
    ok, message = run_periodic_aperiodic_metric(
        context,
        low_freq=2.0,
        high_freq=95.0,
        step_hz=0.5,
        mask_edge_effects=mask,
        bands=[],
        selected_channels=["ch01"],
        method=method,
        time_resolution_s=window_s,
        hop_s=HOP_S,
        min_cycles=MIN_CYCLES,
        mt_time_bandwidth_product=MT_P,
        mt_min_cycles=MIN_CYCLES,
        freq_range_hz=(1.0, 100.0),
        freq_smooth_enabled=True,
        freq_smooth_sigma=FREQUENCY_SMOOTH_SIGMA,
        time_smooth_enabled=True,
        time_smooth_kernel_size=TIME_SMOOTH_WINDOW,
        aperiodic_mode="fixed",
        peak_width_limits_hz=FIT_SETTINGS["peak_width_limits"],
        max_n_peaks=FIT_SETTINGS["max_n_peaks"],
        min_peak_height=FIT_SETTINGS["min_peak_height"],
        peak_threshold=FIT_SETTINGS["peak_threshold"],
        fit_qc_threshold=QC_THRESHOLD,
        notches=[],
        n_jobs=1,
        decompose_fn=capture_fit,
    )
    if not ok:
        raise RuntimeError(message)
    resolver = PathResolver(context)
    periodic, aperiodic = (
        load_pkl(tensor_metric_tensor_path(resolver, key)) for key in COMPONENTS
    )
    p_axes = periodic["meta"]["axes"]
    ap_meta = aperiodic["meta"]
    freqs, times = np.asarray(p_axes["freq"]), np.asarray(p_axes["time"])
    np.testing.assert_array_equal(freqs, FIT_FREQUENCIES_HZ[SCORE_FREQUENCY_SLICE])
    np.testing.assert_array_equal(times, ap_meta["axes"]["time"])
    np.testing.assert_equal(periodic["meta"]["params"]["hop_s_eff"], EFFECTIVE_HOP_S)
    included = np.zeros(times.size, dtype=bool)
    included[ap_meta["params"]["fitted_time_indices"]] = True
    if mask:
        expected, radius = predicted_fit_mask(method, window_s, times)
        np.testing.assert_allclose(
            ap_meta["params"]["annotation_skip_radius_s"], radius, rtol=0, atol=1e-12
        )
        np.testing.assert_array_equal(included, expected)
    else:
        np.testing.assert_array_equal(included, np.ones(times.size, dtype=bool))
    ap_names = list(ap_meta["axes"]["freq"])
    params = aperiodic["tensor"][
        0, 0, [ap_names.index(name) for name in ("offset", "exponent")]
    ]
    periodic_db = 10 * np.log10(periodic["tensor"][0, 0])
    ap_db = 10 * (params[0] - np.log10(freqs)[:, None] * params[1])
    spectra = np.stack((periodic_db, ap_db))
    quality = (
        included
        & np.isfinite(observed["fit_rsq"])
        & (observed["fit_rsq"] >= QC_THRESHOLD)
    )
    np.testing.assert_array_equal(
        np.isfinite(spectra).all(axis=1), np.broadcast_to(quality, (2, times.size))
    )
    np.testing.assert_array_equal(np.isfinite(params).all(axis=0), quality)
    return dict(
        time_s=times,
        frequency_hz=freqs,
        spectra_db=spectra,
        aperiodic_params=params,
        included=included,
        qc_pass=quality,
        **observed,
    )


def measure_phase(condition, seed, clean, folder):
    start = perf_counter()
    method, window_s = CONDITIONS[condition]
    signal = clean.copy()
    if seed:
        signal[FIRST_SAMPLE:STOP_SAMPLE] += broadband_disturbance(
            STOP_SAMPLE - FIRST_SAMPLE, seed
        )
    raw = mne.io.RawArray(
        signal[None, :], mne.create_info(["ch01"], SFREQ, "dbs"), verbose=False
    )
    raw.set_annotations(mne.Annotations([BAD_START], [BAD_STOP - BAD_START], ["BAD"]))
    with TemporaryDirectory() as scratch, mne.use_log_level("ERROR"):
        off, on = (
            measure_mode(
                raw,
                RecordContext(Path(scratch), "sub-synthetic", name),
                method,
                window_s,
                mask,
            )
            for name, mask in (("mask-off", False), ("mask-on", True))
        )
    for key in ("time_s", "frequency_hz", "prefit_power"):
        np.testing.assert_array_equal(off[key], on[key])
    block = signal[FIRST_SAMPLE:STOP_SAMPLE] - clean[FIRST_SAMPLE:STOP_SAMPLE]
    np.savez(
        folder / f"phase_{seed:02d}.npz",
        time_s=on["time_s"],
        frequency_hz=on["frequency_hz"],
        prefit_power=on["prefit_power"],
        on_included=on["included"],
        spectra_db=np.stack([off["spectra_db"], on["spectra_db"]]),
        aperiodic_params=np.stack([off["aperiodic_params"], on["aperiodic_params"]]),
        fit_rsq=np.stack([off["fit_rsq"], on["fit_rsq"]]),
        qc_pass=np.stack([off["qc_pass"], on["qc_pass"]]),
        injected_rms_mv=1e3 * np.sqrt(np.mean(block**2)),
        injected_abs_peak_mv=1e3 * np.abs(block).max(),
    )
    return condition, seed, perf_counter() - start


def measure_sweep(root, conditions, jobs):
    clean, reference = s3_reference()
    for condition in conditions:
        (root / condition).mkdir(parents=True, exist_ok=False)
    tasks = (
        delayed(measure_phase)(condition, int(seed), clean, root / condition)
        for condition in conditions
        for seed in (0, *SEEDS)
    )
    total = len(conditions) * (len(SEEDS) + 1)
    with Parallel(
        n_jobs=jobs, return_as="generator_unordered", max_nbytes=None
    ) as pool:
        for index, (condition, seed, seconds) in enumerate(pool(tasks), start=1):
            print(
                f"{index}/{total} {condition} phase {seed:02d}: both modes in {seconds:.1f} s",
                flush=True,
            )
    return reference


def finite_peak(values):
    peak = np.fmax.reduce(values, axis=None, initial=np.nan)
    return float(peak) if np.isfinite(peak) else None


def prefit_peaks(clean, contaminated, outside_bad, retained):
    """Measure pre-fit distortion in dB on the two plotted sets of centers."""
    delta = np.abs(10 * np.log10(contaminated / clean))
    return finite_peak(delta[:, outside_bad]), finite_peak(delta[:, retained])


def boundary_table(freqs, times, left, right, on_delta, paired):
    frame = pd.DataFrame(
        {
            "component": np.repeat(COMPONENTS, freqs.size),
            "frequency_hz": np.tile(freqs, len(COMPONENTS)),
        }
    )
    for side, kept, adjacent in (("left", left, left + 1), ("right", right, right - 1)):
        values = on_delta[..., kept]
        winners = np.argmax(np.where(np.isfinite(values), values, -np.inf), axis=0)
        maximum = np.fmax.reduce(values, axis=0).ravel()
        frame[f"{side}_mask_edge_s"] = (times[kept] + times[adjacent]) / 2
        frame[f"{side}_retained_center_s"] = times[kept]
        frame[f"{side}_paired_qc_count"] = int(paired[:, kept].sum())
        frame[f"{side}_max_abs_delta_db"] = maximum
        frame[f"{side}_phase_seed"] = pd.array(
            np.where(np.isfinite(maximum), SEEDS[winners.ravel()], np.nan),
            dtype="Int64",
        )
    return frame


def score_condition(output, condition, measurements, reference):
    with np.load(measurements / "phase_00.npz") as source:
        times, freqs = source["time_s"], source["frequency_hz"]
        included, clean_qc = source["on_included"], source["qc_pass"]
        clean_rsq, clean_spectra = source["fit_rsq"], source["spectra_db"]
        clean_params, clean_power = source["aperiodic_params"], source["prefit_power"]
    left = np.flatnonzero(included & (times < BAD_START))[-1]
    right = np.flatnonzero(included & (times >= BAD_STOP))[0]
    exterior = (times < BAD_START) | (times >= BAD_STOP)
    shape = (len(SEEDS), *clean_spectra.shape)
    deltas = np.empty(shape)
    dirty_qc = np.empty((len(SEEDS), *clean_qc.shape), dtype=bool)
    dirty_rsq = np.empty((len(SEEDS), *clean_rsq.shape))
    scores = []
    for index, seed in enumerate(SEEDS):
        with np.load(measurements / f"phase_{seed:02d}.npz") as source:
            for name, expected in (
                ("time_s", times),
                ("frequency_hz", freqs),
                ("on_included", included),
            ):
                np.testing.assert_array_equal(source[name], expected)
            delta = np.abs(source["spectra_db"] - clean_spectra)
            deltas[index] = delta
            dirty_qc[index], dirty_rsq[index] = source["qc_pass"], source["fit_rsq"]
            paired = clean_qc & dirty_qc[index]
            param_delta = np.abs(source["aperiodic_params"][1] - clean_params[1])
            off_prefit, on_prefit = prefit_peaks(clean_power, source["prefit_power"], exterior, included)
            qc_disagreement = clean_qc[1] ^ dirty_qc[index, 1]
            score = dict(
                phase_seed=int(seed),
                injected_rms_mv=source["injected_rms_mv"].item(),
                injected_abs_peak_mv=source["injected_abs_peak_mv"].item(),
                off_paired_qc_centers_outside_bad=int(
                    np.count_nonzero(paired[0] & exterior)
                ),
                on_paired_qc_centers=int(paired[1].sum()),
                on_qc_disagreements=int(np.count_nonzero(qc_disagreement & included)),
                on_offset_peak_abs_delta=finite_peak(param_delta[0]),
                on_exponent_peak_abs_delta=finite_peak(param_delta[1]),
                off_prefit_peak_abs_delta_db=off_prefit,
                on_prefit_peak_abs_delta_db=on_prefit,
            )
        for component, values in zip(COMPONENTS, delta.swapaxes(0, 1), strict=True):
            off, on = values
            score.update(
                {
                    f"{component}_off_peak_db": finite_peak(off[:, exterior]),
                    f"{component}_on_left_peak_db": finite_peak(on[:, left]),
                    f"{component}_on_right_peak_db": finite_peak(on[:, right]),
                    f"{component}_on_retained_peak_db": finite_peak(on),
                    f"{component}_on_cells_above_tolerance": int(
                        np.count_nonzero(on > TOLERANCE_DB)
                    ),
                }
            )
        scores.append(score)

    paired = dirty_qc & clean_qc[None, ...]
    boundary = boundary_table(freqs, times, left, right, deltas[:, 1], paired[:, 1])
    score_table = pd.DataFrame(scores)
    method, window = CONDITIONS[condition]
    _, radius = predicted_fit_mask(method, window, times)
    measurements_summary = {}
    for component, selected in boundary.groupby("component", sort=False):
        measurements_summary[component] = dict(
            off_outside_bad_peak_db=finite_peak(
                score_table[f"{component}_off_peak_db"].to_numpy(dtype=float)
            ),
            on_boundary_peak_db=finite_peak(
                selected[["left_max_abs_delta_db", "right_max_abs_delta_db"]].to_numpy()
            ),
            on_retained_peak_db=finite_peak(
                score_table[f"{component}_on_retained_peak_db"].to_numpy(dtype=float)
            ),
            on_cells_above_tolerance=int(
                score_table[f"{component}_on_cells_above_tolerance"].sum()
            ),
        )
    summary = dict(
        **reference,
        method=method,
        target_time_resolution_s=window,
        minimum_cycles=MIN_CYCLES,
        multitaper_p=MT_P if method == "multitaper" else None,
        seed_root=SEED_ROOT,
        phase_count=len(SEEDS),
        bad_interval_s=[BAD_START, BAD_STOP],
        fit_frequency_range_hz=[1.0, 100.0],
        output_frequency_range_hz=[float(freqs[0]), float(freqs[-1])],
        frequency_step_hz=0.5,
        effective_hop_s=EFFECTIVE_HOP_S,
        fit_settings=FIT_SETTINGS,
        fit_qc_threshold=QC_THRESHOLD,
        frequency_smooth_sigma_bins=FREQUENCY_SMOOTH_SIGMA,
        time_smoothing_columns=TIME_SMOOTH_WINDOW,
        mask_radius_s=radius,
        mask_mismatches_vs_expected=0,
        time_centers=times.size,
        annotation_eligible_time_centers=int(included.sum()),
        clean_qc_pass_time_centers=clean_qc.sum(axis=1).tolist(),
        on_paired_qc_centers=int(paired[:, 1].sum()),
        on_qc_disagreements=int(score_table["on_qc_disagreements"].sum()),
        off_prefit_peak_abs_delta_db=finite_peak(
            score_table["off_prefit_peak_abs_delta_db"].to_numpy(dtype=float)
        ),
        on_prefit_peak_abs_delta_db=finite_peak(
            score_table["on_prefit_peak_abs_delta_db"].to_numpy(dtype=float)
        ),
        tolerance_db=TOLERANCE_DB,
        outputs=measurements_summary,
    )
    dest = output / "data" / condition
    dest.mkdir(parents=True, exist_ok=False)
    score_table.to_csv(dest / "phase_scores.csv", index=False)
    boundary.to_csv(dest / "boundary_by_frequency.csv", index=False)
    np.savez_compressed(
        dest / "phase_leakage.npz",
        time_s=times,
        frequency_hz=freqs,
        components=np.asarray(COMPONENTS),
        phase_seeds=SEEDS,
        observed_on_fit_eligible=included,
        clean_fit_rsq=clean_rsq,
        clean_qc_pass=clean_qc,
        dirty_fit_rsq=dirty_rsq,
        dirty_qc_pass=dirty_qc,
        off_abs_delta_db=deltas[:, 0],
        on_abs_delta_db=deltas[:, 1],
    )
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(f"{condition}: {measurements_summary}", flush=True)


def compute(output, conditions, jobs):
    for condition in conditions:
        dest = output / "data" / condition
        if dest.exists():
            raise FileExistsError(dest)
    with TemporaryDirectory(prefix="lfptp-specparam-masking-") as scratch:
        work = Path(scratch)
        reference = measure_sweep(work, conditions, jobs)
        for condition in conditions:
            score_condition(output, condition, work / condition, reference)


def render_heatmap(frame, boundary, window, limits, ticks, component, path):
    labels = [f"{value:g}" for value in ticks]
    fig = vp.plot_single_effect_df(
        pd.DataFrame({"Value": [frame]}),
        **PANEL_STYLE,
        x_label="Time (s)",
        y_label="Frequency (Hz)",
        x_limits=limits,
        y_limits=(2, 95),
        y_log=True,
        y_label_offset_mm=7,
        colorbar_label=f"{CHANGE_LABEL} (dB)",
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
    mesh.set_norm(SymLogNorm(linthresh=0.1, linscale=0.35, vmin=0, vmax=ticks[-1]))
    mesh.set_rasterized(True)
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
        axis.axvline(
            boundary[f"{side}_mask_edge_s"].iloc[0],
            color="white",
            linestyle="--",
            linewidth=0.60,
            zorder=5,
        )
    time_ticks = (58, 60, 62, 64) if window == 0.3 else (50, 55, 60, 65, 70)
    axis.set_xticks(time_ticks)
    axis.set_yticks(FREQUENCY_TICKS, labels=[str(freq) for freq in FREQUENCY_TICKS])
    axis.yaxis.set_minor_locator(NullLocator())
    colorbar.set_yticks(ticks, labels=labels)
    colorbar.yaxis.set_minor_locator(NullLocator())
    for ax in fig.axes:
        _axis_style(ax)
    _save_pdf(fig, path, top_label=f"{component.capitalize()} power")


def render_curve(boundary, ticks, exponent, component, path):
    labels = [f"{value:g}" for value in ticks]
    power = str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    units = f"×10{power} dB" if exponent else "dB"
    y_label = f"{CHANGE_LABEL}\n({units})"
    x_label = "Frequency (Hz)"
    style = PANEL_STYLE
    layout = vp._compute_fig_layout_from_box_mm(
        nrows=1,
        ncols=1,
        boxsize_mm=style["boxsize"],
        x_label_text=x_label,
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
    for side, color, line in zip(
        ("left", "right"), COLORS[:2], ("-", "--"), strict=True
    ):
        axis.plot(
            boundary["frequency_hz"],
            boundary[f"{side}_max_abs_delta_db"] / 10.0**exponent,
            color=color,
            linestyle=line,
            linewidth=1.0,
            label=f"{side.capitalize()} edge",
        )
    axis.set_xscale("log")
    axis.set_xlim(2, 95)
    axis.set_ylim(-0.04 * ticks[-1], ticks[-1])
    axis.set_xticks(FREQUENCY_TICKS, labels=[str(freq) for freq in FREQUENCY_TICKS])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set_yticks(ticks, labels=labels)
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
    _framed_legend(axis, loc="upper left")
    _save_pdf(fig, path, top_label=f"{component.capitalize()} power")


def render(output):
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    panels = []
    off_peaks, on_peaks = [], []
    for condition, (_, window) in CONDITIONS.items():
        data = output / "data" / condition
        boundary = pd.read_csv(data / "boundary_by_frequency.csv")
        limits = (57, 64) if window == 0.3 else (48, 73)
        with np.load(data / "phase_leakage.npz") as archive:
            freqs, times = archive["frequency_hz"], archive["time_s"]
            values = np.fmax.reduce(archive["off_abs_delta_db"], axis=0)
            np.testing.assert_array_equal(archive["components"], COMPONENTS)
        selected = (times >= limits[0] - 0.05) & (times <= limits[1] + 0.05)
        exterior = (times < BAD_START) | (times >= BAD_STOP)
        for component, matrix in zip(COMPONENTS, values, strict=True):
            sub = boundary.loc[boundary["component"] == component]
            frame = pd.DataFrame(
                matrix[:, selected], index=freqs, columns=times[selected]
            )
            off_peaks.append(finite_peak(matrix[:, exterior]) or 0.0)
            on_peaks.append(
                finite_peak(
                    sub[["left_max_abs_delta_db", "right_max_abs_delta_db"]].to_numpy()
                )
                or 0.0
            )
            stem = f"specparam_{component}_tfr_{condition}"
            heatmap = figures / f"{stem}_mask_heatmap.pdf"
            curves = figures / f"{stem}_boundary_max_curves.pdf"
            for path in (heatmap, curves):
                if path.exists():
                    raise FileExistsError(path)
            panels.append((component, window, limits, frame, sub, heatmap, curves))

    heat_upper = MaxNLocator(nbins=4).tick_values(0, max(max(off_peaks), 0.1))[-1]
    heat_ticks = [v for v in (0, 0.1, 1, 10, 100) if v <= heat_upper / 2.5] + [
        heat_upper
    ]
    on_upper = max(TOLERANCE_DB, max(on_peaks) / 0.72)
    exponent = int(np.floor(np.log10(on_upper)))
    curve_ticks = MaxNLocator(nbins=4, min_n_ticks=3).tick_values(
        0, on_upper / 10.0**exponent
    )
    with plt.rc_context(
        {
            "pdf.fonttype": 42,
            "font.family": PANEL_STYLE["font_family"],
            "savefig.transparent": False,
            "savefig.pad_inches": 0.025,
        }
    ):
        for component, window, limits, frame, sub, heatmap, curves in panels:
            render_heatmap(frame, sub, window, limits, heat_ticks, component, heatmap)
            render_curve(sub, curve_ticks, exponent, component, curves)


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
