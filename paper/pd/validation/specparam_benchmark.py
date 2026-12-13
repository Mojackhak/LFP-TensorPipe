"""Run and score the paired SpecParam time-resolved decomposition benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

import mne
import numpy as np
from joblib import Parallel, delayed
from scipy.io import loadmat, savemat
import specparam

from lfptensorpipe.ground_truth.common import build_fieldtrip_raw_struct, derive_rng
from lfptensorpipe.ground_truth.spectral import (
    FLOOR_CROSSOVER_HZ,
    KNEE_HZ,
    MODES,
    STATE_A_PEAKS,
    STATE_B_PEAKS,
    STATE_EXPONENTS,
    band_rms,
    periodic_transition,
)
from lfptensorpipe.lfp.common.timefreq import (
    compute_decimation,
    morlet_n_cycles_from_time_fwhm,
    multitaper_fixed_p_parameters,
)
from lfptensorpipe.lfp.smooth.smooth import smooth_axis
from lfptensorpipe.lfp.tfr.decompose import _make_time_model, decompose, make_gof_rsquared_masker
from lfptensorpipe.lfp.tfr.grid import grid

from .spectral_paths import SPECPARAM_ARCHIVE
from .raw_power_benchmark import (
    CONDITIONS, DURATION_S, PLOT_TIME_S as ESTIMATE_TIME_S, RAMP_S,
    SEED_COUNT, SEED_ROOT, TARGET_HOPS_S, WHITE_COUNT,
)


SAMPLE_RATE_HZ = 500.0
PLOT_TIME_S = (12.25, 107.75)
STEADY_WINDOWS_S = (("A", 12.25, 47.25), ("B", 72.75, 107.75))
RMS_TARGET_UV = 8.0
CALIBRATION_BAND_HZ = (1.0, 100.0)
FIT_FREQUENCIES_HZ = np.arange(1.0, 100.5, 0.5)
SCORE_FREQUENCY_SLICE = slice(2, 189)
COMPARISONS = (
    "LFP-TensorPipe - truth",
    "FieldTrip - truth",
    "LFP-TensorPipe - FieldTrip",
)
INPUT_ARCHIVE = "spectral_s3_inputs.npz"
MEAN_ARCHIVE = "spectral_s3_tfr.npz"
MAE_TABLE = "spectral_s3_seed_mae.csv"
FIT_SETTINGS = {"peak_width_limits": (2.0, 8.0), "max_n_peaks": 8,
                "min_peak_height": 0.15, "peak_threshold": 2.0}
QC_THRESHOLD = 0.6
APERIODIC_PARAMETERS = {
    "fixed": ("offset", "exponent"),
    "knee": ("offset", "knee", "exponent"),
    "fixed_floor": ("offset", "exponent", "floor"),
}
SMOOTHING = ("No smoothing", "Frequency only", "Time only", "Frequency + time")
ABLATION_CASES = (0, 2)
PERIODIC_SMOOTHING_CASES = (0, 1, 2, 4)
FREQUENCY_SMOOTH_SIGMA = 1.5
TIME_SMOOTH_WINDOW = 13


def _raw(voltages, prefix):
    labels = [f"{prefix}{index + 1:02d}" for index in range(len(voltages))]
    info = mne.create_info(labels, SAMPLE_RATE_HZ, ch_types="dbs")
    return mne.io.RawArray(voltages, info, verbose="ERROR")


def _probe(n_samples):
    impulse = np.zeros((1, n_samples))
    impulse[0, n_samples // 2] = 1.0
    return _raw(impulse, "impulse")


def _kernel_settings():
    cycles, windows, products = [], [], []
    for _, duration, product in CONDITIONS:
        if product is None:
            cycles.append(morlet_n_cycles_from_time_fwhm(
                FIT_FREQUENCIES_HZ, time_fwhm_s=duration, min_cycles=3.0,
            ))
            windows.append(np.full(FIT_FREQUENCIES_HZ.shape, np.nan))
        else:
            n_cycles, window, _, _ = multitaper_fixed_p_parameters(
                FIT_FREQUENCIES_HZ, time_resolution_s=duration,
                mt_time_bandwidth_product=product, mt_min_cycles=3.0,
            )
            cycles.append(n_cycles)
            windows.append(window)
        products.append(np.nan if product is None else product)
    return np.stack(cycles), np.stack(windows), np.asarray(products)


def prepare(work: Path):
    work.mkdir(parents=True, exist_ok=True)
    samples = round(DURATION_S * SAMPLE_RATE_HZ)
    sample_times = np.arange(samples) / SAMPLE_RATE_HZ
    probe_valid = (sample_times >= ESTIMATE_TIME_S[0]) & (sample_times <= ESTIMATE_TIME_S[1])
    decimations = np.array([compute_decimation(SAMPLE_RATE_HZ, hop_s=hop)[0] for hop in TARGET_HOPS_S])
    probe_indices = np.flatnonzero(probe_valid)
    sampled = probe_indices[None, :] % decimations[:, None] == 0
    included = sampled.any(axis=0)
    time_indices = probe_indices[included]
    sampled = sampled[:, included]
    plot_times = np.empty(len(CONDITIONS), dtype=object)
    for index, mask in enumerate(sampled):
        plot_times[index] = sample_times[time_indices[mask]]
    conditions = [
        periodic_transition(
            mode, seed_root=SEED_ROOT, seed_count=SEED_COUNT, duration_s=DURATION_S,
            ramp_s=RAMP_S, target_rms_uv=RMS_TARGET_UV, frequencies_hz=FIT_FREQUENCIES_HZ,
            time_indices=time_indices,
        )
        for mode in MODES
    ]
    voltages, full_psd, ap_psd, gains = map(np.stack, zip(*conditions, strict=True))
    rms_uv = 1e6 * band_rms(voltages, SAMPLE_RATE_HZ, CALIBRATION_BAND_HZ)
    np.testing.assert_allclose(rms_uv, RMS_TARGET_UV, rtol=0, atol=1e-10)
    white = derive_rng(SEED_ROOT, "spectral_s1", "white").normal(size=(WHITE_COUNT, samples))
    cycles, windows, products = _kernel_settings()
    np.savez_compressed(
        work / INPUT_ARCHIVE, voltages_v=voltages, nominal_full_psd=full_psd,
        nominal_aperiodic_psd=ap_psd, seed_voltage_gains=gains, realized_rms_uv=rms_uv,
        rms_target_uv=RMS_TARGET_UV, calibration_band_hz=CALIBRATION_BAND_HZ,
        sample_rate_hz=SAMPLE_RATE_HZ, frequencies_hz=FIT_FREQUENCIES_HZ,
        times_s=sample_times[time_indices], time_indices=time_indices, probe_valid=probe_valid,
        sampled=sampled, decimations=decimations, score_time_s=PLOT_TIME_S,
        steady_time_s=[(start, end) for _, start, end in STEADY_WINDOWS_S],
        peak_width_limits=FIT_SETTINGS["peak_width_limits"], max_n_peaks=FIT_SETTINGS["max_n_peaks"],
        min_peak_height=FIT_SETTINGS["min_peak_height"], peak_threshold=FIT_SETTINGS["peak_threshold"],
        qc_threshold=QC_THRESHOLD, smoothing=SMOOTHING, ablation_cases=ABLATION_CASES,
        frequency_smooth_sigma=FREQUENCY_SMOOTH_SIGMA, time_smooth_window=TIME_SMOOTH_WINDOW,
        transition_s=RAMP_S, seed_root=SEED_ROOT, white=white, modes=MODES,
        methods=[method for method, _, _ in CONDITIONS],
        resolutions_s=[duration for _, duration, _ in CONDITIONS],
        bandwidth_products=products, cycles=cycles, windows_s=windows,
        state_exponents=STATE_EXPONENTS, state_peaks=(STATE_A_PEAKS, STATE_B_PEAKS),
        knee_hz=KNEE_HZ, floor_crossover_hz=FLOOR_CROSSOVER_HZ,
    )
    fieldtrip_records = np.vstack((voltages[:2].reshape(-1, samples), white))
    savemat(
        work / "fieldtrip_input.mat",
        {
            "records": build_fieldtrip_raw_struct(_raw(fieldtrip_records, "input")),
            "impulse": build_fieldtrip_raw_struct(_probe(samples)),
            "frequencies": FIT_FREQUENCIES_HZ,
            "plot_times": plot_times,
            "probe_times": sample_times[probe_valid],
            "cycles": cycles,
            "windows": windows,
            "bandwidth_products": products,
            "seed_count": 2 * SEED_COUNT,
        },
    )
    print(f"Prepared {voltages.shape[0] * voltages.shape[1]} paired clean records at 8 µV RMS.", flush=True)


def fit_path(work, backend, case, mode, smoothing, *, aperiodic=False):
    suffix = "mat" if backend == "fieldtrip" else "npz"
    prefix = "aperiodic_" if aperiodic else ""
    return work / f"{prefix}{backend}_{case + 1}_{mode}_{smoothing}.{suffix}"


def time_mask(times, window):
    return (times >= window[0] - 1e-10) & (times <= window[1] + 1e-10)


def _fit_fixed_with_peaks(psd):
    # The production fit does not expose individual Gaussian sigmas. Read them
    # from the same corrected SpecParam model for the peak-shape ablation.
    model = _make_time_model({**FIT_SETTINGS, "aperiodic_mode": "fixed"})
    model.fit(FIT_FREQUENCIES_HZ, psd, convert_results=False)
    fits = model.results.group_results
    quality = model.results.get_metrics("gof", "rsquared")
    frequencies = FIT_FREQUENCIES_HZ[SCORE_FREQUENCY_SLICE]
    periodic = np.full((frequencies.size, len(fits)), np.nan)
    peaks = np.full((len(fits), FIT_SETTINGS["max_n_peaks"], 3), np.nan)
    for column in np.flatnonzero(np.isfinite(quality) & (quality >= QC_THRESHOLD)):
        gaussians = fits[column].peak_fit
        periodic[:, column] = 10 * model.modes.periodic.func(frequencies, *gaussians.ravel())
        peaks[column, :len(gaussians)] = gaussians
    parameters = np.stack([result.aperiodic_fit for result in fits], axis=1)
    passed = np.isfinite(periodic).all(axis=0) & np.isfinite(parameters).all(axis=0)
    offset, exponent = parameters[:, passed]
    frequency = FIT_FREQUENCIES_HZ[:, None]
    np.testing.assert_allclose(
        offset - exponent * np.log10(frequency),
        model.modes.aperiodic.func(frequency, offset, exponent),
        atol=1e-9, rtol=0,
    )
    return periodic, peaks, parameters, quality, passed


def _decompose_specparam(psd, mode):
    return decompose(
        psd[None, None], FIT_FREQUENCIES_HZ, freq_range=(1.0, 100.0),
        aperiodic_mode=mode, **FIT_SETTINGS,
    )


def _fit_periodic(psd, mode, with_peaks):
    if with_peaks:
        return _fit_fixed_with_peaks(psd)
    aperiodic, periodic, _, params, metadata = _decompose_specparam(psd, mode)
    native, r_squared, passed = _export_aperiodic(aperiodic, periodic, params, metadata, mode)
    scored = make_gof_rsquared_masker(params, metadata, QC_THRESHOLD)(periodic)
    return 10 * np.log10(scored[0, 0, SCORE_FREQUENCY_SLICE]), np.empty(0), native, r_squared, passed


def _fit_aperiodic(psd, mode):
    aperiodic, periodic, _, parameters, metadata = _decompose_specparam(psd, mode)
    return _export_aperiodic(aperiodic, periodic, parameters, metadata, mode)


def _export_aperiodic(aperiodic, periodic, parameters, metadata, mode):
    names = metadata["axes"]["freq"]
    r_squared = parameters[0, 0, names.index("gof_rsquared")]
    native = parameters[0, 0, [names.index(name) for name in APERIODIC_PARAMETERS[mode]]]
    periodic = periodic[0, 0, SCORE_FREQUENCY_SLICE]
    passed = (
        np.isfinite(r_squared) & (r_squared >= QC_THRESHOLD)
        & np.isfinite(native).all(axis=0)
        & (np.isfinite(periodic) & (periodic > 0)).all(axis=0)
    )
    fit = native[:, passed]
    frequency = FIT_FREQUENCIES_HZ[:, None]
    if mode == "knee":
        offset, knee, exponent = fit
        log_psd = offset - np.log10(knee + frequency ** exponent)
    elif mode == "fixed_floor":
        offset, exponent, floor = fit
        log_psd = np.log10(10 ** offset * frequency ** -exponent + floor)
    else:
        offset, exponent = fit
        log_psd = offset - exponent * np.log10(frequency)
    np.testing.assert_allclose(log_psd, np.log10(aperiodic[0, 0][:, passed]), atol=1e-9, rtol=0)
    return native, r_squared, passed


def _smooth_frequency(psd):
    return smooth_axis(psd, method="gaussian", axis=-2, sigma=FREQUENCY_SMOOTH_SIGMA,
                       transform_mode="dB")


def _smooth_time(psd):
    return smooth_axis(psd, kernel_size=TIME_SMOOTH_WINDOW, method="median", transform_mode="dB")


def _case_fits(psd, times, ablation):
    selected = time_mask(times, PLOT_TIME_S)
    for mode, spectra in zip(MODES[:len(psd)], psd, strict=True):
        yield mode, 0, spectra[..., selected]
    if ablation:
        fixed = psd[0]
        frequency_smoothed = _smooth_frequency(fixed)
        yield "fixed", 1, frequency_smoothed[..., selected]
        yield "fixed", 2, _smooth_time(fixed)[..., selected]
        yield "fixed", 3, _smooth_time(frequency_smoothed)[..., selected]


def _prefit_error_sd(spectra, times, nominal_psd, gains):
    stable = np.logical_or.reduce([time_mask(times, (start, end)) for _, start, end in STEADY_WINDOWS_S])
    truth = nominal_psd[SCORE_FREQUENCY_SLICE, :][:, stable]
    power = spectra[:, SCORE_FREQUENCY_SLICE, :][..., stable]
    errors = 10 * np.log10(power / (truth * gains[:, None, None] ** 2))
    return np.sqrt(np.var(errors, axis=0, ddof=1).mean())


def _calibrated_lfp_psd(raw, impulse, case, indices, decimation, probe_valid):
    method, duration, product = CONDITIONS[case]
    plot_columns = indices // decimation
    kwargs = {
        "method": method, "freqs": FIT_FREQUENCIES_HZ, "time_resolution_s": duration,
        "mt_time_bandwidth_product": 4.0 if product is None else product, "n_jobs": 1,
    }
    power, metadata = grid(raw, hop_s=None, decim=int(decimation), **kwargs)
    impulse_power, _ = grid(impulse, hop_s=None, decim=1, **kwargs)
    kernel_energy = impulse_power[0, 0][:, probe_valid].sum(axis=-1)
    scale = (2 / SAMPLE_RATE_HZ) / kernel_energy
    np.testing.assert_array_equal(metadata["axes"]["freq"], FIT_FREQUENCIES_HZ)
    np.testing.assert_allclose(
        metadata["axes"]["time"][plot_columns], indices / SAMPLE_RATE_HZ, rtol=0, atol=1e-10,
    )
    return power[0][..., plot_columns] * scale[:, None], scale


def _save_periodic_fit(path, spectra, mode, times, with_peaks, prefit_sd, parallel):
    results = parallel(delayed(_fit_periodic)(data, mode, with_peaks) for data in spectra)
    periodic, peaks, parameters, r_squared, qc_pass = map(np.stack, zip(*results, strict=True))
    np.savez(path, periodic_db=periodic, peaks=peaks, parameters=parameters, r_squared=r_squared,
             qc_pass=qc_pass, times_s=times, prefit_sd=prefit_sd)


def lfp_smoothing(work: Path, workers: int, window: float | None = None):
    with np.load(work / INPUT_ARCHIVE) as inputs:
        voltages = inputs["voltages_v"][0]
        time_indices, sampled = inputs["time_indices"], inputs["sampled"]
        decimations, probe_valid = inputs["decimations"], inputs["probe_valid"]
        nominal_psd = inputs["nominal_full_psd"][0]
        gains = inputs["seed_voltage_gains"][0]
    raw = _raw(voltages, "fixed")
    impulse = _probe(voltages.shape[-1])
    parallel = Parallel(n_jobs=workers)
    cases = [case for case in PERIODIC_SMOOTHING_CASES if window is None or CONDITIONS[case][1] == window]
    for case in cases:
        native = sampled[case]
        indices = time_indices[native]
        times = indices / SAMPLE_RATE_HZ
        selected = time_mask(times, PLOT_TIME_S)
        score_times = times[selected]
        psd, _ = _calibrated_lfp_psd(raw, impulse, case, indices, decimations[case], probe_valid)
        reference = nominal_psd[:, native][:, selected]
        method, duration, product = CONDITIONS[case]
        for mode, smoothing, spectra in _case_fits(psd[None], times, True):
            prefit_sd = _prefit_error_sd(spectra, score_times, reference, gains)
            _save_periodic_fit(fit_path(work, "lfp_tensorpipe", case, mode, smoothing),
                               spectra, mode, score_times, True, prefit_sd, parallel)
            print(f"LFP-TensorPipe Periodic smoothing {method}, {duration:g} s, "
                  f"P={product}, {SMOOTHING[smoothing]}", flush=True)


def lfp_tensorpipe(work: Path, workers: int, *, aperiodic=False):
    with np.load(work / INPUT_ARCHIVE) as inputs:
        voltages = inputs["voltages_v"]
        white = inputs["white"]
        time_indices = inputs["time_indices"]
        probe_valid = inputs["probe_valid"]
        sampled, decimations = inputs["sampled"], inputs["decimations"]
        nominal_psd = inputs["nominal_full_psd"][0]
        gains = inputs["seed_voltage_gains"][0]
    n_records = len(MODES) * SEED_COUNT
    n_samples = voltages.shape[-1]
    raw = _raw(np.vstack((voltages.reshape(n_records, n_samples), white)), "input")
    impulse = _probe(n_samples)
    scales, white_ratios = [], []
    parallel = Parallel(n_jobs=workers)
    smoothing_cases = ABLATION_CASES if aperiodic else PERIODIC_SMOOTHING_CASES
    for case, (method, duration, product) in enumerate(CONDITIONS):
        indices = time_indices[sampled[case]]
        times = indices / SAMPLE_RATE_HZ
        estimate_to_score = time_mask(times, PLOT_TIME_S)
        psd, scale = _calibrated_lfp_psd(raw, impulse, case, indices, decimations[case], probe_valid)
        scales.append(scale)
        white_ratios.append(psd[n_records:].mean(axis=(0, 2)) / (2 / SAMPLE_RATE_HZ))
        by_mode = psd[:n_records].reshape(len(MODES), SEED_COUNT, *psd.shape[1:])
        print(f"LFP-TensorPipe native PSD {method}, {duration:g} s, P={product}", flush=True)
        for mode, smoothing, spectra in _case_fits(by_mode, times, case in smoothing_cases):
            path = fit_path(work, "lfp_tensorpipe", case, mode, smoothing, aperiodic=aperiodic)
            if aperiodic:
                results = parallel(delayed(_fit_aperiodic)(data, mode) for data in spectra)
                parameters, r_squared, qc_pass = map(np.stack, zip(*results, strict=True))
                np.savez(path, parameters=parameters, r_squared=r_squared, qc_pass=qc_pass,
                         times_s=times[estimate_to_score])
                print(f"LFP-TensorPipe aperiodic {method}, {duration:g} s, P={product}, "
                      f"{mode}, {SMOOTHING[smoothing]}", flush=True)
                continue
            with_peaks = case in smoothing_cases and mode == "fixed"
            prefit_sd = _prefit_error_sd(
                spectra, times[estimate_to_score], nominal_psd[:, sampled[case]][:, estimate_to_score], gains,
            ) if with_peaks else np.nan
            _save_periodic_fit(path, spectra, mode, times[estimate_to_score], with_peaks, prefit_sd, parallel)
            print(f"LFP-TensorPipe {method}, {duration:g} s, P={product}, {mode}, {SMOOTHING[smoothing]}", flush=True)
    calibration = "lfp_tensorpipe_aperiodic_calibration.npz" if aperiodic else "lfp_tensorpipe_calibration.npz"
    np.savez(
        work / calibration,
        scale=np.stack(scales), white_ratio=np.stack(white_ratios),
        mne_version=mne.__version__, specparam_version=specparam.__version__,
    )


def _run_fieldtrip(work, root, stage, workers):
    def quote(path):
        return "'" + str(path).replace("'", "''") + "'"

    runners = quote(Path(__file__).resolve().parent)
    if stage == "estimate":
        arguments = (root, work / "fieldtrip_input.mat", work / "fieldtrip_psd.mat")
        invocation = f"run_fieldtrip_raw_power({', '.join(map(quote, arguments))})"
    else:
        aperiodic = "true" if stage == "aperiodic" else "false"
        invocation = f"run_fieldtrip_specparam({quote(root)}, {quote(work)}, {workers}, {aperiodic})"
    command = f"restoredefaultpath; addpath({runners}); {invocation}"
    subprocess.run(["matlab", "-singleCompThread", "-batch", command], cwd=work, check=True)


def prepare_fieldtrip_fits(work):
    all_psd = loadmat(work / "fieldtrip_psd.mat", variable_names=["seed_psd"], squeeze_me=True)["seed_psd"]
    with np.load(work / INPUT_ARCHIVE) as inputs:
        sampled, times = inputs["sampled"], inputs["times_s"]
    for case, psd in enumerate(all_psd):
        native_times = times[sampled[case]]
        estimate_to_score = time_mask(native_times, PLOT_TIME_S)
        score_times = native_times[estimate_to_score]
        variables = {"times_s": score_times, "frequencies": FIT_FREQUENCIES_HZ,
                     "qc_threshold": QC_THRESHOLD, **FIT_SETTINGS}
        baseline = psd.reshape(2, SEED_COUNT, *psd.shape[1:])
        variables["fixed_0"], variables["knee_0"] = baseline[..., estimate_to_score]
        savemat(work / f"fieldtrip_fit_input_{case + 1}.mat", variables)
        print(f"Prepared FieldTrip fits for condition {case + 1}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "lfp-tensorpipe", "lfp-aperiodic", "lfp-smoothing", "fieldtrip-estimate",
                                           "fieldtrip-fit", "fieldtrip-aperiodic", "score", "score-smoothing"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=SPECPARAM_ARCHIVE / "data",
        help="Score directory (default: %(default)s)",
    )
    parser.add_argument("--fieldtrip", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--window", type=float, choices=(0.3, 5.0), help="Select one smoothing window")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.window is not None and args.stage not in ("lfp-smoothing", "score-smoothing"):
        parser.error("--window applies to lfp-smoothing and score-smoothing")
    if args.stage == "prepare":
        prepare(args.work)
    elif args.stage in ("lfp-tensorpipe", "lfp-aperiodic"):
        lfp_tensorpipe(args.work, args.workers, aperiodic=args.stage == "lfp-aperiodic")
    elif args.stage == "lfp-smoothing":
        lfp_smoothing(args.work, args.workers, args.window)
    elif args.stage.startswith("fieldtrip-"):
        if args.fieldtrip is None:
            parser.error("--fieldtrip is required for the FieldTrip stage")
        stage = args.stage.removeprefix("fieldtrip-")
        if stage == "fit":
            prepare_fieldtrip_fits(args.work)
        _run_fieldtrip(args.work.resolve(), args.fieldtrip.resolve(), stage, args.workers)
    else:
        from .specparam_score import score, score_smoothing

        if args.stage == "score-smoothing":
            score_smoothing(args.work, args.output, window=args.window)
        else:
            score(args.work, args.output)


if __name__ == "__main__":
    main()
