"""Score native SpecParam fits and archive the inputs to the publication figures."""

from __future__ import annotations

import csv
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat

from lfptensorpipe.ground_truth.spectral import STATE_A_PEAKS, STATE_B_PEAKS

from .specparam_benchmark import (
    COMPARISONS, CONDITIONS, INPUT_ARCHIVE, MAE_TABLE, MEAN_ARCHIVE,
    MODES, PERIODIC_SMOOTHING_CASES, PLOT_TIME_S, RAMP_S, SCORE_FREQUENCY_SLICE, SEED_COUNT, SMOOTHING,
    STEADY_WINDOWS_S, fit_path, time_mask,
)


FREQUENCY_TABLE = "spectral_s3_seed_frequency_mae.csv"
SMOOTHING_ARCHIVE = "spectral_s3_smoothing.npz"
SMOOTHING_METRICS = "spectral_s3_smoothing_metrics.csv"
TOOLS = ("LFP-TensorPipe", "FieldTrip")
SOURCES = ("Analytic truth", *TOOLS)
GROUP_COLUMNS = ("experiment", "mode", "method", "resolution_s", "bandwidth_product", "smoothing")
METRIC_COLUMNS = (
    "prefit_error_sd_db", "steady_mae_db", "beta_mae_db",
    "dual_peak_rate", "dual_peak_hits", "steady_eligible_columns",
    "mean_width_bias_hz", "matched_width_count", "mean_valley_depth_loss_db", "valley_count",
    "mean_t50_bias_s", "t50_valid_seeds", "mean_10_90_broadening_s", "width_valid_seeds",
    "qc_retained_fraction", "qc_valid_columns", "eligible_columns",
)


def _load_fit(work, backend, mode, case, smoothing, times, frequencies):
    path = fit_path(work, backend, case, mode, smoothing)
    if backend == "fieldtrip":
        fitted = loadmat(path, squeeze_me=True, variable_names=("periodic_db", "times_s"))
    else:
        with np.load(path) as archive:
            fitted = {name: archive[name] for name in ("periodic_db", "peaks", "times_s", "prefit_sd")}
    if fitted["periodic_db"].shape != (SEED_COUNT, len(frequencies), len(times)):
        raise ValueError(f"Unexpected seed, frequency or time dimension in {path.name}.")
    np.testing.assert_allclose(fitted["times_s"], times, atol=1e-10, rtol=0)
    return fitted


def _valid(fit):
    return np.isfinite(fit["periodic_db"]).all(axis=1)


def _divide(sum_values, counts):
    result = np.full(np.shape(sum_values), np.nan)
    np.divide(sum_values, counts, out=result, where=counts > 0)
    return result


def _steady_masks(times):
    return [(state, time_mask(times, (start, end))) for state, start, end in STEADY_WINDOWS_S]


def _score_group(fits, truth, times, frequencies, common, group, mae, frequency_mae):
    estimates = [fit["periodic_db"] for fit in fits]
    contrasts = [estimates[0] - truth]
    if len(estimates) == 2:
        contrasts.extend((estimates[1] - truth, estimates[0] - estimates[1]))
    seed_counts = common.sum(axis=1)
    time_counts = common.sum(axis=0)
    windows = _steady_masks(times)
    phase_counts = [common[:, mask].sum(axis=1) for _, mask in windows]
    means, steady = [], []
    for label, delta in zip(COMPARISONS[:len(contrasts)], contrasts, strict=True):
        paired = np.where(common[:, None, :], delta, 0)
        means.append(_divide(paired.sum(axis=0), time_counts))
        errors = _divide(np.abs(paired).sum(axis=(1, 2)), seed_counts * len(frequencies))
        mae.writerows(
            (*group, label, seed, error, count * len(frequencies), truth.size, count / len(times))
            for seed, (error, count) in enumerate(zip(errors, seed_counts, strict=True), 1)
        )
        for (state, mask), counts in zip(windows, phase_counts, strict=True):
            counts_in_state = int(mask.sum())
            errors = _divide(np.abs(paired[..., mask]).sum(axis=-1), counts[:, None])
            frequency_mae.writerows(
                (*group, label, seed, state, frequency, error, count, counts_in_state)
                for seed, (curve, count) in enumerate(zip(errors, counts, strict=True), 1)
                for frequency, error in zip(frequencies, curve, strict=True)
            )

    for estimate in [np.broadcast_to(truth, estimates[0].shape), *estimates]:
        masked = np.where(common[:, None, :], estimate, 0)
        states = []
        for (_, mask), counts in zip(windows, phase_counts, strict=True):
            curves = _divide(masked[..., mask].sum(axis=-1), counts[:, None])
            states.append(_divide(np.nansum(curves, axis=0), np.count_nonzero(counts)))
        steady.append(states)
    return np.asarray(means), time_counts, np.asarray(steady)


def _mean(values):
    finite = np.asarray(values)[np.isfinite(values)]
    return float(finite.mean()) if finite.size else np.nan


def _peak_positions(curves, frequencies, centers):
    interior = curves[:, 1:-1]
    local = (interior > curves[:, :-2]) & (interior >= curves[:, 2:]) & (interior >= 2)
    positions, hits = [], []
    for center in centers:
        candidates = np.flatnonzero(np.abs(frequencies[1:-1] - center) <= 2)
        values = np.where(local[:, candidates], interior[:, candidates], -np.inf)
        positions.append(candidates[values.argmax(axis=1)] + 1)
        hits.append(np.isfinite(values).any(axis=1))
    return positions, hits


def _peak_shape_by_seed(estimate, gaussian, truth, times, frequencies):
    seed_count = estimate.shape[0]
    hits = np.zeros(seed_count, dtype=int)
    eligible = np.zeros_like(hits)
    width_sum = np.zeros(seed_count)
    width_count = np.zeros_like(hits)
    valley_sum = np.zeros(seed_count)
    valley_count = np.zeros_like(hits)
    for (_, mask), targets in zip(_steady_masks(times), (STATE_A_PEAKS, STATE_B_PEAKS), strict=True):
        curves = estimate[..., mask]
        parameters = gaussian[:, mask]
        centers = [peak[0] for peak in targets]
        positions, matched = _peak_positions(curves, frequencies, centers)
        dual = matched[0] & matched[1]
        hits += dual.sum(axis=1)
        eligible += dual.shape[1]
        for target, position, found in zip(targets, positions, matched, strict=True):
            center, sigma, _ = target
            seed, column = np.nonzero(found)
            direct = parameters[seed, column]
            distance = np.abs(direct[..., 0] - frequencies[position[seed, column], None])
            matches = (np.abs(direct[..., 0] - center) <= 2) & (distance <= 2)
            nearest = np.argmin(np.where(matches, distance, np.inf), axis=1)
            fitted = direct[np.arange(len(nearest)), nearest, 2]
            usable = matches.any(axis=1)
            np.add.at(width_sum, seed[usable], 2 * (fitted[usable] - sigma))
            np.add.at(width_count, seed[usable], 1)
        truth_curve = truth[:, mask][:, 0]
        endpoints, found = _peak_positions(truth_curve[None, :, None], frequencies, centers)
        if not all(found):
            raise ValueError("The analytic steady spectrum must contain both truth peaks.")
        lo, hi = (int(position.item()) for position in endpoints)
        truth_depth = min(truth_curve[lo], truth_curve[hi]) - truth_curve[lo:hi + 1].min()
        for seed, column in zip(*np.nonzero(dual), strict=True):
            lo, hi = (position[seed, column] for position in positions)
            spectrum = curves[seed, :, column]
            depth = min(spectrum[lo], spectrum[hi]) - spectrum[lo:hi + 1].min()
            valley_sum[seed] += truth_depth - depth
            valley_count[seed] += 1
    return hits, eligible, width_sum, width_count, valley_sum, valley_count


def _peak_shape(estimate, gaussian, truth, times, frequencies):
    hits, eligible, width_sum, width_count, valley_sum, valley_count = (
        values.sum() for values in _peak_shape_by_seed(estimate, gaussian, truth, times, frequencies)
    )
    width = width_sum / width_count if width_count else np.nan
    depth = valley_sum / valley_count if valley_count else np.nan
    return hits / eligible, hits, eligible, width, width_count, depth, valley_count


def _crossings(values, times, level):
    active = (values[:-1] < level) & (values[1:] >= level)
    left = np.flatnonzero(active)
    fraction = (level - values[left]) / (values[left + 1] - values[left])
    return left, times[left] + fraction * (times[left + 1] - times[left])


def _switch(values, times, reference_range=None):
    windows = _steady_masks(times)
    before, after = [_mean(values[mask]) for _, mask in windows]
    if not after > before:
        return np.nan, np.nan, np.nan
    search = time_mask(times, (57, 63))
    values = (values[search] - before) / (after - before)
    times = times[search]
    left, crossings = _crossings(values, times, 0.5)
    if not crossings.size:
        return np.nan, np.nan, np.nan
    center = np.argmin(np.abs(crossings - np.mean(RAMP_S)))
    midpoint = crossings[center]
    gaps = np.r_[-1, np.flatnonzero(~np.isfinite(values)), len(values)]
    gap_before, gap_after = np.searchsorted(gaps, left[center]) + np.array([-1, 0])
    run = slice(gaps[gap_before] + 1, gaps[gap_after])
    contiguous = times[run]
    if reference_range is not None and (
        contiguous[0] > reference_range[0] or contiguous[-1] < reference_range[1]
    ):
        return midpoint, np.nan, np.nan
    _, lower = _crossings(values[run], contiguous, 0.1)
    _, upper = _crossings(values[run], contiguous, 0.9)
    lower, upper = lower[lower <= midpoint], upper[upper >= midpoint]
    return midpoint, lower[-1] if lower.size else np.nan, upper[0] if upper.size else np.nan


def _steady_mae_by_seed(estimate, truth, times, frequencies, common):
    stable = np.logical_or.reduce([mask for _, mask in _steady_masks(times)])
    error = np.where(common[:, None, :], np.abs(estimate - truth), np.nan)[..., stable]
    beta = (frequencies >= 10) & (frequencies <= 36)
    # Each seed contributes its steady MAE once, regardless of its retained columns.
    count = common[:, stable].sum(axis=1)
    full_mae = _divide(np.nansum(error, axis=(1, 2)), count * len(frequencies))
    beta_mae = _divide(np.nansum(error[:, beta], axis=(1, 2)), count * beta.sum())
    return full_mae, beta_mae, count


def _transition_biases(estimate, truth, times, frequencies):
    f25, f30 = np.searchsorted(frequencies, (25, 30))
    contrast = estimate[:, f30] - estimate[:, f25]
    ref_mid, ref_start, ref_end = _switch(truth[f30] - truth[f25], times)
    timing = np.array([_switch(curve, times, (ref_start, ref_end)) for curve in contrast])
    mid_bias = timing[:, 0] - ref_mid
    width_bias = timing[:, 2] - timing[:, 1] - (ref_end - ref_start)
    return mid_bias, width_bias


def _ablation_metrics(fit, truth, times, frequencies, common):
    estimate = fit["periodic_db"]
    full_mae, beta_mae, _ = _steady_mae_by_seed(estimate, truth, times, frequencies, common)
    shape = _peak_shape(estimate, fit["peaks"], truth, times, frequencies)
    mid_bias, width_bias = _transition_biases(estimate, truth, times, frequencies)
    valid = _valid(fit)
    return (float(fit["prefit_sd"]), _mean(full_mae), _mean(beta_mae), *shape,
            _mean(mid_bias), np.isfinite(mid_bias).sum(), _mean(width_bias),
            np.isfinite(width_bias).sum(), valid.mean(), valid.sum(), valid.size)


def _copy_unaffected_rows(path, stream, window):
    with path.open(encoding="utf-8", newline="") as source:
        header = next(source)
        stream.write(header)
        resolution = header.rstrip().split(",").index("resolution_s")
        for row in source:
            if row.startswith("baseline,") or (
                window is not None and float(row.split(",", resolution + 1)[resolution]) != window
            ):
                stream.write(row)


def score_smoothing(work: Path, output: Path, *, window=None):
    with np.load(output / MEAN_ARCHIVE) as archived:
        truth = archived["periodic_truth_db"][0]
        times, sampled = archived["times_s"], archived["sampled"]
        frequencies = archived["frequencies_hz"]
    cases = PERIODIC_SMOOTHING_CASES
    differences = np.full((len(cases), len(SMOOTHING), *truth.shape), np.nan,
                          dtype=np.float32)
    counts = np.zeros((len(cases), len(times)), dtype=np.uint8)
    steady = np.empty((len(cases), len(SMOOTHING) + 1, 2, len(frequencies)))
    selected_cases = [(index, case) for index, case in enumerate(cases)
                      if window is None or CONDITIONS[case][1] == window]
    if window is not None:
        with np.load(output / SMOOTHING_ARCHIVE) as previous:
            previous_cases = previous["cases"].tolist()
            previous_differences = previous["differences_db"]
            previous_counts = previous["valid_seed_counts"]
            previous_steady = previous["steady_spectra_db"]
        for index, case in enumerate(cases):
            if CONDITIONS[case][1] != window:
                old = previous_cases.index(case)
                differences[index], counts[index], steady[index] = (
                    previous_differences[old], previous_counts[old], previous_steady[old],
                )

    # Build the smoothing entries before replacing the combined score tables.
    with TemporaryDirectory(dir=output) as stage:
        staged = Path(stage)
        with ((staged / MAE_TABLE).open("w", encoding="utf-8", newline="") as mae_stream,
              (staged / FREQUENCY_TABLE).open("w", encoding="utf-8", newline="") as frequency_stream,
              (staged / SMOOTHING_METRICS).open("w", encoding="utf-8", newline="") as metrics_stream):
            _copy_unaffected_rows(output / MAE_TABLE, mae_stream, window)
            _copy_unaffected_rows(output / FREQUENCY_TABLE, frequency_stream, window)
            mae, freq, metrics = (csv.writer(stream) for stream in (mae_stream, frequency_stream, metrics_stream))
            if window is None:
                metrics.writerow(("method", "resolution_s", "bandwidth_product", "smoothing", "tool", *METRIC_COLUMNS))
            else:
                _copy_unaffected_rows(output / SMOOTHING_METRICS, metrics_stream, window)
            for index, case in selected_cases:
                condition = CONDITIONS[case]
                native = sampled[case]
                native_times, target = times[native], truth[:, native]
                fits = [_load_fit(work, "lfp_tensorpipe", "fixed", case, setting, native_times, frequencies)
                        for setting in range(len(SMOOTHING))]
                common = np.logical_and.reduce([_valid(fit) for fit in fits])
                counts[index, native] = common.sum(axis=0)
                for setting, (label, fit) in enumerate(zip(SMOOTHING, fits, strict=True)):
                    group = ("smoothing", "fixed", *condition, label)
                    mean, _, spectra = _score_group([fit], target, native_times, frequencies, common, group, mae, freq)
                    differences[index, setting][:, native] = mean[0]
                    steady[index, 0], steady[index, setting + 1] = spectra
                    metrics.writerow((*condition, label, TOOLS[0],
                                      *_ablation_metrics(fit, target, native_times, frequencies, common)))
        np.savez_compressed(staged / SMOOTHING_ARCHIVE, cases=cases, smoothing=SMOOTHING,
                            differences_db=differences, valid_seed_counts=counts, steady_spectra_db=steady)
        for name in (MAE_TABLE, FREQUENCY_TABLE, SMOOTHING_METRICS, SMOOTHING_ARCHIVE):
            (staged / name).replace(output / name)
    print(f"Scored LFP-TensorPipe smoothing against truth in {output}.", flush=True)


def score(work: Path, output: Path):
    with np.load(work / INPUT_ARCHIVE) as inputs:
        plotted = time_mask(inputs["times_s"], PLOT_TIME_S)
        full = inputs["nominal_full_psd"][:, SCORE_FREQUENCY_SLICE, :][..., plotted]
        ap = inputs["nominal_aperiodic_psd"][:, SCORE_FREQUENCY_SLICE, :][..., plotted]
        truth = 10 * np.log10(full / ap)
        axes = {name: inputs[name] for name in ("modes", "methods", "resolutions_s", "bandwidth_products")}
        times = inputs["times_s"][plotted]
        sampled = inputs["sampled"][:, plotted]
        frequencies = inputs["frequencies_hz"][SCORE_FREQUENCY_SLICE]
    output.mkdir(parents=True, exist_ok=True)
    with np.load(work / "lfp_tensorpipe_calibration.npz") as fitted:
        calibration = {f"lfp_tensorpipe_{key}": fitted[key] for key in ("scale", "white_ratio")}
        calibration.update(mne_version=fitted["mne_version"], specparam_version=fitted["specparam_version"])
    reference = loadmat(work / "fieldtrip_psd.mat", squeeze_me=True,
                        variable_names=["scales", "white_ratios", "fieldtrip_version", "matlab_release"])
    for key, name in (("scale", "scales"), ("white_ratio", "white_ratios")):
        calibration[f"fieldtrip_{key}"] = reference[name]
    for key in ("fieldtrip_version", "matlab_release"):
        calibration[key] = reference[key]

    differences = np.full((len(MODES), len(CONDITIONS), len(COMPARISONS), *truth.shape[1:]), np.nan,
                          dtype=np.float32)
    counts = np.zeros((len(MODES), len(CONDITIONS), len(times)), dtype=np.uint8)
    steady = np.full((len(MODES), len(CONDITIONS), len(SOURCES), 2, len(frequencies)), np.nan)
    with ((output / MAE_TABLE).open("w", encoding="utf-8", newline="") as mae_stream,
          (output / FREQUENCY_TABLE).open("w", encoding="utf-8", newline="") as frequency_stream):
        mae, freq = csv.writer(mae_stream), csv.writer(frequency_stream)
        mae.writerow((*GROUP_COLUMNS, "comparison", "seed", "mae_db", "valid_cells", "total_cells", "valid_fraction"))
        freq.writerow((*GROUP_COLUMNS, "comparison", "seed", "state", "frequency_hz", "mae_db",
                       "valid_times", "total_times"))
        for mi, mode in enumerate(MODES):
            for ci, condition in enumerate(CONDITIONS):
                native = sampled[ci]
                native_times, target = times[native], truth[mi][:, native]
                backends = ("lfp_tensorpipe",) if mode == "fixed_floor" else ("lfp_tensorpipe", "fieldtrip")
                fits = [_load_fit(work, backend, mode, ci, 0, native_times, frequencies)
                        for backend in backends]
                common = np.logical_and.reduce([_valid(fit) for fit in fits])
                prefix = ("baseline", mode, *condition, SMOOTHING[0])
                mean, n_valid, spectra = _score_group(fits, target, native_times, frequencies, common,
                                                       prefix, mae, freq)
                differences[mi, ci, :len(mean)][:, :, native] = mean
                steady[mi, ci, :len(spectra)] = spectra
                counts[mi, ci, native] = n_valid
    np.savez_compressed(output / MEAN_ARCHIVE, **axes, **calibration, times_s=times,
                        frequencies_hz=frequencies, sampled=sampled, periodic_truth_db=truth,
                        differences_db=differences, valid_seed_counts=counts, steady_spectra_db=steady,
                        comparisons=COMPARISONS, sources=SOURCES)
    copyfile(work / INPUT_ARCHIVE, output / INPUT_ARCHIVE)
    print(f"Scored paired baseline periodic recovery in {output}.", flush=True)
    score_smoothing(work, output)
