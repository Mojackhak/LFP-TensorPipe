"""Collect Periodic smoothing metrics for the paired SpecParam seeds."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .spectral_paths import SPECPARAM_ARCHIVE
from .specparam_benchmark import (
    CONDITIONS,
    INPUT_ARCHIVE,
    PERIODIC_SMOOTHING_CASES,
    PLOT_TIME_S,
    SAMPLE_RATE_HZ,
    SCORE_FREQUENCY_SLICE,
    SEED_COUNT,
    SMOOTHING,
    _calibrated_lfp_psd,
    _case_fits,
    _prefit_error_sd,
    _probe,
    _raw,
    time_mask,
)
from .specparam_score import (
    _copy_unaffected_rows,
    _divide,
    _load_fit,
    _peak_shape_by_seed,
    _steady_mae_by_seed,
    _steady_masks,
    _transition_biases,
    _valid,
)


SEED_METRICS_TABLE = "spectral_s3_smoothing_seed_metrics.csv"
RECOVERY_METRICS = (
    "within_seed_prefit_error_sd_db", "steady_mae_db", "beta_mae_db", "dual_peak_rate", "qc_retained_fraction",
)
SHAPE_TIMING_METRICS = (
    "mean_width_bias_hz", "mean_valley_depth_loss_db", "t50_bias_s", "broadening_10_90_s",
)
METRICS = RECOVERY_METRICS + SHAPE_TIMING_METRICS
COUNT_COLUMNS = (
    "steady_valid_columns", "steady_eligible_columns", "dual_peak_hits", "matched_width_count",
    "valley_count", "t50_valid", "transition_width_valid", "qc_valid_columns", "eligible_columns",
)
RATE_METRICS = ("dual_peak_rate", "qc_retained_fraction")
DELTA_COLUMNS = tuple(f"delta_{key}{'_pp' if key in RATE_METRICS else ''}" for key in METRICS)


def _within_seed_prefit_sd(spectra, times, nominal_psd, gains):
    variances = []
    for _, selected in _steady_masks(times):
        reference = nominal_psd[SCORE_FREQUENCY_SLICE, :][:, selected] * gains[:, None, None] ** 2
        power = spectra[:, SCORE_FREQUENCY_SLICE, :][..., selected]
        errors = 10 * np.log10(power / reference)
        variances.append(np.var(errors, axis=-1, ddof=1).mean(axis=1))
    return np.sqrt(np.mean(variances, axis=0))


def _seed_metrics(fit, truth, times, frequencies, common_qc, prefit_sd):
    estimate = fit["periodic_db"]
    full_mae, beta_mae, steady_valid = _steady_mae_by_seed(estimate, truth, times, frequencies, common_qc)
    hits, eligible, width_sum, width_count, valley_sum, valley_count = _peak_shape_by_seed(
        estimate, fit["peaks"], truth, times, frequencies,
    )
    midpoint, broadening = _transition_biases(estimate, truth, times, frequencies)
    qc_count = _valid(fit).sum(axis=1)
    values = np.column_stack((
        prefit_sd, full_mae, beta_mae, _divide(hits, eligible), qc_count / times.size,
        _divide(width_sum, width_count), _divide(valley_sum, valley_count), midpoint, broadening,
    ))
    counts = np.column_stack((
        steady_valid, eligible, hits, width_count, valley_count, np.isfinite(midpoint),
        np.isfinite(broadening), qc_count, np.full_like(qc_count, times.size),
    ))
    return values, counts


def score(archive: Path, work: Path, output: Path, *, window=None) -> Path:
    with np.load(archive / INPUT_ARCHIVE) as inputs:
        voltages = inputs["voltages_v"][0]
        reference_psd = inputs["nominal_full_psd"][0]
        reference_aperiodic = inputs["nominal_aperiodic_psd"][0]
        gains = inputs["seed_voltage_gains"][0]
        indices = inputs["time_indices"]
        sampled = inputs["sampled"]
        decimations = inputs["decimations"]
        probe_valid = inputs["probe_valid"]
        frequencies = inputs["frequencies_hz"][SCORE_FREQUENCY_SLICE]
    raw = _raw(voltages, "fixed")
    impulse = _probe(voltages.shape[-1])
    output.mkdir(parents=True, exist_ok=True)
    path = output / SEED_METRICS_TABLE
    rate_indices = [METRICS.index(key) for key in RATE_METRICS]
    cases = [case for case in PERIODIC_SMOOTHING_CASES if window is None or CONDITIONS[case][1] == window]
    with TemporaryDirectory(dir=output) as temporary:
        staged = Path(temporary) / SEED_METRICS_TABLE
        with staged.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            if window is None:
                writer.writerow(("method", "resolution_s", "bandwidth_product", "smoothing", "seed",
                                 *METRICS, *DELTA_COLUMNS, *COUNT_COLUMNS))
            else:
                _copy_unaffected_rows(path, stream, window)
            for case in cases:
                native = sampled[case]
                native_indices = indices[native]
                times = native_indices / SAMPLE_RATE_HZ
                scored = time_mask(times, PLOT_TIME_S)
                score_times = times[scored]
                nominal = reference_psd[:, native][:, scored]
                background = reference_aperiodic[:, native][:, scored]
                truth = 10 * np.log10(nominal[SCORE_FREQUENCY_SLICE] / background[SCORE_FREQUENCY_SLICE])
                fits = [_load_fit(work, "lfp_tensorpipe", "fixed", case, setting, score_times, frequencies)
                        for setting in range(len(SMOOTHING))]
                common_qc = np.logical_and.reduce([_valid(fit) for fit in fits])
                psd, _ = _calibrated_lfp_psd(raw, impulse, case, native_indices, decimations[case], probe_valid)
                for _, setting, spectra in _case_fits(psd[None], times, True):
                    fit = fits[setting]
                    np.testing.assert_allclose(
                        _prefit_error_sd(spectra, score_times, nominal, gains),
                        fit["prefit_sd"], rtol=0, atol=1e-10,
                    )
                    prefit_sd = _within_seed_prefit_sd(spectra, score_times, nominal, gains)
                    values, counts = _seed_metrics(fit, truth, score_times, frequencies, common_qc, prefit_sd)
                    if setting == 0:
                        unsmoothed = values
                    delta = values - unsmoothed
                    delta[:, rate_indices] *= 100.
                    prefix = (*CONDITIONS[case], SMOOTHING[setting])
                    for seed in range(SEED_COUNT):
                        writer.writerow((*prefix, seed + 1, *values[seed], *delta[seed], *counts[seed]))
                method, duration, _ = CONDITIONS[case]
                print(f"Scored {SEED_COUNT} seeds per smoothing setting for {method} {duration:g} s.", flush=True)
        staged.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=SPECPARAM_ARCHIVE / "tables",
        help="Seed-level table directory (default: %(default)s)",
    )
    parser.add_argument("--window", type=float, choices=(0.3, 5.0), help="Update this window in the existing table")
    args = parser.parse_args()
    print(score(args.archive, args.work, args.output, window=args.window))


if __name__ == "__main__":
    main()
