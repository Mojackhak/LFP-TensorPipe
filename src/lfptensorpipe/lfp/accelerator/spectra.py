"""Fixed-mode parallel fitting with the original SpecParam inputs and result model."""

from __future__ import annotations

import ctypes as ct

import numpy as np


def fit_batch(execution, model, freq_range, freqs, spectra, *, jobs):
    """Compute a channel's independent fits and return the reconstructed power."""
    from specparam.data.stores import FitResults
    from specparam.models import SpectralModel

    from .native import fit_fixed

    model.add_data(freqs, spectra, freq_range=freq_range)
    alg = model.algorithm
    alg._fit_prechecks(model.verbose)
    hz = np.ascontiguousarray(model.data.freqs, dtype=float)
    if not np.array_equal(hz, freqs):
        # rc6 can trim the requested fit range while retaining an
        # independent output grid. The fused renderer needs matching axes.
        model.fit()
        return None
    power = np.ascontiguousarray(model.data.power_spectra, dtype=float)
    windows, bins = power.shape
    settings = alg.settings
    internal = alg._settings
    cap = int(settings.max_n_peaks)
    options = np.array(
        [
            settings.peak_width_limits[0] / 2.0,
            settings.peak_width_limits[1] / 2.0,
            settings.min_peak_height,
            settings.peak_threshold,
            internal.ap_percentile_thresh,
            internal.bw_std_edge,
            internal.gauss_overlap_thresh,
            internal.cf_bound,
            alg._cf_settings.tol,
            model.data.freq_res,
        ],
        dtype=float,
    )
    background = np.empty((windows, 2))
    peaks = np.zeros((windows, cap, 3))
    counts = np.empty(windows, dtype=np.int32)
    ap = np.empty_like(power)
    periodic = np.zeros_like(power)
    error = ct.create_string_buffer(512)
    if fit_fixed(
        hz,
        power,
        bins,
        windows,
        jobs,
        cap,
        alg._cf_settings.maxfev,
        options,
        background,
        peaks,
        counts,
        ap,
        periodic,
        error,
    ):
        raise RuntimeError(f"Fixed model fit failed: {error.value.decode()}")
    execution.check_cancel()

    # Preserve rc6's decisions for sensitive slopes, rank loss and ties.
    rejected = {}

    def reference_fit(i):
        execution.check_cancel()
        model._pass_through_spectrum(power[i])
        SpectralModel.fit(model, prechecks=False)
        fallback = model.results._get_results()
        rejected[i] = fallback
        background[i] = fallback.aperiodic_fit
        counts[i] = len(fallback.peak_fit)
        peaks[i, : counts[i]] = fallback.peak_fit
        ap[i] = model.modes.aperiodic.func(hz, *fallback.aperiodic_fit)
        periodic[i] = model.modes.periodic.func(hz, *fallback.peak_fit.ravel())

    for i in np.flatnonzero(counts < 0):
        reference_fit(i)

    predicted = ap + periodic
    mae = np.mean(np.abs(predicted - power), axis=1)
    centered = predicted - predicted.mean(axis=1, keepdims=True)
    observed = power - power.mean(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.sum(centered * observed, axis=1) ** 2 / (
            np.sum(centered**2, axis=1) * np.sum(observed**2, axis=1)
        )
    r2[(np.ptp(predicted, axis=1) == 0) | (np.ptp(power, axis=1) == 0)] = np.nan
    if execution.qc_threshold is not None:
        # Compare to the original cutoff on the original solver if the
        # fitted score is within the validated R² error budget.
        for i in np.flatnonzero(np.abs(r2 - execution.qc_threshold) <= 1e-8):
            if i not in rejected:
                reference_fit(i)

    # Build the same rc6 time-model records consumed by the existing
    # parameter table, time-index sidecar and report renderer.
    converted = peaks.copy()
    ti, pi = np.nonzero(np.arange(cap) < counts[:, None])
    centers = peaks[ti, pi, 0]
    right = np.searchsorted(hz, centers).clip(1, len(hz) - 1)
    closest = np.where(hz[right] - centers < centers - hz[right - 1], right, right - 1)
    converted[ti, pi, 1] = predicted[ti, closest] - ap[ti, closest]
    converted[ti, pi, 2] *= 2
    records = [
        rejected[i]
        if i in rejected
        else FitResults(
            background[i],
            None,
            peaks[i, :p],
            converted[i, :p],
            {"error_mae": mae[i], "gof_rsquared": r2[i]},
        )
        for i, p in enumerate(counts)
    ]
    model.results.add_results(records)
    model.results.convert_results()
    return (10.0**ap).T, (10.0**periodic).T
