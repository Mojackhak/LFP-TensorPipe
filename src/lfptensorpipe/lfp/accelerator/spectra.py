"""Parallel fitting with the original SpecParam inputs, bounds and result model."""

from __future__ import annotations

import ctypes as ct

import numpy as np

from . import gpu_requested, supports_peak_fit


def fit_batch(execution, model, freq_range, freqs, spectra, *, jobs):
    """Compute a channel's independent fits and return the reconstructed power."""
    model.add_data(freqs, spectra, freq_range=freq_range)
    ap, periodic = fit_prepared(execution, model, jobs=jobs)
    model.results.convert_results()
    # When fitting and output grids differ, evaluate the output on the
    # original full grid using the same model functions as the CPU path.
    if np.array_equal(model.data.freqs, freqs):
        return (10.0**ap).T, (10.0**periodic).T
    return None


def fit_prepared(execution, model, *, jobs):
    """Fit log spectra, including centered knee and fixed_floor inputs."""
    from specparam.data.stores import FitResults
    from specparam.models import SpectralModel

    from .native import fit_spectra

    alg = model.algorithm
    alg._fit_prechecks(model.verbose)
    hz = np.ascontiguousarray(model.data.freqs, dtype=float)
    mode = {"fixed": 0, "knee": 1, "fixed_floor": 2}[model.modes.aperiodic.name]
    power = np.ascontiguousarray(model.data.power_spectra, dtype=float)
    windows, bins = power.shape
    settings = alg.settings
    internal = alg._settings
    # Each positive maximum is zeroed at its center. Later subtractions
    # cannot select that bin again, even with an unlimited search.
    search_limit = int(min(settings.max_n_peaks, bins))
    # A joint fit has three parameters per retained peak. Excess peaks
    # use the original FitError path after edge and overlap rejection.
    cap = min(search_limit, bins // 3)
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
            search_limit,
        ],
        dtype=float,
    )
    background = np.empty((windows, 2 if mode == 0 else 3))
    peaks = np.zeros((windows, cap, 3))
    counts = np.empty(windows, dtype=np.int32)
    ap = np.empty_like(power)
    periodic = np.zeros_like(power)
    error = ct.create_string_buffer(512)
    device = gpu_requested() and supports_peak_fit(bins, windows, search_limit)
    extra = ()
    if device:
        from . import cuda, native

        fit_spectra = native.lib.fit_spectra_device
        fit_spectra.argtypes = [*native.fit_spectra.argtypes, ct.c_void_p, native.real]
        fit_spectra.restype = ct.c_int
        stats = np.empty(4)
        extra = (cuda.lib.peak_qr, stats)
    # Bound time between Stop checks, even for a long single channel.
    start = 0
    available = execution.threads
    while start < windows:
        execution.check_cancel()
        # The coordinator may release slots while this channel is fitting.
        threads = jobs + (execution.threads - available)
        part = slice(start, start + 96 * threads)
        if device:
            stats.fill(0)
        if fit_spectra(
            hz,
            power[part],
            bins,
            len(power[part]),
            threads,
            cap,
            alg._cf_settings.maxfev,
            mode,
            options,
            background[part],
            peaks[part],
            counts[part],
            ap[part],
            periodic[part],
            error,
            *extra,
        ):
            raise RuntimeError(f"Spectral fit failed: {error.value.decode()}")
        if device:
            for key, elapsed in zip(("upload", "peak_fit", "download"), stats[:3]):
                timing = execution.timing_ms
                timing[key] = timing.get(key, 0.0) + float(elapsed)
            execution.device_commands.append(
                dict(
                    stage="peak_fit",
                    solved_windows=int(stats[3]),
                    cpu_windows=len(power[part]) - int(stats[3]),
                )
            )
        start = part.stop
    execution.check_cancel()

    # Use the same local Python estimator for sensitive backgrounds and ties.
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
        # Use the Python estimator within the validated R² error budget.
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
    return ap, periodic
