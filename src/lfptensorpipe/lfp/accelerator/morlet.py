"""Support-aware FP64 batches for Morlet and periodic DPSS estimators."""

from __future__ import annotations

import ctypes as ct
from collections.abc import Sequence

import numpy as np
from mne.time_frequency import morlet

from . import APPLE_SILICON, METAL_WINDOW_THREADS, Execution, gpu_requested

_POWER, _COHERENCY, _PHASE, _GC, _CSD = range(5)
_TIMES = ("upload", "convolution", "reduction", "download")


def wave_bank(sfreq, freqs, cycles, bandwidth=None, *, power=True):
    """Return one (tapers, samples) array per frequency and its amplitude weights."""
    if bandwidth is None:
        waves = morlet(sfreq, freqs, n_cycles=cycles, zero_mean=power)
        return [wave[None, :] for wave in waves], None

    from mne.time_frequency.multitaper import dpss_windows

    count = int(np.floor(bandwidth - 1))
    windows = {}
    waves, weights = [], []
    for freq, n_cycles in zip(freqs, cycles, strict=True):
        duration = n_cycles / float(freq)
        times = np.arange(0.0, duration, 1.0 / sfreq)
        n = len(times)
        # The periodic tapers depend only on the integer length within
        # this fixed-bandwidth request. The phase still uses the exact duration.
        if n not in windows:
            windows[n] = dpss_windows(n, bandwidth / 2.0, count, sym=False)
        tapers, concentration = windows[n]
        carrier = np.exp(2.0j * np.pi * freq * (times - duration / 2.0))
        bank = carrier * tapers
        for wave in bank:
            wave -= wave.mean()
            wave /= np.sqrt(0.5) * np.linalg.norm(wave)
        waves.append(bank)
        weights.append(np.sqrt(concentration))
    return waves, np.asarray(weights)


def _tiles(data, centers, radius, width, span):
    # Both sides of a center need the full averaging and wavelet radii.
    first = 0
    while first < centers.size:
        stop = np.searchsorted(centers, centers[first] + span)
        portion = slice(first, stop)
        start = max(0, centers[first] - radius - width // 2)
        end = min(data.shape[1], centers[stop - 1] + radius + width // 2 + 1)
        yield portion, data[:, start:end], centers[portion] - start
        first = stop


def _host_windows(
    execution,
    x,
    bank,
    centers,
    pairs,
    length,
    radius,
    mode,
    order,
    use_metal,
    out,
    flags,
    error,
):
    """Share the host normalization and pairwise Granger model across both paths."""
    from .native import cpu_connectivity

    recovery = None
    target = out
    if use_metal:
        from .metal import window_spectra
        from .native import apple_model

        moments = np.empty((*out.shape[:3], 4)) if mode == _GC else out
        weak = window_spectra(
            execution, x, bank, centers, pairs, length, radius, mode, moments
        )
        execution.check_cancel()
        if not len(weak):
            if mode == _GC:
                return apple_model(
                    moments,
                    len(bank),
                    len(centers) * len(pairs),
                    order,
                    execution.threads,
                    out,
                    flags,
                    error,
                )
            flags.fill(0)
            return 0
        # A GC model consumes the entire covariance sequence. Other
        # estimators can recover just the unresolved frequency rows.
        if mode != _GC and len(weak) < len(bank):
            recovery = weak
            bank = bank[weak]
            target = np.empty((*out.shape[:2], len(weak), out.shape[-1]))
        elif mode == _GC:
            execution.device_commands[-1]["host_filters"] = len(bank)

    failed = cpu_connectivity(
        x,
        bank,
        centers,
        pairs,
        *x.shape,
        len(bank),
        bank.shape[-1],
        length,
        len(centers),
        len(pairs),
        radius,
        mode,
        order,
        bank.shape[1],
        execution.threads,
        target,
        flags,
        error,
    )
    if not failed and recovery is not None:
        out[:, :, recovery, :] = target
    return failed


def _evaluate(
    execution: Execution,
    data: np.ndarray,
    waves: list[np.ndarray],
    centers: np.ndarray,
    *,
    mode: int,
    weights: np.ndarray | None = None,
    pairs: np.ndarray | None = None,
    radius: int = 0,
    order: int = 0,
    reverse: bool = False,
):
    use_cuda = not APPLE_SILICON and gpu_requested()
    if use_cuda:
        from .cuda import spectral_batch
    elif APPLE_SILICON and mode == _POWER:
        from .metal import sampled_power

    width = max(w.shape[-1] for w in waves)
    aperture = min(w.shape[-1] for w in waves) if mode != _POWER else 0
    tapers = waves[0].shape[0]
    kernels = np.zeros((len(waves), tapers, width), dtype=np.complex128)
    if weights is not None and (tapers > 1 or mode != _POWER):
        weights = weights * np.sqrt(2.0 / np.sum(weights**2, axis=1, keepdims=True))
    for k, wave in enumerate(waves):
        n = wave.shape[-1]
        left = (width - 1) // 2 - (n - 1) // 2
        kernels[k, :, left : left + n] = (
            wave if weights is None else weights[k, :, None] * wave
        )
    if pairs is None:
        pairs = np.zeros((1, 2), dtype=np.int32)
    channels = data.shape[0]
    # Add the actual support on both sides plus width - 1 zeros for
    # linear convolution. Even-length DPSS windows can use one more sample.
    extra = 2 * (radius + width // 2) + width - 1
    device_windows = (
        APPLE_SILICON
        and mode != _POWER
        and gpu_requested()
        and execution.threads <= METAL_WINDOW_THREADS
    )
    # Short tiles keep the per-thread CPU transforms in cache.
    span = 65536 if use_cuda or device_windows or mode == _POWER else 8192
    limit = max(span, 1 << (2 * extra).bit_length())
    if mode == _GC:
        # All frequency bins of a covariance sequence must be in the same call.
        capacity = (1 << 26) // (channels * tapers * len(waves))
        limit = min(limit, 1 << max(0, capacity.bit_length() - 1))
        if limit <= extra:
            return None
    features = 6 if mode == _PHASE else 4 if mode == _CSD else 2
    shape = (
        (channels, len(waves), centers.size)
        if mode == _POWER
        else (centers.size, len(pairs), len(waves), features)
    )
    values = np.empty(shape)
    flags_shape = (centers.size, len(pairs)) if mode == _GC else centers.size
    recheck = np.zeros(flags_shape, dtype=bool)
    elapsed = np.empty(4, dtype=np.float32)
    error = ct.create_string_buffer(512)
    for take, signal, local in _tiles(data, centers, radius, width, limit - extra):
        n = signal.shape[1]
        if reverse:
            signal = signal[:, ::-1]
            local = n - 1 - local
        x = np.ascontiguousarray(signal, dtype=np.float64)
        offsets = np.ascontiguousarray(local, dtype=np.int32)
        length = 1 << (n + width - 2).bit_length()
        if mode != _POWER:
            # A quiet part of a long transform inherits roundoff from louder
            # samples outside its window. Use the original epoch estimator
            # where normalization can amplify this above the absolute budget.
            floor = np.finfo(float).eps * (length.bit_length() - 1) / 1e-10
            for channel, row in enumerate(x):
                magnitude = np.abs(row)
                quiet = magnitude <= floor * magnitude.max()
                if np.count_nonzero(quiet) < aperture:
                    continue
                # Phase is normalized per sample, even in a window that
                # straddles the transition. Use half-open quiet intervals.
                edges = np.flatnonzero(np.diff(quiet, prepend=False, append=False))
                on, off = edges[::2], edges[1::2]
                spans = off - on >= aperture
                unresolved = np.searchsorted(
                    on[spans], offsets + radius, side="right"
                ) > np.searchsorted(off[spans], offsets - radius, side="right")
                if mode == _GC:
                    affected = (pairs == channel).any(axis=1)
                    recheck[take] |= unresolved[:, None] & affected
                else:
                    recheck[take] |= unresolved
        # The C ABI uses int32 indexing. Bound the workspace for inverse
        # transforms and the number of warp jobs per launch.
        count = min(
            (1 << 26) // (channels * length * tapers),
            (1 << 24) // (len(pairs) * len(offsets)),
        )
        if APPLE_SILICON and mode == _POWER:
            # Very long filters must still yield to Stop between commands.
            work_per_bin = channels * len(offsets) * width * tapers
            count = min(count, max(1, (1 << 35) // work_per_bin))
        if count < 1 or (mode == _GC and count < len(waves)):
            return None
        # On M4 Max the complete Metal reduction wins when other
        # estimators own most of the CPU budget. Larger pools use vDSP.
        use_metal = device_windows and 256 <= length <= 65536
        if use_metal:
            # At most 256 MiB of shared window moments per command.
            group_size = (1 << 22) // (len(pairs) * len(offsets))
            if group_size < (len(waves) if mode == _GC else 1):
                use_metal = False
            else:
                count = min(count, group_size)
        for start in range(0, len(waves), count):
            execution.check_cancel()
            group = slice(start, start + count)
            w = kernels[group]
            output = np.empty(
                (channels, len(w), len(offsets))
                if mode == _POWER
                else (len(offsets), len(pairs), len(w), features)
            )
            flags = np.empty(recheck[take].shape, dtype=np.int32)
            if APPLE_SILICON and mode == _POWER:
                sampled_power(execution, x, w, offsets, output)
                execution.check_cancel()
                values[:, group, take] = output
                continue
            if not use_cuda:
                failed = _host_windows(
                    execution,
                    x,
                    w,
                    offsets,
                    pairs,
                    length,
                    radius,
                    mode,
                    order,
                    use_metal,
                    output,
                    flags,
                    error,
                )
            else:
                failed = spectral_batch(
                    x,
                    w,
                    offsets,
                    pairs,
                    channels,
                    n,
                    len(w),
                    width,
                    length,
                    len(offsets),
                    len(pairs),
                    radius,
                    mode,
                    order,
                    tapers,
                    output,
                    flags,
                    elapsed,
                    error,
                )
            if failed:
                backend = "CUDA" if use_cuda else "Native"
                raise RuntimeError(
                    f"{backend} spectral computation failed: {error.value.decode()}"
                )
            execution.check_cancel()
            if use_cuda:
                for label, ms in zip(_TIMES, elapsed):
                    timing = execution.timing_ms
                    timing[label] = timing.get(label, 0.0) + float(ms)
            if mode == _POWER:
                values[:, group, take] = output
            else:
                values[take, :, group, :] = output
            recheck[take] |= flags != 0
    return values, recheck


def _silent_support(data, waves):
    """A fully silent aperture makes FFT roundoff determine phase and relative error."""
    width = min(w.shape[-1] for w in waves)
    if np.count_nonzero(data == 0) <= width // 2:
        return False
    for row in data:
        live = np.flatnonzero(row)
        if (
            not live.size
            or live[0] > width // 2
            or live[-1] < row.size - 1 - width // 2
            or np.any(np.diff(live) > width)
        ):
            return True
    return False


def _cpu_power(execution, data, waves, decim, weights=None, bins=None):
    """Keep the reference FFT and taper reduction order for fits and thresholds."""
    from mne.time_frequency.tfr import _get_nfft
    from scipy.fft import fft, ifft

    n = data.shape[-1]
    length = _get_nfft([wave[0] for wave in waves], data, use_fft=True)
    # Use the original transform length, even for a single unstable row.
    if bins is not None:
        waves = [waves[i] for i in bins]
        if weights is not None:
            weights = weights[bins]
    x = fft(data, n=length, workers=execution.threads)
    tapers = waves[0].shape[0]
    result = np.zeros((1, len(x), len(waves), len(range(0, n, decim))))
    # Only the inverse transforms need one full complex row per channel and bin.
    work = len(x) * length * tapers
    batch = max(1, (1 << 22) // work)
    teams = 1
    if len(waves) > batch:
        # Parallelize the products as well as the transforms.
        # Bound aggregate inverse rows to 256 MiB or one complete filter.
        teams = min(execution.threads, max(1, (1 << 24) // work))
        if teams > 1:
            batch = min(2, (1 << 24) // (teams * work))
    workers = 1 if teams > 1 else execution.threads

    def transform(start):
        execution.check_cancel()
        kernels = waves[start : start + batch]
        padded = np.zeros((len(kernels), tapers, length), dtype=np.complex128)
        for j, wave in enumerate(kernels):
            padded[j, :, : wave.shape[-1]] = wave
        w = fft(padded, overwrite_x=True, workers=workers)
        data_tf = ifft(x[:, None, None] * w, overwrite_x=True, workers=workers)
        for j, wave in enumerate(kernels):
            left = (wave.shape[-1] - 1) // 2
            for taper in range(tapers):
                z = data_tf[:, j, taper, left : left + n : decim]
                if weights is not None:
                    z = weights[start + j, taper] * z
                result[0, :, start + j] += (z * z.conj()).real

    starts = range(0, len(waves), batch)
    if teams == 1:
        for start in starts:
            transform(start)
    else:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=teams) as pool:
            list(pool.map(transform, starts))
    if tapers > 1:
        # Sum along the original taper-major axis to match NumPy's
        # reduction order even when eight or more tapers are requested.
        weights_by_taper = np.ascontiguousarray(weights.T)
        result *= (2.0 / np.sum(weights_by_taper**2, axis=0))[:, None]
    return result


def power(execution, data, sfreq, freqs, cycles, decim, bandwidth=None):
    waves, weights = wave_bank(sfreq, freqs, cycles, bandwidth)
    width = max(w.shape[-1] for w in waves)
    if width > data.shape[-1]:
        return None
    if execution.plan == "periodic_aperiodic" or not gpu_requested():
        return _cpu_power(execution, data, waves, decim, weights)
    if not np.isfinite(data).all():
        return None
    if _silent_support(data, waves):
        if APPLE_SILICON:
            return _cpu_power(execution, data, waves, decim, weights)
        return None
    centers = np.arange(0, data.shape[-1], decim)
    result = _evaluate(execution, data, waves, centers, mode=_POWER, weights=weights)
    if result is None:
        return None
    values = result[0]
    # Near spectral nulls, roundoff can exceed the 1e-8 dB power
    # requirement. Preserve the original FFT and its exact padding.
    depth = (data.shape[-1] + width - 2).bit_length()
    amplitude_budget = 1e-8 * np.log(10.0) / 20.0
    noise_ratio = (depth * np.finfo(float).eps / amplitude_budget) ** 2
    uncertain = values.min(axis=2) <= noise_ratio * values.max(axis=(1, 2))[:, None]
    for ch in np.flatnonzero(uncertain.any(axis=1)):
        bins = np.flatnonzero(uncertain[ch])
        values[ch, bins] = _cpu_power(
            execution, data[ch : ch + 1], waves, decim, weights, bins=bins
        )[0, 0]
    return values[None]


def replay_pair_gc(epochs, indices, pad, order):
    """Use the original Granger estimator on independent epochs of one pair."""
    from mne_connectivity.spectral.epochs_multivariate import _GCEst

    class BatchedGC(_GCEst):
        def _iss_to_tf(self, A, C, K, z):
            # The same LU solve at independent frequencies and times.
            # Limit each complex system stack to 8 MiB or one frequency.
            events, dim, _ = A.shape
            signals = C.shape[1]
            eye = np.eye(dim)
            output = np.empty((len(z), events, signals, signals), dtype=np.complex128)
            batch = max(1, (1 << 19) // (events * dim * dim))
            for first in range(0, len(z), batch):
                pos = slice(first, first + batch)
                systems = z[pos, None, None, None] * eye - A
                output[pos] = np.eye(signals) + C @ np.linalg.solve(
                    systems, K[None, ...]
                )
            return output

    data = epochs.get_data(picks=np.arange(epochs.info["nchan"]))
    if pad:
        data = data[..., pad:-pad]
    weights = epochs.weights[..., None]
    events, channels, _, bins, _ = data.shape
    count = len(indices[0])
    rank = np.ones(count, dtype=int)
    estimator = BatchedGC(channels, count, bins, events, order, n_jobs=1)
    # The estimator's time axis holds independent rank-one pair models.
    # Match the original weighted products and taper-then-time order.
    norm = (weights * weights.conj()).real.sum(axis=0)
    for x in range(channels):
        for y in range(channels):
            csd = (weights * data[:, x] * (weights * data[:, y]).conj()).sum(axis=1)
            mean = (csd * 2 / norm).mean(axis=-1)
            estimator.accumulate(x * channels + y, mean.T)
    estimator.compute_con(tuple(np.ma.asarray(i) for i in indices), (rank, rank))
    return estimator.con_scores.transpose(2, 0, 1)


def _notched_gc(execution, entries, freqs, clean, method, order, recheck):
    """Reconstruct clean-bin spectra with the same host HPD and VAR model."""
    from ..connectivity.gc_csd import reconstruct_csd_hpd, state_space_gc_from_csd

    rows = entries.reshape(-1, entries.shape[2], 4)
    scores = np.empty((len(rows), len(freqs), 2))
    # Bound each 2x2 complex128 matrix stack to 8 MiB, or one full spectrum.
    batch = max(1, (1 << 17) // len(freqs))
    for first in range(0, len(rows), batch):
        execution.check_cancel()
        part = slice(first, first + batch)
        block = rows[part]
        # The matrix log amplifies errors by the inverse small eigenvalue.
        # Use det / trace² as a lower bound for the reciprocal condition.
        x, y, re, im = np.moveaxis(block, -1, 0)
        determinant = x * y - re**2 - im**2
        unstable = np.any(
            determinant <= (np.finfo(float).eps / 1e-10) * (x + y) ** 2, axis=1
        )
        if np.any(unstable):
            recheck[(first + np.flatnonzero(unstable)) // entries.shape[1]] = True
            block = block[~unstable]
            if not len(block):
                continue
        csd = np.empty((*block.shape[:2], 2, 2), dtype=np.complex128)
        csd[..., 0, 0] = block[..., 0]
        csd[..., 1, 1] = block[..., 1]
        csd[..., 0, 1] = block[..., 2] + 1j * block[..., 3]
        csd[..., 1, 0] = csd[..., 0, 1].conj()
        uniform = reconstruct_csd_hpd(csd, freqs, clean, method=method)
        forward, backward = state_space_gc_from_csd(uniform, n_lags=order)
        scores[part][~unstable, :, 0] = forward
        scores[part][~unstable, :, 1] = backward
    return scores.reshape(*entries.shape[:2], len(freqs), 2)


def connectivity(
    execution: Execution,
    data: np.ndarray,
    sfreq: float,
    freqs: np.ndarray,
    cycles: np.ndarray,
    centers: np.ndarray,
    radius: int,
    seeds: np.ndarray,
    targets: np.ndarray,
    methods: Sequence[str],
    order: int,
    reverse: bool,
    bandwidth: float | None = None,
    clean_mask: np.ndarray | None = None,
    notch_method: str = "linear",
):
    """Compute only the supported centers. Retain the original pair order."""
    if not np.isfinite(data).all():
        return None
    if list(methods) != ["gc"] and not set(methods) <= {
        "cohy",
        "plv",
        "ciplv",
        "pli",
        "wpli",
    }:
        return None
    missing = clean_mask is not None and not clean_mask.all()
    waves, weights = wave_bank(
        sfreq,
        freqs[clean_mask] if missing else freqs,
        cycles[clean_mask] if missing else cycles,
        bandwidth,
        power=False,
    )
    if _silent_support(data, waves):
        return None
    directed = methods[0] == "gc"
    pairs = np.column_stack((seeds.ravel(), targets.ravel())).astype(np.int32)
    if directed:
        backwards = pairs[:, 0] > pairs[:, 1]
        pairs, restore = np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True)
        mode = _CSD if missing else _GC
    else:
        mode = _COHERENCY if list(methods) == ["cohy"] else _PHASE
    batch = _evaluate(
        execution,
        data,
        waves,
        centers,
        mode=mode,
        weights=weights,
        pairs=np.ascontiguousarray(pairs),
        radius=radius,
        order=order,
        reverse=reverse,
    )
    if batch is None:
        return None
    values, recheck = batch
    if directed:
        if missing:
            values = _notched_gc(
                execution, values, freqs, clean_mask, notch_method, order, recheck
            )
        else:
            recheck = recheck[:, restore]
        result = np.empty((len(centers), len(restore), len(freqs)))
        for j, idx in enumerate(restore):
            result[:, j] = values[:, idx, :, int(backwards[j])]
        return {"gc": result}, recheck
    derived = {}
    if "cohy" in methods:
        derived["cohy"] = values[..., 0] + 1j * values[..., 1]
    for k, name in enumerate(("plv", "ciplv", "pli", "wpli"), start=2):
        if name in methods:
            derived[name] = values[..., k]
    return derived, recheck
