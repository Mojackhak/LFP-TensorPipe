"""Support-aware FP64 batches for Morlet and periodic DPSS estimators."""

from __future__ import annotations

import ctypes as ct
from collections.abc import Sequence

import numpy as np
from mne.time_frequency import morlet

from . import Execution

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
    from .native import spectral_batch

    width = max(w.shape[-1] for w in waves)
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
    limit = max(65536, 1 << (2 * extra).bit_length())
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
        # The C ABI uses int32 indexing. Bound the workspace for inverse
        # transforms and the number of warp jobs per launch.
        count = min(
            (1 << 26) // (channels * length * tapers),
            (1 << 24) // (len(pairs) * len(offsets)),
        )
        if count < 1 or (mode == _GC and count < len(waves)):
            return None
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
            if spectral_batch(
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
            ):
                raise RuntimeError(
                    f"CUDA spectral computation failed: {error.value.decode()}"
                )
            execution.check_cancel()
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
    batch = max(1, (1 << 22) // (len(x) * length * tapers))
    for start in range(0, len(waves), batch):
        execution.check_cancel()
        kernels = waves[start : start + batch]
        padded = np.zeros((len(kernels), tapers, length), dtype=np.complex128)
        for j, wave in enumerate(kernels):
            padded[j, :, : wave.shape[-1]] = wave
        w = fft(padded, overwrite_x=True, workers=execution.threads)
        data_tf = ifft(
            x[:, None, None] * w, overwrite_x=True, workers=execution.threads
        )
        for j, wave in enumerate(kernels):
            left = (wave.shape[-1] - 1) // 2
            for taper in range(tapers):
                z = data_tf[:, j, taper, left : left + n : decim]
                if weights is not None:
                    z = weights[start + j, taper] * z
                result[0, :, start + j] += (z * z.conj()).real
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
    if execution.plan == "periodic_aperiodic":
        return _cpu_power(execution, data, waves, decim, weights)
    if not np.isfinite(data).all() or _silent_support(data, waves):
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


def _notched_gc(execution, entries, freqs, clean, method, order, recheck):
    """Reconstruct clean-bin CUDA spectra with the same host HPD and VAR model."""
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
