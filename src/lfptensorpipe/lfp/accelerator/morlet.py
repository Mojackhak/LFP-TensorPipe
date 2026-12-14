"""Support-aware batches for the production Morlet estimators."""

from __future__ import annotations

import ctypes as ct
from collections.abc import Sequence

import numpy as np
from mne.time_frequency import morlet

from . import Execution

_POWER, _COHERENCY, _PHASE, _GC = range(4)
_TIMES = ("upload", "convolution", "reduction", "download")


def _tiles(data, centers, radius, width):
    # Both sides of a center need the full averaging and wavelet radii.
    # Include another width - 1 zeros for linear convolution.
    extra = 2 * (radius + width - 1)
    limit = max(65536, 1 << (2 * extra).bit_length())
    first = 0
    while first < centers.size:
        stop = np.searchsorted(centers, centers[first] + limit - extra)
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
    pairs: np.ndarray | None = None,
    radius: int = 0,
    order: int = 0,
    reverse: bool = False,
):
    from .native import morlet_batch

    width = max(w.size for w in waves)
    kernels = np.zeros((len(waves), width), dtype=np.complex128)
    for k, wave in enumerate(waves):
        left = (width - wave.size) // 2
        kernels[k, left : left + wave.size] = wave
    if pairs is None:
        pairs = np.zeros((1, 2), dtype=np.int32)
    channels = data.shape[0]
    features = 6 if mode == _PHASE else 2
    shape = (
        (channels, len(waves), centers.size)
        if mode == _POWER
        else (centers.size, len(pairs), len(waves), features)
    )
    values = np.empty(shape)
    recheck = np.zeros(centers.size, dtype=bool)
    elapsed = np.empty(4, dtype=np.float32)
    error = ct.create_string_buffer(512)
    for take, signal, local in _tiles(data, centers, radius, width):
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
            (1 << 26) // (channels * length), (1 << 24) // (len(pairs) * len(offsets))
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
            flags = np.empty(len(offsets), dtype=np.int32)
            if morlet_batch(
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
                output,
                flags,
                elapsed,
                error,
            ):
                raise RuntimeError(
                    f"CUDA Morlet computation failed: {error.value.decode()}"
                )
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
    width = min(w.size for w in waves)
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


def _cpu_power(execution, data, waves, decim, bins=None):
    """Reuse MNE wavelets across channels with the same CPU FFT and alignment."""
    from mne.time_frequency.tfr import _get_nfft
    from scipy.fft import fft, ifft

    n = data.shape[-1]
    length = _get_nfft(waves, data, use_fft=True)
    # Use the original transform length, even for a single unstable row.
    if bins is not None:
        waves = [waves[i] for i in bins]
    x = fft(data, n=length, workers=execution.threads)
    result = np.empty((1, len(x), len(waves), len(range(0, n, decim))))
    # Only the inverse transforms need one full complex row per channel and bin.
    batch = max(1, (1 << 22) // (len(x) * length))
    for start in range(0, len(waves), batch):
        execution.check_cancel()
        kernels = waves[start : start + batch]
        padded = np.zeros((len(kernels), length), dtype=np.complex128)
        for j, wave in enumerate(kernels):
            padded[j, : wave.size] = wave
        w = fft(padded, overwrite_x=True, workers=execution.threads)
        data_tf = ifft(x[:, None] * w, overwrite_x=True, workers=execution.threads)
        for j, wave in enumerate(kernels):
            left = (wave.size - 1) // 2
            z = data_tf[:, j, left : left + n : decim]
            result[0, :, start + j] = (z * z.conj()).real
    return result


def power(execution, data, sfreq, freqs, cycles, decim):
    waves = morlet(sfreq, freqs, n_cycles=cycles, zero_mean=True)
    if any(w.size > data.shape[-1] for w in waves):
        return None
    if execution.plan == "periodic_aperiodic":
        return _cpu_power(execution, data, waves, decim)
    if not np.isfinite(data).all() or _silent_support(data, waves):
        return None
    centers = np.arange(0, data.shape[-1], decim)
    result = _evaluate(execution, data, waves, centers, mode=_POWER)
    if result is None:
        return None
    values = result[0]
    # Near spectral nulls, roundoff can exceed the 1e-8 dB power
    # requirement. Preserve the original FFT and its exact padding.
    depth = (data.shape[-1] + max(w.size for w in waves) - 2).bit_length()
    amplitude_budget = 1e-8 * np.log(10.0) / 20.0
    noise_ratio = (depth * np.finfo(float).eps / amplitude_budget) ** 2
    uncertain = values.min(axis=2) <= noise_ratio * values.max(axis=(1, 2))[:, None]
    for ch in np.flatnonzero(uncertain.any(axis=1)):
        bins = np.flatnonzero(uncertain[ch])
        values[ch, bins] = _cpu_power(
            execution, data[ch : ch + 1], waves, decim, bins=bins
        )[0, 0]
    return values[None]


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
    waves = morlet(sfreq, freqs, n_cycles=cycles, zero_mean=False)
    if _silent_support(data, waves):
        return None
    directed = methods[0] == "gc"
    pairs = np.column_stack((seeds.ravel(), targets.ravel())).astype(np.int32)
    if directed:
        backwards = pairs[:, 0] > pairs[:, 1]
        pairs, restore = np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True)
        mode = _GC
    else:
        mode = _COHERENCY if list(methods) == ["cohy"] else _PHASE
    batch = _evaluate(
        execution,
        data,
        waves,
        centers,
        mode=mode,
        pairs=np.ascontiguousarray(pairs),
        radius=radius,
        order=order,
        reverse=reverse,
    )
    if batch is None:
        return None
    values, recheck = batch
    if directed:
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
