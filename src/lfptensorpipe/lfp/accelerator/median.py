"""Exact device selection of the median inside SpecParam time smoothing."""

import ctypes as ct

import numpy as np
from numpy.ctypeslib import ndpointer

from ...utils.transforms import apply_inverse_transform_array, apply_transform_array
from . import APPLE_SILICON

if APPLE_SILICON:
    from .metal import _lib as lib, _record
else:
    from .cuda import lib

_real = ndpointer("float64", flags="C_CONTIGUOUS")
_prepare = lib.prepare_median
_prepare.argtypes = [ct.c_char_p]
_prepare.restype = ct.c_int
_median = lib.temporal_median
_median.argtypes = [_real, ct.c_uint, ct.c_uint, ct.c_uint, _real, _real, ct.c_char_p]
_median.restype = ct.c_int


def prepare():
    """Initialize only the selected time filter while the CPU computes power."""
    error = ct.create_string_buffer(512)
    if _prepare(error):
        raise RuntimeError(f"GPU median setup failed: {error.value.decode()}")


def smooth(execution, data, kernel):
    """Retain the CPU dB transforms and the omit rule for incomplete windows."""
    execution.check_cancel()
    x = apply_transform_array(data, mode="dB")
    if not np.isfinite(x).all():
        from ..smooth.smooth import smooth_axis

        result = smooth_axis(x, kernel_size=kernel, method="median", axis=-1)
    else:
        x = np.ascontiguousarray(x)
        result = np.empty_like(x)
        times = x.shape[-1]
        stats = np.empty(7)
        error = ct.create_string_buffer(512)
        if _median(x, x.size // times, times, kernel, result, stats, error):
            raise RuntimeError(f"GPU temporal median failed: {error.value.decode()}")
        if APPLE_SILICON:
            _record(execution, "temporal_median", stats)
        else:
            for key, elapsed in zip(
                ("upload", "temporal_median", "download"), stats[:3]
            ):
                timing = execution.timing_ms
                timing[key] = timing.get(key, 0.0) + float(elapsed)
    execution.check_cancel()
    return apply_inverse_transform_array(result, mode="dB")
