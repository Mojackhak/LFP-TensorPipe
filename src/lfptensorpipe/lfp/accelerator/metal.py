"""Metal sampled power and shared window statistics. Loaded only by a selected Apple GPU worker."""

import ctypes as ct
from pathlib import Path

import numpy as np
from numpy.ctypeslib import ndpointer

try:
    _lib = ct.CDLL(str(Path(__file__).with_name("tensor_metal.dylib")))
    _sample = _lib.sampled_power
    _windows = _lib.window_spectra
    prepare_power = _lib.prepare_power
except (OSError, AttributeError) as exc:
    raise RuntimeError(
        "Metal acceleration requires the native macOS build. "
        "Run sh src/lfptensorpipe/lfp/accelerator/build_macos.sh with lfptp active or uncheck GPU. "
        f"Loader error: {exc}"
    ) from exc

_real = ndpointer("float64", flags="C_CONTIGUOUS")
_complex = ndpointer("complex128", flags="C_CONTIGUOUS")
_indices = ndpointer("int32", flags="C_CONTIGUOUS")
prepare_power.argtypes = []
prepare_power.restype = None
_sample.argtypes = [
    _real,
    _complex,
    _indices,
    *([ct.c_uint] * 6),
    _real,
    _real,
    ct.c_char_p,
]
_sample.restype = ct.c_int
_windows.argtypes = [
    _real,
    _complex,
    _indices,
    _indices,
    *([ct.c_uint] * 10),
    _real,
    _indices,
    _real,
    ct.c_char_p,
]
_windows.restype = ct.c_int


def sampled_power(execution, x, bank, centers, out):
    stats = np.empty(9)
    error = ct.create_string_buffer(512)
    if _sample(
        x, bank, centers, *x.shape, *bank.shape, len(centers), out, stats, error
    ):
        raise RuntimeError(f"Metal power failed: {error.value.decode()}")
    _record(execution, "convolution", stats[:7])
    execution.device_commands[-1].update(
        corrected_samples=int(stats[7]), recovery_ms=float(stats[8])
    )


def window_spectra(execution, x, bank, centers, pairs, length, radius, mode, out):
    """Return indices requiring the original host precision on this tile."""
    stats = np.empty(7)
    weak = np.empty(len(bank), dtype=np.int32)
    error = ct.create_string_buffer(512)
    if _windows(
        x,
        bank,
        centers,
        pairs,
        *x.shape,
        *bank.shape,
        length,
        len(centers),
        len(pairs),
        radius,
        mode,
        out,
        weak,
        stats,
        error,
    ):
        raise RuntimeError(f"Metal connectivity failed: {error.value.decode()}")
    indices = np.flatnonzero(weak)
    _record(execution, "spectra", stats, len(indices))
    return indices


def _record(execution, stage, stats, recomputed=0):
    setup, upload, start, end, download, lanes, allocated = stats
    timing = execution.timing_ms
    for key, elapsed in (
        ("setup", setup),
        ("upload", upload),
        (stage, 1000 * (end - start)),
        ("download", download),
    ):
        timing[key] = timing.get(key, 0.0) + float(elapsed)
    execution.device_commands.append(
        dict(
            stage=stage,
            start_s=float(start),
            end_s=float(end),
            bytes=int(allocated),
            lanes=int(lanes),
            host_filters=recomputed,
        )
    )
