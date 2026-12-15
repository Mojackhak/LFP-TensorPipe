"""Typed entry points for the optional Windows x64 accelerator."""

import ctypes as ct
import os
from pathlib import Path

from numpy.ctypeslib import ndpointer


if os.name != "nt":
    raise RuntimeError(
        "The optional CUDA backend requires native Windows. "
        "Unset LFPTENSORPIPE_USE_CUDA to use the CPU."
    )

try:
    with os.add_dll_directory(str(Path(os.environ["CUDA_PATH"]) / "bin")):
        lib = ct.CDLL(str(Path(__file__).with_name("tensor_cuda.dll")))
    spectral_batch = lib.spectral_blocks
    fit_spectra = lib.fit_spectra
except (KeyError, OSError, AttributeError) as exc:
    raise RuntimeError(
        "CUDA acceleration requires CUDA_PATH and tensor_cuda.dll. "
        "Run lfp/accelerator/build.cmd in an x64 MSVC shell with lfptp activated "
        "or uncheck GPU (CLI: unset LFPTENSORPIPE_USE_CUDA) to use the CPU. "
        f"Loader error: {exc}"
    ) from exc

real = ndpointer("float64", flags="C_CONTIGUOUS")
indices = ndpointer("int32", flags="C_CONTIGUOUS")
spectral_batch.argtypes = [
    real,
    ndpointer("complex128", flags="C_CONTIGUOUS"),
    indices,
    indices,
    *([ct.c_int] * 11),
    real,
    indices,
    ndpointer("float32", flags="C_CONTIGUOUS"),
    ct.c_char_p,
]
spectral_batch.restype = ct.c_int

fit_spectra.argtypes = [
    real,
    real,
    *([ct.c_int] * 6),
    real,
    real,
    real,
    indices,
    real,
    real,
    ct.c_char_p,
]
fit_spectra.restype = ct.c_int
