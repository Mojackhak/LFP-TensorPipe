"""Typed entry points for native fitting and spectral kernels."""

import ctypes as ct
import os
from pathlib import Path
import sys

from numpy.ctypeslib import ndpointer


real = ndpointer("float64", flags="C_CONTIGUOUS")
indices = ndpointer("int32", flags="C_CONTIGUOUS")

if sys.platform == "darwin":
    try:
        lib = ct.CDLL(str(Path(__file__).with_name("tensor_cpu.dylib")))
    except OSError as exc:
        raise RuntimeError(
            "Native Apple Silicon execution requires tensor_cpu.dylib. "
            "Run sh src/lfptensorpipe/lfp/accelerator/build_macos.sh with lfptp active. "
            f"Loader error: {exc}"
        ) from exc
    fit_spectra = lib.fit_spectra
    apple_connectivity = lib.apple_connectivity
    apple_connectivity.argtypes = [
        real,
        ndpointer("complex128", flags="C_CONTIGUOUS"),
        indices,
        indices,
        *([ct.c_int] * 12),
        real,
        indices,
        ct.c_char_p,
    ]
    apple_connectivity.restype = ct.c_int
    apple_sos = lib.apple_sos
    apple_sos.argtypes = [
        real,
        ct.c_int,
        ct.c_int,
        real,
        ct.c_int,
        real,
        ct.c_int,
        real,
    ]
    apple_sos.restype = ct.c_int
    apple_model = lib.apple_model
    apple_model.argtypes = [real, *([ct.c_int] * 4), real, indices, ct.c_char_p]
    apple_model.restype = ct.c_int
elif os.name == "nt":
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
else:
    raise RuntimeError(
        "The optional CUDA backend requires native Windows. "
        "Unset LFPTENSORPIPE_USE_CUDA to use the CPU."
    )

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
