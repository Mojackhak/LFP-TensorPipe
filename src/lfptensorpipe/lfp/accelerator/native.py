"""Typed entry points for native CPU kernels."""

import ctypes as ct
import os
from pathlib import Path
import sys

from numpy.ctypeslib import ndpointer

from . import LINUX_X86_64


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
    cpu_connectivity = lib.apple_connectivity
    cpu_sos = lib.apple_sos
    apple_model = lib.apple_model
    apple_model.argtypes = [real, *([ct.c_int] * 4), real, indices, ct.c_char_p]
    apple_model.restype = ct.c_int
elif os.name == "nt" or LINUX_X86_64:
    filename = "tensor_cpu.so" if LINUX_X86_64 else "tensor_cpu.dll"
    try:
        lib = ct.CDLL(str(Path(__file__).with_name(filename)))
    except OSError as exc:
        if LINUX_X86_64:
            raise RuntimeError(
                "Native Linux execution requires tensor_cpu.so. "
                "Run sh src/lfptensorpipe/lfp/accelerator/build_linux.sh cpu with lfptp active. "
                f"Loader error: {exc}"
            ) from exc
        raise RuntimeError(
            "Native Windows execution requires tensor_cpu.dll. "
            "Run lfp/accelerator/build.cmd cpu in an x64 MSVC shell with lfptp active. "
            f"Loader error: {exc}"
        ) from exc
    fit_spectra = lib.fit_spectra
    cpu_connectivity = lib.cpu_connectivity
    cpu_sos = lib.cpu_sos
else:
    raise RuntimeError(
        "The optional CUDA backend requires Windows or x86-64 Linux. "
        "Unset LFPTENSORPIPE_USE_CUDA to use the CPU."
    )

cpu_connectivity.argtypes = [
    real,
    ndpointer("complex128", flags="C_CONTIGUOUS"),
    indices,
    indices,
    *([ct.c_int] * 12),
    real,
    indices,
    ct.c_char_p,
]
cpu_connectivity.restype = ct.c_int
cpu_sos.argtypes = [
    real,
    ct.c_int,
    ct.c_int,
    real,
    ct.c_int,
    real,
    ct.c_int,
    real,
]
cpu_sos.restype = ct.c_int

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
