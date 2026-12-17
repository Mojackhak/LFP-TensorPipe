"""Load cuFFT and the spectral kernels only for CUDA plans."""

import ctypes as ct
import os
from pathlib import Path

from numpy.ctypeslib import ndpointer

from . import LINUX_X86_64


real = ndpointer("float64", flags="C_CONTIGUOUS")
indices = ndpointer("int32", flags="C_CONTIGUOUS")

try:
    if LINUX_X86_64:
        lib = ct.CDLL(str(Path(__file__).with_name("tensor_cuda.so")))
    elif os.name == "nt":
        with os.add_dll_directory(str(Path(os.environ["CUDA_PATH"]) / "bin")):
            lib = ct.CDLL(str(Path(__file__).with_name("tensor_cuda.dll")))
    else:
        raise RuntimeError(
            "CUDA acceleration requires Windows or x86-64 Linux. "
            "Unset LFPTENSORPIPE_USE_CUDA to use the CPU."
        )
    spectral_batch = lib.spectral_blocks
except (KeyError, OSError, AttributeError) as exc:
    if LINUX_X86_64:
        raise RuntimeError(
            "CUDA acceleration requires tensor_cuda.so and the CUDA runtime. "
            "Run sh src/lfptensorpipe/lfp/accelerator/build_linux.sh with lfptp active "
            "or uncheck GPU (CLI: unset LFPTENSORPIPE_USE_CUDA) to use the CPU. "
            f"Loader error: {exc}"
        ) from exc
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
