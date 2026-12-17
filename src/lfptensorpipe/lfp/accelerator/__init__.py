"""Build Tensor scheduling and worker-local device selection."""

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
import os
from pathlib import Path
import sys

CUDA_ENV = "LFPTENSORPIPE_USE_CUDA"
APPLE_SILICON = sys.platform == "darwin" and os.uname().machine == "arm64"
LINUX_X86_64 = sys.platform == "linux" and os.uname().machine == "x86_64"
GPU_ENV = "LFPTENSORPIPE_USE_METAL" if APPLE_SILICON else CUDA_ENV
METAL_WINDOW_THREADS = 4


@dataclass
class Execution:
    """One numerical plan inside the Build Tensor slot budget."""

    plan: str
    threads: int
    check_cancel: Callable[[], None]
    timing_ms: dict[str, float] = field(default_factory=dict)
    qc_threshold: float | None = None
    device_commands: list[dict[str, float | str]] = field(default_factory=list)


current: ContextVar[Execution | None] = ContextVar("tensor_execution", default=None)


def gpu_requested() -> bool:
    """Read the execution choice without loading a device library."""
    return os.environ.get(GPU_ENV) == "1"


def supports_temporal_median(kernel: int | None, cells: int) -> bool:
    """Measured crossover per channel for SpecParam's odd time window."""
    return kernel is not None and 13 <= kernel <= 31 and cells >= 1 << 19


def supports_peak_fit(bins: int, windows: int, max_peaks: float) -> bool:
    """Only large CUDA batches amortize the bounded peak solver's startup."""
    return (
        not APPLE_SILICON and 32 <= bins <= 160 and windows >= 1024 and max_peaks >= 3
    )


def native_cpu() -> bool:
    """A native CPU installation can run plans with the GPU turned off."""
    if sys.platform == "win32":
        return Path(__file__).with_name("tensor_cpu.dll").is_file()
    if LINUX_X86_64:
        return Path(__file__).with_name("tensor_cpu.so").is_file()
    return APPLE_SILICON and Path(__file__).with_name("tensor_cpu.dylib").is_file()


GPU_SUPPORTED = (
    APPLE_SILICON
    or sys.platform == "win32"
    or (
        LINUX_X86_64
        and native_cpu()
        and Path(__file__).with_name("tensor_cuda.so").is_file()
    )
)


def requested() -> bool:
    """Select the shared native scheduler independently of the GPU switch."""
    return gpu_requested() or native_cpu()


def plan_threads(keys, slots: int, *, gpu: bool) -> dict[str, int]:
    """Initial allocation shared by the scheduler and its read-only preview."""
    counts = dict.fromkeys(keys, 1)
    spare = max(0, slots - len(counts))
    if len(counts) == 1:
        return dict.fromkeys(counts, slots)
    if "burst" in counts:
        shared = "periodic_aperiodic" in counts or "connectivity" in counts
        extra = min(spare, 1) if shared else spare
        counts["burst"] += extra
        spare -= extra
    if "connectivity" in counts:
        extra = spare
        if "periodic_aperiodic" in counts:
            extra = 0 if gpu else min(spare, 1 if APPLE_SILICON else 3)
        counts["connectivity"] += extra
        spare -= extra
    if "periodic_aperiodic" in counts:
        counts["periodic_aperiodic"] += spare
    return counts
