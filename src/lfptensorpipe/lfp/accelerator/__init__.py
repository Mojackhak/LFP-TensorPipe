"""Opt-in native Windows acceleration for Build Tensor."""

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
import os

CUDA_ENV = "LFPTENSORPIPE_USE_CUDA"


@dataclass
class Execution:
    """One numerical plan inside the Build Tensor slot budget."""

    plan: str
    threads: int
    check_cancel: Callable[[], None]
    timing_ms: dict[str, float] = field(default_factory=dict)
    qc_threshold: float | None = None


current: ContextVar[Execution | None] = ContextVar("tensor_execution", default=None)


def requested() -> bool:
    """Read the execution choice without loading a device library."""
    return os.environ.get(CUDA_ENV) == "1"
