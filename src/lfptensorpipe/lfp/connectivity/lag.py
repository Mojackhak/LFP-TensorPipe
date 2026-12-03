"""Model-lag conversions for uniformly spaced GC fitting spectra."""

from __future__ import annotations

from math import floor, isfinite

import numpy as np

DEFAULT_GC_LAG_MS = 100.0


def gc_lag_step_ms(frequencies_hz: np.ndarray) -> float:
    """Return the lag spacing of a mirrored, uniformly spaced CSD grid."""
    if frequencies_hz.size < 2:
        raise ValueError("GC model lag requires at least two frequencies.")
    span_hz = float(frequencies_hz[-1] - frequencies_hz[0])
    if not isfinite(span_hz) or span_hz <= 0.0:
        raise ValueError("GC model lag requires a positive frequency span.")
    return 500.0 / span_hz


def gc_order_for_lag(lag_ms: float, frequencies_hz: np.ndarray) -> int:
    """Round a model lag to the closest integer order, breaking ties upward."""
    steps = lag_ms / gc_lag_step_ms(frequencies_hz)
    if not isfinite(steps):
        raise ValueError("gc_lag_ms exceeds the available GC model lag range.")
    return floor(steps + 0.5)
