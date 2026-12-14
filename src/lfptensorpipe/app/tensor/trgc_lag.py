"""Convert persisted TRGC model orders on the effective CSD frequency grid."""

from __future__ import annotations

from typing import Any

import numpy as np

from lfptensorpipe.app.path_resolver import RecordContext
from lfptensorpipe.lfp.connectivity.lag import gc_lag_step_ms

from .frequency import (
    _build_frequency_grid,
    _compute_notch_intervals,
    _expand_notch_radii,
    _load_finish_nyquist_hz,
)


def legacy_gc_order(value: Any) -> int:
    """Read one positive integer from the legacy configuration field."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("gc_n_lags must be a positive integer.")
    try:
        order = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("gc_n_lags must be a positive integer.") from exc
    if not np.isfinite(order) or not order.is_integer() or order < 1:
        raise ValueError("gc_n_lags must be a positive integer.")
    return int(order)


def migrate_trgc_lag_params(
    params: dict[str, Any],
    *,
    context: RecordContext | None = None,
    nyquist_freq: float | None = None,
    frequency_defaults: dict[str, Any] | None = None,
    frequencies_hz: np.ndarray | None = None,
) -> None:
    """Replace a legacy order in a configuration copy and retain its provenance."""
    if "gc_n_lags" not in params:
        return
    if "gc_lag_ms" in params:
        params.pop("gc_n_lags")
        return

    order = legacy_gc_order(params["gc_n_lags"])
    grid = frequencies_hz
    if grid is None:
        frequencies = (frequency_defaults or {}) | params
        low = float(frequencies["low_freq_hz"])
        high = float(frequencies["high_freq_hz"])
        step = float(frequencies["freq_step_hz"])
        if nyquist_freq is None and context is not None:
            nyquist_freq = _load_finish_nyquist_hz(context)
        if nyquist_freq is not None:
            high = min(high, nyquist_freq)
        grid = _build_frequency_grid(low, high, step)
    if order >= 2 * (grid.size - 1):
        raise ValueError("gc_n_lags is too high for the complete TRGC frequency grid.")
    lag_ms = order * gc_lag_step_ms(grid)
    params.update(
        gc_lag_ms=lag_ms,
        gc_lag_conversion={
            "gc_n_lags": order,
            "frequency_range_hz": [float(grid[0]), float(grid[-1])],
            "frequency_step_hz": float(grid[1] - grid[0]),
            "gc_lag_ms": lag_ms,
        },
    )
    params.pop("gc_n_lags")


def trgc_grid_lag_params(params: dict[str, Any]) -> dict[str, Any]:
    """Select the lag input consumed by the GC grid."""
    lag_ms = params.get("gc_lag_ms")
    if lag_ms is not None:
        return {"gc_lag_ms": float(lag_ms)}
    return {"gc_n_lags": int(params["gc_n_lags"])}


def trgc_lag_receipt(params: dict[str, Any]) -> dict[str, Any]:
    """Record the requested lag together with any legacy conversion."""
    receipt = trgc_grid_lag_params(params)
    if params.get("gc_lag_conversion") is not None:
        receipt["gc_lag_conversion"] = params["gc_lag_conversion"]
    return receipt


def gc_group_key(
    output_indices: Any, call_indices: Any, order: int
) -> tuple[int, int, int, int, int]:
    """Summarize the two contiguous frequency spans and realized order."""
    return (
        int(output_indices[0]),
        int(output_indices[-1]),
        int(call_indices[0]),
        int(call_indices[-1]),
        int(order),
    )


def gc_lag_plan_signature(
    groups: list[dict[str, Any]],
) -> tuple[tuple[int, int, int, int, int], ...] | None:
    """Read the realized GC plan from its group metadata when recorded."""
    if not groups or "call_frequency_range_indices" not in groups[0]:
        return None
    return tuple(
        gc_group_key(
            group["output_frequency_indices"],
            group["call_frequency_range_indices"],
            group["gc_n_lags"],
        )
        for group in groups
    )


def plan_trgc_lag_groups(
    frequencies: np.ndarray,
    *,
    sfreq: float,
    params: dict[str, Any],
    notch_intervals: list[tuple[float, float]],
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Describe the realized group plans from canonical Build Tensor settings."""
    from lfptensorpipe.lfp.connectivity.grid import gc_frequency_group_plan

    return gc_frequency_group_plan(
        frequencies,
        sfreq=sfreq,
        spectral_mode=params["method"],
        time_resolution_s=params["time_resolution_s"],
        min_cycles=params.get("min_cycles", 3.0),
        max_cycles=params.get("max_cycles"),
        mt_time_bandwidth_product=params.get("mt_time_bandwidth_product", 4.0),
        mt_min_cycles=params.get("mt_min_cycles", 3.0),
        mt_max_cycles=params.get("mt_max_cycles"),
        group_by_samples=params.get("group_by_samples", False),
        round_ms=params.get("round_ms", 50.0),
        notch_intervals=notch_intervals,
        **trgc_grid_lag_params(params),
    )


def preview_trgc_lag_range(
    context: RecordContext, params: dict[str, Any]
) -> tuple[float, float] | None:
    """Preview the smallest and largest effective lags on this recording."""
    nyquist = _load_finish_nyquist_hz(context)
    if nyquist is None:
        return None
    frequencies, groups = resolved_trgc_lag_groups(params, sfreq=2.0 * nyquist)
    effective = [
        order * gc_lag_step_ms(frequencies[fitted]) for _, fitted, order in groups
    ]
    return min(effective), max(effective)


def resolved_trgc_lag_groups(params: dict[str, Any], *, sfreq: float):
    """Resolve the requested windows and model orders on the record's fitting grid."""
    low = params["low_freq_hz"]
    high = min(params["high_freq_hz"], sfreq / 2)
    frequencies = _build_frequency_grid(low, high, params["freq_step_hz"])
    notches = tuple(params.get("notches", ()))
    intervals = _compute_notch_intervals(
        low_freq=low,
        high_freq=high,
        notches=notches,
        notch_radii=_expand_notch_radii(params.get("notch_radii", 2.0), len(notches)),
    )
    return frequencies, plan_trgc_lag_groups(
        frequencies, sfreq=sfreq, params=params, notch_intervals=intervals
    )
