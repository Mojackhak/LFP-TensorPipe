"""Compute time-frequency connectivity aligned to a TFR time grid.

This module provides :func:`grid`, which computes a time-resolved connectivity
tensor (pairs x freqs x times) such that the **time centers** match the decimated
time grid produced by :func:`lfp.tfr.grid.grid`.

Design notes
------------
- By default this implementation uses **frequency-dependent windowing** (formerly
  called "per_freq"): each frequency (or frequency group) is computed using a
  time window that safely contains either Morlet wavelet support
  (`spectral_mode='cwt_morlet'`) or the multitaper window
  (`spectral_mode='multitaper'`).
- ``shared_window=True`` uses the longest central averaging interval and
  kernel padding across the requested frequencies, while retaining each
  frequency's own spectral kernel. PSI uses one such call per original band.
- Morlet cycle limits and the Multitaper minimum-cycle rule can impose longer
  low-frequency windows. The resulting lower temporal resolution is the
  intended trade-off for stable low-frequency estimates.
- Every input epoch contains the retained central analysis interval plus one
  half-kernel support margin on each side. The same margin is passed to
  MNE-Connectivity as ``padding`` so edge-contaminated coefficients are
  discarded before connectivity is aggregated.
- For multivariate Granger causality (GC), MNE-Connectivity requires a minimum
  number of frequency bins per call relative to `gc_n_lags`. If dynamic windows
  cause each low-frequency bin to become its own window-group, the GC estimator
  can fail with "frequency resolution (0)". We prevent this by **padding the
  frequency list per window-group** with neighboring bins (and then keeping only
  the original bins in the output).

All code comments and docstrings are in English (per project rules).
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, List, Sequence, Tuple
import warnings

import numpy as np
from joblib import Parallel, delayed

import mne

from ..accelerator import current
from ..common.timefreq import (
    channel_names_after_picks,
    decimated_times_from_raw,
    morlet_n_cycles_from_time_fwhm,
    multitaper_fixed_p_parameters,
)
from ..runtime.tensor_helpers import build_annotation_skip_time_mask
from . import CONNECTIVITY_PADDING_MODE
from .gc_csd import (
    TRGC_NOTCH_HANDLING,
    compute_pairwise_gc_time_from_epochs,
)
from .lag import gc_lag_step_ms, gc_order_for_lag
from .selection import resolve_pairs


def _validate_freqs(freqs: np.ndarray) -> np.ndarray:
    freqs = np.asarray(freqs, dtype=float)
    if freqs.ndim != 1 or freqs.size < 1:
        raise ValueError("`freqs` must be a 1D array with at least one element.")
    if not np.all(np.isfinite(freqs)):
        raise ValueError("`freqs` must be finite.")
    if np.any(freqs <= 0):
        raise ValueError("`freqs` must be > 0.")
    return freqs


def _centers_to_events(
    center_samps: np.ndarray,
    *,
    raw_first_samp: int,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Convert center sample indices into an MNE events array."""
    centers = np.round(center_samps[valid_mask]).astype("int64") + int(raw_first_samp)
    return np.column_stack(
        [
            centers,
            np.zeros(centers.size, dtype=int),
            np.ones(centers.size, dtype=int),
        ]
    )


def _compute_wavelet_support_seconds(
    freqs: np.ndarray, n_cycles: np.ndarray
) -> np.ndarray:
    """Morlet 10σ time support used as a safe window length.

    L_wave(f) = (5/pi) * n_cycles(f) / f
    """
    return (5.0 / np.pi) * (n_cycles / freqs)


def _support_window_geometry(
    *,
    kernel_support_s: float,
    analysis_half_s: float,
    sfreq: float,
    decim_internal: int,
    requested_min_padding_s: float,
) -> dict[str, float | int]:
    """Resolve an edge-safe connectivity epoch on the raw sample grid.

    The central analysis interval is retained. One half of the longest kernel
    support used by the estimator call is added to each side, then removed by
    MNE-Connectivity's ``padding`` crop. Padding is rounded outward to an exact
    multiple of the internal decimation factor so the crop cannot retain a
    coefficient without full kernel support.
    """
    kernel_support = float(kernel_support_s)
    analysis_half = float(analysis_half_s)
    sfreq_use = float(sfreq)
    decim_use = int(decim_internal)
    requested_padding = float(requested_min_padding_s)

    if not np.isfinite(kernel_support) or kernel_support <= 0:
        raise ValueError("`kernel_support_s` must be finite and > 0.")
    if not np.isfinite(analysis_half) or analysis_half < 0:
        raise ValueError("`analysis_half_s` must be finite and >= 0.")
    analysis_radius_samples = int(np.ceil(analysis_half * sfreq_use))
    required_padding_samples = int(np.ceil(0.5 * kernel_support * sfreq_use))
    requested_padding_samples = int(np.ceil(requested_padding * sfreq_use))
    minimum_padding_samples = max(required_padding_samples, requested_padding_samples)
    padding_output_samples = int(np.ceil(minimum_padding_samples / float(decim_use)))
    padding_samples = padding_output_samples * decim_use
    input_epoch_radius_samples = analysis_radius_samples + padding_samples
    padding_s = padding_samples / sfreq_use

    return {
        "kernel_support_s": kernel_support,
        "analysis_radius_samples": analysis_radius_samples,
        "analysis_span_s": 2.0 * analysis_radius_samples / sfreq_use,
        "required_padding_samples": required_padding_samples,
        "padding_samples": padding_samples,
        "padding_output_samples": padding_output_samples,
        "padding_s": padding_s,
        "input_epoch_radius_samples": input_epoch_radius_samples,
        "input_epoch_span_s": 2.0 * input_epoch_radius_samples / sfreq_use,
        "input_epoch_n_samples": 2 * input_epoch_radius_samples + 1,
    }


def _normalize_spectral_mode(spectral_mode: str) -> str:
    """Normalize user-facing spectral mode aliases to MNE-Connectivity names."""
    mode_in = str(spectral_mode).strip().lower()
    aliases = {
        "cwt_morlet": "cwt_morlet",
        "morlet": "cwt_morlet",
        "cwt": "cwt_morlet",
        "multitaper": "multitaper",
        "mt": "multitaper",
    }
    try:
        return aliases[mode_in]
    except KeyError as exc:
        raise ValueError(
            "`spectral_mode` must be one of "
            "{'cwt_morlet','morlet','cwt','multitaper','mt'}."
        ) from exc


def _gc_min_freqs(gc_n_lags: int) -> int:
    """Minimum number of frequency bins required for MNE-Connectivity GC.

    MNE-Connectivity uses:
        freq_res = 2 * (n_freqs - 1)
    and requires:
        n_lags < freq_res

    Therefore:
        n_freqs > (n_lags / 2) + 1
    The smallest integer satisfying this is:
        n_freqs_min = (n_lags // 2) + 2
    """
    n_lags = int(gc_n_lags)
    if n_lags < 0:
        raise ValueError("`gc_n_lags` must be >= 0.")
    return int((n_lags // 2) + 2)


def _gc_target_freqs(gc_n_lags: int, gc_pad_scale: float, n_total: int) -> int:
    """Return the padded GC target count capped by the available grid size."""
    n_total_i = int(n_total)
    if n_total_i <= 0:
        raise ValueError("`n_total` must be > 0.")

    scale = float(gc_pad_scale)
    if not np.isfinite(scale) or scale < 1.0:
        raise ValueError("`gc_pad_scale` must be a finite float >= 1.0.")

    base = _gc_min_freqs(int(gc_n_lags))
    if n_total_i < base:
        raise ValueError(
            f"Need at least {base} frequency bins for gc_n_lags={int(gc_n_lags)} "
            f"(got {n_total_i})."
        )
    target = int(np.ceil(base * scale))
    target = max(target, base)
    return min(target, n_total_i)


def _split_contiguous_runs(values: np.ndarray) -> List[np.ndarray]:
    """Split indices into contiguous runs where `values` is constant."""
    v = np.asarray(values)
    if v.size == 0:
        return []
    groups: List[np.ndarray] = []
    start = 0
    for i in range(1, v.size):
        if v[i] != v[i - 1]:
            groups.append(np.arange(start, i, dtype=int))
            start = i
    groups.append(np.arange(start, v.size, dtype=int))
    return groups


def _pad_freq_indices_for_gc(
    orig_idx: np.ndarray,
    *,
    n_total: int,
    min_size: int,
) -> np.ndarray:
    """Pad a frequency-index group with neighboring indices (symmetric-first).

    This is used for multivariate Granger causality (GC): MNE-Connectivity
    requires a minimum number of frequency bins per call relative to
    ``gc_n_lags``. If a window-group contains too few bins (often at low
    frequencies when ``min_cycles`` floors ``n_cycles``), we extend the
    frequency indices by including neighbors.

    Padding strategy (as requested)
    -------------------------------
    1) Expand *symmetrically* to both sides as much as possible.
    2) If still too small, expand to **higher frequencies** (right side).
    3) If still too small, expand to **lower frequencies** (left side).

    Notes
    -----
    - The returned indices are always a **contiguous** range.
    - The caller is responsible for discarding the padded bins in the final
      output (keeping only the original bins).

    Args:
        orig_idx: Original frequency indices for one window-group.
        n_total: Total number of frequencies in the full grid.
        min_size: Minimum required number of frequencies for a GC call.

    Returns:
        Padded contiguous indices to use in the GC call.
    """
    idx = np.asarray(orig_idx, dtype=int)
    if idx.size == 0:
        return idx
    idx = np.unique(idx)
    idx.sort()

    n_total_i = int(n_total)
    min_size_i = int(min_size)

    if n_total_i <= 0:
        raise ValueError("`n_total` must be > 0.")
    if min_size_i <= 0:
        raise ValueError("`min_size` must be > 0.")
    if n_total_i < min_size_i:
        raise ValueError(
            f"Cannot pad to min_size={min_size_i} with only n_total={n_total_i} frequencies."
        )

    left = int(idx[0])
    right = int(idx[-1])

    # If the current contiguous span already meets the minimum, return it.
    span_len = right - left + 1
    if span_len >= min_size_i:
        return np.arange(left, right + 1, dtype=int)

    need = min_size_i - span_len

    # ---- 1) symmetric padding first ----
    left_avail = left  # indices available on the left: [0 .. left-1]
    right_avail = (n_total_i - 1) - right  # indices available on the right
    sym_each = need // 2
    sym_take = min(sym_each, left_avail, right_avail)

    left -= sym_take
    right += sym_take
    need -= 2 * sym_take

    # ---- 2) then pad to higher frequencies (right) ----
    if need > 0:
        right_avail = (n_total_i - 1) - right
        take_r = min(need, right_avail)
        right += take_r
        need -= take_r

    # ---- 3) finally pad to lower frequencies (left) ----
    if need > 0:
        left_avail = left
        take_l = min(need, left_avail)
        left -= take_l
        need -= take_l

    if need > 0:
        raise ValueError(
            "Failed to pad frequency group to required minimum size. "
            f"need={need}, span=({left},{right}), n_total={n_total_i}, min_size={min_size_i}."
        )

    return np.arange(left, right + 1, dtype=int)


def _spectral_window_parameters(
    freqs: np.ndarray,
    spectral_mode: str,
    *,
    time_resolution_s: float,
    min_cycles: float | None,
    max_cycles: float | None,
    mt_time_bandwidth_product: float,
    mt_min_cycles: float,
    mt_max_cycles: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, str]:
    if spectral_mode == "cwt_morlet":
        cycles = morlet_n_cycles_from_time_fwhm(
            freqs,
            time_fwhm_s=float(time_resolution_s),
            min_cycles=min_cycles,
            max_cycles=max_cycles,
        )
        return (
            cycles,
            _compute_wavelet_support_seconds(freqs, cycles),
            None,
            "morlet_fwhm_time_const",
        )
    cycles, window_s, bandwidth_hz, _ = multitaper_fixed_p_parameters(
        freqs,
        time_resolution_s=float(time_resolution_s),
        mt_time_bandwidth_product=float(mt_time_bandwidth_product),
        mt_min_cycles=float(mt_min_cycles),
        mt_max_cycles=float(mt_max_cycles) if mt_max_cycles is not None else None,
    )
    return cycles, window_s, bandwidth_hz, "multitaper_fixed_P_adaptive_window"


def _frequency_window_groups(
    kernel_support_s: np.ndarray,
    sfreq: float,
    *,
    group_by_samples: bool,
    round_ms: float,
    duration_guard_samples: int = 1,
    shared_window: bool = False,
) -> tuple[list[np.ndarray], np.ndarray]:
    if group_by_samples:
        group_key = (np.ceil(kernel_support_s * sfreq)).astype(int) + max(
            0, int(duration_guard_samples)
        )
        half_per_freq = (group_key - 1) / (2.0 * sfreq)
    else:
        step = float(round_ms) / 1000.0
        if step <= 0:
            raise ValueError("`round_ms` must be > 0 when group_by_samples=False.")
        group_key = np.ceil((kernel_support_s + 1.0 / sfreq) / step) * step
        half_per_freq = group_key / 2.0
    groups = (
        [np.arange(kernel_support_s.size, dtype=int)]
        if shared_window
        else _split_contiguous_runs(group_key)
    )
    return groups, half_per_freq


def validate_gc_lag_target(freqs: np.ndarray, lag_ms: float) -> None:
    if not np.isfinite(lag_ms) or lag_ms <= 0.0:
        raise ValueError("gc_lag_ms must be finite and > 0.")
    if freqs.size < 2:
        raise ValueError("gc_lag_ms requires at least two CSD frequencies.")
    spacing = np.diff(freqs)
    if spacing[0] <= 0 or not np.allclose(spacing, spacing[0]):
        raise ValueError("gc_lag_ms requires a uniformly spaced increasing CSD grid.")
    order = gc_order_for_lag(lag_ms, freqs)
    if not 1 <= order < 2 * (freqs.size - 1):
        raise ValueError(
            f"gc_lag_ms ({lag_ms:g} ms) is outside the available order "
            f"range (1–{2 * (freqs.size - 1) - 1}, "
            f"{gc_lag_step_ms(freqs):g} ms per lag on the complete grid)."
        )


def _notch_frequency_mask(
    freqs: np.ndarray, notch_intervals: Sequence[Tuple[float, float]] | None
) -> np.ndarray:
    mask = np.zeros(freqs.size, dtype=bool)
    for interval in notch_intervals or ():
        lo, hi = float(interval[0]), float(interval[1])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi < lo:
            raise ValueError(f"Invalid notch interval: {interval!r}.")
        mask |= (freqs >= lo) & (freqs <= hi)
    return mask


def _gc_group_frequencies(
    freqs: np.ndarray,
    out_idx: np.ndarray,
    notch_mask: np.ndarray,
    *,
    gc_n_lags: int,
    gc_lag_ms: float | None,
    gc_pad_scale: float,
    minimum_count: int,
) -> tuple[np.ndarray, int]:
    """Expand one group until its actual order and fit grid agree."""
    call_idx = out_idx
    while True:
        if call_idx.size < minimum_count:
            call_idx = _pad_freq_indices_for_gc(
                out_idx, n_total=freqs.size, min_size=minimum_count
            )
        if notch_mask[call_idx[0]] or notch_mask[call_idx[-1]]:
            left, right = int(call_idx[0]), int(call_idx[-1])
            while left > 0 and bool(notch_mask[left]):
                left -= 1
            while right < freqs.size - 1 and bool(notch_mask[right]):
                right += 1
            call_idx = np.arange(left, right + 1, dtype=int)
        if gc_lag_ms is None:
            return call_idx, gc_n_lags
        step_order = gc_order_for_lag(gc_lag_ms, freqs[call_idx])
        if step_order < 1:
            minimum_count = call_idx.size + 1
            continue
        minimum_count = _gc_target_freqs(step_order, gc_pad_scale, freqs.size)
        if call_idx.size >= minimum_count:
            return call_idx, step_order


def gc_frequency_group_plan(
    freqs: np.ndarray,
    *,
    sfreq: float,
    spectral_mode: str,
    time_resolution_s: float,
    min_cycles: float | None = 3.0,
    max_cycles: float | None = None,
    mt_time_bandwidth_product: float = 4.0,
    mt_min_cycles: float = 3.0,
    mt_max_cycles: float | None = None,
    group_by_samples: bool = False,
    round_ms: float = 50.0,
    gc_n_lags: int = 20,
    gc_lag_ms: float | None = None,
    notch_intervals: Sequence[Tuple[float, float]] | None = None,
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Plan the Build Tensor GC frequency groups without loading signal samples."""
    if gc_lag_ms is not None:
        validate_gc_lag_target(freqs, gc_lag_ms)
    _, window_s, _, _ = _spectral_window_parameters(
        freqs,
        _normalize_spectral_mode(spectral_mode),
        time_resolution_s=time_resolution_s,
        min_cycles=min_cycles,
        max_cycles=max_cycles,
        mt_time_bandwidth_product=mt_time_bandwidth_product,
        mt_min_cycles=mt_min_cycles,
        mt_max_cycles=mt_max_cycles,
    )
    groups, _ = _frequency_window_groups(
        np.maximum(window_s, 1.0 / sfreq),
        sfreq,
        group_by_samples=group_by_samples,
        round_ms=round_ms,
    )
    notch_mask = _notch_frequency_mask(freqs, notch_intervals)
    if notch_mask[0] or notch_mask[-1]:
        raise ValueError("TRGC notch intervals must stay strictly inside the frequency grid.")
    minimum_count = (
        _gc_target_freqs(gc_n_lags, 3.0, freqs.size) if gc_lag_ms is None else 2
    )
    return [
        (
            out_idx,
            *_gc_group_frequencies(
                freqs,
                out_idx,
                notch_mask,
                gc_n_lags=gc_n_lags,
                gc_lag_ms=gc_lag_ms,
                gc_pad_scale=3.0,
                minimum_count=minimum_count,
            ),
        )
        for out_idx in groups
    ]


def grid(
    raw: mne.io.BaseRaw,
    *,
    freqs: np.ndarray,
    time_resolution_s: float,
    pairs: Sequence[Tuple[str, str]] | None = None,
    groups: Dict[str, Sequence[str]] | None = None,
    method: str | Sequence[str] = "coh",
    multivariate: bool = False,
    hop_s: float | None = None,
    decim: int | None = None,
    target_n_times: int | None = None,
    spectral_mode: str = "cwt_morlet",
    # Cycle constraints
    min_cycles: float | None = 1.0,
    max_cycles: float | None = None,
    # Multitaper options
    mt_time_bandwidth_product: float = 4.0,
    mt_min_cycles: float = 3.0,
    mt_max_cycles: float | None = None,
    mt_adaptive: bool | None = None,
    mt_low_bias: bool | None = None,
    window_multiple: float = 1.0,
    safety_margin: float = 1.0,
    round_ms: float = 10.0,
    duration_guard_samples: int = 1,
    group_by_samples: bool = True,
    shared_window: bool = False,
    # connectivity opts
    sm_times: float = 0.0,
    sm_freqs: int = 1,
    sm_kernel: str = "hanning",
    padding: float = 0.0,
    decim_internal: int = 1,
    gc_n_lags: int = 20,
    gc_lag_ms: float | None = None,
    gc_pad_scale: float = 3.0,
    picks: list[str] | None = None,
    time_reversed: bool = False,
    # parallel (outer only)
    outer_n_jobs: int = -1,
    outer_backend: str = "loky",
    return_connectivity_objects: bool = False,
    ordered_pairs: bool = False,
    annotation_skip_radius_s: float | None = None,
    notch_intervals: Sequence[Tuple[float, float]] | None = None,
    notch_interp_method: str = "linear",
    task_group_id: int | None = None,
    task_time_indices: Sequence[int] | None = None,
    return_task_description: bool = False,
    return_task_blocks: bool = False,
) -> Any:
    """Compute time-frequency connectivity aligned to a TFR time grid.

    The returned tensor has shape (1, n_pairs, n_freqs, n_times).

    Pair selection:
      - Provide `pairs` for explicit ordered pairs.
      - Provide `groups` to build within-group pairs.
      - Provide neither to compute all pairs from the picked channels.

    Spectral estimation mode:
      - `spectral_mode="cwt_morlet"` uses CWT-Morlet kernels.
      - `spectral_mode="multitaper"` uses multitaper kernels
        The time-domain MNE connectivity backend in the supported environment
        exposes neither adaptive DPSS weighting nor low-bias taper selection.
        These optional flags have no effect there, including on notch reconstruction.

    Notes
    -----
    Frequency-dependent windowing is the default. ``shared_window=True`` groups
    all requested frequencies into one call, using their longest central
    averaging interval and kernel padding without changing individual kernels.

    ``padding`` is a programmatic minimum per-side crop. The effective padding
    is always at least one half of the longest spectral-kernel support used by
    the estimator call; matching raw samples are added to the input epoch before
    the crop is applied.

    For multivariate Granger causality (GC), MNE-Connectivity requires a minimum
    number of frequency bins per call relative to ``gc_n_lags``. Window-grouping
    can produce very small frequency groups (especially at low frequencies when
    ``min_cycles`` floors ``n_cycles``). To avoid estimator failures and reduce
    numerical instability, GC window-groups are padded with neighboring frequency
    bins.

    When ``gc_lag_ms`` is provided, each group resolves its order on the
    actual CSD grid after padding and notch-anchor selection.

    The padding target is controlled by ``gc_pad_scale``:
    - Let ``gc_min_freqs = gc_n_lags//2 + 2`` (the smallest valid count).
    - We pad any GC frequency group to at least
      ``ceil(gc_pad_scale * gc_min_freqs)`` bins.
    - If the available full-grid size is smaller than `gc_min_freqs`, we still
      raise an error because the estimator hard minimum cannot be met.
    - Otherwise, if the scaled target exceeds the available full-grid size, it
      is capped to the maximum available frequency-bin count.
    - After computing GC on the padded bins, we keep only the original bins in
      the returned tensor.

    Returns:
        If return_connectivity_objects is False:
            (conn_tensor, metadata)
        else:
            (conn_tensor, metadata, con_objs)
    """
    freqs = _validate_freqs(freqs)
    if float(time_resolution_s) <= 0:
        raise ValueError("`time_resolution_s` must be > 0.")
    spectral_mode_use = _normalize_spectral_mode(spectral_mode)

    sfreq = float(raw.info["sfreq"])
    if sfreq <= 0:
        raise ValueError("Raw sampling rate must be > 0.")
    if int(decim_internal) <= 0:
        raise ValueError("`decim_internal` must be > 0.")
    if not np.isfinite(float(padding)) or float(padding) < 0:
        raise ValueError("`padding` must be finite and >= 0.")

    # Convenience alias:
    # Users often refer to "gc_tr" as time-reversed Granger causality.
    method_inputs = (
        [str(method)] if isinstance(method, str) else [str(item) for item in method]
    )
    if not method_inputs:
        raise ValueError("`method` must contain at least one connectivity estimator.")
    if len(method_inputs) > 1 and any(
        item.lower() == "gc_tr" for item in method_inputs
    ):
        raise ValueError("`gc_tr` cannot be combined with another estimator call.")
    method_uses: list[str] = []
    method_use_by_input: dict[str, str] = {}
    output_components: dict[str, str | None] = {}
    time_reversed_use = bool(time_reversed)
    for method_input in method_inputs:
        method_use = method_input
        output_component: str | None = None
        if method_input.lower() == "imcoh_abs":
            method_use = "cohy"
            output_component = "absolute_imaginary"
        elif method_input.lower() == "gc_tr":
            method_use = "gc"
            time_reversed_use = True
        if method_use not in method_uses:
            method_uses.append(method_use)
        method_use_by_input[method_input] = method_use
        output_components[method_input] = output_component

    if time_reversed_use and any(item.lower() != "gc" for item in method_uses):
        raise ValueError("Time reversal is supported only for Granger causality.")
    is_gc_method = any(item.lower() == "gc" for item in method_uses)
    if is_gc_method and not bool(multivariate):
        raise ValueError(
            "For 'gc'/'gc_tr', set multivariate=True (directed connectivity)."
        )

    def cpu_estimator():
        try:
            from mne_connectivity.spectral.time import spectral_connectivity_time
        except Exception as exc:  # pragma: no cover
            raise ModuleNotFoundError(
                "mne_connectivity is required for time-frequency connectivity. "
                f"Import failed with {type(exc).__name__}: {exc}. "
                "Install with 'pip install mne-connectivity'."
            ) from exc
        spectral_conn_params = set(
            inspect.signature(spectral_connectivity_time).parameters
        )
        if "mode" not in spectral_conn_params and spectral_mode_use != "cwt_morlet":
            raise RuntimeError(
                "Installed mne-connectivity does not expose a `mode` argument in "
                "`spectral_connectivity_time`, so multitaper mode is unavailable."
            )

        if spectral_mode_use == "cwt_morlet":
            if "n_cycles" in spectral_conn_params:
                cycles_kw = "n_cycles"
            elif "cwt_n_cycles" in spectral_conn_params:
                cycles_kw = "cwt_n_cycles"
            else:
                raise RuntimeError(
                    "Installed mne-connectivity does not expose `n_cycles` or "
                    "`cwt_n_cycles` in `spectral_connectivity_time`; cannot "
                    "control cwt_morlet temporal resolution."
                )
        else:
            if "n_cycles" not in spectral_conn_params:
                raise RuntimeError(
                    "Installed mne-connectivity does not expose `n_cycles` in "
                    "`spectral_connectivity_time`; cannot control multitaper "
                    "temporal resolution with `time_resolution_s`."
                )
            cycles_kw = "n_cycles"

        mt_param_flags = {
            "mt_bandwidth": mt_time_bandwidth_product,
            "mt_adaptive": mt_adaptive,
            "mt_low_bias": mt_low_bias,
        }
        if spectral_mode_use == "multitaper":
            unsupported_mt = [
                name
                for name, value in mt_param_flags.items()
                if value is not None and name not in spectral_conn_params
            ]
            if unsupported_mt:
                raise RuntimeError(
                    "Installed mne-connectivity does not support multitaper arguments: "
                    f"{unsupported_mt}."
                )
        return spectral_connectivity_time, spectral_conn_params, cycles_kw

    cpu = None if current.get() is not None else cpu_estimator()

    # ----- (A) Recreate TFR time grid exactly -----
    if decim is not None and int(decim) > 0:
        decim_eff = int(decim)
    else:
        if hop_s is None or float(hop_s) <= 0:
            raise ValueError("Provide `hop_s` or explicit `decim` to align with TFR.")
        decim_eff = max(1, int(round(sfreq * float(hop_s))))

    times_tfr = decimated_times_from_raw(
        raw, decim=decim_eff, target_n_times=target_n_times
    )
    raw_times = np.asarray(raw.times, dtype=float)

    center_samps_full = (times_tfr - raw_times[0]) * sfreq  # float sample indices
    finite_time_mask = np.isfinite(times_tfr)

    # ----- (B) Pair indices -----
    ch_names = channel_names_after_picks(raw, picks)
    seeds_idx, targets_idx, pair_names, pair_meta = resolve_pairs(
        ch_names,
        pairs=pairs,
        groups=groups,
        ordered_pairs=bool(ordered_pairs),
    )
    n_pairs = len(pair_names)

    if annotation_skip_radius_s is None:
        skip_time_mask = np.zeros(times_tfr.shape, dtype=bool)
    else:
        skip_time_mask = build_annotation_skip_time_mask(
            raw,
            times_s=times_tfr,
            radius_s=float(annotation_skip_radius_s),
            output_channels=pair_names,
        )
    n_columns_total = int(np.sum(finite_time_mask))
    n_columns_skipped_masked = int(np.sum(finite_time_mask & skip_time_mask))

    # ----- (C) n_cycles + analysis window length per frequency -----
    n_cycles, window_len_s, mt_effective_bandwidth_hz, n_cycles_source = (
        _spectral_window_parameters(
            freqs,
            spectral_mode_use,
            time_resolution_s=time_resolution_s,
            min_cycles=min_cycles,
            max_cycles=max_cycles,
            mt_time_bandwidth_product=mt_time_bandwidth_product,
            mt_min_cycles=mt_min_cycles,
            mt_max_cycles=mt_max_cycles,
        )
    )
    if spectral_mode_use == "multitaper":
        available_duration_s = float(max(0, raw.n_times - 1)) / float(sfreq)
        longest_index = int(np.argmax(window_len_s))
        if float(window_len_s[longest_index]) > available_duration_s:
            raise ValueError(
                "Effective Multitaper window at "
                f"{float(freqs[longest_index]):g} Hz is "
                f"{float(window_len_s[longest_index]):g} s, longer than the "
                f"available duration {available_duration_s:g} s."
            )

    L_wave = np.maximum(
        window_len_s * float(window_multiple) * float(safety_margin), 1.0 / sfreq
    )

    # MNE-Connectivity expects (n_pairs, 1) indices for multivariate methods.
    if multivariate:
        seeds_idx = seeds_idx.reshape(-1, 1)
        targets_idx = targets_idx.reshape(-1, 1)

    n_times_tfr = int(times_tfr.size)
    con_objs: list[Any] = []

    is_gc_call = bool(is_gc_method) and bool(multivariate)
    if is_gc_call and gc_lag_ms is not None:
        gc_lag_ms = float(gc_lag_ms)
        validate_gc_lag_target(freqs, gc_lag_ms)
    notch_mask = _notch_frequency_mask(freqs, notch_intervals)
    has_gc_notch = bool(is_gc_call) and bool(np.any(notch_mask))
    if has_gc_notch:
        if bool(notch_mask[0]) or bool(notch_mask[-1]):
            raise ValueError(
                "TRGC notch intervals must stay strictly inside the frequency grid "
                "so clean anchor bins exist on both boundaries."
            )
        if return_connectivity_objects:
            raise ValueError(
                "return_connectivity_objects=True is not supported when TRGC "
                "notch CSD reconstruction is active."
            )
        if len(method_uses) != 1 or method_uses[0] != "gc":
            raise ValueError(
                "TRGC notch CSD reconstruction only supports single-method GC calls."
            )

    def _run_one_group(
        *,
        out_idx: np.ndarray,
        keep_pos: np.ndarray,
        half_s: float,
        padding_s: float,
        valid_mask: np.ndarray,
        freqs_sub: np.ndarray,
        n_cycles_sub: np.ndarray,
        gc_order: int,
        clean_mask_sub: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], Any, np.ndarray]:
        """Compute connectivity for one frequency group."""
        if out_idx.size == 0:
            return out_idx, {}, None, valid_mask

        if not np.any(valid_mask):
            return (
                out_idx,
                {},
                None,
                valid_mask,
            )

        execution = (
            current.get()
            if return_task_blocks or (is_gc_call and not return_connectivity_objects)
            else None
        )
        accelerated = None
        reference_mask = valid_mask
        epoch_picks = picks
        epoch_indices = (seeds_idx, targets_idx)
        epoch_channels = len(ch_names)
        if (
            execution is not None
            and not raw.info["projs"]
            and decim_internal == 1
            and sm_times == 0
            and sm_freqs == 1
        ):
            from ..accelerator.morlet import connectivity

            radius = round((half_s - padding_s) * sfreq)
            accelerated = connectivity(
                execution,
                raw.get_data(picks=picks),
                sfreq,
                freqs_sub,
                n_cycles_sub,
                np.rint(center_samps_full[valid_mask]).astype(int),
                radius,
                seeds_idx,
                targets_idx,
                method_uses,
                gc_order,
                time_reversed_use,
                bandwidth=(
                    float(mt_time_bandwidth_product)
                    if spectral_mode_use == "multitaper"
                    else None
                ),
                clean_mask=clean_mask_sub,
                notch_method=notch_interp_method,
            )
            if accelerated is not None:
                estimates, recheck = accelerated
                data_gpu = {
                    key: estimates[method_use_by_input[key]][:, :, keep_pos]
                    for key in method_inputs
                }
                for key, component in output_components.items():
                    if component == "absolute_imaginary":
                        data_gpu[key] = np.abs(data_gpu[key].imag)
                if not np.any(recheck):
                    return out_idx, data_gpu, None, valid_mask
                # Phase signs near numerical cancellation and singular GC
                # models must use the original per-epoch estimator.
                if recheck.ndim == 2:
                    # Both directions of an unresolved GC pair need replay.
                    # Keep the original order when scattering back the scores.
                    columns = np.flatnonzero(recheck.any(axis=0))
                    links = np.array([seeds_idx[columns], targets_idx[columns]])
                    channels, inverse = np.unique(links, return_inverse=True)
                    epoch_picks = [ch_names[i] for i in channels]
                    epoch_channels = len(channels)
                    epoch_indices = tuple(inverse.reshape(links.shape))
                    recheck = recheck.any(axis=1)
                    replay = np.ix_(recheck, columns)
                else:
                    replay = recheck
                reference_mask = valid_mask.copy()
                reference_mask[valid_mask] = recheck

        events = _centers_to_events(
            center_samps_full, raw_first_samp=raw.first_samp, valid_mask=reference_mask
        )

        keep_pos_i = np.asarray(keep_pos, dtype=int)
        if keep_pos_i.ndim != 1 or keep_pos_i.size != out_idx.size:
            raise RuntimeError(
                "GC padding mapping error: keep_pos must be 1D and match out_idx size. "
                f"Got keep_pos shape={keep_pos_i.shape}, out_idx size={out_idx.size}."
            )

        def estimate_epochs(subset):
            epochs = mne.Epochs(
                raw,
                subset,
                tmin=-half_s,
                tmax=+half_s,
                baseline=None,
                preload=True,
                picks=epoch_picks,
                reject_by_annotation=False,
                verbose=False,
            )

            if time_reversed_use:
                # Reverse time within each epoch window (classic time-reversal control).
                # We keep the event centers the same so the output time grid remains aligned.
                ep_data = epochs.get_data(copy=True)
                epochs._data = ep_data[..., ::-1]

            if (
                has_gc_notch
                and clean_mask_sub is not None
                and not bool(np.all(clean_mask_sub))
            ):
                values = compute_pairwise_gc_time_from_epochs(
                    epochs.get_data(copy=False),
                    sfreq=sfreq,
                    freqs=freqs_sub,
                    n_cycles=n_cycles_sub,
                    seeds_idx=seeds_idx.ravel(),
                    targets_idx=targets_idx.ravel(),
                    spectral_mode=spectral_mode_use,
                    gc_n_lags=gc_order,
                    padding_s=np.nextafter(float(padding_s), np.inf),
                    decim=int(decim_internal),
                    mt_bandwidth=float(mt_time_bandwidth_product),
                    sm_times=float(sm_times),
                    sm_freqs=int(sm_freqs),
                    sm_kernel=str(sm_kernel),
                    clean_mask=clean_mask_sub,
                    notch_interp_method=notch_interp_method,
                )
                data_keep = {method_inputs[0]: values[:, :, keep_pos_i]}
                return data_keep, None

            spectral_connectivity_time, spectral_conn_params, cycles_kw = (
                cpu or cpu_estimator()
            )
            conn_kwargs: Dict[str, Any] = dict(
                freqs=freqs_sub,
                method=(method_uses[0] if len(method_uses) == 1 else list(method_uses)),
                indices=epoch_indices,
                average=False,
                sm_times=sm_times,
                sm_freqs=sm_freqs,
                sm_kernel=sm_kernel,
                padding=np.nextafter(float(padding_s), np.inf),
                decim=int(decim_internal),
                n_jobs=1,
                verbose=False,
                **{cycles_kw: n_cycles_sub},
            )
            if "mode" in spectral_conn_params:
                conn_kwargs["mode"] = spectral_mode_use
            if "gc_n_lags" in spectral_conn_params:
                conn_kwargs["gc_n_lags"] = gc_order
            if spectral_mode_use == "multitaper":
                if "mt_bandwidth" in spectral_conn_params:
                    conn_kwargs["mt_bandwidth"] = float(mt_time_bandwidth_product)
                if mt_adaptive is not None and "mt_adaptive" in spectral_conn_params:
                    conn_kwargs["mt_adaptive"] = bool(mt_adaptive)
                if mt_low_bias is not None and "mt_low_bias" in spectral_conn_params:
                    conn_kwargs["mt_low_bias"] = bool(mt_low_bias)
                if accelerated is not None and len(subset) > 1:
                    # Rebuild exactly the flagged epochs, sharing DPSS design
                    # across the batch. Keep MNE's original connectivity solver.
                    epochs = epochs.compute_tfr(
                        method="multitaper",
                        freqs=freqs_sub,
                        n_cycles=n_cycles_sub,
                        time_bandwidth=float(mt_time_bandwidth_product),
                        output="complex",
                        picks="all",
                        n_jobs=1,
                        verbose=False,
                    )
                    if is_gc_call:
                        if epoch_channels == 2:
                            from ..accelerator.morlet import replay_pair_gc

                            pad = int(np.floor(conn_kwargs["padding"] * sfreq))
                            try:
                                values = replay_pair_gc(
                                    epochs, epoch_indices, pad, gc_order
                                )
                            except RuntimeError as exc:
                                # A singular later epoch can mask an earlier residual
                                # error in a batch. Use MNE's epoch order below.
                                if not str(exc).startswith(
                                    "the autocovariance matrix is singular"
                                ):
                                    raise
                            else:
                                return {method_inputs[0]: values[:, :, keep_pos_i]}, None
                        # Each side of a pair has one channel. Preserve its
                        # time-domain rank instead of ranking the taper axis.
                        rank = np.ones(len(epoch_indices[0]), dtype=int)
                        conn_kwargs["rank"] = (rank, rank)

            con = spectral_connectivity_time(epochs, **conn_kwargs)
            con_by_method = (
                {method_uses[0]: con}
                if len(method_uses) == 1
                else dict(zip(method_uses, list(con)))
            )

            data_keep: dict[str, np.ndarray] = {}
            for method_input in method_inputs:
                method_use = method_use_by_input[method_input]
                values = np.asarray(con_by_method[method_use].get_data())
                if output_components[method_input] == "absolute_imaginary":
                    values = np.abs(np.imag(values))
                data_keep[method_input] = values[:, :, keep_pos_i]
            return data_keep, con

        batch = len(events)
        if execution is not None:
            # A device task can hold all centers at once. The original
            # epoch transform needs one complex row per channel, taper and
            # frequency for every center. Limit that stack to 128 MiB.
            tapers = (
                int(mt_time_bandwidth_product - 1)
                if spectral_mode_use == "multitaper"
                else 1
            )
            samples = 2 * round(half_s * sfreq) + 1
            batch = max(
                1, (1 << 23) // (samples * epoch_channels * tapers * len(freqs_sub))
            )
        if batch >= len(events):
            data_keep, con = estimate_epochs(events)
        else:
            parts = []
            for start in range(0, len(events), batch):
                execution.check_cancel()
                values, _ = estimate_epochs(events[start : start + batch])
                parts.append(values)
            data_keep = {
                key: np.concatenate([values[key] for values in parts])
                for key in method_inputs
            }
            con = None
        if accelerated is not None:
            for key, reference in data_keep.items():
                data_gpu[key][replay] = reference
            data_keep = data_gpu
        return out_idx, data_keep, con, valid_mask

    # ----- (E) Frequency-dependent grouping (always "per_freq") -----
    groups_idx, half_per_freq = _frequency_window_groups(
        L_wave,
        sfreq,
        group_by_samples=group_by_samples,
        round_ms=round_ms,
        duration_guard_samples=duration_guard_samples,
        shared_window=shared_window,
    )

    # GC fix (neighbor padding):
    # MNE-Connectivity multivariate GC requires a minimum number of frequency bins per call:
    #   gc_n_lags < 2 * (n_freqs_sub - 1)
    # Singleton (or tiny) window-groups can happen at low frequencies when `min_cycles` floors n_cycles,
    # which may cause GC to fail with "frequency resolution (0)".
    #
    # We keep frequency-dependent windowing, but if a window-group has too few frequency bins for GC,
    # we *pad* its frequency index range with neighboring bins, compute GC, and then keep only the
    # original bins in the output tensor.
    gc_min_freqs_base: int | None = None
    gc_min_freqs_required: int | None = None
    if is_gc_call and gc_lag_ms is None:
        gc_min_freqs_base = _gc_min_freqs(int(gc_n_lags))

        # The base minimum is the smallest count that satisfies the estimator's
        # hard constraint. `gc_pad_scale` lets users request a larger, more
        # stable frequency set for each window-group. If the full grid itself
        # cannot satisfy the estimator hard minimum, we still raise. Otherwise,
        # we cap any oversized scaled target to the available full-grid size.
        gc_min_freqs_required = _gc_target_freqs(
            int(gc_n_lags),
            float(gc_pad_scale),
            int(freqs.size),
        )

    def _make_group_call(
        out_idx: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
        float,
        np.ndarray,
        dict[str, Any],
    ]:
        """Build a computation spec for one window-group."""
        out_idx = np.asarray(out_idx, dtype=int)
        if is_gc_call:
            call_idx, gc_order = _gc_group_frequencies(
                freqs,
                out_idx,
                notch_mask,
                gc_n_lags=int(gc_n_lags),
                gc_lag_ms=gc_lag_ms,
                gc_pad_scale=gc_pad_scale,
                minimum_count=gc_min_freqs_required or 2,
            )
        else:
            call_idx, gc_order = out_idx, int(gc_n_lags)
        keep_pos = np.searchsorted(call_idx, out_idx)

        analysis_half_s = float(np.max(half_per_freq[call_idx]))
        support_geometry = _support_window_geometry(
            kernel_support_s=float(np.max(L_wave[call_idx])),
            analysis_half_s=analysis_half_s,
            sfreq=sfreq,
            decim_internal=int(decim_internal),
            requested_min_padding_s=float(padding),
        )
        input_half_s = int(support_geometry["input_epoch_radius_samples"]) / sfreq
        padding_s = float(support_geometry["padding_s"])
        feasible_mask = np.isfinite(center_samps_full)
        if np.any(feasible_mask):
            centers_valid = np.round(center_samps_full[feasible_mask]).astype("int64")
            radius_samples = int(support_geometry["input_epoch_radius_samples"])
            feas = (centers_valid - radius_samples >= 0) & (
                centers_valid + radius_samples < raw.n_times
            )
            feasible_mask[feasible_mask] &= feas

        valid_mask = feasible_mask & ~skip_time_mask
        group_counts = {
            "output_frequency_indices": [int(item) for item in out_idx.tolist()],
            "n_columns_total": int(n_columns_total),
            "n_columns_skipped_masked": int(n_columns_skipped_masked),
            "n_columns_dropped_infeasible": int(
                np.sum(finite_time_mask & ~skip_time_mask & ~feasible_mask)
            ),
            **support_geometry,
        }
        if is_gc_call:
            group_counts.update(
                call_frequency_range_indices=[int(call_idx[0]), int(call_idx[-1])],
                gc_n_lags=gc_order,
            )
            if gc_lag_ms is not None:
                group_counts["gc_lag_effective_ms"] = (
                    gc_order * gc_lag_step_ms(freqs[call_idx])
                )

        return (
            out_idx,
            call_idx,
            keep_pos,
            input_half_s,
            padding_s,
            valid_mask,
            group_counts,
        )

    groups_spec = [
        (group_id, *_make_group_call(group_idx))
        for group_id, group_idx in enumerate(groups_idx)
    ]
    if task_group_id is not None:
        group_id_use = int(task_group_id)
        groups_spec = [spec for spec in groups_spec if int(spec[0]) == group_id_use]
        if not groups_spec:
            raise ValueError(f"Unknown connectivity task group id: {group_id_use}.")
    if task_time_indices is not None:
        task_time_idx = np.asarray(task_time_indices, dtype=int).ravel()
        if task_time_idx.size and (
            np.min(task_time_idx) < 0 or np.max(task_time_idx) >= n_times_tfr
        ):
            raise ValueError("Connectivity task time indices are out of range.")
        allowed_mask = np.zeros(n_times_tfr, dtype=bool)
        allowed_mask[task_time_idx] = True
        groups_spec = [
            (
                group_id,
                out_idx,
                call_idx,
                keep_pos,
                half,
                padding_s,
                valid_mask & allowed_mask,
                group_counts,
            )
            for (
                group_id,
                out_idx,
                call_idx,
                keep_pos,
                half,
                padding_s,
                valid_mask,
                group_counts,
            ) in groups_spec
        ]
    window_group_counts = [dict(spec[7]) for spec in groups_spec]

    task_description = {
        "shape": [1, int(n_pairs), int(freqs.size), int(n_times_tfr)],
        "pair_names": list(pair_names),
        "freqs": np.asarray(freqs, dtype=float),
        "times": np.asarray(times_tfr, dtype=float),
        "groups": [
            {
                "group_id": int(group_id),
                "output_frequency_indices": np.asarray(out_idx, dtype=int),
                "call_frequency_indices": np.asarray(call_idx, dtype=int),
                "valid_time_indices": np.flatnonzero(valid_mask),
                "support_geometry": {
                    key: value
                    for key, value in group_counts.items()
                    if key
                    not in {
                        "output_frequency_indices",
                        "n_columns_total",
                        "n_columns_skipped_masked",
                        "n_columns_dropped_infeasible",
                        "call_frequency_range_indices",
                        "gc_n_lags",
                        "gc_lag_effective_ms",
                    }
                },
            }
            for (
                group_id,
                out_idx,
                call_idx,
                _keep_pos,
                _half,
                _padding_s,
                valid_mask,
                group_counts,
            ) in groups_spec
        ],
    }

    def _build_metadata(method_input: str) -> dict[str, Any]:
        method_use = method_use_by_input[method_input]
        output_component = output_components[method_input]
        shape = (1, n_pairs, freqs.size, n_times_tfr)
        return dict(
            axes=dict(
                epoch=np.arange(shape[0]),
                channel=list(pair_names),
                freq=freqs,
                time=times_tfr,
                shape=shape,
            ),
            params=dict(
                method=str(method_input),
                method_internal=str(method_use),
                **(
                    {"output_component": output_component}
                    if output_component is not None
                    else {}
                ),
                time_reversed=bool(time_reversed_use),
                multivariate=bool(multivariate),
                time_resolution_s=float(time_resolution_s),
                spectral_mode=str(spectral_mode_use),
                n_cycles_source=str(n_cycles_source),
                hop_s=hop_s,
                decim=int(decim_eff),
                target_n_times=target_n_times,
                min_cycles=min_cycles,
                max_cycles=max_cycles,
                mt_time_bandwidth_product=(
                    float(mt_time_bandwidth_product)
                    if spectral_mode_use == "multitaper"
                    else None
                ),
                mt_min_cycles=(
                    float(mt_min_cycles) if spectral_mode_use == "multitaper" else None
                ),
                mt_max_cycles=(
                    float(mt_max_cycles)
                    if spectral_mode_use == "multitaper" and mt_max_cycles is not None
                    else None
                ),
                mt_effective_window_s=(
                    np.asarray(window_len_s, dtype=float)
                    if spectral_mode_use == "multitaper"
                    else None
                ),
                mt_effective_bandwidth_hz=(
                    np.asarray(mt_effective_bandwidth_hz, dtype=float)
                    if spectral_mode_use == "multitaper"
                    else None
                ),
                mt_adaptive=(bool(mt_adaptive) if mt_adaptive is not None else None),
                mt_low_bias=(bool(mt_low_bias) if mt_low_bias is not None else None),
                window_multiple=float(window_multiple),
                safety_margin=float(safety_margin),
                round_ms=float(round_ms),
                duration_guard_samples=int(duration_guard_samples),
                group_by_samples=bool(group_by_samples),
                **({"shared_window": True} if shared_window else {}),
                sm_times=float(sm_times),
                sm_freqs=int(sm_freqs),
                sm_kernel=str(sm_kernel),
                padding=float(padding),
                padding_mode=CONNECTIVITY_PADDING_MODE,
                requested_min_padding_s=float(padding),
                decim_internal=int(decim_internal),
                **(
                    {"gc_n_lags": int(gc_n_lags)}
                    if gc_lag_ms is None
                    else {"gc_lag_ms": gc_lag_ms}
                ),
                gc_pad_scale=float(gc_pad_scale),
                picks=picks,
                outer_n_jobs=int(outer_n_jobs),
                outer_backend=str(outer_backend),
                ordered_pairs=bool(ordered_pairs),
                annotation_skip_radius_s=(
                    float(annotation_skip_radius_s)
                    if annotation_skip_radius_s is not None
                    else None
                ),
                n_columns_total=int(n_columns_total),
                n_columns_skipped_masked=int(n_columns_skipped_masked),
                window_group_counts=window_group_counts,
                gc_min_freqs_base=gc_min_freqs_base,
                gc_min_freqs_required=gc_min_freqs_required,
                gc_freq_padding=("neighbors" if is_gc_call else None),
                **(
                    {"trgc_notch_handling": TRGC_NOTCH_HANDLING[notch_interp_method]}
                    if has_gc_notch
                    else {}
                ),
                **pair_meta,
            ),
        )

    metadata_by_method = {
        method_input: _build_metadata(method_input) for method_input in method_inputs
    }
    metadata_out: Any = (
        metadata_by_method[method_inputs[0]]
        if len(method_inputs) == 1
        else metadata_by_method
    )
    if return_task_description:
        return task_description, metadata_out

    # Pool tasks return chunk-sized blocks and never own a full output tensor.
    # The legacy complete-output path retains the accumulator contract.
    data_accum = None
    if not return_task_blocks:
        data_accum = {
            method_input: np.full(
                (n_times_tfr, n_pairs, freqs.size),
                np.nan,
                dtype=(
                    np.complex128
                    if method_use_by_input[method_input] == "cohy"
                    and output_components[method_input] is None
                    else float
                ),
            )
            for method_input in method_inputs
        }

    results = Parallel(n_jobs=int(outer_n_jobs), backend=str(outer_backend))(
        delayed(_run_one_group)(
            out_idx=out_idx,
            keep_pos=keep_pos,
            half_s=half,
            padding_s=padding_s,
            valid_mask=valid_mask,
            freqs_sub=freqs[call_idx],
            n_cycles_sub=n_cycles[call_idx],
            gc_order=group_counts.get("gc_n_lags", int(gc_n_lags)),
            clean_mask_sub=(~notch_mask[call_idx] if has_gc_notch else None),
        )
        for (
            _group_id,
            out_idx,
            call_idx,
            keep_pos,
            half,
            padding_s,
            valid_mask,
            group_counts,
        ) in groups_spec
    )

    task_blocks: list[dict[str, Any]] = []
    for group_spec, result in zip(groups_spec, results):
        group_id = int(group_spec[0])
        out_idx, data_by_method, con, valid_mask = result
        if not data_by_method:
            continue
        time_idx = np.flatnonzero(valid_mask)
        for method_input, values in data_by_method.items():
            if values.shape != (time_idx.size, n_pairs, out_idx.size):
                raise RuntimeError(
                    f"Connectivity data shape mismatch: got {values.shape}, expected "
                    f"({time_idx.size}, {n_pairs}, {out_idx.size})."
                )
            if data_accum is not None:
                data_accum[method_input][
                    np.ix_(time_idx, np.arange(n_pairs), out_idx)
                ] = values
        task_blocks.append(
            {
                "group_id": group_id,
                "time_indices": time_idx,
                "frequency_indices": np.asarray(out_idx, dtype=int),
                "data": data_by_method,
            }
        )
        if return_connectivity_objects and con is not None:
            con_objs.append(con)

    if return_task_blocks:
        return task_blocks, metadata_out

    conn_by_method = {
        method_input: np.transpose(values, (1, 2, 0))[np.newaxis, ...]
        for method_input, values in data_accum.items()
    }
    unusable_counts = {
        method_input: int(np.sum(~np.any(np.isfinite(values), axis=(0, 1, 3))))
        for method_input, values in conn_by_method.items()
    }
    unusable_counts = {
        method_input: count
        for method_input, count in unusable_counts.items()
        if count > 0
    }
    if unusable_counts:
        if len(method_inputs) == 1:
            message = (
                "Connectivity contains "
                f"{next(iter(unusable_counts.values()))} frequency entries "
                "with no usable output centers; they remain NaN."
            )
        else:
            summary = ", ".join(
                f"{method_input}={count}"
                for method_input, count in unusable_counts.items()
            )
            message = (
                "Connectivity contains frequency entries with no usable output "
                f"centers by estimator ({summary}); they remain NaN."
            )
        warnings.warn(message, UserWarning, stacklevel=2)

    conn_out: Any = (
        conn_by_method[method_inputs[0]] if len(method_inputs) == 1 else conn_by_method
    )

    if return_connectivity_objects:
        return conn_out, metadata_out, con_objs
    return conn_out, metadata_out
