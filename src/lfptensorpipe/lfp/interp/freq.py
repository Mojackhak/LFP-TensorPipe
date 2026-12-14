"""Frequency-axis interpolation for LFP tensors.

This module fills "holes" on a full frequency grid (freqs_out) using values
computed on a reduced grid (freqs_in), typically after removing notch-overlapping
frequency bins.

Design principles (practical and boring, as it should be):
- Missing bins are derived ONLY from (freqs_in vs freqs_out). No notch metadata
  is required for the interpolation itself.
- If freqs_in is a strict subset of freqs_out (within a tight tolerance), we can
  identify missing bins and optionally apply smoothing only on those missing bins.
- If freqs_in is NOT a subset of freqs_out, we either:
    (a) raise, or
    (b) fall back to a pure resampling interpolation onto freqs_out.
"""

from __future__ import annotations

import copy
import warnings
from typing import Any, Dict, Literal

import numpy as np

from .methods import interp_linear_1d, interp_pchip_1d
from lfptensorpipe.utils.transforms import (
    TransformMode,
    TransformPolicy,
    apply_transform_array,
    attach_transform_policy,
    get_transform_pair,
)

InterpMethod = Literal["linear", "savgol", "pchip"]
OnMismatch = Literal["raise", "interpolate"]


def _validate_freq_grid(freqs: np.ndarray, *, name: str) -> np.ndarray:
    """Validate a 1D, strictly increasing, finite frequency grid."""
    f = np.asarray(freqs, dtype=float).ravel()
    if f.ndim != 1 or f.size < 2:
        raise ValueError(f"{name} must be a 1D array with at least 2 elements.")
    if np.any(~np.isfinite(f)):
        raise ValueError(f"{name} must be finite (no NaN/inf).")
    if not np.all(np.diff(f) > 0):
        raise ValueError(f"{name} must be strictly increasing.")
    return f


def _default_match_tol_hz(freqs_out: np.ndarray) -> float:
    """A tight default tolerance for matching freqs_in to freqs_out (Hz)."""
    fout = _validate_freq_grid(freqs_out, name="freqs_out")
    step = float(np.median(np.diff(fout)))
    # Tight tolerance: enough for floating-point round-off, not enough for "half a bin".
    return max(1e-12, 1e-6 * step)


def _subset_indices_or_none(
    freqs_in: np.ndarray,
    freqs_out: np.ndarray,
    *,
    tol_hz: float | None = None,
) -> np.ndarray | None:
    """Return indices mapping freqs_in -> freqs_out if subset; else None.

    The mapping is 1-to-1 and strictly increasing.

    This is intentionally strict: if the grids do not align, any attempt to
    "copy back" or compute a set difference will be ambiguous and may create
    spurious bumps/steps.
    """
    fin = _validate_freq_grid(freqs_in, name="freqs_in")
    fout = _validate_freq_grid(freqs_out, name="freqs_out")

    if tol_hz is None:
        tol_hz = _default_match_tol_hz(fout)
    tol_hz = float(tol_hz)
    if tol_hz <= 0:
        raise ValueError("tol_hz must be > 0.")

    idx = np.empty(fin.size, dtype=int)
    last = -1

    for i, f in enumerate(fin):
        j = int(np.searchsorted(fout, f, side="left"))

        # Candidate indices: j-1 and j (if in range)
        cand: list[int] = []
        if 0 <= j - 1 < fout.size:
            cand.append(j - 1)
        if 0 <= j < fout.size:
            cand.append(j)

        if not cand:
            return None

        k = min(cand, key=lambda kk: abs(float(fout[kk] - f)))
        if abs(float(fout[k] - f)) > tol_hz:
            return None

        if k <= last:
            return None

        idx[i] = k
        last = k

    return idx


def diff_freq_grids(
    freqs_in: np.ndarray,
    freqs_out: np.ndarray,
    *,
    tol_hz: float | None = None,
) -> Dict[str, Any]:
    """Compare two frequency grids and compute missing bins (freqs_out \\ freqs_in).

    Returns a dict with:
      - is_subset: bool
      - keep_out_idx: np.ndarray | None
      - missing_out_idx: np.ndarray | None
      - missing_freqs: np.ndarray | None
      - tol_hz: float
    """
    x_in = _validate_freq_grid(freqs_in, name="freqs_in")
    x_out = _validate_freq_grid(freqs_out, name="freqs_out")

    if tol_hz is None:
        tol_hz = _default_match_tol_hz(x_out)

    keep_out_idx = _subset_indices_or_none(x_in, x_out, tol_hz=tol_hz)
    if keep_out_idx is None:
        return {
            "is_subset": False,
            "keep_out_idx": None,
            "missing_out_idx": None,
            "missing_freqs": None,
            "tol_hz": float(tol_hz),
        }

    keep_mask = np.zeros(x_out.size, dtype=bool)
    keep_mask[keep_out_idx] = True
    missing_out_idx = np.flatnonzero(~keep_mask)
    return {
        "is_subset": True,
        "keep_out_idx": keep_out_idx,
        "missing_out_idx": missing_out_idx,
        "missing_freqs": x_out[missing_out_idx],
        "tol_hz": float(tol_hz),
    }


def _normalize_savgol_params(
    n: int,
    *,
    window_length: int,
    polyorder: int,
) -> tuple[int, int]:
    """Auto-adjust Savitzky-Golay parameters to valid values."""
    if n < 3:
        raise ValueError("Need at least 3 frequency bins for Savitzky-Golay.")

    w = int(window_length)
    p = int(polyorder)

    if p < 0:
        raise ValueError("savgol polyorder must be >= 0.")
    if w < 3:
        w = 3
    if w % 2 == 0:
        w += 1
    if w > n:
        w = n if (n % 2 == 1) else (n - 1)
    if w < (p + 2):
        p = max(0, w - 2)

    return w, p


def interior_gaps(keep):
    """Yield each bracketed missing run and its consecutive measured PCHIP donors."""
    kept = np.flatnonzero(keep)
    for index in np.flatnonzero(np.diff(kept) > 1):
        left, right = kept[index : index + 2]
        donors = [left, right]
        if left > 0 and keep[left - 1]:
            donors.insert(0, left - 1)
        if right + 1 < len(keep) and keep[right + 1]:
            donors.append(right + 1)
        yield int(left + 1), int(right), np.asarray(donors)


def equal_width_donors(keep, start, stop):
    """Inclusive endpoint pairs for the immediately adjacent clean donor segments."""
    width = stop - start + 2
    return tuple(
        (left, left + width - 1)
        for left in (start - width, stop)
        if left >= 0 and left + width <= len(keep) and keep[left : left + width].all()
    )


def spectral_ar_context(keep, start, stop):
    """Equal consecutive model-grid support available for a spectral AR gap."""
    target = min(16, max(6, 2 * (stop - start)))
    left = keep[max(0, start - target) : start][::-1]
    right = keep[stop : stop + target]
    # Accumulated AND counts the consecutive True prefix of each flank.
    return int(
        min(
            np.logical_and.accumulate(left).sum(),
            np.logical_and.accumulate(right).sum(),
        )
    )


def fill_fixed_frequency_gaps(
    values, coords, keep, *, axis, method, transform_mode="none"
):
    """Insert missing bins, copying measured bins and propagating invalid donors."""
    measured = np.moveaxis(values, axis, -1)
    output = np.full(
        (*measured.shape[:-1], len(coords)),
        np.nan,
        dtype=np.result_type(measured.dtype, float),
    )
    rows = output.reshape(-1, len(coords))
    rows[:, keep] = measured.reshape(len(rows), measured.shape[-1])
    forward, inverse = get_transform_pair(transform_mode)
    if method not in ("linear", "pchip"):
        raise ValueError(f"Unsupported scalar gap method: {method}")
    interp = interp_pchip_1d if method == "pchip" else interp_linear_1d
    for start, stop, donors in interior_gaps(keep):
        if method == "linear":
            donors = np.array([start - 1, stop])
        samples = forward(rows[:, donors])
        finite = np.isfinite(samples).all(axis=1)
        if finite.any():
            rows[finite, start:stop] = inverse(
                interp(coords[donors], samples[finite], coords[start:stop])
            )
    return np.moveaxis(output, -1, axis)


def _interpolate_subset(data, freqs_out, mapping, axis, transform_mode, method):
    if not mapping["is_subset"]:
        raise ValueError("PCHIP notch interpolation requires a subset frequency grid.")
    keep = np.ones(len(freqs_out), dtype=bool)
    keep[mapping["missing_out_idx"]] = False
    return fill_fixed_frequency_gaps(
        data,
        np.asarray(freqs_out),
        keep,
        axis=axis,
        method=method,
        transform_mode=transform_mode,
    )


def interpolate_freq_axis(
    tensor: np.ndarray,
    *,
    freqs_in: np.ndarray,
    freqs_out: np.ndarray,
    axis: int,
    method: InterpMethod = "linear",
    savgol_window: int = 11,
    savgol_polyorder: int = 2,
    freq_match_tol_hz: float | None = None,
    on_mismatch: OnMismatch = "raise",
) -> np.ndarray:
    """Interpolate a tensor from freqs_in to freqs_out along one axis.

    Semantics:
      - method="linear": piecewise-linear interpolation onto freqs_out only
        within each series' finite input-frequency interval. Outputs outside
        that closed interval remain NaN.
      - method="pchip": reconstruct interior subset gaps with fixed finite donors.
      - method="savgol": linear interpolation first; then apply Savitzky-Golay
        smoothing ONLY to bins that are missing in freqs_in and lie within the
        same finite input-frequency interval (requires subset match).

    Matched frequencies use the target coordinates, including endpoints within
    the matching tolerance. Integer and boolean inputs produce floating-point
    output so interpolated fractions and missing support can be represented.

    If an input center cannot be matched to the target grid within the tolerance:
      - on_mismatch="raise": both linear and Savitzky-Golay interpolation raise ValueError.
      - on_mismatch="interpolate": fall back to pure linear interpolation. If
        method="savgol", we warn and still fall back to pure linear interpolation,
        because "missing-bin-only smoothing" is undefined without subset matching.
    """
    x_in = _validate_freq_grid(freqs_in, name="freqs_in")
    x_out = _validate_freq_grid(freqs_out, name="freqs_out")

    axis_i = int(axis)
    if axis_i < 0:
        axis_i += tensor.ndim
    if axis_i < 0 or axis_i >= tensor.ndim:
        raise ValueError("axis is out of bounds for tensor.")
    if tensor.shape[axis_i] != x_in.size:
        raise ValueError("tensor frequency axis length must match freqs_in.")

    info = diff_freq_grids(x_in, x_out, tol_hz=freq_match_tol_hz)
    is_subset = bool(info["is_subset"])
    if is_subset:
        x_in = x_out[info["keep_out_idx"]]
    elif on_mismatch == "raise":
        raise ValueError(
            "freqs_in must be a subset of freqs_out within the matching tolerance. "
            "Set on_mismatch='interpolate' to resample onto a different grid."
        )
    if method == "pchip" or (method == "linear" and is_subset):
        data = np.asarray(tensor)
        filled = _interpolate_subset(data, x_out, info, axis_i, "none", method)
        return (
            filled.astype(data.dtype, copy=False) if data.dtype.kind == "f" else filled
        )
    if method == "savgol" and not is_subset:
        warnings.warn(
            "freqs_in is not a subset of freqs_out; falling back to pure linear interpolation "
            "(no missing-bin-only Savitzky-Golay smoothing).",
            category=RuntimeWarning,
            stacklevel=2,
        )
        method_eff: InterpMethod = "linear"
    else:
        method_eff = method

    # Bring frequency axis to last dimension and flatten all other dimensions.
    data = np.moveaxis(np.asarray(tensor), axis_i, -1)
    orig_shape = data.shape
    n_freq_in = orig_shape[-1]
    n_series = int(np.prod(orig_shape[:-1]))
    y_in = data.reshape(n_series, n_freq_in)

    # Interpolate each series independently.
    y_out = np.full((n_series, x_out.size), np.nan, dtype=float)
    for i in range(n_series):
        yi = y_in[i]
        if method == "linear":
            y_out[i] = np.interp(x_out, x_in, np.where(np.isfinite(yi), yi, np.nan), left=np.nan, right=np.nan)
            continue
        finite = np.isfinite(yi)
        if int(np.sum(finite)) < 2:
            continue
        x_finite = x_in[finite]
        bounded = (x_out >= x_finite[0]) & (x_out <= x_finite[-1])
        y_out[i, bounded] = interp_linear_1d(
            x_finite,
            yi[finite],
            x_out[bounded],
        )

    if method_eff == "savgol":
        from scipy.signal import savgol_filter

        missing_idx = np.asarray(info["missing_out_idx"], dtype=int)
        if missing_idx.size > 0:
            missing_mask = np.zeros(x_out.size, dtype=bool)
            missing_mask[missing_idx] = True
            for i in range(n_series):
                bounded_idx = np.flatnonzero(np.isfinite(y_out[i]))
                if bounded_idx.size < 3:
                    continue
                replace_idx = bounded_idx[missing_mask[bounded_idx]]
                if replace_idx.size == 0:
                    continue
                w, p = _normalize_savgol_params(
                    int(bounded_idx.size),
                    window_length=savgol_window,
                    polyorder=savgol_polyorder,
                )
                y_sg = savgol_filter(
                    y_out[i, bounded_idx],
                    window_length=w,
                    polyorder=p,
                    axis=-1,
                    mode="interp",
                )
                # Replace ONLY missing bins with the smoothed estimate.
                replace_positions = np.searchsorted(bounded_idx, replace_idx)
                y_out[i, replace_idx] = y_sg[replace_positions]
    elif method_eff != "linear":
        raise ValueError("method must be 'linear', 'pchip', or 'savgol'.")

    out = y_out.reshape(*orig_shape[:-1], x_out.size)
    out = np.moveaxis(out, -1, axis_i)
    if np.issubdtype(data.dtype, np.integer) or data.dtype == np.bool_:
        return out
    return out.astype(data.dtype, copy=False)


def interpolate_freq_axis_transformed(
    tensor: np.ndarray,
    *,
    freqs_in: np.ndarray,
    freqs_out: np.ndarray,
    axis: int,
    method: InterpMethod = "linear",
    transform_mode: TransformMode = "none",
    savgol_window: int = 11,
    savgol_polyorder: int = 2,
    freq_match_tol_hz: float | None = None,
    on_mismatch: OnMismatch = "raise",
) -> np.ndarray:
    """Transform -> interpolate -> inverse-transform along the frequency axis.

    This is the safe way to do "interpolate in dB/log domain but return to linear".

    Args:
        tensor: N-D array.
        freqs_in: Frequency grid corresponding to tensor on `axis`.
        freqs_out: Target full frequency grid.
        axis: Frequency axis index (can be negative, e.g., -2).
        method: "linear", "pchip", or "savgol" (see interpolate_freq_axis).
        transform_mode: Transform mode applied BEFORE interpolation and inverted AFTER.
        savgol_window/polyorder: used only if method="savgol".
        freq_match_tol_hz/on_mismatch: passed through to interpolate_freq_axis.

    Returns:
        Tensor interpolated onto freqs_out, returned in the ORIGINAL domain.
    """
    if transform_mode == "none":
        return interpolate_freq_axis(
            tensor,
            freqs_in=freqs_in,
            freqs_out=freqs_out,
            axis=axis,
            method=method,
            savgol_window=savgol_window,
            savgol_polyorder=savgol_polyorder,
            freq_match_tol_hz=freq_match_tol_hz,
            on_mismatch=on_mismatch,
        )

    if method in {"linear", "pchip"}:
        mapping = diff_freq_grids(freqs_in, freqs_out, tol_hz=freq_match_tol_hz)
        if method == "pchip" or mapping["is_subset"]:
            return _interpolate_subset(
                np.asarray(tensor, dtype=float), freqs_out, mapping, axis, transform_mode, method
            )

    forward, inverse = get_transform_pair(transform_mode)

    # Transform in float to avoid dtype traps; preserve NaNs naturally.
    x = np.asarray(tensor, dtype=float)
    x_t = forward(x)

    y_t = interpolate_freq_axis(
        x_t,
        freqs_in=freqs_in,
        freqs_out=freqs_out,
        axis=axis,
        method=method,
        savgol_window=savgol_window,
        savgol_polyorder=savgol_polyorder,
        freq_match_tol_hz=freq_match_tol_hz,
        on_mismatch=on_mismatch,
    )

    y = inverse(np.asarray(y_t, dtype=float))

    # Return float in general; if you really want original dtype, cast outside explicitly.
    return y


def interpolate_tensor_with_metadata_transformed(
    tensor: np.ndarray,
    metadata: Dict[str, Any],
    *,
    freqs_out: np.ndarray,
    axis: int,
    method: InterpMethod = "linear",
    transform_mode: TransformMode = "none",
    savgol_window: int = 11,
    savgol_polyorder: int = 2,
    freq_match_tol_hz: float | None = None,
    on_mismatch: OnMismatch = "raise",
) -> tuple[np.ndarray, Dict[str, Any]]:
    """Transform -> interpolate -> inverse-transform, and update metadata freq axis.

    Requirements:
        metadata["axes"]["freq"] must exist.
    """
    if "axes" not in metadata or "freq" not in metadata["axes"]:
        raise ValueError("metadata must contain metadata['axes']['freq'].")

    if transform_mode is None:
        transform_mode = "none"

    freqs_in = np.asarray(metadata["axes"]["freq"], dtype=float)

    tensor_i = interpolate_freq_axis_transformed(
        tensor,
        freqs_in=freqs_in,
        freqs_out=freqs_out,
        axis=axis,
        method=method,
        transform_mode=transform_mode,
        savgol_window=savgol_window,
        savgol_polyorder=savgol_polyorder,
        freq_match_tol_hz=freq_match_tol_hz,
        on_mismatch=on_mismatch,
    )

    meta_i = _interpolation_metadata(
        metadata,
        freqs_in,
        freqs_out,
        axis,
        method,
        transform_mode,
        freq_match_tol_hz,
        savgol_window,
        savgol_polyorder,
    )
    return tensor_i, meta_i


def _interpolation_metadata(
    metadata,
    freqs_in,
    freqs_out,
    axis,
    method,
    transform_mode,
    freq_match_tol_hz=None,
    savgol_window=11,
    savgol_polyorder=2,
):
    meta_i: Dict[str, Any] = copy.deepcopy(metadata)
    meta_i.setdefault("axes", {})
    meta_i["axes"]["freq"] = np.asarray(freqs_out, dtype=float)

    # Update stored shape if present.
    if "shape" in meta_i["axes"] and meta_i["axes"]["shape"] is not None:
        shp = list(meta_i["axes"]["shape"])
        ax = int(axis)
        if ax < 0:
            ax += len(shp)
        if 0 <= ax < len(shp):
            shp[ax] = int(np.asarray(freqs_out).size)
            meta_i["axes"]["shape"] = tuple(int(x) for x in shp)

    # Bookkeeping for QC/debug.
    info = diff_freq_grids(freqs_in, freqs_out, tol_hz=freq_match_tol_hz)
    meta_i.setdefault("params", {})
    meta_i["params"]["freqs_compute"] = np.asarray(freqs_in, dtype=float)
    meta_i["params"]["freqs_full"] = np.asarray(freqs_out, dtype=float)
    meta_i["params"]["interp_method"] = str(method)
    meta_i["params"]["freq_match_tol_hz"] = float(info["tol_hz"])
    meta_i["params"]["freqs_in_is_subset_of_freqs_out"] = bool(info["is_subset"])
    meta_i["params"]["missing_out_idx"] = (
        None
        if info["missing_out_idx"] is None
        else np.asarray(info["missing_out_idx"], dtype=int)
    )
    meta_i["params"]["missing_freqs_hz"] = (
        None
        if info["missing_freqs"] is None
        else np.asarray(info["missing_freqs"], dtype=float)
    )

    meta_i["params"]["interp_transform_mode"] = str(transform_mode)
    if method == "savgol":
        meta_i["params"]["savgol_window"] = int(savgol_window)
        meta_i["params"]["savgol_polyorder"] = int(savgol_polyorder)

    return meta_i


def interpolate_tensor_with_metadata_policy(
    tensor: np.ndarray,
    metadata: Dict[str, Any],
    *,
    freqs_out: np.ndarray,
    axis: int,
    policy: TransformPolicy,
    method: InterpMethod = "linear",
    savgol_window: int = 11,
    savgol_polyorder: int = 2,
    freq_match_tol_hz: float | None = None,
    on_mismatch: OnMismatch = "raise",
) -> tuple[np.ndarray, Dict[str, Any]]:
    """Interpolate in the domain declared by a value-transform policy."""

    interpolation_mode: TransformMode = (
        policy.mode if policy.interpolation_domain == "transformed" else "none"
    )
    tensor_i, meta_i = interpolate_tensor_with_metadata_transformed(
        tensor,
        metadata,
        freqs_out=freqs_out,
        axis=axis,
        method=method,
        transform_mode=interpolation_mode,
        savgol_window=savgol_window,
        savgol_polyorder=savgol_polyorder,
        freq_match_tol_hz=freq_match_tol_hz,
        on_mismatch=on_mismatch,
    )
    if policy.tensor_storage_domain == "transformed":
        tensor_i = apply_transform_array(tensor_i, mode=policy.mode)
    return tensor_i, attach_transform_policy(meta_i, policy)
