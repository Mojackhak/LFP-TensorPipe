"""TRGC connectivity tensor runners."""

from __future__ import annotations

from lfptensorpipe.lfp import accelerator
from lfptensorpipe.lfp.connectivity.gc_csd import TRGC_NOTCH_HANDLING
from lfptensorpipe.lfp.interp.registry import notch_method

from ..cancellation import (
    BuildTensorCancellationRequested,
    raise_if_tensor_cancellation_requested,
)
from ..task_progress import publish_metric

from copy import deepcopy
from itertools import permutations
import os
from pathlib import Path
from typing import Any
import warnings

import numpy as np

from lfptensorpipe.app.path_resolver import PathResolver, RecordContext
from lfptensorpipe.app.preproc_service import (
    preproc_step_log_path,
    preproc_step_raw_path,
)
from lfptensorpipe.app.runlog_store import indicator_from_log
from lfptensorpipe.io.pkl_io import load_pkl, save_pkl
from lfptensorpipe.lfp.connectivity import (
    CONNECTIVITY_PADDING_MODE,
)
from lfptensorpipe.lfp.connectivity.lag import DEFAULT_GC_LAG_MS

from lfptensorpipe.app.shared.atomic_outputs import (
    write_outputs_atomically as _write_output_set_atomically,
)
from lfptensorpipe.app.shared.generation_lineage import (
    GENERATION_RECEIPT_SEMANTICS,
    GENERATION_RECEIPT_SEMANTICS_KEY,
)
from ..coercion import _normalize_metric_method
from ..frequency import (
    ESTIMATOR_MASK_SUPPORT_SEMANTICS,
    _apply_dynamic_edge_mask_strict,
    _build_frequency_grid,
    _connectivity_consumed_support_radii_seconds,
    _compute_mask_radii_seconds,
    _compute_notch_intervals,
    _cut_frequency_grid_by_intervals,
    _effective_n_jobs_payload,
    _expand_notch_radii,
    load_tensor_filter_inheritance,
    build_tensor_metric_notch_payload,
    validate_trgc_notch_bounds_on_grid,
)
from ..logging import (
    TENSOR_RUN_ID_ENV,
    write_metric_config as _write_metric_config,
    write_metric_log as _write_metric_log,
    write_metric_log_to_path as _write_metric_log_to_path,
)
from ..lineage import (
    require_tensor_input_generation_unchanged,
    tensor_input_generations_from_environment,
    trgc_runner_entry,
)
from ..params import TENSOR_METRICS_BY_KEY
from ..paths import (
    tensor_metric_config_path,
    tensor_metric_log_path,
    tensor_metric_tensor_path,
)
from ..selectors import (
    normalize_selected_pairs,
    select_usable_channels,
    select_usable_pairs,
    tensor_channel_inventory_from_raw,
)
from ..trgc_lag import (
    gc_lag_plan_signature,
    migrate_trgc_lag_params,
    trgc_grid_lag_params,
    trgc_lag_receipt,
)

TRGC_GC_BACKEND_PLAN_KEY = "trgc_gc_backend"
TRGC_GC_TR_BACKEND_PLAN_KEY = "trgc_gc_tr_backend"
TRGC_FINALIZE_PLAN_KEY = "trgc"
TRGC_BACKEND_METHODS = ("gc", "gc_tr")
_TRGC_NUMPY_DET_WARNING_MESSAGE = r"invalid value encountered in det"
_TRGC_NUMPY_DET_WARNING_MODULE = r"numpy\.linalg\._linalg"


def _write_outputs_atomically(outputs):
    return _write_output_set_atomically(
        outputs,
        precommit_check=require_tensor_input_generation_unchanged,
    )


def _normalize_backend_tensor(
    tensor: np.ndarray,
    *,
    metric_label: str,
    backend_method: str,
) -> np.ndarray:
    tensor4d = np.asarray(tensor, dtype=float)
    if tensor4d.ndim == 3:
        tensor4d = tensor4d[None, ...]
    if tensor4d.ndim != 4:
        raise ValueError(
            f"Unexpected {metric_label} tensor shape from backend '{backend_method}': {tensor4d.shape}"
        )
    return tensor4d


def _normalize_pair_axis(
    metadata: dict[str, Any],
    *,
    expected_size: int,
    metric_label: str,
    backend_method: str,
) -> list[tuple[str, str]]:
    pair_axis = (metadata.get("axes", {}) or {}).get("channel", [])
    pair_names: list[tuple[str, str]] = []
    for item in list(pair_axis):
        if isinstance(item, np.ndarray):
            item = item.tolist()
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(
                f"{metric_label} backend '{backend_method}' returned invalid directed pair metadata: {item!r}"
            )
        pair_names.append((str(item[0]), str(item[1])))
    if len(pair_names) != int(expected_size):
        raise ValueError(
            f"{metric_label} backend '{backend_method}' pair axis length mismatch: "
            f"{len(pair_names)} != {int(expected_size)}."
        )
    return pair_names


def _close_directed_pairs(
    requested_pairs: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    pairs_compute: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for seed, target in requested_pairs:
        pair = (str(seed), str(target))
        if pair not in seen:
            seen.add(pair)
            pairs_compute.append(pair)
    for seed, target in requested_pairs:
        recip = (str(target), str(seed))
        if recip not in seen:
            seen.add(recip)
            pairs_compute.append(recip)
    return pairs_compute


def _serialize_pairs(pairs: list[tuple[str, str]]) -> list[list[str]]:
    return [[str(seed), str(target)] for seed, target in pairs]


def _select_pair_axis(
    tensor: np.ndarray,
    metadata: dict[str, Any],
    *,
    pair_names_full: list[tuple[str, str]],
    pair_names_keep: list[tuple[str, str]],
) -> tuple[np.ndarray, dict[str, Any]]:
    idx_of = {pair: idx for idx, pair in enumerate(pair_names_full)}
    missing = [pair for pair in pair_names_keep if pair not in idx_of]
    if missing:
        raise ValueError(f"Missing directed pairs in TRGC backend output: {missing}")
    keep_idx = np.asarray([idx_of[pair] for pair in pair_names_keep], dtype=int)
    tensor_keep = np.take(np.asarray(tensor, dtype=float), keep_idx, axis=1)

    metadata_keep = deepcopy(metadata)
    axes = dict(metadata_keep.get("axes", {}) or {})
    axes["channel"] = list(pair_names_keep)
    axes["shape"] = tensor_keep.shape
    metadata_keep["axes"] = axes
    return tensor_keep, metadata_keep


def _derive_trgc_tensor(
    gc_tensor: np.ndarray,
    gc_metadata: dict[str, Any],
    gc_tr_tensor: np.ndarray,
    gc_tr_metadata: dict[str, Any],
    *,
    requested_pairs: list[tuple[str, str]],
    compute_pairs: list[tuple[str, str]],
) -> tuple[np.ndarray, dict[str, Any]]:
    from lfptensorpipe.lfp.connectivity.utils import (
        swap_reciprocal_pairs_on_channel_axis,
    )

    pair_names_gc = _normalize_pair_axis(
        gc_metadata,
        expected_size=gc_tensor.shape[1],
        metric_label="TRGC",
        backend_method="gc",
    )
    pair_names_gc_tr = _normalize_pair_axis(
        gc_tr_metadata,
        expected_size=gc_tr_tensor.shape[1],
        metric_label="TRGC",
        backend_method="gc_tr",
    )
    if pair_names_gc != pair_names_gc_tr:
        raise ValueError(
            "TRGC backend pair axes do not match between 'gc' and 'gc_tr'."
        )
    if pair_names_gc != compute_pairs:
        raise ValueError(
            "TRGC backend pair axis does not match the requested compute pair order."
        )
    if gc_tensor.shape != gc_tr_tensor.shape:
        raise ValueError(
            f"TRGC backend tensor shape mismatch: {gc_tensor.shape} != {gc_tr_tensor.shape}."
        )

    net_gc = gc_tensor - swap_reciprocal_pairs_on_channel_axis(gc_tensor, pair_names_gc)
    net_gc_tr = gc_tr_tensor - swap_reciprocal_pairs_on_channel_axis(
        gc_tr_tensor, pair_names_gc
    )
    trgc_tensor = np.asarray(net_gc - net_gc_tr, dtype=float)

    trgc_tensor, trgc_metadata = _select_pair_axis(
        trgc_tensor,
        gc_metadata,
        pair_names_full=pair_names_gc,
        pair_names_keep=requested_pairs,
    )
    params = dict(trgc_metadata.get("params", {}) or {})
    params.update(
        {
            "method": "trgc",
            "method_internal": "trgc",
            "time_reversed": False,
            "connectivity_metric": "trgc",
            "backend_methods": ["gc", "gc_tr"],
            "pairs_requested": list(requested_pairs),
            "pairs_compute": list(compute_pairs),
        }
    )
    trgc_metadata["params"] = params
    return trgc_tensor, trgc_metadata


def _validate_backend_method(backend_method: str) -> str:
    normalized = str(backend_method)
    if normalized not in TRGC_BACKEND_METHODS:
        raise ValueError(f"Unsupported TRGC backend method: {backend_method!r}")
    return normalized


def _trgc_metric_dir(resolver: Any, *, create: bool = False) -> Path:
    return tensor_metric_tensor_path(resolver, "trgc", create=create).parent


def _trgc_backend_tensor_path(
    resolver: Any, backend_method: str, *, create: bool = False
) -> Path:
    normalized = _validate_backend_method(backend_method)
    metric_dir = _trgc_metric_dir(resolver, create=create)
    return metric_dir / f"_{normalized}_backend.pkl"


def _trgc_backend_log_path(
    resolver: Any, backend_method: str, *, create: bool = False
) -> Path:
    normalized = _validate_backend_method(backend_method)
    metric_dir = _trgc_metric_dir(resolver, create=create)
    return metric_dir / f"_{normalized}_backend_log.json"


def _prepare_trgc_backend_inputs(
    context: RecordContext,
    *,
    low_freq: float,
    high_freq: float,
    step_hz: float,
    mask_edge_effects: bool,
    bands: list[dict[str, Any]],
    selected_channels: list[str] | None,
    selected_pairs: list[tuple[str, str]] | None,
    time_resolution_s: float,
    hop_s: float,
    method: str,
    mt_time_bandwidth_product: float,
    mt_min_cycles: float,
    mt_max_cycles: float | None,
    min_cycles: float | None,
    max_cycles: float | None,
    gc_n_lags: int | None = None,
    gc_lag_ms: float | None = None,
    gc_lag_conversion: dict[str, Any] | None = None,
    group_by_samples: bool,
    round_ms: float,
    notches: Any = None,
    notch_radii: Any = 2.0,
    notch_interp_method: str = "linear",
    read_raw_fif_fn=None,
    normalize_selected_pairs_fn=None,
    compute_notch_intervals_fn=None,
) -> dict[str, Any]:
    resolver = PathResolver(context)
    metric_label = TENSOR_METRICS_BY_KEY["trgc"].display_name
    input_path = preproc_step_raw_path(resolver, "finish", create=False)
    inheritance = load_tensor_filter_inheritance(context)
    notch_method("trgc", {"notch_interp_method": notch_interp_method})
    runtime_notch_payload = build_tensor_metric_notch_payload(
        notches,
        notch_radii,
    )
    runtime_notches = tuple(float(item) for item in runtime_notch_payload["notches"])
    runtime_notch_radii = _expand_notch_radii(
        runtime_notch_payload["notch_radii"],
        len(runtime_notches),
    )

    if indicator_from_log(preproc_step_log_path(resolver, "finish", create=False)) != "green":
        raise ValueError("Missing green preproc finish log.")
    if not input_path.exists():
        raise ValueError("Missing preproc finish raw input.")

    if read_raw_fif_fn is None:
        import mne

        read_raw_fif = mne.io.read_raw_fif
    else:
        read_raw_fif = read_raw_fif_fn

    raw = read_raw_fif(str(input_path), preload=False, verbose="ERROR")
    try:
        inventory = tensor_channel_inventory_from_raw(raw)
        available_channels = set(inventory.usable_channels)
        if selected_pairs is None:
            picks, _excluded_channels = select_usable_channels(
                selected_channels,
                inventory=inventory,
            )
            if len(picks) < 2:
                raise ValueError(f"{metric_label} requires at least 2 valid channels.")
            pairs_requested = list(permutations(picks, 2))
        else:
            usable_pairs, _excluded_pairs = select_usable_pairs(
                selected_pairs,
                inventory=inventory,
            )
            pairs_requested = (normalize_selected_pairs_fn or normalize_selected_pairs)(
                usable_pairs,
                available_channels=available_channels,
                directed=True,
            )
            if not pairs_requested:
                raise ValueError(
                    f"No valid selected directed pairs available for {metric_label}."
                )
            picks = [
                name
                for name in inventory.usable_channels
                if any(name in pair for pair in pairs_requested)
            ]
            if len(picks) < 2:
                raise ValueError(f"{metric_label} requires at least 2 valid channels.")
    except Exception:
        if hasattr(raw, "close"):
            raw.close()
        raise

    pairs_compute = _close_directed_pairs(pairs_requested)
    nyquist = float(raw.info["sfreq"]) / 2.0
    applied_high = min(float(high_freq), nyquist)
    if applied_high <= float(low_freq):
        raise ValueError("High frequency is invalid for current Nyquist frequency.")

    freqs_full = _build_frequency_grid(low_freq, applied_high, step_hz)
    if gc_lag_ms is None and gc_n_lags is not None:
        lag_params: dict[str, Any] = {"gc_n_lags": gc_n_lags}
    else:
        lag_params = {
            "gc_lag_ms": DEFAULT_GC_LAG_MS if gc_lag_ms is None else gc_lag_ms,
            "gc_lag_conversion": gc_lag_conversion,
        }
    try:
        migrate_trgc_lag_params(lag_params, frequencies_hz=freqs_full)
    except ValueError:
        if hasattr(raw, "close"):
            raw.close()
        raise
    notch_intervals = (compute_notch_intervals_fn or _compute_notch_intervals)(
        low_freq=low_freq,
        high_freq=applied_high,
        notches=runtime_notches,
        notch_radii=runtime_notch_radii,
    )
    notch_intervals = validate_trgc_notch_bounds_on_grid(freqs_full, notch_intervals)
    freqs_compute = freqs_full
    interpolation_applied = False
    if notch_intervals:
        freqs_compute, removed_mask = _cut_frequency_grid_by_intervals(
            freqs_full, notch_intervals
        )
        interpolation_applied = bool(np.any(removed_mask))

    method_norm = _normalize_metric_method(method, metric_label=metric_label)
    spectral_mode_use = "cwt_morlet" if method_norm == "morlet" else "multitaper"
    final_mask_radii = _compute_mask_radii_seconds(
        freqs_full,
        method=method_norm,
        time_resolution_s=float(time_resolution_s),
        min_cycles=min_cycles,
        max_cycles=max_cycles,
        mt_time_bandwidth_product=float(mt_time_bandwidth_product),
        mt_min_cycles=float(mt_min_cycles),
        mt_max_cycles=mt_max_cycles,
    )
    annotation_skip_radius_s = (
        float(np.min(final_mask_radii)) if mask_edge_effects else None
    )
    return {
        "resolver": resolver,
        "metric_label": metric_label,
        "input_path": input_path,
        "raw": raw,
        "bands": list(bands),
        "picks": picks,
        "pairs_requested": pairs_requested,
        "pairs_compute": pairs_compute,
        "applied_high": float(applied_high),
        "freqs_full": np.asarray(freqs_full, dtype=float),
        "freqs_compute": np.asarray(freqs_compute, dtype=float),
        "notch_intervals": [(float(lo), float(hi)) for lo, hi in notch_intervals],
        "interpolation_applied": bool(interpolation_applied),
        "inheritance": inheritance,
        "runtime_notches": runtime_notches,
        "runtime_notch_radii": runtime_notch_radii,
        "notch_interp_method": notch_interp_method,
        "method_norm": str(method_norm),
        "spectral_mode_use": str(spectral_mode_use),
        "mask_edge_effects": bool(mask_edge_effects),
        "annotation_skip_radius_s": annotation_skip_radius_s,
        "time_resolution_s": float(time_resolution_s),
        "hop_s": float(hop_s),
        "mt_time_bandwidth_product": float(mt_time_bandwidth_product),
        "mt_min_cycles": float(mt_min_cycles),
        "mt_max_cycles": (float(mt_max_cycles) if mt_max_cycles is not None else None),
        "min_cycles": min_cycles,
        "max_cycles": max_cycles,
        **lag_params,
        "group_by_samples": bool(group_by_samples),
        "round_ms": float(round_ms),
        "low_freq": float(low_freq),
        "step_hz": float(step_hz),
        "selected_channels_input": [str(item) for item in (selected_channels or [])],
    }


def _compute_trgc_backend_tensor(
    prepared: dict[str, Any],
    *,
    backend_method: str,
    conn_grid_fn=None,
    interpolate_freq_tensor_fn=None,
) -> tuple[np.ndarray, dict[str, Any]]:
    _ = interpolate_freq_tensor_fn
    if conn_grid_fn is None:
        from lfptensorpipe.lfp.connectivity.grid import grid as conn_grid
    else:
        conn_grid = conn_grid_fn

    grid_call_kwargs: dict[str, Any] = dict(
        freqs=prepared["freqs_full"],
        time_resolution_s=float(prepared["time_resolution_s"]),
        hop_s=float(prepared["hop_s"]),
        pairs=prepared["pairs_compute"],
        method=str(backend_method),
        multivariate=True,
        ordered_pairs=True,
        spectral_mode=str(prepared["spectral_mode_use"]),
        mt_time_bandwidth_product=float(prepared["mt_time_bandwidth_product"]),
        mt_min_cycles=float(prepared["mt_min_cycles"]),
        mt_max_cycles=prepared["mt_max_cycles"],
        min_cycles=prepared["min_cycles"],
        max_cycles=prepared["max_cycles"],
        **trgc_grid_lag_params(prepared),
        group_by_samples=bool(prepared["group_by_samples"]),
        round_ms=float(prepared["round_ms"]),
        picks=prepared["picks"],
        outer_n_jobs=1,
        annotation_skip_radius_s=prepared["annotation_skip_radius_s"],
    )
    if prepared["interpolation_applied"]:
        grid_call_kwargs["notch_intervals"] = prepared["notch_intervals"]
        grid_call_kwargs["notch_interp_method"] = prepared["notch_interp_method"]

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=_TRGC_NUMPY_DET_WARNING_MESSAGE,
            category=RuntimeWarning,
            module=_TRGC_NUMPY_DET_WARNING_MODULE,
        )
        # Direct TRGC and the coordinator must use the same estimator.
        # Keep the direct runner's one-slot contract and any injected grid.
        token = None
        if (
            conn_grid_fn is None
            and accelerator.current.get() is None
            and accelerator.requested()
        ):
            token = accelerator.current.set(
                accelerator.Execution(
                    "connectivity", 1, raise_if_tensor_cancellation_requested
                )
            )
        try:
            backend_tensor, backend_metadata = conn_grid(
                prepared["raw"], **grid_call_kwargs
            )
        finally:
            if token is not None:
                accelerator.current.reset(token)
    backend_tensor4d = _normalize_backend_tensor(
        backend_tensor,
        metric_label=prepared["metric_label"],
        backend_method=str(backend_method),
    )
    full_mask_radii = None
    if prepared["mask_edge_effects"]:
        full_mask_radii = _connectivity_consumed_support_radii_seconds(
            backend_metadata,
            sfreq=float(prepared["raw"].info["sfreq"]),
            n_freqs=int(prepared["freqs_full"].size),
        )
    inheritance = prepared["inheritance"]
    backend_metadata = dict(backend_metadata)
    backend_params = backend_metadata.get("params", {})
    backend_params = dict(backend_params) if isinstance(backend_params, dict) else {}
    backend_params["mask_support_semantics"] = ESTIMATOR_MASK_SUPPORT_SEMANTICS
    backend_params["mask_support_radii_s"] = (
        [float(item) for item in full_mask_radii.tolist()]
        if full_mask_radii is not None
        else []
    )
    if prepared["interpolation_applied"]:
        backend_params["trgc_notch_handling"] = TRGC_NOTCH_HANDLING[
            prepared["notch_interp_method"]
        ]
    backend_metadata["params"] = backend_params
    backend_metadata.update(
        {
            "notches": [float(item) for item in prepared["runtime_notches"]],
            "notch_interp_method": prepared["notch_interp_method"],
            "notch_radii": [float(item) for item in prepared["runtime_notch_radii"]],
            "notch_intervals_hz": [
                [float(low), float(high)] for low, high in prepared["notch_intervals"]
            ],
            "inherited_filter_notches": [float(item) for item in inheritance.notches],
            "inherited_filter_notch_widths": [
                float(item) for item in inheritance.notch_widths
            ],
        }
    )
    return backend_tensor4d, backend_metadata


def _build_trgc_backend_state(
    prepared: dict[str, Any],
    *,
    backend_method: str,
    n_jobs: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    inheritance = prepared["inheritance"]
    runtime_notches = prepared["runtime_notches"]
    runtime_notch_radii = prepared["runtime_notch_radii"]
    grid_params = metadata.get("params", {}) if isinstance(metadata, dict) else {}
    if not isinstance(grid_params, dict):
        grid_params = {}
    input_generations = tensor_input_generations_from_environment() or {}
    return {
        "metric_key": "trgc",
        "metric_label": prepared["metric_label"],
        "backend_method": str(backend_method),
        "padding_mode": CONNECTIVITY_PADDING_MODE,
        "connectivity_metric": "trgc",
        "method": str(prepared["method_norm"]),
        "backend_methods": list(TRGC_BACKEND_METHODS),
        "mask_edge_effects": bool(prepared["mask_edge_effects"]),
        "mask_support_semantics": ESTIMATOR_MASK_SUPPORT_SEMANTICS,
        "mask_support_radii_s": list(grid_params.get("mask_support_radii_s", [])),
        "annotation_skip_radius_s": prepared["annotation_skip_radius_s"],
        "low_freq": float(prepared["low_freq"]),
        "high_freq": float(prepared["applied_high"]),
        "step_hz": float(prepared["step_hz"]),
        "time_resolution_s": float(prepared["time_resolution_s"]),
        "hop_s": float(prepared["hop_s"]),
        "mt_time_bandwidth_product": float(prepared["mt_time_bandwidth_product"]),
        "mt_min_cycles": float(prepared["mt_min_cycles"]),
        "mt_max_cycles": prepared["mt_max_cycles"],
        "min_cycles": (
            float(prepared["min_cycles"])
            if prepared["min_cycles"] is not None
            else None
        ),
        "max_cycles": (
            float(prepared["max_cycles"])
            if prepared["max_cycles"] is not None
            else None
        ),
        "group_by_samples": bool(prepared["group_by_samples"]),
        "round_ms": float(prepared["round_ms"]),
        "bands": list(prepared["bands"]),
        "channels": list(prepared["picks"]),
        "selected_channels": list(prepared["picks"]),
        "selected_pairs": _serialize_pairs(prepared["pairs_requested"]),
        "pairs": _serialize_pairs(prepared["pairs_requested"]),
        "pairs_compute": _serialize_pairs(prepared["pairs_compute"]),
        **trgc_lag_receipt(prepared),
        "freqs_compute": [float(item) for item in prepared["freqs_compute"].tolist()],
        "freqs_full": [float(item) for item in prepared["freqs_full"].tolist()],
        "notches": [float(item) for item in runtime_notches],
        "notch_interp_method": prepared["notch_interp_method"],
        "notch_radii": [float(item) for item in runtime_notch_radii],
        "inherited_filter_notches": [float(item) for item in inheritance.notches],
        "inherited_filter_notch_widths": [
            float(item) for item in inheritance.notch_widths
        ],
        "notch_intervals_hz": [
            [float(lo), float(hi)] for lo, hi in prepared["notch_intervals"]
        ],
        "interpolation_applied": bool(prepared["interpolation_applied"]),
        **(
            {
                "trgc_notch_handling": TRGC_NOTCH_HANDLING[
                    prepared["notch_interp_method"]
                ]
            }
            if prepared["interpolation_applied"]
            else {}
        ),
        "n_pairs": len(prepared["pairs_requested"]),
        "n_pairs_compute": len(prepared["pairs_compute"]),
        "n_columns_total": int(grid_params.get("n_columns_total", 0)),
        "n_columns_skipped_masked": int(grid_params.get("n_columns_skipped_masked", 0)),
        "window_group_counts": list(grid_params.get("window_group_counts", [])),
        "execution_model": "trgc_backend_plan",
        GENERATION_RECEIPT_SEMANTICS_KEY: GENERATION_RECEIPT_SEMANTICS,
        "run_id": os.environ.get(TENSOR_RUN_ID_ENV, "").strip(),
        "input_generations": dict(input_generations),
        **_effective_n_jobs_payload(
            n_jobs=int(n_jobs),
            outer_n_jobs=1,
        ),
    }


def _load_trgc_backend_payload(resolver: Any, backend_method: str) -> dict[str, Any]:
    backend_path = _trgc_backend_tensor_path(resolver, backend_method)
    if not backend_path.exists():
        raise FileNotFoundError(f"Missing TRGC backend artifact: {backend_path}")
    payload = load_pkl(backend_path)
    if not isinstance(payload, dict):
        raise ValueError(
            f"Invalid TRGC backend artifact payload type for {backend_method}: {type(payload)!r}"
        )
    if "tensor" not in payload or "meta" not in payload or "state" not in payload:
        raise ValueError(
            f"TRGC backend artifact for {backend_method} is missing required keys."
        )
    return payload


def _write_trgc_public_failure_log(
    context: RecordContext,
    *,
    message: str,
    mask_edge_effects: bool,
    group_by_samples: bool,
    round_ms: float,
    n_jobs: int,
    outer_n_jobs: int,
) -> None:
    resolver = PathResolver(context)
    _write_metric_log(
        resolver,
        "trgc",
        completed=False,
        params={
            "connectivity_metric": "trgc",
            "mask_edge_effects": bool(mask_edge_effects),
            "group_by_samples": bool(group_by_samples),
            "round_ms": float(round_ms),
            "execution_model": "trgc_one_shot_wrapper",
            **_effective_n_jobs_payload(
                n_jobs=int(n_jobs),
                outer_n_jobs=int(outer_n_jobs),
            ),
        },
        input_path=str(preproc_step_raw_path(resolver, "finish", create=False)),
        output_path=str(tensor_metric_tensor_path(resolver, "trgc", create=True)),
        message=str(message),
    )


@trgc_runner_entry
def run_trgc_backend_metric(
    context: RecordContext,
    *,
    backend_method: str,
    low_freq: float,
    high_freq: float,
    step_hz: float,
    mask_edge_effects: bool,
    bands: list[dict[str, Any]],
    selected_channels: list[str] | None,
    selected_pairs: list[tuple[str, str]] | None,
    time_resolution_s: float = 0.5,
    hop_s: float = 0.025,
    method: str = "morlet",
    mt_time_bandwidth_product: float = 4.0,
    mt_min_cycles: float = 3.0,
    mt_max_cycles: float | None = None,
    min_cycles: float | None = 3.0,
    max_cycles: float | None = None,
    gc_n_lags: int | None = None,
    gc_lag_ms: float | None = None,
    gc_lag_conversion: dict[str, Any] | None = None,
    group_by_samples: bool = False,
    round_ms: float = 50.0,
    notches: Any = None,
    notch_radii: Any = 2.0,
    notch_interp_method: str = "linear",
    n_jobs: int = 1,
    outer_n_jobs: int = 1,
    read_raw_fif_fn=None,
    normalize_selected_pairs_fn=None,
    compute_notch_intervals_fn=None,
    conn_grid_fn=None,
    interpolate_freq_tensor_fn=None,
) -> tuple[bool, str]:
    normalized_backend = _validate_backend_method(backend_method)
    plan_key = (
        TRGC_GC_BACKEND_PLAN_KEY
        if normalized_backend == "gc"
        else TRGC_GC_TR_BACKEND_PLAN_KEY
    )
    prepared: dict[str, Any] | None = None
    output_path = None
    log_path = None
    runtime_notch_payload = build_tensor_metric_notch_payload(notches, notch_radii)
    runtime_notches = [float(item) for item in runtime_notch_payload["notches"]]
    runtime_notch_radii = list(
        _expand_notch_radii(
            runtime_notch_payload["notch_radii"],
            len(runtime_notches),
        )
    )
    inheritance = load_tensor_filter_inheritance(context)
    try:
        prepared = _prepare_trgc_backend_inputs(
            context,
            low_freq=low_freq,
            high_freq=high_freq,
            step_hz=step_hz,
            mask_edge_effects=mask_edge_effects,
            bands=bands,
            selected_channels=selected_channels,
            selected_pairs=selected_pairs,
            time_resolution_s=time_resolution_s,
            hop_s=hop_s,
            method=method,
            mt_time_bandwidth_product=float(mt_time_bandwidth_product),
            mt_min_cycles=float(mt_min_cycles),
            mt_max_cycles=mt_max_cycles,
            min_cycles=min_cycles,
            max_cycles=max_cycles,
            gc_n_lags=gc_n_lags,
            gc_lag_ms=gc_lag_ms,
            gc_lag_conversion=gc_lag_conversion,
            group_by_samples=group_by_samples,
            round_ms=round_ms,
            notches=notches,
            notch_radii=notch_radii,
            notch_interp_method=notch_interp_method,
            read_raw_fif_fn=read_raw_fif_fn,
            normalize_selected_pairs_fn=normalize_selected_pairs_fn,
            compute_notch_intervals_fn=compute_notch_intervals_fn,
        )
        resolver = prepared["resolver"]
        output_path = _trgc_backend_tensor_path(
            resolver, normalized_backend, create=True
        )
        log_path = _trgc_backend_log_path(resolver, normalized_backend, create=True)
        tensor4d, metadata = _compute_trgc_backend_tensor(
            prepared,
            backend_method=normalized_backend,
            conn_grid_fn=conn_grid_fn,
            interpolate_freq_tensor_fn=interpolate_freq_tensor_fn,
        )
        artifact_payload = {
            "tensor": tensor4d,
            "meta": metadata,
            "state": _build_trgc_backend_state(
                prepared,
                backend_method=normalized_backend,
                n_jobs=int(n_jobs),
                metadata=metadata,
            ),
        }
        success_message = (
            f"{prepared['metric_label']} {normalized_backend} backend computed."
        )
        log_params = dict(artifact_payload["state"])
        log_params["tensor_shape"] = [int(item) for item in tensor4d.shape]
        log_params["outer_n_jobs_requested"] = int(outer_n_jobs)
        _write_outputs_atomically(
            [
                (output_path, lambda path: save_pkl(artifact_payload, path)),
                (
                    log_path,
                    lambda path: _write_metric_log_to_path(
                        path,
                        plan_key,
                        completed=True,
                        params=log_params,
                        input_path=str(prepared["input_path"]),
                        output_path=str(output_path),
                        message=success_message,
                    ),
                ),
            ]
        )
        return True, success_message
    except BuildTensorCancellationRequested:
        raise
    except Exception as exc:  # noqa: BLE001
        if prepared is None:
            resolver = PathResolver(context)
            input_path = preproc_step_raw_path(resolver, "finish", create=False)
            output_path = _trgc_backend_tensor_path(
                resolver, normalized_backend, create=True
            )
            log_path = _trgc_backend_log_path(resolver, normalized_backend, create=True)
            metric_label = TENSOR_METRICS_BY_KEY["trgc"].display_name
        else:
            resolver = prepared["resolver"]
            input_path = prepared["input_path"]
            metric_label = prepared["metric_label"]
        _write_metric_log_to_path(
            log_path,
            plan_key,
            completed=False,
            params={
                "backend_method": normalized_backend,
                "connectivity_metric": "trgc",
                "mask_edge_effects": bool(mask_edge_effects),
                "group_by_samples": bool(group_by_samples),
                "round_ms": float(round_ms),
                "notches": list(runtime_notches),
                "notch_radii": list(runtime_notch_radii),
                "inherited_filter_notches": [
                    float(item) for item in inheritance.notches
                ],
                "inherited_filter_notch_widths": [
                    float(item) for item in inheritance.notch_widths
                ],
                "n_jobs": int(n_jobs),
                "outer_n_jobs": 1,
                "outer_n_jobs_requested": int(outer_n_jobs),
            },
            input_path=str(input_path),
            output_path=str(output_path),
            message=f"{metric_label} {normalized_backend} backend failed: {exc}",
        )
        return False, f"{metric_label} {normalized_backend} backend failed: {exc}"
    finally:
        if prepared is not None:
            raw = prepared.get("raw")
            if raw is not None and hasattr(raw, "close"):
                raw.close()


@trgc_runner_entry
def run_trgc_finalize_metric(
    context: RecordContext,
    *,
    mask_edge_effects: bool,
    n_jobs: int = 1,
    outer_n_jobs: int = 1,
) -> tuple[bool, str]:
    resolver = PathResolver(context)
    metric_key = "trgc"
    metric_label = TENSOR_METRICS_BY_KEY[metric_key].display_name
    input_path = preproc_step_raw_path(resolver, "finish", create=False)
    output_path = tensor_metric_tensor_path(resolver, metric_key, create=True)
    config_path = tensor_metric_config_path(resolver, metric_key, create=True)
    log_path = tensor_metric_log_path(resolver, metric_key, create=True)
    raw = None
    gc_state: dict[str, Any] = {}
    try:
        gc_payload = _load_trgc_backend_payload(resolver, "gc")
        gc_tr_payload = _load_trgc_backend_payload(resolver, "gc_tr")

        gc_state = dict(gc_payload["state"])
        gc_tr_state = dict(gc_tr_payload["state"])
        if (
            gc_state.get(GENERATION_RECEIPT_SEMANTICS_KEY)
            != GENERATION_RECEIPT_SEMANTICS
            or gc_tr_state.get(GENERATION_RECEIPT_SEMANTICS_KEY)
            != GENERATION_RECEIPT_SEMANTICS
            or not str(gc_state.get("run_id", "")).strip()
            or not str(gc_tr_state.get("run_id", "")).strip()
        ):
            raise ValueError(
                "TRGC backend artifacts are missing non-empty run lineage; "
                "re-run both backends before finalizing."
            )
        if gc_state.get("run_id") != gc_tr_state.get("run_id"):
            raise ValueError(
                "TRGC backend run lineage mismatch; re-run both backends "
                "before finalizing."
            )
        current_run_id = os.environ.get(TENSOR_RUN_ID_ENV, "").strip()
        if current_run_id and gc_state.get("run_id") != current_run_id:
            raise ValueError(
                "TRGC backend artifacts do not belong to the current Build run."
            )
        if (
            "input_generations" not in gc_state
            or "input_generations" not in gc_tr_state
            or gc_state.get("input_generations") != gc_tr_state.get("input_generations")
        ):
            raise ValueError(
                "TRGC backend input lineage mismatch; re-run both backends "
                "before finalizing."
            )
        current_input_generations = tensor_input_generations_from_environment()
        if current_input_generations is not None and gc_state.get(
            "input_generations"
        ) != dict(current_input_generations):
            raise ValueError(
                "TRGC backend artifacts do not match the current Build input."
            )
        missing_mt_fields = [
            field_name
            for field_name in ("mt_time_bandwidth_product", "mt_min_cycles")
            if gc_state.get(field_name) is None
        ]
        if missing_mt_fields:
            raise ValueError(
                "TRGC backend artifact predates the fixed-P Multitaper contract "
                "(missing " + ", ".join(missing_mt_fields) + "); re-run the TRGC "
                "backends before finalizing."
            )
        mt_time_bandwidth_product = float(gc_state["mt_time_bandwidth_product"])
        mt_min_cycles = float(gc_state["mt_min_cycles"])
        mt_max_cycles = (
            float(gc_state["mt_max_cycles"])
            if gc_state.get("mt_max_cycles") is not None
            else None
        )
        gc_tr_mt_max_cycles = (
            float(gc_tr_state["mt_max_cycles"])
            if gc_tr_state.get("mt_max_cycles") is not None
            else None
        )
        if mt_max_cycles != gc_tr_mt_max_cycles:
            raise ValueError(
                "TRGC Multitaper maximum-cycle metadata mismatch between gc and gc_tr."
            )
        if gc_state.get("pairs_compute") != gc_tr_state.get("pairs_compute"):
            raise ValueError(
                "TRGC backend pair metadata mismatch between gc and gc_tr."
            )
        if gc_state.get("selected_pairs") != gc_tr_state.get("selected_pairs"):
            raise ValueError(
                "TRGC selected-pair metadata mismatch between gc and gc_tr."
            )
        if gc_state.get("freqs_full") != gc_tr_state.get("freqs_full"):
            raise ValueError("TRGC frequency metadata mismatch between gc and gc_tr.")
        gc_groups = gc_lag_plan_signature(gc_state.get("window_group_counts", []))
        gc_tr_groups = gc_lag_plan_signature(gc_tr_state.get("window_group_counts", []))
        if (
            gc_state.get("gc_lag_ms") is not None
            or gc_tr_state.get("gc_lag_ms") is not None
        ):
            if gc_groups is None or gc_groups != gc_tr_groups:
                raise ValueError("TRGC model lag plan mismatch between gc and gc_tr.")
        elif gc_state.get("gc_n_lags") != gc_tr_state.get("gc_n_lags"):
            raise ValueError("TRGC model order mismatch between gc and gc_tr.")
        notch_interp_method = notch_method("trgc", gc_state)
        if gc_state.get(
            "interpolation_applied"
        ) and notch_interp_method != gc_tr_state.get("notch_interp_method", "linear"):
            raise ValueError(
                "TRGC notch interpolation methods differ between the two backends."
            )
        if gc_state.get("trgc_notch_handling") != gc_tr_state.get(
            "trgc_notch_handling"
        ):
            raise ValueError(
                "TRGC notch-handling metadata mismatch between gc and gc_tr; "
                "re-run both backends before finalizing."
            )
        if bool(gc_state.get("interpolation_applied", False)) and (
            gc_state.get("trgc_notch_handling")
            != TRGC_NOTCH_HANDLING[notch_interp_method]
        ):
            raise ValueError(
                "TRGC backend artifacts predate CSD-domain notch reconstruction; "
                "re-run both backends before finalizing."
            )
        if gc_state.get("mask_edge_effects") != bool(
            mask_edge_effects
        ) or gc_tr_state.get("mask_edge_effects") != bool(mask_edge_effects):
            raise ValueError(
                "TRGC backend mask mode mismatch; re-run both backends with the current setting before finalizing."
            )
        final_mask_radii = None
        if mask_edge_effects:
            for state, backend_name in ((gc_state, "gc"), (gc_tr_state, "gc_tr")):
                if (
                    state.get("mask_support_semantics")
                    != ESTIMATOR_MASK_SUPPORT_SEMANTICS
                ):
                    raise ValueError(
                        f"TRGC {backend_name} backend is missing current mask support semantics; "
                        "re-run both backends before finalizing."
                    )
            gc_radii = np.asarray(gc_state.get("mask_support_radii_s", []), dtype=float)
            gc_tr_radii = np.asarray(
                gc_tr_state.get("mask_support_radii_s", []), dtype=float
            )
            n_freqs = len(gc_state.get("freqs_full", []))
            if (
                gc_radii.shape != (n_freqs,)
                or gc_tr_radii.shape != (n_freqs,)
                or np.any(~np.isfinite(gc_radii))
                or np.any(gc_radii < 0.0)
                or not np.array_equal(gc_radii, gc_tr_radii)
            ):
                raise ValueError(
                    "TRGC backend mask support vectors are missing or inconsistent; "
                    "re-run both backends before finalizing."
                )
            final_mask_radii = gc_radii

        requested_pairs = [
            (str(seed), str(target))
            for seed, target in list(gc_state.get("selected_pairs", []))
        ]
        compute_pairs = [
            (str(seed), str(target))
            for seed, target in list(gc_state.get("pairs_compute", []))
        ]
        tensor4d, metadata = _derive_trgc_tensor(
            np.asarray(gc_payload["tensor"], dtype=float),
            dict(gc_payload["meta"]),
            np.asarray(gc_tr_payload["tensor"], dtype=float),
            dict(gc_tr_payload["meta"]),
            requested_pairs=requested_pairs,
            compute_pairs=compute_pairs,
        )

        if mask_edge_effects:
            import mne

            if indicator_from_log(preproc_step_log_path(resolver, "finish", create=False)) != "green":
                raise ValueError("Missing green preproc finish log.")
            if not input_path.exists():
                raise ValueError("Missing preproc finish raw input.")

            raw = mne.io.read_raw_fif(str(input_path), preload=False, verbose="ERROR")
            freq_axis = np.asarray(
                (metadata.get("axes", {}) or {}).get("freq", []), dtype=float
            ).ravel()
            if freq_axis.size != tensor4d.shape[2]:
                raise ValueError(
                    f"{metric_label} edge mask failed: metadata frequency axis does not match tensor."
                )
            if final_mask_radii is None or final_mask_radii.size != freq_axis.size:
                raise ValueError(
                    f"{metric_label} edge mask support mapping is incomplete."
                )
            tensor4d, metadata = _apply_dynamic_edge_mask_strict(
                raw=raw,
                tensor=tensor4d,
                metadata=metadata,
                metric_label=metric_label,
                freqs_lookup=[float(item) for item in freq_axis.tolist()],
                radii_s=[float(item) for item in final_mask_radii.tolist()],
            )

        metadata = dict(metadata)
        metadata_params = metadata.get("params", {})
        metadata_params = (
            dict(metadata_params) if isinstance(metadata_params, dict) else {}
        )
        metadata_params.pop("mask_support_radii_s", None)
        metadata_params["mask_support_semantics"] = ESTIMATOR_MASK_SUPPORT_SEMANTICS
        if bool(gc_state.get("interpolation_applied", False)):
            metadata_params["trgc_notch_handling"] = TRGC_NOTCH_HANDLING[
                notch_interp_method
            ]
        metadata["params"] = metadata_params
        metadata.update(
            {
                "notches": list(gc_state.get("notches", [])),
                "notch_interp_method": notch_interp_method,
                "notch_radii": list(gc_state.get("notch_radii", [])),
                "notch_intervals_hz": list(gc_state.get("notch_intervals_hz", [])),
                "inherited_filter_notches": list(
                    gc_state.get("inherited_filter_notches", [])
                ),
                "inherited_filter_notch_widths": list(
                    gc_state.get("inherited_filter_notch_widths", [])
                ),
            }
        )

        config_payload = {
            "metric_key": metric_key,
            "metric_label": metric_label,
            "connectivity_metric": "trgc",
            "padding_mode": CONNECTIVITY_PADDING_MODE,
            "method": str(gc_state["method"]),
            "backend_methods": list(TRGC_BACKEND_METHODS),
            "low_freq": float(gc_state["low_freq"]),
            "high_freq": float(gc_state["high_freq"]),
            "step_hz": float(gc_state["step_hz"]),
            "time_resolution_s": float(gc_state["time_resolution_s"]),
            "hop_s": float(gc_state["hop_s"]),
            "mt_time_bandwidth_product": mt_time_bandwidth_product,
            "mt_min_cycles": mt_min_cycles,
            "mt_max_cycles": mt_max_cycles,
            "min_cycles": gc_state.get("min_cycles"),
            "max_cycles": gc_state.get("max_cycles"),
            "group_by_samples": bool(gc_state.get("group_by_samples", False)),
            "round_ms": float(gc_state.get("round_ms", 50.0)),
            "mask_edge_effects": bool(mask_edge_effects),
            "bands": list(gc_state.get("bands", [])),
            "channels": list(gc_state.get("channels", [])),
            "selected_channels": list(gc_state.get("selected_channels", [])),
            "selected_pairs": list(gc_state.get("selected_pairs", [])),
            "pairs": list(gc_state.get("selected_pairs", [])),
            "pairs_compute": list(gc_state.get("pairs_compute", [])),
            **trgc_lag_receipt(gc_state),
            "freqs_compute": list(gc_state.get("freqs_compute", [])),
            "freqs_full": list(gc_state.get("freqs_full", [])),
            "notches": list(gc_state.get("notches", [])),
            "notch_interp_method": notch_interp_method,
            "notch_radii": list(gc_state.get("notch_radii", [])),
            "inherited_filter_notches": list(
                gc_state.get("inherited_filter_notches", [])
            ),
            "inherited_filter_notch_widths": list(
                gc_state.get("inherited_filter_notch_widths", [])
            ),
            "notch_intervals_hz": list(gc_state.get("notch_intervals_hz", [])),
            "interpolation_applied": bool(gc_state.get("interpolation_applied", False)),
            **(
                {"trgc_notch_handling": TRGC_NOTCH_HANDLING[notch_interp_method]}
                if bool(gc_state.get("interpolation_applied", False))
                else {}
            ),
            "mask_support_semantics": ESTIMATOR_MASK_SUPPORT_SEMANTICS,
            "tensor_shape": [int(item) for item in tensor4d.shape],
            "n_pairs": int(gc_state.get("n_pairs", len(requested_pairs))),
            "n_pairs_compute": int(gc_state.get("n_pairs_compute", len(compute_pairs))),
            "n_columns_total": int(gc_state.get("n_columns_total", 0)),
            "n_columns_skipped_masked": int(
                gc_state.get("n_columns_skipped_masked", 0)
            ),
            "window_group_counts": {
                "gc": list(gc_state.get("window_group_counts", [])),
                "gc_tr": list(gc_tr_state.get("window_group_counts", [])),
            },
            "execution_model": "trgc_backend_finalize",
            "runtime_plans": [
                TRGC_GC_BACKEND_PLAN_KEY,
                TRGC_GC_TR_BACKEND_PLAN_KEY,
                TRGC_FINALIZE_PLAN_KEY,
            ],
            **_effective_n_jobs_payload(
                n_jobs=int(n_jobs),
                outer_n_jobs=int(outer_n_jobs),
            ),
        }
        success_message = (
            f"{metric_label} tensor computed (with notch interpolation)."
            if bool(gc_state.get("interpolation_applied", False))
            else f"{metric_label} tensor computed."
        )
        log_params = {
            "low_freq": float(gc_state["low_freq"]),
            "high_freq": float(gc_state["high_freq"]),
            "step_hz": float(gc_state["step_hz"]),
            "time_resolution_s": float(gc_state["time_resolution_s"]),
            "hop_s": float(gc_state["hop_s"]),
            "connectivity_metric": "trgc",
            "padding_mode": CONNECTIVITY_PADDING_MODE,
            "method": str(gc_state["method"]),
            "backend_methods": list(TRGC_BACKEND_METHODS),
            "mt_time_bandwidth_product": mt_time_bandwidth_product,
            "mt_min_cycles": mt_min_cycles,
            "mt_max_cycles": mt_max_cycles,
            "min_cycles": gc_state.get("min_cycles"),
            "max_cycles": gc_state.get("max_cycles"),
            "group_by_samples": bool(gc_state.get("group_by_samples", False)),
            "round_ms": float(gc_state.get("round_ms", 50.0)),
            "mask_edge_effects": bool(mask_edge_effects),
            "notches": list(gc_state.get("notches", [])),
            "notch_interp_method": notch_interp_method,
            "notch_radii": list(gc_state.get("notch_radii", [])),
            "inherited_filter_notches": list(
                gc_state.get("inherited_filter_notches", [])
            ),
            "inherited_filter_notch_widths": list(
                gc_state.get("inherited_filter_notch_widths", [])
            ),
            "interpolation_applied": bool(gc_state.get("interpolation_applied", False)),
            **(
                {"trgc_notch_handling": TRGC_NOTCH_HANDLING[notch_interp_method]}
                if bool(gc_state.get("interpolation_applied", False))
                else {}
            ),
            "mask_support_semantics": ESTIMATOR_MASK_SUPPORT_SEMANTICS,
            "n_channels": len(gc_state.get("channels", [])),
            "n_pairs": int(gc_state.get("n_pairs", len(requested_pairs))),
            "n_pairs_compute": int(gc_state.get("n_pairs_compute", len(compute_pairs))),
            "n_columns_total": int(gc_state.get("n_columns_total", 0)),
            "n_columns_skipped_masked": int(
                gc_state.get("n_columns_skipped_masked", 0)
            ),
            "window_group_counts": {
                "gc": list(gc_state.get("window_group_counts", [])),
                "gc_tr": list(gc_tr_state.get("window_group_counts", [])),
            },
            "selected_channels": list(gc_state.get("selected_channels", [])),
            "selected_pairs": list(gc_state.get("selected_pairs", [])),
            "pairs_compute": list(gc_state.get("pairs_compute", [])),
            "n_freqs": int(tensor4d.shape[2]),
            "n_times": int(tensor4d.shape[3]),
            **trgc_lag_receipt(gc_state),
            "execution_model": "trgc_backend_finalize",
            **_effective_n_jobs_payload(
                n_jobs=int(n_jobs),
                outer_n_jobs=int(outer_n_jobs),
            ),
        }
        publish_metric(
            metric_key,
            _write_outputs_atomically,
            [
                (
                    output_path,
                    lambda path: save_pkl(
                        {"tensor": tensor4d, "meta": metadata},
                        path,
                    ),
                ),
                (
                    config_path,
                    lambda path: _write_metric_config(path, config_payload),
                ),
                (
                    log_path,
                    lambda path: _write_metric_log_to_path(
                        path,
                        metric_key,
                        completed=True,
                        params=log_params,
                        input_path=str(input_path),
                        output_path=str(output_path),
                        message=success_message,
                    ),
                ),
            ],
        )
        return (
            True,
            (
                f"{metric_label} tensor computed with notch interpolation."
                if bool(gc_state.get("interpolation_applied", False))
                else f"{metric_label} tensor computed."
            ),
        )
    except BuildTensorCancellationRequested:
        raise
    except Exception as exc:  # noqa: BLE001
        _write_metric_log(
            resolver,
            metric_key,
            completed=False,
            params={
                "connectivity_metric": "trgc",
                "mask_edge_effects": bool(mask_edge_effects),
                "group_by_samples": bool(gc_state.get("group_by_samples", False)),
                "round_ms": float(gc_state.get("round_ms", 50.0)),
                "execution_model": "trgc_backend_finalize",
                "notches": list(gc_state.get("notches", [])),
                "notch_interp_method": gc_state.get("notch_interp_method", "linear"),
                "notch_radii": list(gc_state.get("notch_radii", [])),
                "inherited_filter_notches": list(
                    gc_state.get("inherited_filter_notches", [])
                ),
                "inherited_filter_notch_widths": list(
                    gc_state.get("inherited_filter_notch_widths", [])
                ),
                **_effective_n_jobs_payload(
                    n_jobs=int(n_jobs),
                    outer_n_jobs=int(outer_n_jobs),
                ),
            },
            input_path=str(input_path),
            output_path=str(output_path),
            message=f"{metric_label} failed: {exc}",
        )
        return False, f"{metric_label} failed: {exc}"
    finally:
        if raw is not None and hasattr(raw, "close"):
            raw.close()


@trgc_runner_entry
def run_trgc_metric(
    context: RecordContext,
    *,
    low_freq: float,
    high_freq: float,
    step_hz: float,
    mask_edge_effects: bool,
    bands: list[dict[str, Any]],
    selected_channels: list[str] | None,
    selected_pairs: list[tuple[str, str]] | None,
    time_resolution_s: float = 0.5,
    hop_s: float = 0.025,
    method: str = "morlet",
    mt_time_bandwidth_product: float = 4.0,
    mt_min_cycles: float = 3.0,
    mt_max_cycles: float | None = None,
    min_cycles: float | None = 3.0,
    max_cycles: float | None = None,
    gc_n_lags: int | None = None,
    gc_lag_ms: float | None = None,
    group_by_samples: bool = False,
    round_ms: float = 50.0,
    notches: Any = None,
    notch_radii: Any = 2.0,
    notch_interp_method: str = "linear",
    n_jobs: int = 1,
    outer_n_jobs: int = 1,
    read_raw_fif_fn=None,
    normalize_selected_pairs_fn=None,
    compute_notch_intervals_fn=None,
    conn_grid_fn=None,
    interpolate_freq_tensor_fn=None,
) -> tuple[bool, str]:
    ok_gc, message_gc = run_trgc_backend_metric(
        context,
        backend_method="gc",
        low_freq=low_freq,
        high_freq=high_freq,
        step_hz=step_hz,
        mask_edge_effects=mask_edge_effects,
        bands=bands,
        selected_channels=selected_channels,
        selected_pairs=selected_pairs,
        time_resolution_s=time_resolution_s,
        hop_s=hop_s,
        method=method,
        mt_time_bandwidth_product=float(mt_time_bandwidth_product),
        mt_min_cycles=float(mt_min_cycles),
        mt_max_cycles=mt_max_cycles,
        min_cycles=min_cycles,
        max_cycles=max_cycles,
        gc_n_lags=gc_n_lags,
        gc_lag_ms=gc_lag_ms,
        group_by_samples=group_by_samples,
        round_ms=round_ms,
        notches=notches,
        notch_radii=notch_radii,
        notch_interp_method=notch_interp_method,
        n_jobs=n_jobs,
        outer_n_jobs=1,
        read_raw_fif_fn=read_raw_fif_fn,
        normalize_selected_pairs_fn=normalize_selected_pairs_fn,
        compute_notch_intervals_fn=compute_notch_intervals_fn,
        conn_grid_fn=conn_grid_fn,
        interpolate_freq_tensor_fn=interpolate_freq_tensor_fn,
    )
    if not ok_gc:
        _write_trgc_public_failure_log(
            context,
            message=message_gc,
            mask_edge_effects=mask_edge_effects,
            group_by_samples=group_by_samples,
            round_ms=round_ms,
            n_jobs=n_jobs,
            outer_n_jobs=outer_n_jobs,
        )
        return False, message_gc

    ok_gc_tr, message_gc_tr = run_trgc_backend_metric(
        context,
        backend_method="gc_tr",
        low_freq=low_freq,
        high_freq=high_freq,
        step_hz=step_hz,
        mask_edge_effects=mask_edge_effects,
        bands=bands,
        selected_channels=selected_channels,
        selected_pairs=selected_pairs,
        time_resolution_s=time_resolution_s,
        hop_s=hop_s,
        method=method,
        mt_time_bandwidth_product=float(mt_time_bandwidth_product),
        mt_min_cycles=float(mt_min_cycles),
        mt_max_cycles=mt_max_cycles,
        min_cycles=min_cycles,
        max_cycles=max_cycles,
        gc_n_lags=gc_n_lags,
        gc_lag_ms=gc_lag_ms,
        group_by_samples=group_by_samples,
        round_ms=round_ms,
        notches=notches,
        notch_radii=notch_radii,
        notch_interp_method=notch_interp_method,
        n_jobs=n_jobs,
        outer_n_jobs=1,
        read_raw_fif_fn=read_raw_fif_fn,
        normalize_selected_pairs_fn=normalize_selected_pairs_fn,
        compute_notch_intervals_fn=compute_notch_intervals_fn,
        conn_grid_fn=conn_grid_fn,
        interpolate_freq_tensor_fn=interpolate_freq_tensor_fn,
    )
    if not ok_gc_tr:
        _write_trgc_public_failure_log(
            context,
            message=message_gc_tr,
            mask_edge_effects=mask_edge_effects,
            group_by_samples=group_by_samples,
            round_ms=round_ms,
            n_jobs=n_jobs,
            outer_n_jobs=outer_n_jobs,
        )
        return False, message_gc_tr

    return run_trgc_finalize_metric(
        context,
        mask_edge_effects=mask_edge_effects,
        n_jobs=n_jobs,
        outer_n_jobs=outer_n_jobs,
    )


__all__ = [
    "TRGC_BACKEND_METHODS",
    "TRGC_FINALIZE_PLAN_KEY",
    "TRGC_GC_BACKEND_PLAN_KEY",
    "TRGC_GC_TR_BACKEND_PLAN_KEY",
    "run_trgc_backend_metric",
    "run_trgc_finalize_metric",
    "run_trgc_metric",
]
