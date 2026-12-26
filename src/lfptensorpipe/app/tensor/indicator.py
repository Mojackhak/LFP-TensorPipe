"""Draft-aware indicator helpers for Build Tensor metric rows."""

from __future__ import annotations

from lfptensorpipe.lfp.tfr.fit_qc import active_rules

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from lfptensorpipe.app.path_resolver import PathResolver, RecordContext
from lfptensorpipe.app.runlog_store import read_run_log
from lfptensorpipe.utils.freqs import decimal_notch_intervals
from lfptensorpipe.io.burst_thresholds import (
    load_burst_threshold_json,
    normalize_burst_threshold_payload,
    recorded_burst_band_grid,
    select_burst_threshold_subset,
)
from lfptensorpipe.lfp.burst.semantics import (
    BURST_DEFAULT_MORLET_N_CYCLES,
    BURST_NATIVE_DECIM,
    BURST_NATIVE_HOP_S,
    burst_estimator_signature,
    burst_value_semantics,
    has_compatible_burst_value_semantics,
    normalize_burst_estimator_signature,
)
from lfptensorpipe.lfp.connectivity import (
    CONNECTIVITY_PADDING_MODE,
)
from lfptensorpipe.lfp.interp.registry import notch_method
from lfptensorpipe.lfp.connectivity.gc_csd import TRGC_NOTCH_HANDLING
from lfptensorpipe.lfp.psi import PSI_COHERENCY_ESTIMATION
from lfptensorpipe.lfp.mask.annotations import ANNOTATION_SCOPE_SEMANTICS
from lfptensorpipe.utils.transforms import (
    VALUE_TRANSFORM_POLICY_KEY,
    get_transform_policy,
    transform_policy_metadata,
)

from .coercion import _as_float, _as_int, _as_optional_float, _as_optional_int
from .annotation_source import finish_has_channel_specific_mask_annotations
from .frequency import (
    DEFAULT_TENSOR_NOTCH_RADIUS,
    ESTIMATOR_MASK_SUPPORT_SEMANTICS,
    TENSOR_NOTCH_TOLERANCE_HZ,
    _build_frequency_grid,
    _compute_notch_intervals,
    _cut_frequency_grid_by_intervals,
    _load_finish_nyquist_hz,
    load_tensor_frequency_defaults,
    normalize_tensor_metric_notch_params,
    validate_tensor_frequency_params,
)
from .orchestration_plan_validation import prepare_metric_plan_inputs
from .params import (
    TENSOR_BAND_REQUIRED_KEYS,
    TENSOR_CHANNEL_SELECTOR_KEYS,
    TENSOR_COMMON_BASIC_KEYS,
    TENSOR_DIRECTED_SELECTOR_KEYS,
    TENSOR_METRICS_BY_KEY,
    TENSOR_UNDIRECTED_SELECTOR_KEYS,
)
from .paths import tensor_metric_config_path, tensor_metric_log_path
from .lineage import tensor_metric_lineage_is_current
from .runners.burst import (
    BURST_BASELINE_FALLBACK,
    _build_runtime_bands as _build_burst_runtime_bands,
    _serialize_runtime_bands as _serialize_burst_runtime_bands,
)
from .runners.connectivity_psi import (
    _build_runtime_bands as _build_psi_runtime_bands,
    _serialize_runtime_bands as _serialize_psi_runtime_bands,
)
from .runners.periodic_aperiodic_models import MASK_SUPPORT_SEMANTICS
from .selectors import (
    TensorChannelInventory,
    load_tensor_channel_inventory,
    normalize_metric_bands,
    normalize_metric_channels,
    normalize_metric_pairs,
    select_usable_channels,
    select_usable_pairs,
)
from .validators import validate_bands as _validate_bands
from .trgc_lag import gc_group_key, gc_lag_plan_signature, plan_trgc_lag_groups


class _IndicatorValidationSvc:
    TENSOR_BAND_REQUIRED_KEYS = TENSOR_BAND_REQUIRED_KEYS
    TENSOR_CHANNEL_SELECTOR_KEYS = TENSOR_CHANNEL_SELECTOR_KEYS
    TENSOR_COMMON_BASIC_KEYS = TENSOR_COMMON_BASIC_KEYS
    TENSOR_DIRECTED_SELECTOR_KEYS = TENSOR_DIRECTED_SELECTOR_KEYS
    TENSOR_UNDIRECTED_SELECTOR_KEYS = TENSOR_UNDIRECTED_SELECTOR_KEYS

    @staticmethod
    def _as_float(value: Any, default: float) -> float:
        return _as_float(value, default)

    @staticmethod
    def _as_optional_float(value: Any, default: float | None = None) -> float | None:
        return _as_optional_float(value, default)

    @staticmethod
    def _normalize_metric_channels(value: Any) -> list[str] | None:
        return normalize_metric_channels(value)

    @staticmethod
    def _normalize_metric_pairs(value: Any) -> list[tuple[str, str]] | None:
        return normalize_metric_pairs(value)

    @staticmethod
    def _normalize_metric_bands(value: Any) -> list[dict[str, Any]]:
        return normalize_metric_bands(value)

    @staticmethod
    def _validate_bands(value: list[dict[str, Any]]) -> tuple[bool, str]:
        return _validate_bands(value)

    @staticmethod
    def load_tensor_frequency_defaults(
        context: RecordContext,
    ) -> tuple[float, float, float]:
        return load_tensor_frequency_defaults(context)

    @staticmethod
    def validate_tensor_frequency_params(
        context: RecordContext,
        *,
        low_freq: float,
        high_freq: float,
        step_hz: float,
    ) -> tuple[bool, str, Any]:
        return validate_tensor_frequency_params(
            context,
            low_freq=low_freq,
            high_freq=high_freq,
            step_hz=step_hz,
        )


_VALIDATION_SVC = _IndicatorValidationSvc()


def _read_payload(path: Path) -> dict[str, Any] | None:
    try:
        payload = read_run_log(path)
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _notch_payload(params: dict[str, Any]) -> tuple[list[float], list[float]] | None:
    legacy_notch_fields = "notch_radii" not in params and "notch_widths" in params
    radii_value = (
        params.get("notch_radii")
        if "notch_radii" in params
        else params.get("notch_widths", DEFAULT_TENSOR_NOTCH_RADIUS)
    )
    try:
        notches, notch_radii = normalize_tensor_metric_notch_params(
            params.get("notches"),
            radii_value,
            legacy_mismatched_list_broadcast=legacy_notch_fields,
        )
    except Exception:
        return None
    return list(notches), list(notch_radii)


def _notch_intervals_signature(
    *,
    notches: list[float],
    notch_radii: list[float],
    low_freq: float,
    high_freq: float,
) -> list[list[float]]:
    intervals = _compute_notch_intervals(
        low_freq=float(low_freq),
        high_freq=float(high_freq),
        notches=tuple(notches),
        notch_radii=tuple(notch_radii),
    )
    clipped = sorted(
        (
            max(float(low), float(low_freq)),
            min(float(high), float(high_freq)),
        )
        for low, high in intervals
    )
    merged: list[list[float]] = []
    for low, high in clipped:
        if merged and float(low) <= float(merged[-1][1]) + TENSOR_NOTCH_TOLERANCE_HZ:
            merged[-1][1] = max(float(merged[-1][1]), float(high))
            continue
        merged.append([float(low), float(high)])
    return merged


def _frequency_interpolation_applied(
    *,
    low_freq: float,
    high_freq: float,
    step_hz: float,
    notch_intervals: list[list[float]],
) -> bool:
    if not notch_intervals:
        return False
    freqs = _build_frequency_grid(float(low_freq), float(high_freq), float(step_hz))
    _, removed = _cut_frequency_grid_by_intervals(
        freqs,
        [(float(low), float(high)) for low, high in notch_intervals],
    )
    return bool(np.any(removed))


def _normalize_channels(value: Any) -> list[str] | None:
    try:
        return normalize_metric_channels(value)
    except Exception:
        return None


def _normalize_pairs(value: Any, *, directed: bool) -> list[list[str]] | None:
    try:
        pairs = normalize_metric_pairs(value)
    except Exception:
        return None
    if pairs is None:
        return None
    normalized: list[list[str]] = []
    seen: set[tuple[str, str]] = set()
    for source, target in pairs:
        pair = (source, target) if directed else tuple(sorted((source, target)))
        if pair in seen:
            continue
        seen.add(pair)
        normalized.append([pair[0], pair[1]])
    return normalized


def _normalize_runtime_bands_signature(
    value: Any,
) -> dict[str, list[float] | list[list[float]]] | None:
    if not isinstance(value, dict):
        return None
    normalized: dict[str, list[float] | list[list[float]]] = {}
    for name in sorted(str(key).strip() for key in value.keys() if str(key).strip()):
        item = value.get(name)
        if (
            isinstance(item, (list, tuple))
            and len(item) == 2
            and all(isinstance(part, (int, float)) for part in item)
        ):
            normalized[name] = [float(item[0]), float(item[1])]
            continue
        if not isinstance(item, (list, tuple)):
            return None
        segments: list[list[float]] = []
        for segment in item:
            if not isinstance(segment, (list, tuple)) or len(segment) != 2:
                return None
            segments.append([float(segment[0]), float(segment[1])])
        normalized[name] = segments
    return normalized


def _burst_threshold_outputs_match(
    resolver: PathResolver,
    log_params: dict[str, Any],
) -> bool:
    try:
        artifact_payload = load_burst_threshold_json(
            resolver.tensor_metric_dir("burst") / "thresholds.json"
        )
        with tensor_metric_config_path(resolver, "burst").open(
            "r", encoding="utf-8"
        ) as handle:
            config_payload = yaml.safe_load(handle)
        if not isinstance(config_payload, dict):
            return False
        config_thresholds = normalize_burst_threshold_payload(
            config_payload.get("thresholds_used")
        )
        log_thresholds = normalize_burst_threshold_payload(
            log_params.get("thresholds_used")
        )
    except Exception:
        return False
    return artifact_payload == config_thresholds == log_thresholds


def _max_n_peaks_signature(value: Any) -> str | float:
    if isinstance(value, str) and value.strip().lower() == "inf":
        return "inf"
    parsed = float(value)
    return "inf" if np.isinf(parsed) else float(parsed)


def _periodic_freq_range(params: dict[str, Any]) -> list[float] | None:
    freq_range = params.get("freq_range_hz")
    if isinstance(freq_range, (list, tuple)) and len(freq_range) == 2:
        low = _as_optional_float(freq_range[0])
        high = _as_optional_float(freq_range[1])
        if low is not None and high is not None and high > low:
            return [float(low), float(high)]
    spec_low = _as_optional_float(params.get("specparam_low_freq"))
    spec_high = _as_optional_float(params.get("specparam_high_freq"))
    if spec_low is None or spec_high is None or spec_high <= spec_low:
        return None
    return [float(spec_low), float(spec_high)]


def _spectral_method_signature(
    params: dict[str, Any],
    *,
    require_multitaper_fields: bool = False,
) -> dict[str, Any]:
    method = str(params.get("method", "morlet")).strip().lower()
    if method == "multitaper":
        product = (
            _as_optional_float(params.get("mt_time_bandwidth_product"))
            if require_multitaper_fields
            else _as_float(params.get("mt_time_bandwidth_product"), 4.0)
        )
        minimum_cycles = (
            _as_optional_float(params.get("mt_min_cycles"))
            if require_multitaper_fields
            else _as_float(params.get("mt_min_cycles"), 3.0)
        )
        maximum_cycles = _as_optional_float(params.get("mt_max_cycles"))
        return {
            "method": method,
            "mt_time_bandwidth_product": product,
            "mt_min_cycles": minimum_cycles,
            "mt_max_cycles": maximum_cycles,
        }
    return {
        "method": method,
        "min_cycles": _as_optional_float(params.get("min_cycles"), 3.0),
        "max_cycles": _as_optional_float(params.get("max_cycles")),
    }


def _resolved_trgc_lag_plan(
    context: RecordContext,
    signature: dict[str, Any],
    *,
    gc_n_lags: int = 20,
    gc_lag_ms: float | None = None,
) -> tuple[tuple[int, int, int, int, int], ...] | None:
    nyquist = _load_finish_nyquist_hz(context)
    if nyquist is None:
        return None
    freqs = _build_frequency_grid(
        signature["low_freq"],
        min(signature["high_freq"], nyquist),
        signature["step_hz"],
    )
    return tuple(
        gc_group_key(output, fitted, order)
        for output, fitted, order in plan_trgc_lag_groups(
            freqs,
            sfreq=2.0 * nyquist,
            params=signature | {"gc_n_lags": gc_n_lags, "gc_lag_ms": gc_lag_ms},
            notch_intervals=signature["notch_intervals_hz"],
        )
    )


def _metric_log_signature(
    metric_key: str, params: dict[str, Any]
) -> dict[str, Any] | None:
    notch_payload = _notch_payload(params)
    if notch_payload is None:
        return None
    notches, notch_radii = notch_payload
    freq_range = (
        _periodic_freq_range(params) if metric_key == "periodic_aperiodic" else None
    )
    try:
        notch_intervals = _notch_intervals_signature(
            notches=notches,
            notch_radii=notch_radii,
            low_freq=freq_range[0] if freq_range else float(params.get("low_freq")),
            high_freq=freq_range[1] if freq_range else float(params.get("high_freq")),
        )
        notch_fields = {}
        if metric_key not in ("burst", "psi") and _frequency_interpolation_applied(
            low_freq=freq_range[0] if freq_range else float(params.get("low_freq")),
            high_freq=freq_range[1] if freq_range else float(params.get("high_freq")),
            step_hz=float(params.get("step_hz")),
            notch_intervals=notch_intervals,
        ):
            notch_fields["notch_interp_method"] = notch_method(metric_key, params)
    except (TypeError, ValueError):
        return None
    if metric_key == "raw_power":
        channels = _normalize_channels(params.get("selected_channels"))
        if channels is None:
            return None
        signature = {
            **notch_fields,
            "low_freq": float(params.get("low_freq")),
            "high_freq": float(params.get("high_freq")),
            "step_hz": float(params.get("step_hz")),
            **_spectral_method_signature(params, require_multitaper_fields=True),
            "time_resolution_s": float(params.get("time_resolution_s")),
            "hop_s": float(params.get("hop_s")),
            "mask_edge_effects": bool(params.get("mask_edge_effects", True)),
            "notch_intervals_hz": notch_intervals,
            "selected_channels": channels,
        }
        if signature["mask_edge_effects"] and bool(
            params.get("interpolation_applied", False)
        ):
            signature["mask_support_semantics"] = params.get("mask_support_semantics")
        return signature
    if metric_key == "periodic_aperiodic":
        channels = _normalize_channels(params.get("selected_channels"))
        if channels is None or freq_range is None:
            return None
        peak_width_limits = params.get("peak_width_limits_hz", [2.0, 12.0])
        if (
            not isinstance(peak_width_limits, (list, tuple))
            or len(peak_width_limits) != 2
        ):
            return None
        signature = {
            **notch_fields,
            "low_freq": float(params.get("low_freq")),
            "high_freq": float(params.get("high_freq")),
            "step_hz": float(params.get("step_hz")),
            **_spectral_method_signature(params, require_multitaper_fields=True),
            "time_resolution_s": float(params.get("time_resolution_s")),
            "hop_s": float(params.get("hop_s")),
            "freq_range_hz": freq_range,
            "freq_smooth_enabled": bool(params.get("freq_smooth_enabled", True)),
            "time_smooth_enabled": bool(params.get("time_smooth_enabled", True)),
            "aperiodic_mode": str(params.get("aperiodic_mode", "fixed")),
            "peak_width_limits_hz": [
                float(peak_width_limits[0]),
                float(peak_width_limits[1]),
            ],
            "max_n_peaks": _max_n_peaks_signature(params.get("max_n_peaks", "inf")),
            "min_peak_height": _as_float(params.get("min_peak_height"), 0.0),
            "peak_threshold": _as_float(params.get("peak_threshold"), 2.0),
            "fit_qc": active_rules(params.get("fit_qc", {}), params.get("aperiodic_mode", "fixed")),
            "fit_qc_threshold": _as_float(params.get("fit_qc_threshold"), 0.6),
            "mask_edge_effects": bool(params.get("mask_edge_effects", True)),
            "mask_support_semantics": params.get("mask_support_semantics"),
            "notch_intervals_hz": notch_intervals,
            "selected_channels": channels,
        }
        if signature["freq_smooth_enabled"]:
            signature["freq_smooth_sigma"] = _as_optional_float(
                params.get("freq_smooth_sigma"), 1.5
            )
        if signature["time_smooth_enabled"]:
            signature["time_smooth_kernel_size"] = _as_optional_int(
                params.get("time_smooth_kernel_size")
            )
        return signature
    if metric_key in {"coherence", "imcoh_abs", "plv", "ciplv", "pli", "wpli"}:
        if params.get("padding_mode") != CONNECTIVITY_PADDING_MODE:
            return None
        directed = False
        pairs = _normalize_pairs(params.get("selected_pairs"), directed=directed)
        if pairs is None:
            return None
        connectivity_metric_map = {
            "coherence": "coh",
            "imcoh_abs": "imcoh_abs",
            "plv": "plv",
            "ciplv": "ciplv",
            "pli": "pli",
            "wpli": "wpli",
        }
        signature = {
            **notch_fields,
            "low_freq": float(params.get("low_freq")),
            "high_freq": float(params.get("high_freq")),
            "step_hz": float(params.get("step_hz")),
            "time_resolution_s": float(params.get("time_resolution_s")),
            "hop_s": float(params.get("hop_s")),
            "connectivity_metric": connectivity_metric_map[metric_key],
            "padding_mode": CONNECTIVITY_PADDING_MODE,
            **_spectral_method_signature(params, require_multitaper_fields=True),
            "mask_edge_effects": bool(params.get("mask_edge_effects", True)),
            "notch_intervals_hz": notch_intervals,
            "selected_pairs": pairs,
        }
        if signature["mask_edge_effects"]:
            signature["mask_support_semantics"] = params.get("mask_support_semantics")
        return signature
    if metric_key == "trgc":
        if params.get("padding_mode") != CONNECTIVITY_PADDING_MODE:
            return None
        pairs = _normalize_pairs(params.get("selected_pairs"), directed=True)
        if pairs is None:
            return None
        signature = {
            **notch_fields,
            "low_freq": float(params.get("low_freq")),
            "high_freq": float(params.get("high_freq")),
            "step_hz": float(params.get("step_hz")),
            "time_resolution_s": float(params.get("time_resolution_s")),
            "hop_s": float(params.get("hop_s")),
            "connectivity_metric": "trgc",
            "padding_mode": CONNECTIVITY_PADDING_MODE,
            **_spectral_method_signature(params, require_multitaper_fields=True),
            "group_by_samples": bool(params.get("group_by_samples", False)),
            "mask_edge_effects": bool(params.get("mask_edge_effects", True)),
            "notch_intervals_hz": notch_intervals,
            "selected_pairs": pairs,
        }
        if not signature["group_by_samples"]:
            signature["round_ms"] = _as_float(params.get("round_ms"), 50.0)
        if signature["mask_edge_effects"]:
            signature["mask_support_semantics"] = params.get("mask_support_semantics")
        if notch_fields:
            signature["trgc_notch_handling"] = params.get("trgc_notch_handling")
        group_counts = params.get("window_group_counts") or []
        if isinstance(group_counts, dict):
            group_counts = group_counts.get("gc", [])
        lag_plan = gc_lag_plan_signature(group_counts)
        if lag_plan is not None:
            signature["gc_lag_plan"] = lag_plan
        elif params.get("gc_lag_ms") is not None:
            return None
        else:
            signature["gc_n_lags"] = _as_int(params.get("gc_n_lags"), 20)
        return signature
    if metric_key == "psi":
        if params.get("coherency_estimation") != PSI_COHERENCY_ESTIMATION:
            return None
        pairs = _normalize_pairs(params.get("selected_pairs"), directed=True)
        bands_used = _normalize_runtime_bands_signature(params.get("bands_used"))
        if pairs is None or bands_used is None:
            return None
        method_signature = _spectral_method_signature(
            params, require_multitaper_fields=True
        )
        signature = {
            "low_freq": float(params.get("low_freq")),
            "high_freq": float(params.get("high_freq")),
            **method_signature,
            "time_resolution_s": float(params.get("time_resolution_s")),
            "hop_s": float(params.get("hop_s")),
            "mask_edge_effects": bool(params.get("mask_edge_effects", True)),
            "notch_intervals_hz": notch_intervals,
            "bands_used": bands_used,
            "selected_pairs": pairs,
        }
        signature["coherency_estimation"] = PSI_COHERENCY_ESTIMATION
        signature["step_hz"] = float(params.get("step_hz"))
        return signature
    if metric_key == "burst":
        burst_policy = transform_policy_metadata(
            get_transform_policy(TENSOR_METRICS_BY_KEY["burst"].value_transform_mode)
        )
        if params.get(VALUE_TRANSFORM_POLICY_KEY) != burst_policy:
            return None
        channels = _normalize_channels(params.get("selected_channels"))
        bands_used = _normalize_runtime_bands_signature(params.get("bands_used"))
        if channels is None or bands_used is None:
            return None
        if not has_compatible_burst_value_semantics(
            params.get("value_semantics"),
            bands_segments_hz=bands_used,
        ):
            return None
        threshold_mode = params.get("threshold_mode")
        if threshold_mode not in {"computed", "provided"}:
            return None
        mask_edge_effects = bool(params.get("mask_edge_effects", True))
        boundary_isolated_filter_effective = bool(
            mask_edge_effects and bool(params.get("boundary_isolated_filter", False))
        )
        try:
            estimator_signature = normalize_burst_estimator_signature(
                params.get("estimator_signature")
            )
        except ValueError:
            return None
        signature = {
            "low_freq": float(params.get("low_freq")),
            "high_freq": float(params.get("high_freq")),
            "min_cycles": _as_float(params.get("min_cycles"), 2.0),
            "max_cycles": _as_optional_float(params.get("max_cycles")),
            "hop_s": BURST_NATIVE_HOP_S,
            "decim": BURST_NATIVE_DECIM,
            "mask_edge_effects": mask_edge_effects,
            "boundary_isolated_filter_effective": (boundary_isolated_filter_effective),
            "threshold_mode": threshold_mode,
            "notch_intervals_hz": notch_intervals,
            "bands_used": bands_used,
            "selected_channels": channels,
            "estimator_signature": estimator_signature,
            "value_semantics": dict(params["value_semantics"]),
            VALUE_TRANSFORM_POLICY_KEY: burst_policy,
        }
        if estimator_signature["method"] == "hilbert":
            filter_method = str(params.get("hilbert_filter_method", "")).strip().lower()
            if filter_method != estimator_signature["filter_method"]:
                return None
            signature["hilbert_filter_method"] = filter_method
            tolerance = _as_float(params.get("hilbert_edge_tolerance_pct"), np.nan)
            if not np.isfinite(tolerance) or not (0.0 < tolerance < 100.0):
                return None
            signature["hilbert_edge_tolerance_pct"] = tolerance
        else:
            threshold_payload = normalize_burst_threshold_payload(
                params.get("thresholds_used")
            )
            if threshold_payload["value_semantics"] != params["value_semantics"]:
                return None
            signature["notch_methods_by_band"] = {
                band["name"]: band["notch_interp_method"]
                for band in threshold_payload["bands"]
                if "notch_interp_method" in band
            }
            signature["frequency_grid_hz_by_band"] = {
                band["name"]: recorded_burst_band_grid(
                    band, estimator_signature["freq_step_hz"]
                )
                for band in threshold_payload["bands"]
            }
        if threshold_mode == "provided":
            try:
                _, signature["thresholds_used"] = select_burst_threshold_subset(
                    params.get("thresholds_used"),
                    channels=channels,
                    bands=bands_used,
                    estimator=estimator_signature,
                    frequency_grid_hz_by_band=signature.get(
                        "frequency_grid_hz_by_band"
                    ),
                    notch_methods_by_band=signature.get("notch_methods_by_band"),
                )
            except ValueError:
                return None
            return signature
        baseline_keep = (
            sorted(
                {
                    str(item).strip()
                    for item in (params.get("baseline_keep") or [])
                    if str(item).strip()
                }
            )
            or None
        )
        signature.update(
            {
                "percentile": _as_float(params.get("percentile"), 75.0),
                "baseline_keep": baseline_keep,
                "baseline_match": "exact",
                "baseline_fallback": (
                    str(params.get("baseline_fallback", "full")).strip().lower()
                    if baseline_keep is not None
                    else None
                ),
            }
        )
        return signature
    return None


def _psi_or_burst_bands_signature(
    *,
    metric_key: str,
    metric_low: float,
    metric_high: float,
    bands: list[dict[str, Any]],
    notches: list[float],
    notch_radii: list[float],
) -> dict[str, list[float] | list[list[float]]] | None:
    notch_intervals = _compute_notch_intervals(
        low_freq=metric_low,
        high_freq=metric_high,
        notches=tuple(notches),
        notch_radii=tuple(notch_radii),
    )
    if metric_key == "psi":
        runtime_bands = _build_psi_runtime_bands(
            bands=bands,
            low_freq=metric_low,
            high_freq=metric_high,
            notch_intervals=notch_intervals,
        )
        return _normalize_runtime_bands_signature(
            _serialize_psi_runtime_bands(runtime_bands)
        )
    runtime_bands, _, _ = _build_burst_runtime_bands(
        bands=bands,
        low_freq=metric_low,
        high_freq=metric_high,
        notch_intervals=notch_intervals,
    )
    return _normalize_runtime_bands_signature(
        _serialize_burst_runtime_bands(runtime_bands)
    )


def _current_metric_signature(
    context: RecordContext,
    *,
    metric_key: str,
    metric_params: dict[str, Any],
    mask_edge_effects: bool,
    channel_inventory: TensorChannelInventory | None = None,
) -> dict[str, Any] | None:
    spec = TENSOR_METRICS_BY_KEY.get(metric_key)
    if spec is None or not spec.supported:
        return None
    effective_params = dict(metric_params)
    if isinstance(channel_inventory, TensorChannelInventory):
        if metric_key in TENSOR_CHANNEL_SELECTOR_KEYS:
            channels, _excluded_channels = select_usable_channels(
                effective_params.get("selected_channels"),
                inventory=channel_inventory,
            )
            effective_params["selected_channels"] = channels
        elif metric_key in (
            TENSOR_UNDIRECTED_SELECTOR_KEYS | TENSOR_DIRECTED_SELECTOR_KEYS
        ):
            pairs, _excluded_pairs = select_usable_pairs(
                effective_params.get("selected_pairs"),
                inventory=channel_inventory,
            )
            if pairs is not None:
                effective_params["selected_pairs"] = [list(pair) for pair in pairs]
    prepared = prepare_metric_plan_inputs(
        _VALIDATION_SVC,
        context,
        metric_key=metric_key,
        metric_label=spec.display_name,
        metric_params=effective_params,
    )
    params = prepared.metric_params
    interp_method = notch_method(metric_key, params)
    notch_payload = _notch_payload(params)
    if notch_payload is None:
        return None
    notches, notch_radii = notch_payload
    fit_range = (
        prepared.parsed_freq_range if metric_key == "periodic_aperiodic" else None
    )
    notch_intervals = _notch_intervals_signature(
        notches=notches,
        notch_radii=notch_radii,
        low_freq=fit_range[0] if fit_range else prepared.metric_low,
        high_freq=fit_range[1] if fit_range else prepared.metric_high,
    )
    notch_fields = {}
    if metric_key not in ("burst", "psi") and _frequency_interpolation_applied(
        low_freq=fit_range[0] if fit_range else prepared.metric_low,
        high_freq=fit_range[1] if fit_range else prepared.metric_high,
        step_hz=prepared.metric_step,
        notch_intervals=notch_intervals,
    ):
        notch_fields["notch_interp_method"] = interp_method
    if metric_key == "raw_power":
        channels = _normalize_channels(prepared.metric_channels)
        if channels is None:
            return None
        signature = {
            **notch_fields,
            "low_freq": prepared.metric_low,
            "high_freq": prepared.metric_high,
            "step_hz": prepared.metric_step,
            **_spectral_method_signature(params),
            "time_resolution_s": float(params["time_resolution_s"]),
            "hop_s": float(params["hop_s"]),
            "mask_edge_effects": bool(mask_edge_effects),
            "notch_intervals_hz": notch_intervals,
            "selected_channels": channels,
        }
        if signature["mask_edge_effects"] and notch_fields:
            signature["mask_support_semantics"] = ESTIMATOR_MASK_SUPPORT_SEMANTICS
        return signature
    if metric_key == "periodic_aperiodic":
        channels = _normalize_channels(prepared.metric_channels)
        if channels is None or prepared.parsed_freq_range is None:
            return None
        peak_width_limits = prepared.parsed_peak_width_limits
        signature = {
            **notch_fields,
            "low_freq": prepared.metric_low,
            "high_freq": prepared.metric_high,
            "step_hz": prepared.metric_step,
            **_spectral_method_signature(params),
            "time_resolution_s": float(params["time_resolution_s"]),
            "hop_s": float(params["hop_s"]),
            "freq_range_hz": [
                float(prepared.parsed_freq_range[0]),
                float(prepared.parsed_freq_range[1]),
            ],
            "freq_smooth_enabled": bool(params["freq_smooth_enabled"]),
            "time_smooth_enabled": bool(params["time_smooth_enabled"]),
            "aperiodic_mode": str(params["aperiodic_mode"]),
            "peak_width_limits_hz": [
                float(peak_width_limits[0]),
                float(peak_width_limits[1]),
            ],
            "max_n_peaks": _max_n_peaks_signature(params["max_n_peaks"]),
            "min_peak_height": float(params["min_peak_height"]),
            "peak_threshold": float(params["peak_threshold"]),
            "fit_qc": active_rules(params.get("fit_qc", {}), params.get("aperiodic_mode", "fixed")),
            "fit_qc_threshold": float(params["fit_qc_threshold"]),
            "mask_edge_effects": bool(mask_edge_effects),
            "mask_support_semantics": MASK_SUPPORT_SEMANTICS,
            "notch_intervals_hz": notch_intervals,
            "selected_channels": channels,
        }
        if signature["freq_smooth_enabled"]:
            signature["freq_smooth_sigma"] = params["freq_smooth_sigma"]
        if signature["time_smooth_enabled"]:
            signature["time_smooth_kernel_size"] = params["time_smooth_kernel_size"]
        return signature
    if metric_key in {"coherence", "imcoh_abs", "plv", "ciplv", "pli", "wpli"}:
        pairs = _normalize_pairs(prepared.metric_pairs, directed=False)
        if pairs is None:
            return None
        connectivity_metric_map = {
            "coherence": "coh",
            "imcoh_abs": "imcoh_abs",
            "plv": "plv",
            "ciplv": "ciplv",
            "pli": "pli",
            "wpli": "wpli",
        }
        signature = {
            **notch_fields,
            "low_freq": prepared.metric_low,
            "high_freq": prepared.metric_high,
            "step_hz": prepared.metric_step,
            "time_resolution_s": float(params["time_resolution_s"]),
            "hop_s": float(params["hop_s"]),
            "connectivity_metric": connectivity_metric_map[metric_key],
            "padding_mode": CONNECTIVITY_PADDING_MODE,
            **_spectral_method_signature(params),
            "mask_edge_effects": bool(mask_edge_effects),
            "notch_intervals_hz": notch_intervals,
            "selected_pairs": pairs,
        }
        if signature["mask_edge_effects"]:
            signature["mask_support_semantics"] = ESTIMATOR_MASK_SUPPORT_SEMANTICS
        return signature
    if metric_key == "trgc":
        pairs = _normalize_pairs(prepared.metric_pairs, directed=True)
        if pairs is None:
            return None
        signature = {
            **notch_fields,
            "low_freq": prepared.metric_low,
            "high_freq": prepared.metric_high,
            "step_hz": prepared.metric_step,
            "time_resolution_s": float(params["time_resolution_s"]),
            "hop_s": float(params["hop_s"]),
            "connectivity_metric": "trgc",
            "padding_mode": CONNECTIVITY_PADDING_MODE,
            **_spectral_method_signature(params),
            "group_by_samples": bool(params["group_by_samples"]),
            "mask_edge_effects": bool(mask_edge_effects),
            "notch_intervals_hz": notch_intervals,
            "selected_pairs": pairs,
        }
        if not signature["group_by_samples"]:
            signature["round_ms"] = float(params["round_ms"])
        if signature["mask_edge_effects"]:
            signature["mask_support_semantics"] = ESTIMATOR_MASK_SUPPORT_SEMANTICS
        if notch_fields:
            signature["trgc_notch_handling"] = TRGC_NOTCH_HANDLING[
                notch_fields["notch_interp_method"]
            ]
        lag_plan = _resolved_trgc_lag_plan(
            context, signature, gc_lag_ms=float(params["gc_lag_ms"])
        )
        if lag_plan is None:
            return None
        signature["gc_lag_plan"] = lag_plan
        return signature
    if metric_key == "psi":
        pairs = _normalize_pairs(prepared.metric_pairs, directed=True)
        bands = normalize_metric_bands(params.get("bands"))
        bands_used = _psi_or_burst_bands_signature(
            metric_key=metric_key,
            metric_low=prepared.metric_low,
            metric_high=prepared.metric_high,
            bands=bands,
            notches=notches,
            notch_radii=notch_radii,
        )
        if pairs is None or bands_used is None:
            return None
        method_signature = _spectral_method_signature(params)
        signature = {
            "low_freq": prepared.metric_low,
            "high_freq": prepared.metric_high,
            **method_signature,
            "time_resolution_s": float(params["time_resolution_s"]),
            "hop_s": float(params["hop_s"]),
            "mask_edge_effects": bool(mask_edge_effects),
            "notch_intervals_hz": notch_intervals,
            "bands_used": bands_used,
            "selected_pairs": pairs,
        }
        signature["coherency_estimation"] = PSI_COHERENCY_ESTIMATION
        signature["step_hz"] = prepared.metric_step
        return signature
    if metric_key == "burst":
        channels = _normalize_channels(prepared.metric_channels)
        bands = normalize_metric_bands(params.get("bands"))
        estimator_signature = burst_estimator_signature(
            method=params.get("method", "hilbert"),
            hilbert_filter_method=params.get("hilbert_filter_method", "iir"),
            filter_order=4,
            hilbert_edge_tolerance_pct=params.get("hilbert_edge_tolerance_pct", 10.0),
            freq_step_hz=params.get("freq_step_hz", 1.0),
            morlet_n_cycles=params.get(
                "morlet_n_cycles", BURST_DEFAULT_MORLET_N_CYCLES
            ),
            mt_n_cycles=params.get("mt_n_cycles", 7.0),
            mt_time_bandwidth_product=params.get("mt_time_bandwidth_product", 4.0),
        )
        runtime_bands, spectral_grids, band_methods = _build_burst_runtime_bands(
            notch_interp_method=interp_method,
            bands=bands,
            low_freq=prepared.metric_low,
            high_freq=prepared.metric_high,
            notch_intervals=[
                (float(segment[0]), float(segment[1])) for segment in notch_intervals
            ],
            spectral_step=estimator_signature.get("freq_step_hz"),
            spectral_notches=(
                decimal_notch_intervals(notches, notch_radii)
                if estimator_signature["method"] != "hilbert"
                else None
            ),
        )
        bands_used = _normalize_runtime_bands_signature(
            _serialize_burst_runtime_bands(runtime_bands)
        )
        if channels is None or bands_used is None:
            return None
        thresholds_payload = params.get("thresholds")
        threshold_mode = "provided" if thresholds_payload is not None else "computed"
        boundary_isolated_filter_effective = bool(
            mask_edge_effects and bool(params.get("boundary_isolated_filter", True))
        )
        signature = {
            "low_freq": prepared.metric_low,
            "high_freq": prepared.metric_high,
            "min_cycles": float(params["min_cycles"]),
            "max_cycles": params["max_cycles"],
            "hop_s": BURST_NATIVE_HOP_S,
            "decim": BURST_NATIVE_DECIM,
            "mask_edge_effects": bool(mask_edge_effects),
            "boundary_isolated_filter_effective": (boundary_isolated_filter_effective),
            "threshold_mode": threshold_mode,
            "notch_intervals_hz": notch_intervals,
            "bands_used": bands_used,
            "selected_channels": channels,
            "estimator_signature": estimator_signature,
            "value_semantics": burst_value_semantics(
                interp_method if band_methods else "none"
            ),
            VALUE_TRANSFORM_POLICY_KEY: transform_policy_metadata(
                get_transform_policy(
                    TENSOR_METRICS_BY_KEY["burst"].value_transform_mode
                )
            ),
        }
        if estimator_signature["method"] == "hilbert":
            signature["hilbert_filter_method"] = str(
                estimator_signature["filter_method"]
            )
            signature["hilbert_edge_tolerance_pct"] = float(
                params.get("hilbert_edge_tolerance_pct", 10.0)
            )
        else:
            signature["notch_methods_by_band"] = band_methods
            signature["frequency_grid_hz_by_band"] = spectral_grids
        if threshold_mode == "provided":
            _, thresholds_used = select_burst_threshold_subset(
                thresholds_payload,
                channels=channels,
                bands=bands_used,
                estimator=estimator_signature,
                frequency_grid_hz_by_band=spectral_grids,
                notch_methods_by_band=band_methods,
            )
            signature["thresholds_used"] = thresholds_used
            return signature
        baseline_keep = (
            sorted(
                {
                    str(item).strip()
                    for item in (params.get("baseline_keep") or [])
                    if str(item).strip()
                }
            )
            or None
        )
        signature.update(
            {
                "percentile": float(params["percentile"]),
                "baseline_keep": baseline_keep,
                "baseline_match": "exact",
                "baseline_fallback": (
                    BURST_BASELINE_FALLBACK if baseline_keep is not None else None
                ),
            }
        )
        return signature
    return None


def tensor_metric_panel_state(
    context: RecordContext | None,
    *,
    metric_key: str,
    metric_params: dict[str, Any] | None,
    mask_edge_effects: bool,
    channel_inventory: TensorChannelInventory | None = None,
) -> str:
    """Return `gray|yellow|green` for one Build Tensor metric row.

    Read Finish channel eligibility only when comparing a completed result and
    the caller has not supplied the current record's channel inventory.
    """
    if context is None:
        return "gray"
    resolver = PathResolver(context)
    log_path = tensor_metric_log_path(resolver, metric_key)
    payload = _read_payload(log_path)
    if payload is None:
        return "gray"
    completed = payload.get("completed")
    if completed is False:
        return "yellow"
    if completed is not True:
        return "gray"
    if log_path.exists() and not tensor_metric_lineage_is_current(resolver, metric_key):
        return "yellow"
    params = payload.get("params")
    if not isinstance(params, dict):
        return "yellow"
    if (
        bool(params.get("mask_edge_effects", True))
        and params.get("annotation_scope_semantics") != ANNOTATION_SCOPE_SEMANTICS
        and finish_has_channel_specific_mask_annotations(context)
    ):
        return "yellow"
    try:
        completed_signature = _metric_log_signature(metric_key, params)
    except Exception:
        return "yellow"
    if completed_signature is None:
        return "yellow"
    if metric_key == "burst" and not _burst_threshold_outputs_match(resolver, params):
        return "yellow"
    current_params = dict(metric_params) if isinstance(metric_params, dict) else {}
    try:
        if channel_inventory is None:
            channel_inventory = load_tensor_channel_inventory(
                resolver.preproc_step_dir("finish", create=False) / "raw.fif"
            )
        current_signature = _current_metric_signature(
            context,
            metric_key=metric_key,
            metric_params=current_params,
            mask_edge_effects=mask_edge_effects,
            channel_inventory=channel_inventory,
        )
    except Exception:
        return "yellow"
    if current_signature is None:
        return "yellow"
    if metric_key == "trgc" and "gc_n_lags" in completed_signature:
        legacy_order = completed_signature.pop("gc_n_lags")
        current_plan = current_signature.pop("gc_lag_plan")
        if current_signature != completed_signature:
            return "yellow"
        try:
            legacy_plan = _resolved_trgc_lag_plan(
                context, completed_signature, gc_n_lags=legacy_order
            )
        except ValueError:
            return "yellow"
        return "green" if current_plan == legacy_plan else "yellow"
    return "green" if current_signature == completed_signature else "yellow"


__all__ = ["tensor_metric_panel_state"]
