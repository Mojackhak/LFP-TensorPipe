"""Pure helpers for GUI parameter/default normalization and nested dict ops."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any


def deep_merge_dict(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, value in overlay.items():
        if (
            key != "significance_thresholds_by_channel"
            and isinstance(value, dict)
            and isinstance(merged.get(key), dict)
        ):
            merged[key] = deep_merge_dict(dict(merged.get(key, {})), dict(value))
        elif key == "significance_thresholds_by_channel" and isinstance(value, dict):
            merged[key] = dict(value)
        else:
            merged[key] = value
    return merged


def _cleanline_threshold_nodes(advance_params: Any) -> list[dict[str, Any]]:
    if not isinstance(advance_params, dict):
        return []
    model = advance_params.get("notch_model")
    if not isinstance(model, dict):
        return []
    nodes: list[dict[str, Any]] = []
    params_by_method = model.get("params_by_method")
    if isinstance(params_by_method, dict) and isinstance(
        params_by_method.get("cleanline"), dict
    ):
        nodes.append(params_by_method["cleanline"])
    if model.get("method") == "cleanline" and isinstance(model.get("params"), dict):
        nodes.append(model["params"])
    return nodes


def has_cleanline_channel_thresholds(advance_params: Any) -> bool:
    """Return whether Filter Advance params contain any CleanLine channel overrides."""
    return any(
        isinstance(node.get("significance_thresholds_by_channel"), dict)
        and bool(node["significance_thresholds_by_channel"])
        for node in _cleanline_threshold_nodes(advance_params)
    )


def filter_cleanline_channel_thresholds(
    advance_params: dict[str, Any],
    channel_names: Sequence[str] | None,
) -> dict[str, Any]:
    """Scope CleanLine per-channel threshold overrides to the provided channels."""
    if not isinstance(advance_params, dict) or channel_names is None:
        return advance_params
    model = advance_params.get("notch_model")
    if not isinstance(model, dict):
        return advance_params
    allowed = set(channel_names)
    updated_model: dict[str, Any] | None = None

    params_by_method = model.get("params_by_method")
    if isinstance(params_by_method, dict):
        cleanline = params_by_method.get("cleanline")
        if isinstance(cleanline, dict):
            overrides = cleanline.get("significance_thresholds_by_channel")
            if isinstance(overrides, dict):
                filtered = {
                    name: value for name, value in overrides.items() if name in allowed
                }
                if filtered != overrides:
                    updated_model = dict(model)
                    updated_methods = dict(params_by_method)
                    updated_cleanline = dict(cleanline)
                    updated_cleanline["significance_thresholds_by_channel"] = filtered
                    updated_methods["cleanline"] = updated_cleanline
                    updated_model["params_by_method"] = updated_methods

    if model.get("method") == "cleanline" and isinstance(model.get("params"), dict):
        params = model["params"]
        overrides = params.get("significance_thresholds_by_channel")
        if isinstance(overrides, dict):
            filtered = {
                name: value for name, value in overrides.items() if name in allowed
            }
            if filtered != overrides:
                updated_model = dict(updated_model or model)
                updated_params = dict(params)
                updated_params["significance_thresholds_by_channel"] = filtered
                updated_model["params"] = updated_params

    if updated_model is None:
        return advance_params
    return {**advance_params, "notch_model": updated_model}


def nested_get(payload: dict[str, Any], path: tuple[str, ...]) -> Any:
    current: Any = payload
    for token in path:
        if not isinstance(current, dict) or token not in current:
            return None
        current = current[token]
    return current


def nested_set(payload: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    if not path:
        return
    current: dict[str, Any] = payload
    for token in path[:-1]:
        node = current.get(token)
        if not isinstance(node, dict):
            node = {}
            current[token] = node
        current = node
    current[path[-1]] = value


def default_preproc_viz_psd_params() -> dict[str, Any]:
    return dict(
        fmin=1.0,
        fmax=200.0,
        n_fft=1024,
        welch_overlap_percent=0.0,
        mt_psd_mode="whole",
        mt_overlap_percent=50.0,
        window_length_s=4.0,
        average=True,
        method="welch",
        tmin=None,
        tmax=None,
        exclude_bad=True,
        bandwidth=1.0,
        cycles=None,
        n_freqs=400,
        spacing="linear",
    )


def default_preproc_filter_basic_params() -> dict[str, Any]:
    return {
        "notches": [50.0, 100.0],
        "l_freq": 1.0,
        "h_freq": 200.0,
    }


def normalize_filter_notches_config(value: Any) -> list[float]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = [item.strip() for item in value.split(",") if item.strip()]
        if not parts:
            return []
        parsed = [float(item) for item in parts]
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        parsed = [float(value)]
    elif isinstance(value, (list, tuple)):
        if any(isinstance(item, bool) for item in value):
            raise ValueError("notches must contain positive finite numbers.")
        parsed = [float(item) for item in value]
    else:
        raise ValueError("notches must be a number, list, or comma-separated string.")
    if any(not math.isfinite(item) or item <= 0.0 for item in parsed):
        raise ValueError("notches must contain positive finite numbers.")
    return parsed


def _normalize_optional_filter_frequency(
    value: Any,
    *,
    field_name: str,
) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric when provided.")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{field_name} must be finite when provided.")
    return parsed


def normalize_preproc_filter_basic_params(
    params: dict[str, Any] | None,
) -> tuple[bool, dict[str, Any], str]:
    defaults = default_preproc_filter_basic_params()
    if params is None:
        return True, defaults, ""
    if not isinstance(params, dict):
        return False, defaults, "Filter basic params must be a dictionary."

    merged = dict(defaults)
    for key in ("notches", "l_freq", "h_freq"):
        if key in params:
            merged[key] = params[key]
    try:
        notches = normalize_filter_notches_config(merged["notches"])
        l_freq = _normalize_optional_filter_frequency(
            merged["l_freq"], field_name="l_freq"
        )
        h_freq = _normalize_optional_filter_frequency(
            merged["h_freq"], field_name="h_freq"
        )
    except Exception as exc:  # noqa: BLE001
        return False, defaults, str(exc)

    if l_freq is not None and l_freq < 0.0:
        return False, defaults, "l_freq must be >= 0 when provided."
    if h_freq is not None and h_freq <= 0.0:
        return False, defaults, "h_freq must be > 0 when provided."
    if l_freq is not None and h_freq is not None and h_freq <= l_freq:
        return (
            False,
            defaults,
            "h_freq must be greater than l_freq when both are provided.",
        )

    return True, {"notches": notches, "l_freq": l_freq, "h_freq": h_freq}, ""


def default_preproc_viz_tfr_params() -> dict[str, Any]:
    return dict(
        fmin=1.0,
        fmax=120.0,
        n_freqs=40,
        decim=4,
        mt_overlap_percent=None,
        method="morlet",
        tmin=None,
        tmax=None,
        exclude_bad=True,
        average=True,
        cycles=None,
        window_length_s=4.0,
        bandwidth=1.0,
        spacing="log",
    )


def _active_viz_numbers(mode, method, mt_psd_mode, *, auto_hop):
    keys = ["fmin", "fmax", "tmin", "tmax"]
    if method == "welch":
        keys += ["n_fft", "welch_overlap_percent"]
    else:
        keys.append("n_freqs")
    if method == "morlet":
        keys.append("cycles")
    if method == "multitaper":
        keys.append("bandwidth")
        if mode == "tfr" or mt_psd_mode == "windowed":
            keys += ["window_length_s", "mt_overlap_percent"]
    if mode == "tfr" and (method != "multitaper" or auto_hop):
        keys.append("decim")
    return keys


def preproc_viz_compute_params(params: dict[str, Any], mode: str) -> dict[str, Any]:
    """Select the effective calculation settings from normalized plot settings."""
    method = params["method"]
    numeric_keys = _active_viz_numbers(
        mode,
        method,
        params.get("mt_psd_mode"),
        auto_hop=params.get("mt_overlap_percent") is None,
    )
    effective = {key: 0.0 if params[key] == 0 else params[key] for key in numeric_keys}
    effective.update(method=method, exclude_bad=params["exclude_bad"])
    if method != "welch":
        effective["spacing"] = params["spacing"]
    if method == "multitaper" and mode == "psd":
        effective["mt_psd_mode"] = params["mt_psd_mode"]
    effective["tmin"] = effective["tmin"] or 0.0
    return effective


def _normalize_viz(params, mode):
    defaults = (
        default_preproc_viz_psd_params()
        if mode == "psd"
        else default_preproc_viz_tfr_params()
    )
    if params is not None and not isinstance(params, dict):
        return False, defaults, f"{mode.upper()} params must be a dictionary."
    merged = {**defaults, **{k: v for k, v in (params or {}).items() if k in defaults}}
    try:
        methods = (
            ("welch", "multitaper", "morlet")
            if mode == "psd"
            else ("morlet", "multitaper")
        )
        if merged["method"] not in methods:
            raise ValueError("Unsupported method.")
        for key in ("average", "exclude_bad"):
            if not isinstance(merged[key], bool):
                raise ValueError(f"{key} must be true or false.")
        method = merged["method"]
        mt_psd_mode = merged.get("mt_psd_mode")
        if method != "welch" and merged["spacing"] not in ("linear", "log"):
            raise ValueError("spacing must be linear or log.")
        if (
            method == "multitaper"
            and mode == "psd"
            and mt_psd_mode not in ("whole", "windowed")
        ):
            raise ValueError("mt_psd_mode must be whole or windowed.")
        auto_hop = merged.get("mt_overlap_percent") in (None, "")
        active = _active_viz_numbers(mode, method, mt_psd_mode, auto_hop=auto_hop)
        for key in active:
            raw = merged[key]
            if mode == "tfr" and key == "mt_overlap_percent" and auto_hop:
                merged[key] = None
                continue
            if key in ("tmin", "tmax", "cycles") and (raw is None or raw == ""):
                merged[key] = None
                continue
            if isinstance(raw, bool):
                raise ValueError(f"{key} must be numeric.")
            try:
                value = float(raw)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{key} must be numeric.") from exc
            if not math.isfinite(value):
                raise ValueError(f"{key} must be finite.")
            if key in ("n_fft", "n_freqs", "decim"):
                minimum = {"n_fft": 16, "n_freqs": 4, "decim": 1}[key]
                if not value.is_integer() or value < minimum:
                    raise ValueError(f"{key} must be an integer >= {minimum}.")
                value = int(value)
            elif key in ("mt_overlap_percent", "welch_overlap_percent"):
                if not 0 <= value < 100:
                    raise ValueError(f"{key} must be at least zero and less than 100.")
            elif value < 0 or (key not in ("fmin", "tmin") and value == 0):
                raise ValueError(f"{key} is outside the allowed range.")
            merged[key] = value
        if merged["fmax"] <= merged["fmin"]:
            raise ValueError("fmax must be greater than fmin.")
        if merged["fmin"] == 0 and (
            mode == "tfr"
            or merged["method"] == "morlet"
            or (merged["method"] != "welch" and merged["spacing"] == "log")
        ):
            raise ValueError(
                "fmin must be positive for wavelets or logarithmic spacing."
            )
        if merged["tmax"] is not None and merged["tmax"] <= (merged["tmin"] or 0):
            raise ValueError("tmax must be greater than tmin.")
        if (
            mode == "tfr"
            and merged["method"] == "multitaper"
            and merged["window_length_s"] * merged["bandwidth"] < 2
        ):
            raise ValueError("window_length_s times bandwidth must be >= 2.")
        if (
            mode == "psd"
            and merged["method"] == "multitaper"
            and merged["mt_psd_mode"] == "windowed"
            and merged["window_length_s"] * merged["bandwidth"] < 1
        ):
            raise ValueError(
                "window_length_s times bandwidth must be >= 1 for windowed PSD."
            )
    except ValueError as exc:
        return False, defaults, str(exc)
    return True, merged, ""


def normalize_preproc_viz_psd_params(params):
    return _normalize_viz(params, "psd")


def normalize_preproc_viz_tfr_params(params):
    return _normalize_viz(params, "tfr")


__all__ = [
    "deep_merge_dict",
    "filter_cleanline_channel_thresholds",
    "has_cleanline_channel_thresholds",
    "nested_get",
    "nested_set",
    "default_preproc_viz_psd_params",
    "default_preproc_filter_basic_params",
    "normalize_filter_notches_config",
    "normalize_preproc_filter_basic_params",
    "normalize_preproc_viz_psd_params",
    "default_preproc_viz_tfr_params",
    "normalize_preproc_viz_tfr_params",
]
