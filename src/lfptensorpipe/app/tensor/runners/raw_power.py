"""Raw-power metric runner."""

from __future__ import annotations

from lfptensorpipe.lfp.interp.registry import notch_method

from ..task_progress import publish_metric

from typing import Any
from functools import partial

import numpy as np

from lfptensorpipe.app.path_resolver import RecordContext
from lfptensorpipe.utils.transforms import (
    attach_transform_policy,
    get_transform_policy,
)

from .. import service as svc
from ..cancellation import BuildTensorCancellationRequested
from ..lineage import require_tensor_input_generation_unchanged, tensor_runner_entry


@partial(tensor_runner_entry, raw_power=True)
def run_raw_power_metric(
    context: RecordContext,
    *,
    low_freq: float,
    high_freq: float,
    step_hz: float,
    mask_edge_effects: bool,
    bands: list[dict[str, Any]],
    selected_channels: list[str] | None,
    method: str = "morlet",
    time_resolution_s: float = 0.5,
    hop_s: float = 0.025,
    min_cycles: float | None = 3.0,
    max_cycles: float | None = None,
    mt_time_bandwidth_product: float = 4.0,
    mt_min_cycles: float = 3.0,
    mt_max_cycles: float | None = None,
    notches: Any = None,
    notch_radii: Any = 2.0,
    notch_interp_method: str = "linear",
    n_jobs: int = 1,
    outer_n_jobs: int = 1,
    read_raw_fif_fn=None,
    tfr_grid_fn=None,
    interpolate_freq_tensor_fn=None,
    load_tensor_filter_inheritance_fn=None,
) -> tuple[bool, str]:
    if tfr_grid_fn is None:
        from lfptensorpipe.lfp.tfr.grid import grid as tfr_grid
    else:
        tfr_grid = tfr_grid_fn
    if interpolate_freq_tensor_fn is None:
        from lfptensorpipe.lfp.interp.freq import (
            interpolate_tensor_with_metadata_policy as interpolate_freq_tensor,
        )
    else:
        interpolate_freq_tensor = interpolate_freq_tensor_fn

    PathResolver = svc.PathResolver
    preproc_step_raw_path = svc.preproc_step_raw_path
    preproc_step_log_path = svc.preproc_step_log_path
    tensor_metric_tensor_path = svc.tensor_metric_tensor_path
    tensor_metric_config_path = svc.tensor_metric_config_path
    tensor_metric_log_path = svc.tensor_metric_log_path
    load_tensor_filter_inheritance = (
        load_tensor_filter_inheritance_fn or svc.load_tensor_filter_inheritance
    )
    indicator_from_log = svc.indicator_from_log
    _write_metric_log = svc._write_metric_log
    _write_metric_log_to_path = svc._write_metric_log_to_path
    _write_metric_config = svc._write_metric_config
    _write_outputs_atomically = svc._write_outputs_atomically
    _build_frequency_grid = svc._build_frequency_grid
    _compute_notch_intervals = svc._compute_notch_intervals
    _cut_frequency_grid_by_intervals = svc._cut_frequency_grid_by_intervals
    _normalize_metric_method = svc._normalize_metric_method
    _compute_mask_radii_seconds = svc._compute_mask_radii_seconds
    _interpolated_support_radii_seconds = svc._interpolated_support_radii_seconds
    _apply_dynamic_edge_mask_strict = svc._apply_dynamic_edge_mask_strict
    mask_support_semantics = svc.ESTIMATOR_MASK_SUPPORT_SEMANTICS
    save_pkl = svc.save_pkl
    TENSOR_METRICS_BY_KEY = svc.TENSOR_METRICS_BY_KEY
    _effective_n_jobs_payload = svc._effective_n_jobs_payload

    resolver = PathResolver(context)
    metric_key = "raw_power"
    transform_policy = get_transform_policy(
        TENSOR_METRICS_BY_KEY[metric_key].value_transform_mode
    )
    input_path = preproc_step_raw_path(resolver, "finish")
    output_path = tensor_metric_tensor_path(resolver, metric_key, create=True)
    config_path = tensor_metric_config_path(resolver, metric_key, create=True)
    log_path = tensor_metric_log_path(resolver, metric_key, create=True)
    inheritance = load_tensor_filter_inheritance(context)
    notch_method("raw_power", {"notch_interp_method": notch_interp_method})
    runtime_notch_payload = svc.build_tensor_metric_notch_payload(notches, notch_radii)
    runtime_notches = tuple(float(item) for item in runtime_notch_payload["notches"])
    runtime_notch_radii = svc._expand_notch_radii(
        runtime_notch_payload["notch_radii"],
        len(runtime_notches),
    )

    if indicator_from_log(preproc_step_log_path(resolver, "finish")) != "green":
        message = "Missing green preproc finish log."
        _write_metric_log(
            resolver,
            metric_key,
            completed=False,
            params={},
            input_path=str(input_path),
            output_path=str(output_path),
            message=message,
        )
        return False, message
    if not input_path.exists():
        message = "Missing preproc finish raw input."
        _write_metric_log(
            resolver,
            metric_key,
            completed=False,
            params={},
            input_path=str(input_path),
            output_path=str(output_path),
            message=message,
        )
        return False, message

    raw = None
    try:
        if read_raw_fif_fn is None:
            import mne

            read_raw_fif = mne.io.read_raw_fif
        else:
            read_raw_fif = read_raw_fif_fn

        raw = read_raw_fif(str(input_path), preload=False, verbose="ERROR")
        inventory = svc._tensor_channel_inventory_from_raw(raw)
        picks, _excluded_channels = svc._select_usable_channels(
            selected_channels,
            inventory=inventory,
        )
        if not picks:
            raise ValueError("No valid channels selected for Raw power.")

        nyquist = float(raw.info["sfreq"]) / 2.0
        applied_high = min(high_freq, nyquist)
        if applied_high <= low_freq:
            raise ValueError("High frequency is invalid for current Nyquist frequency.")
        freqs_full = _build_frequency_grid(low_freq, applied_high, step_hz)
        notch_intervals = _compute_notch_intervals(
            low_freq=low_freq,
            high_freq=applied_high,
            notches=runtime_notches,
            notch_radii=runtime_notch_radii,
        )
        freqs_compute = freqs_full
        interpolation_applied = False
        if notch_intervals:
            freqs_compute, removed_mask = _cut_frequency_grid_by_intervals(
                freqs_full, notch_intervals
            )
            if bool(np.any(removed_mask)):
                if freqs_compute.size < 2:
                    raise ValueError(
                        "Notch exclusion removed too many bins; reduce notch radii or widen the frequency range."
                    )
                interpolation_applied = True

        method_norm = _normalize_metric_method(method, metric_label="Raw power")

        power, metadata = tfr_grid(
            raw,
            method=method_norm,
            freqs=freqs_compute,
            picks=picks,
            time_resolution_s=float(time_resolution_s),
            hop_s=float(hop_s),
            min_cycles=min_cycles,
            max_cycles=max_cycles,
            mt_time_bandwidth_product=float(mt_time_bandwidth_product),
            mt_min_cycles=float(mt_min_cycles),
            mt_max_cycles=mt_max_cycles,
            n_jobs=int(n_jobs),
        )
        tensor = np.asarray(power, dtype=float)
        if tensor.ndim == 3:
            tensor = tensor[None, ...]
        if tensor.ndim != 4:
            raise ValueError(f"Unexpected Raw power tensor shape: {tensor.shape}")
        final_mask_radii = None
        if mask_edge_effects:
            compute_mask_radii = _compute_mask_radii_seconds(
                freqs_compute,
                method=method_norm,
                time_resolution_s=float(time_resolution_s),
                min_cycles=min_cycles,
                max_cycles=max_cycles,
                mt_time_bandwidth_product=float(mt_time_bandwidth_product),
                mt_min_cycles=float(mt_min_cycles),
                mt_max_cycles=mt_max_cycles,
            )
            if interpolation_applied:
                tensor, metadata = _apply_dynamic_edge_mask_strict(
                    raw=raw,
                    tensor=tensor,
                    metadata=metadata,
                    metric_label="Raw power",
                    freqs_lookup=[float(item) for item in freqs_compute.tolist()],
                    radii_s=[float(item) for item in compute_mask_radii.tolist()],
                    warn_fully_masked=False,
                )
                final_mask_radii = _interpolated_support_radii_seconds(
                    freqs_compute,
                    compute_mask_radii,
                    freqs_full,
                    notch_interp_method,
                )
            else:
                final_mask_radii = compute_mask_radii
        if interpolation_applied:
            tensor, metadata = interpolate_freq_tensor(
                tensor,
                metadata,
                freqs_out=freqs_full,
                axis=-2,
                method=notch_interp_method,
                policy=transform_policy,
            )
            tensor = np.asarray(tensor, dtype=float)
        metadata = attach_transform_policy(metadata, transform_policy)
        if mask_edge_effects:
            freq_axis = np.asarray(
                (metadata.get("axes", {}) or {}).get("freq", []), dtype=float
            ).ravel()
            if freq_axis.size != tensor.shape[2]:
                raise ValueError(
                    "Raw power edge mask failed: metadata frequency axis does not match tensor."
                )
            if final_mask_radii is None or final_mask_radii.size != freq_axis.size:
                raise ValueError("Raw power edge mask support mapping is incomplete.")
            tensor, metadata = _apply_dynamic_edge_mask_strict(
                raw=raw,
                tensor=tensor,
                metadata=metadata,
                metric_label="Raw power",
                freqs_lookup=[float(item) for item in freq_axis.tolist()],
                radii_s=[float(item) for item in final_mask_radii.tolist()],
            )
        metadata = dict(metadata)
        metadata_params = metadata.get("params", {})
        metadata_params = (
            dict(metadata_params) if isinstance(metadata_params, dict) else {}
        )
        metadata_params["mask_support_semantics"] = mask_support_semantics
        metadata["params"] = metadata_params
        metadata.update(
            {
                "notches": [float(item) for item in runtime_notches],
                "notch_interp_method": notch_interp_method,
                "notch_radii": [float(item) for item in runtime_notch_radii],
                "notch_intervals_hz": [
                    [float(low), float(high)] for low, high in notch_intervals
                ],
                "inherited_filter_notches": [
                    float(item) for item in inheritance.notches
                ],
                "inherited_filter_notch_widths": [
                    float(item) for item in inheritance.notch_widths
                ],
            }
        )
        config_payload = {
            "metric_key": metric_key,
            "metric_label": TENSOR_METRICS_BY_KEY[metric_key].display_name,
            "method": method_norm,
            "low_freq": float(low_freq),
            "high_freq": float(applied_high),
            "step_hz": float(step_hz),
            "time_resolution_s": float(time_resolution_s),
            "hop_s": float(hop_s),
            "min_cycles": (float(min_cycles) if min_cycles is not None else None),
            "max_cycles": (float(max_cycles) if max_cycles is not None else None),
            "mt_time_bandwidth_product": float(mt_time_bandwidth_product),
            "mt_min_cycles": float(mt_min_cycles),
            "mt_max_cycles": (
                float(mt_max_cycles) if mt_max_cycles is not None else None
            ),
            "mask_edge_effects": bool(mask_edge_effects),
            "bands": bands,
            "channels": picks,
            "selected_channels": picks,
            "freqs_compute": [float(item) for item in freqs_compute.tolist()],
            "freqs_full": [float(item) for item in freqs_full.tolist()],
            "notches": [float(item) for item in runtime_notches],
            "notch_interp_method": notch_interp_method,
            "notch_radii": [float(item) for item in runtime_notch_radii],
            "inherited_filter_notches": [float(item) for item in inheritance.notches],
            "inherited_filter_notch_widths": [
                float(item) for item in inheritance.notch_widths
            ],
            "notch_intervals_hz": [
                [float(lo), float(hi)] for lo, hi in notch_intervals
            ],
            "interpolation_applied": bool(interpolation_applied),
            "mask_support_semantics": mask_support_semantics,
            "tensor_shape": [int(item) for item in tensor.shape],
            **_effective_n_jobs_payload(
                n_jobs=int(n_jobs),
                outer_n_jobs=int(outer_n_jobs),
            ),
        }
        success_message = (
            "Raw power tensor computed (with notch interpolation)."
            if interpolation_applied
            else "Raw power tensor computed."
        )
        log_params = {
            "low_freq": float(low_freq),
            "high_freq": float(applied_high),
            "step_hz": float(step_hz),
            "method": method_norm,
            "time_resolution_s": float(time_resolution_s),
            "hop_s": float(hop_s),
            "min_cycles": (float(min_cycles) if min_cycles is not None else None),
            "max_cycles": (float(max_cycles) if max_cycles is not None else None),
            "mt_time_bandwidth_product": float(mt_time_bandwidth_product),
            "mt_min_cycles": float(mt_min_cycles),
            "mt_max_cycles": (
                float(mt_max_cycles) if mt_max_cycles is not None else None
            ),
            "mask_edge_effects": bool(mask_edge_effects),
            "notches": [float(item) for item in runtime_notches],
            "notch_interp_method": notch_interp_method,
            "notch_radii": [float(item) for item in runtime_notch_radii],
            "inherited_filter_notches": [float(item) for item in inheritance.notches],
            "inherited_filter_notch_widths": [
                float(item) for item in inheritance.notch_widths
            ],
            "interpolation_applied": bool(interpolation_applied),
            "mask_support_semantics": mask_support_semantics,
            "n_channels": len(picks),
            "selected_channels": picks,
            "n_freqs": int(tensor.shape[2]),
            "n_times": int(tensor.shape[3]),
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
                    lambda path: save_pkl({"tensor": tensor, "meta": metadata}, path),
                ),
                (config_path, lambda path: _write_metric_config(path, config_payload)),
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
            **(
                {
                    "precommit_check": partial(
                        require_tensor_input_generation_unchanged, signal_only=True
                    )
                }
                if not mask_edge_effects
                else {}
            ),
        )
        return (
            True,
            (
                "Raw power tensor computed with notch interpolation."
                if interpolation_applied
                else "Raw power tensor computed."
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
                "low_freq": float(low_freq),
                "high_freq": float(high_freq),
                "step_hz": float(step_hz),
                "method": str(method),
                "time_resolution_s": float(time_resolution_s),
                "hop_s": float(hop_s),
                "min_cycles": (float(min_cycles) if min_cycles is not None else None),
                "max_cycles": (float(max_cycles) if max_cycles is not None else None),
                "mt_time_bandwidth_product": float(mt_time_bandwidth_product),
                "mt_min_cycles": float(mt_min_cycles),
                "mt_max_cycles": (
                    float(mt_max_cycles) if mt_max_cycles is not None else None
                ),
                "mask_edge_effects": bool(mask_edge_effects),
                "notches": [float(item) for item in runtime_notches],
                "notch_interp_method": notch_interp_method,
                "notch_radii": [float(item) for item in runtime_notch_radii],
                "inherited_filter_notches": [
                    float(item) for item in inheritance.notches
                ],
                "inherited_filter_notch_widths": [
                    float(item) for item in inheritance.notch_widths
                ],
                "selected_channels": [str(item) for item in (selected_channels or [])],
                **_effective_n_jobs_payload(
                    n_jobs=int(n_jobs),
                    outer_n_jobs=int(outer_n_jobs),
                ),
            },
            input_path=str(input_path),
            output_path=str(output_path),
            message=f"Raw power failed: {exc}",
        )
        return False, f"Raw power failed: {exc}"
    finally:
        if raw is not None and hasattr(raw, "close"):
            raw.close()


__all__ = ["run_raw_power_metric"]
