"""Burst metric runner."""

from __future__ import annotations

from lfptensorpipe.lfp.interp.registry import notch_method
from lfptensorpipe.lfp.burst.semantics import BurstNotchBoundaryError

from ..task_progress import publish_metric

from typing import Any

import numpy as np

from lfptensorpipe.app.path_resolver import RecordContext
from lfptensorpipe.app.preproc.finish_fingerprint import (
    burst_baseline_annotation_digest,
)
from lfptensorpipe.io.atomic_file import strict_json_text
from lfptensorpipe.io.burst_thresholds import (
    build_burst_threshold_payload,
    select_burst_threshold_subset,
)
from lfptensorpipe.lfp.burst.semantics import (
    BURST_DEFAULT_MORLET_N_CYCLES,
    burst_estimator_signature,
    burst_value_semantics,
    normalize_burst_method,
)
from lfptensorpipe.lfp.runtime.tensor_helpers import cut_frequency_grid_by_intervals
from lfptensorpipe.utils.freqs import (
    decimal_notch_intervals,
    regular_frequency_grid,
    split_bands_by_intervals,
)
from lfptensorpipe.utils.transforms import (
    VALUE_TRANSFORM_POLICY_KEY,
    attach_transform_policy,
    get_transform_policy,
    transform_policy_metadata,
)

from .. import service as svc
from ..cancellation import BuildTensorCancellationRequested
from ..lineage import require_tensor_input_generation_unchanged, tensor_runner_entry

BURST_BASELINE_FALLBACK = "raise"


class _BurstBaselineChanged(RuntimeError):
    """Finish no longer contains the baseline used by this candidate."""


def _build_runtime_bands(
    *,
    bands: list[dict[str, Any]],
    low_freq: float,
    high_freq: float,
    notch_intervals: list[tuple[float, float]],
    spectral_step: float | None = None,
    spectral_notches: list[tuple[float, float]] | None = None,
    notch_interp_method: str = "none",
) -> tuple[dict[str, Any], dict[str, list[float]] | None, dict[str, str]]:
    runtime_bands: dict[str, tuple[float, float]] = {}
    for band in bands:
        name = str(band.get("name", "")).strip()
        if not name:
            continue
        start = float(band.get("start"))
        end = float(band.get("end"))
        lo = max(start, float(low_freq))
        hi = min(end, float(high_freq))
        if hi <= lo:
            continue
        runtime_bands[name] = (float(lo), float(hi))
    segments = split_bands_by_intervals(
        runtime_bands,
        notch_intervals,
        include_edges=True,
        drop_empty=True,
    )
    if spectral_step is None:
        return segments, None, {}
    grids: dict[str, list[float]] = {}
    methods = {}
    intervals = spectral_notches if spectral_notches is not None else notch_intervals
    names = segments if notch_interp_method == "none" else runtime_bands
    for name in names:
        low, high = runtime_bands[name]
        if notch_interp_method != "none" and any(
            lo <= low <= hi or lo <= high <= hi for lo, hi in intervals
        ):
            raise BurstNotchBoundaryError(
                f"Burst notch interval touches or crosses band '{name}' boundary [{low:g}, {high:g}] Hz."
            )
        full = regular_frequency_grid(low, high, spectral_step)
        retained, removed = cut_frequency_grid_by_intervals(
            full[(full >= low) & (full <= high)],
            intervals,
        )
        if notch_interp_method != "none" and removed.any():
            if removed[0] or removed[-1]:
                raise BurstNotchBoundaryError(
                    f"Burst notch requires measured anchor bins on both sides in band '{name}'."
                )
            methods[name] = notch_interp_method
        if not retained.size:
            raise ValueError(f"Burst band '{name}' has no retained frequency bins.")
        grids[name] = retained.tolist()
    return segments, grids, methods


def _serialize_runtime_bands(
    bands: dict[str, Any],
) -> dict[str, list[float] | list[list[float]]]:
    serialized: dict[str, list[float] | list[list[float]]] = {}
    for name, value in bands.items():
        if isinstance(value, tuple) and len(value) == 2:
            serialized[name] = [float(value[0]), float(value[1])]
            continue
        serialized[name] = [
            [float(segment[0]), float(segment[1])] for segment in list(value)
        ]
    return serialized


def _resolve_burst_time_grid(
    *,
    hop_s: float | None,
    decim: int | None,
) -> tuple[float | None, int | None]:
    hop_s_use = float(hop_s) if hop_s is not None else None
    if decim is not None:
        return hop_s_use, int(decim)
    if hop_s_use is None:
        return None, 1
    return hop_s_use, None


@tensor_runner_entry
def run_burst_metric(
    context: RecordContext,
    *,
    low_freq: float,
    high_freq: float,
    step_hz: float = 1.0,
    mask_edge_effects: bool,
    bands: list[dict[str, Any]],
    selected_channels: list[str] | None,
    boundary_isolated_filter: bool = True,
    method: str = "hilbert",
    hilbert_filter_method: str = "iir",
    morlet_n_cycles: float = BURST_DEFAULT_MORLET_N_CYCLES,
    mt_n_cycles: float = 7.0,
    mt_time_bandwidth_product: float = 4.0,
    hilbert_edge_tolerance_pct: float = 10.0,
    percentile: float = 75.0,
    baseline_keep: list[str] | None = None,
    min_cycles: float = 2.0,
    max_cycles: float | None = None,
    hop_s: float | None = None,
    decim: int | None = None,
    thresholds: Any = None,
    thresholds_source_path: str | None = None,
    notches: Any = None,
    notch_radii: Any = 2.0,
    notch_interp_method: str = "none",
    n_jobs: int = 1,
    outer_n_jobs: int = 1,
    read_raw_fif_fn=None,
    burst_grid_fn=None,
    compute_notch_intervals_fn=None,
) -> tuple[bool, str]:
    """Build Burst outputs on the native time grid."""
    if burst_grid_fn is None:
        from lfptensorpipe.lfp.burst.grid import grid as burst_grid
    else:
        burst_grid = burst_grid_fn

    PathResolver = svc.PathResolver
    preproc_step_raw_path = svc.preproc_step_raw_path
    preproc_step_log_path = svc.preproc_step_log_path
    tensor_metric_tensor_path = svc.tensor_metric_tensor_path
    tensor_metric_config_path = svc.tensor_metric_config_path
    tensor_metric_log_path = svc.tensor_metric_log_path
    load_tensor_filter_inheritance = svc.load_tensor_filter_inheritance
    indicator_from_log = svc.indicator_from_log
    _write_metric_log = svc._write_metric_log
    _write_metric_log_to_path = svc._write_metric_log_to_path
    _write_metric_config = svc._write_metric_config
    _write_outputs_atomically = svc._write_outputs_atomically
    _compute_notch_intervals = (
        compute_notch_intervals_fn or svc._compute_notch_intervals
    )
    _effective_n_jobs_payload = svc._effective_n_jobs_payload
    save_pkl = svc.save_pkl
    TENSOR_METRICS_BY_KEY = svc.TENSOR_METRICS_BY_KEY

    resolver = PathResolver(context)
    metric_key = "burst"
    metric_spec = TENSOR_METRICS_BY_KEY[metric_key]
    metric_label = metric_spec.display_name
    transform_policy = get_transform_policy(metric_spec.value_transform_mode)
    metric_dir = resolver.tensor_metric_dir(metric_key, create=True)
    input_path = preproc_step_raw_path(resolver, "finish")
    output_path = tensor_metric_tensor_path(resolver, metric_key, create=True)
    config_path = tensor_metric_config_path(resolver, metric_key, create=True)
    log_path = tensor_metric_log_path(resolver, metric_key, create=True)
    thresholds_artifact_path = metric_dir / "thresholds.json"
    threshold_mode = "provided" if thresholds is not None else "computed"
    method_eff = normalize_burst_method(method)
    notch_method(
        "burst", {"method": method_eff, "notch_interp_method": notch_interp_method}
    )
    estimator_signature = burst_estimator_signature(
        method=method_eff,
        hilbert_filter_method=hilbert_filter_method,
        filter_order=4,
        hilbert_edge_tolerance_pct=hilbert_edge_tolerance_pct,
        freq_step_hz=step_hz,
        morlet_n_cycles=morlet_n_cycles,
        mt_n_cycles=mt_n_cycles,
        mt_time_bandwidth_product=mt_time_bandwidth_product,
    )
    if method_eff == "hilbert":
        active_method_params = {
            "hilbert_filter_method": str(estimator_signature["filter_method"]),
            "hilbert_edge_tolerance_pct": float(hilbert_edge_tolerance_pct),
        }
    elif method_eff == "morlet":
        active_method_params = {
            "step_hz": float(step_hz),
            "morlet_n_cycles": float(morlet_n_cycles),
        }
    else:
        active_method_params = {
            "step_hz": float(step_hz),
            "mt_n_cycles": float(mt_n_cycles),
            "mt_time_bandwidth_product": float(mt_time_bandwidth_product),
        }
    normalized_source_path = (
        str(thresholds_source_path).strip()
        if threshold_mode == "provided"
        and isinstance(thresholds_source_path, str)
        and thresholds_source_path.strip()
        else None
    )
    effective_baseline_keep = (
        None
        if threshold_mode == "provided"
        else (list(baseline_keep) if baseline_keep is not None else None)
    )
    effective_baseline_match = None if threshold_mode == "provided" else "exact"
    effective_baseline_fallback = (
        None if threshold_mode == "provided" else BURST_BASELINE_FALLBACK
    )
    boundary_isolated_filter_requested = bool(boundary_isolated_filter)
    boundary_isolated_filter_effective = bool(
        mask_edge_effects and boundary_isolated_filter_requested
    )
    inheritance = load_tensor_filter_inheritance(context)
    runtime_notch_payload = svc.build_tensor_metric_notch_payload(notches, notch_radii)
    runtime_notches = tuple(float(item) for item in runtime_notch_payload["notches"])
    runtime_notch_radii = svc._expand_notch_radii(
        runtime_notch_payload["notch_radii"],
        len(runtime_notches),
    )
    notch_intervals = _compute_notch_intervals(
        low_freq=float(low_freq),
        high_freq=float(high_freq),
        notches=runtime_notches,
        notch_radii=runtime_notch_radii,
    )
    hop_s_use, decim_use = _resolve_burst_time_grid(hop_s=hop_s, decim=decim)
    # Read before the Raw: if Finish changes in between, the recorded digest
    # is then the older one and this result reads as stale, never as current.
    baseline_annotation_digest = burst_baseline_annotation_digest(
        resolver,
        effective_baseline_keep,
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
            raise ValueError(f"{metric_label} requires at least 1 valid channel.")

        burst_bands, spectral_grids, band_methods = _build_runtime_bands(
            bands=bands,
            low_freq=float(low_freq),
            high_freq=float(high_freq),
            notch_intervals=notch_intervals,
            notch_interp_method=notch_interp_method,
            spectral_step=float(step_hz) if method_eff != "hilbert" else None,
            spectral_notches=(
                decimal_notch_intervals(runtime_notches, runtime_notch_radii)
                if method_eff != "hilbert"
                else None
            ),
        )
        effective_method = notch_interp_method if band_methods else "none"
        if not burst_bands:
            raise ValueError(
                "No valid burst band intersects current frequency range. "
                "Adjust bands or low/high frequency limits."
            )

        selected_thresholds = None
        selected_thresholds_payload = None
        if threshold_mode == "provided":
            selected_thresholds, selected_thresholds_payload = (
                select_burst_threshold_subset(
                    thresholds,
                    channels=picks,
                    bands=burst_bands,
                    estimator=estimator_signature,
                    frequency_grid_hz_by_band=spectral_grids,
                    notch_methods_by_band=band_methods,
                )
            )
        effective_percentile = (
            None if threshold_mode == "provided" else float(percentile)
        )

        tensor, metadata = burst_grid(
            raw,
            bands=burst_bands,
            thresholds=selected_thresholds,
            percentile=effective_percentile,
            baseline_keep=effective_baseline_keep,
            baseline_match="exact",
            baseline_fallback=BURST_BASELINE_FALLBACK,
            min_cycles=float(min_cycles),
            max_cycles=(float(max_cycles) if max_cycles is not None else None),
            method=method_eff,
            hilbert_filter_method=str(hilbert_filter_method),
            freq_step_hz=float(step_hz),
            **({"notch_interp_method": notch_interp_method} if band_methods else {}),
            **(
                {"frequency_grid_hz_by_band": spectral_grids}
                if spectral_grids is not None
                else {}
            ),
            morlet_n_cycles=float(morlet_n_cycles),
            mt_n_cycles=float(mt_n_cycles),
            mt_time_bandwidth_product=float(mt_time_bandwidth_product),
            hilbert_edge_tolerance_pct=float(hilbert_edge_tolerance_pct),
            hop_s=hop_s_use,
            decim=decim_use,
            picks=picks,
            edge_anno=("bad", "edge") if mask_edge_effects else None,
            boundary_isolated_filter=boundary_isolated_filter,
            n_jobs=int(n_jobs),
        )
        tensor4d = np.asarray(tensor, dtype=float)
        if tensor4d.ndim == 3:
            tensor4d = tensor4d[None, ...]
        if tensor4d.ndim != 4:
            raise ValueError(
                f"Unexpected {metric_label} tensor shape: {tensor4d.shape}"
            )

        metadata = attach_transform_policy(metadata, transform_policy)
        metadata.update(
            {
                "value_semantics": burst_value_semantics(effective_method),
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
                "boundary_isolated_filter_requested": (
                    boundary_isolated_filter_requested
                ),
                "boundary_isolated_filter_effective": (
                    boundary_isolated_filter_effective
                ),
            }
        )

        written_thresholds = None
        if isinstance(metadata, dict):
            qc = metadata.get("qc", {})
            if isinstance(qc, dict):
                written_thresholds = qc.get("thresholds")
        if written_thresholds is None:
            raise ValueError("Burst did not return required threshold values.")
        thresholds_used = build_burst_threshold_payload(
            channels=picks,
            bands=burst_bands,
            values=written_thresholds,
            estimator=estimator_signature,
            frequency_grid_hz_by_band=spectral_grids,
            notch_methods_by_band=band_methods,
        )
        if (
            selected_thresholds_payload is not None
            and thresholds_used != selected_thresholds_payload
        ):
            raise ValueError(
                "Burst returned thresholds that differ from the selected payload."
            )

        config_payload = {
            "metric_key": metric_key,
            "metric_label": metric_label,
            "method": method_eff,
            "estimator_signature": estimator_signature,
            **active_method_params,
            "low_freq": float(low_freq),
            "high_freq": float(high_freq),
            "percentile": effective_percentile,
            "baseline_keep": effective_baseline_keep,
            "baseline_match": effective_baseline_match,
            "baseline_fallback": effective_baseline_fallback,
            "min_cycles": float(min_cycles),
            "max_cycles": (float(max_cycles) if max_cycles is not None else None),
            "hop_s": hop_s_use,
            "decim": decim_use,
            "mask_edge_effects": bool(mask_edge_effects),
            "boundary_isolated_filter": boundary_isolated_filter_requested,
            "boundary_isolated_filter_effective": (boundary_isolated_filter_effective),
            "bands": bands,
            "bands_used": _serialize_runtime_bands(burst_bands),
            "channels": picks,
            "selected_channels": picks,
            "threshold_mode": threshold_mode,
            "thresholds_source_path": normalized_source_path,
            "thresholds_artifact_path": str(thresholds_artifact_path),
            "thresholds_used": thresholds_used,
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
            "interpolation_applied": bool(band_methods),
            "value_semantics": burst_value_semantics(effective_method),
            VALUE_TRANSFORM_POLICY_KEY: transform_policy_metadata(transform_policy),
            "tensor_shape": [int(item) for item in tensor4d.shape],
            **_effective_n_jobs_payload(
                n_jobs=int(n_jobs),
                outer_n_jobs=int(outer_n_jobs),
            ),
        }
        success_message = f"{metric_label} tensor computed."
        log_params = {
            "method": method_eff,
            "estimator_signature": estimator_signature,
            **active_method_params,
            "low_freq": float(low_freq),
            "high_freq": float(high_freq),
            "percentile": effective_percentile,
            "baseline_keep": effective_baseline_keep,
            "baseline_match": effective_baseline_match,
            "baseline_fallback": effective_baseline_fallback,
            "baseline_annotation_digest": baseline_annotation_digest,
            "min_cycles": float(min_cycles),
            "max_cycles": (float(max_cycles) if max_cycles is not None else None),
            "hop_s": hop_s_use,
            "decim": decim_use,
            "mask_edge_effects": bool(mask_edge_effects),
            "boundary_isolated_filter": boundary_isolated_filter_requested,
            "boundary_isolated_filter_effective": (boundary_isolated_filter_effective),
            "threshold_mode": threshold_mode,
            "thresholds_source_path": normalized_source_path,
            "thresholds_artifact_path": str(thresholds_artifact_path),
            "thresholds_used": thresholds_used,
            "notches": [float(item) for item in runtime_notches],
            "notch_interp_method": notch_interp_method,
            "notch_radii": [float(item) for item in runtime_notch_radii],
            "inherited_filter_notches": [float(item) for item in inheritance.notches],
            "inherited_filter_notch_widths": [
                float(item) for item in inheritance.notch_widths
            ],
            "bands_used": _serialize_runtime_bands(burst_bands),
            "interpolation_applied": bool(band_methods),
            "value_semantics": burst_value_semantics(effective_method),
            VALUE_TRANSFORM_POLICY_KEY: transform_policy_metadata(transform_policy),
            "n_channels": len(picks),
            "selected_channels": picks,
            "n_bands": int(tensor4d.shape[2]),
            "n_times": int(tensor4d.shape[3]),
            "thresholds_written": True,
            **_effective_n_jobs_payload(
                n_jobs=int(n_jobs),
                outer_n_jobs=int(outer_n_jobs),
            ),
        }
        if max_cycles is not None:
            for key in ("min_run_samples_by_band", "max_run_samples_by_band"):
                if key in metadata.get("params", {}):
                    log_params[key] = metadata["params"][key]
        outputs = [
            (
                output_path,
                lambda path: save_pkl({"tensor": tensor4d, "meta": metadata}, path),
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
            (
                thresholds_artifact_path,
                lambda path: path.write_text(
                    strict_json_text(thresholds_used), encoding="utf-8"
                ),
            ),
        ]
        if effective_baseline_keep:

            def check_burst_inputs() -> None:
                require_tensor_input_generation_unchanged()
                if (
                    burst_baseline_annotation_digest(resolver, effective_baseline_keep)
                    != baseline_annotation_digest
                ):
                    raise _BurstBaselineChanged(
                        "Burst baseline annotations changed during computation."
                    )

            publish_metric(
                metric_key,
                _write_outputs_atomically,
                outputs,
                precommit_check=check_burst_inputs,
            )
        else:
            publish_metric(metric_key, _write_outputs_atomically, outputs)
        return True, f"{metric_label} tensor computed."
    except _BurstBaselineChanged as exc:
        return False, str(exc)
    except BuildTensorCancellationRequested:
        raise
    except Exception as exc:  # noqa: BLE001
        _write_metric_log(
            resolver,
            metric_key,
            completed=False,
            params={
                "method": method_eff,
                "estimator_signature": estimator_signature,
                **active_method_params,
                "low_freq": float(low_freq),
                "high_freq": float(high_freq),
                "threshold_mode": threshold_mode,
                "percentile": (
                    None if threshold_mode == "provided" else float(percentile)
                ),
                "baseline_keep": effective_baseline_keep,
                "baseline_match": effective_baseline_match,
                "baseline_fallback": effective_baseline_fallback,
                "min_cycles": float(min_cycles),
                "max_cycles": (float(max_cycles) if max_cycles is not None else None),
                "hop_s": hop_s_use,
                "decim": decim_use,
                "mask_edge_effects": bool(mask_edge_effects),
                "boundary_isolated_filter": boundary_isolated_filter_requested,
                "boundary_isolated_filter_effective": (
                    boundary_isolated_filter_effective
                ),
                "thresholds_source_path": normalized_source_path,
                "thresholds_artifact_path": str(thresholds_artifact_path),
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
            message=f"{metric_label} failed: {exc}",
        )
        return False, f"{metric_label} failed: {exc}"
    finally:
        if raw is not None and hasattr(raw, "close"):
            raw.close()


__all__ = ["BURST_BASELINE_FALLBACK", "run_burst_metric"]
