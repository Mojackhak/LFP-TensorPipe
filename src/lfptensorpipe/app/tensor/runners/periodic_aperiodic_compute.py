"""Compute helpers for the periodic/aperiodic tensor runner."""

from __future__ import annotations

from lfptensorpipe.lfp.tfr.fit_qc import active_rules, fit_diagnostics

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from lfptensorpipe.lfp.accelerator import (
    current,
    gpu_requested,
    supports_temporal_median,
)
from lfptensorpipe.lfp.common.timefreq import compute_decimation
from lfptensorpipe.lfp.mask.annotations import (
    has_channel_specific_mask_annotations,
    output_time_mask_by_annotations,
)
from lfptensorpipe.lfp.runtime.tensor_helpers import build_annotation_skip_time_mask
from lfptensorpipe.utils.transforms import (
    attach_transform_policy,
    get_transform_policy,
)

from .. import service as svc
from .. import task_progress
from lfptensorpipe.lfp.interp.freq import (
    _interpolation_metadata,
    fill_fixed_frequency_gaps,
    interior_gaps,
    spectral_ar_context,
)
from lfptensorpipe.lfp.interp.methods import (
    InvalidARSupport,
    interp_ar_conditional_1d,
    interp_empirical_residual_1d,
    interpolation_seed,
)
from .periodic_aperiodic_models import (
    MASK_SUPPORT_SEMANTICS,
    NOTCH_INTERPOLATION_METHOD,
    NOTCH_INTERPOLATION_SEED,
    PeriodicAperiodicOptions,
    PeriodicAperiodicOutputs,
    PeriodicAperiodicPreparedInput,
    derive_notch_interpolation_seed,
)


def _effective_time_smoothing_kernel_size(
    options: PeriodicAperiodicOptions,
) -> int | None:
    if not bool(options.time_smooth_enabled):
        return None
    kernel = (
        int(options.time_smooth_kernel_size)
        if options.time_smooth_kernel_size is not None
        else max(
            1,
            int(round(float(options.time_resolution_s) / float(options.hop_s))),
        )
    )
    kernel = max(1, kernel)
    return kernel + 1 if kernel % 2 == 0 else kernel


def _effective_tfr_hop_seconds(
    metadata: dict[str, Any],
    prepared: PeriodicAperiodicPreparedInput,
) -> float:
    params = metadata.get("params", {}) if isinstance(metadata, dict) else {}
    if not isinstance(params, dict):
        params = {}
    hop_s_eff = params.get("hop_s_eff")
    try:
        hop_s_eff_float = float(hop_s_eff)
    except (TypeError, ValueError):
        hop_s_eff_float = float("nan")
    if np.isfinite(hop_s_eff_float) and hop_s_eff_float > 0.0:
        return hop_s_eff_float

    try:
        decim_eff = int(params.get("decim_eff"))
        sfreq = float(prepared.raw.info["sfreq"])
    except (KeyError, TypeError, ValueError):
        decim_eff = 0
        sfreq = float("nan")
    if decim_eff > 0 and np.isfinite(sfreq) and sfreq > 0.0:
        return float(decim_eff / sfreq)

    axes = metadata.get("axes", {}) if isinstance(metadata, dict) else {}
    times = np.asarray(axes.get("time", []), dtype=float).ravel()
    finite_diffs = np.diff(times)
    finite_diffs = finite_diffs[np.isfinite(finite_diffs) & (finite_diffs > 0.0)]
    if finite_diffs.size > 0:
        return float(np.median(finite_diffs))
    raise ValueError("Periodic/Aperiodic TFR metadata is missing its effective hop.")


def _periodic_annotation_support(
    prepared: PeriodicAperiodicPreparedInput,
    options: PeriodicAperiodicOptions,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    consumed_freqs = np.asarray(prepared.freqs_compute, dtype=float).ravel()
    if consumed_freqs.size < 1 or not np.all(np.isfinite(consumed_freqs)):
        raise ValueError(
            "Periodic/Aperiodic consumed TFR frequencies must be finite and non-empty."
        )
    hop_s_eff = _effective_tfr_hop_seconds(metadata, prepared)
    kernel_eff = _effective_time_smoothing_kernel_size(options)
    support: dict[str, Any] = {
        "mask_support_semantics": MASK_SUPPORT_SEMANTICS,
        "consumed_tfr_frequency_min_hz": float(np.min(consumed_freqs)),
        "consumed_tfr_frequency_max_hz": float(np.max(consumed_freqs)),
        "consumed_tfr_frequency_count": int(consumed_freqs.size),
        "time_smoothing_kernel_size_eff": kernel_eff,
        "hop_s_eff": float(hop_s_eff),
    }
    if not bool(options.mask_edge_effects):
        support.update(
            {
                "annotation_estimator_support_radius_s": None,
                "annotation_time_smoothing_radius_s": None,
                "annotation_skip_radius_s": None,
            }
        )
        return support

    estimator_radii = svc._compute_mask_radii_seconds(
        consumed_freqs,
        method=prepared.method_norm,
        time_resolution_s=float(options.time_resolution_s),
        min_cycles=options.min_cycles,
        max_cycles=options.max_cycles,
        mt_time_bandwidth_product=float(options.mt_time_bandwidth_product),
        mt_min_cycles=float(options.mt_min_cycles),
        mt_max_cycles=options.mt_max_cycles,
    )
    estimator_radius_s = float(np.max(estimator_radii))
    time_smoothing_radius_s = (
        float((kernel_eff // 2) * hop_s_eff) if kernel_eff is not None else 0.0
    )
    support.update(
        {
            "annotation_estimator_support_radius_s": estimator_radius_s,
            "annotation_time_smoothing_radius_s": time_smoothing_radius_s,
            "annotation_skip_radius_s": (estimator_radius_s + time_smoothing_radius_s),
        }
    )
    return support


def _normalize_power_tensor(power: Any) -> np.ndarray:
    power_tensor = np.asarray(power, dtype=float)
    if power_tensor.ndim == 3:
        power_tensor = power_tensor[None, ...]
    if power_tensor.ndim != 4:
        raise ValueError(f"Unexpected TFR tensor shape: {power_tensor.shape}")
    return power_tensor


def _axes_from_metadata(
    metadata: Any, power_tensor: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    axes = metadata.get("axes", {}) if isinstance(metadata, dict) else {}
    freqs_meta = np.asarray(axes.get("freq"), dtype=float)
    if freqs_meta.ndim != 1 or freqs_meta.size != power_tensor.shape[2]:
        raise ValueError("TFR metadata is missing/invalid frequency axis.")
    times_meta = np.asarray(axes.get("time"), dtype=float)
    channel_meta = [
        str(item) for item in np.asarray(axes.get("channel"), dtype=object).tolist()
    ]
    return freqs_meta, times_meta, channel_meta


def _minimum_positive_finite_value(power_tensor: np.ndarray) -> float:
    positive_values = np.asarray(power_tensor, dtype=float)
    positive_values = positive_values[
        np.isfinite(positive_values) & (positive_values > 0)
    ]
    if positive_values.size < 1:
        raise ValueError(
            "Periodic/APeriodic interpolation clip requires at least one positive finite TFR value."
        )
    return float(np.min(positive_values))


def _impute_notch_intervals_local_residual(
    power_tensor: np.ndarray,
    freqs: np.ndarray,
    intervals: list[tuple[float, float]],
    *,
    seed: int = NOTCH_INTERPOLATION_SEED,
) -> np.ndarray:
    """Impute notch bins with reproducibly sampled local spectral residuals."""
    if not intervals:
        return np.asarray(power_tensor, dtype=float)

    frequency_axis = np.asarray(freqs, dtype=float).ravel()
    values = np.asarray(power_tensor, dtype=float)
    if values.shape[-2] != frequency_axis.size:
        raise ValueError(
            "Periodic/APeriodic tensor frequency axis does not match the model grid."
        )

    moved = np.moveaxis(values, -2, -1)
    original_shape = moved.shape
    rows = moved.reshape(-1, frequency_axis.size)
    supported = np.isfinite(rows) & (rows > 0.0)
    source_log_power = np.full(rows.shape, np.nan, dtype=float)
    source_log_power[supported] = np.log10(rows[supported])
    filled = np.where(supported, rows, np.nan)
    log_frequency = np.log10(frequency_axis)
    rng = np.random.default_rng(int(seed))

    for low, high in intervals:
        interval_mask = (frequency_axis >= float(low)) & (frequency_axis <= float(high))
        interval_indices = np.flatnonzero(interval_mask)
        if interval_indices.size == 0:
            continue
        first_index = int(interval_indices[0])
        last_index = int(interval_indices[-1])
        target_left = first_index - 1
        target_right = last_index + 1
        if target_left < 0 or target_right >= frequency_axis.size:
            raise ValueError(
                "Notch imputation requires one model bin outside each interval."
            )

        donor_bounds = svc._clean_equal_width_notch_donor_bounds(
            frequency_axis,
            intervals,
            (low, high),
        )
        if not donor_bounds:
            raise ValueError(
                "Notch imputation requires a nearest equal-width non-notch donor "
                "segment on at least one side of the interval."
            )
        gap = interp_empirical_residual_1d(
            log_frequency,
            source_log_power,
            first_index,
            last_index + 1,
            donor_bounds,
            rng,
            group_size=original_shape[-2],
        )
        filled[:, interval_indices] = np.power(10.0, gap)
    restored = filled.reshape(original_shape)
    return np.moveaxis(restored, -1, -2)


def _fill_model_grid(power, metadata, prepared, options):
    """Fill only excised model bins on log-frequency/log-power coordinates."""
    method = options.notch_interp_method
    freqs = prepared.freqs_model
    keep = np.isin(freqs, prepared.freqs_compute)
    coords = np.log10(freqs)
    log_values = np.full_like(power, np.nan)
    np.log10(power, out=log_values, where=(power > 0) & np.isfinite(power))
    if method in ("linear", "pchip"):
        model_log = fill_fixed_frequency_gaps(
            log_values, coords, keep, axis=-2, method=method
        )
    else:
        model_log = np.full((*power.shape[:2], len(freqs), power.shape[-1]), np.nan)
        model_log[:, :, keep, :] = log_values
        channels = metadata["axes"]["channel"]
        for start, stop, _ in interior_gaps(keep):
            context = spectral_ar_context(keep, start, stop)
            for epoch, channel, time in np.ndindex(
                power.shape[0], power.shape[1], power.shape[-1]
            ):
                row = model_log[epoch, channel, :, time]
                if not np.isfinite(row[keep]).all():
                    continue
                seed = interpolation_seed(
                    options.context.subject,
                    options.context.record,
                    "periodic_aperiodic",
                    method,
                    epoch,
                    channels[channel],
                    time,
                    start,
                    stop,
                )
                try:
                    row[start:stop] = interp_ar_conditional_1d(
                        coords,
                        row,
                        start,
                        stop,
                        context,
                        2,
                        np.random.default_rng(seed),
                    )
                except InvalidARSupport:
                    continue  # The decomposition applies the unsupported-spectrum policy.
    model = np.power(10.0, model_log)
    model[:, :, keep, :] = power
    meta = _interpolation_metadata(
        metadata, prepared.freqs_compute, freqs, -2, method, "log10"
    )
    meta["notch_interpolation"] = {
        "method": method,
        "domain": "log_frequency_log_power",
        "intervals_hz": [list(pair) for pair in prepared.notch_intervals],
    }
    if method == "ar_conditional":
        meta["notch_interpolation"]["assignment"] = "per_epoch_channel_time_gap"
    return model, meta


def _run_tfr_grid(
    prepared: PeriodicAperiodicPreparedInput,
    options: PeriodicAperiodicOptions,
    *,
    tfr_grid_fn=None,
    interpolate_freq_tensor_fn=None,
    smooth_axis_fn=None,
    device_filter=None,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray, np.ndarray]:
    if interpolate_freq_tensor_fn is None:
        from lfptensorpipe.lfp.interp.freq import (
            interpolate_tensor_with_metadata_policy as interpolate_freq_tensor,
        )
    else:
        interpolate_freq_tensor = interpolate_freq_tensor_fn
    if smooth_axis_fn is None:
        from lfptensorpipe.lfp.smooth.smooth import smooth_axis
    else:
        smooth_axis = smooth_axis_fn
    if tfr_grid_fn is None:
        from lfptensorpipe.lfp.tfr.grid import grid as tfr_grid
    else:
        tfr_grid = tfr_grid_fn

    execution = current.get()
    kernel = _effective_time_smoothing_kernel_size(options)
    power, metadata = tfr_grid(
        prepared.raw,
        method=prepared.method_norm,
        freqs=prepared.freqs_compute,
        picks=prepared.picks,
        time_resolution_s=float(options.time_resolution_s),
        hop_s=float(options.hop_s),
        min_cycles=options.min_cycles,
        max_cycles=options.max_cycles,
        mt_time_bandwidth_product=float(options.mt_time_bandwidth_product),
        mt_min_cycles=float(options.mt_min_cycles),
        mt_max_cycles=options.mt_max_cycles,
        n_jobs=int(options.n_jobs),
    )
    power_tensor = _normalize_power_tensor(power)
    transform_policy = get_transform_policy(options.value_transform_mode)

    if (
        prepared.interpolation_applied
        and options.notch_interp_method != "empirical_residual"
    ):
        power_tensor, metadata = _fill_model_grid(
            power_tensor, metadata, prepared, options
        )
    elif prepared.interpolation_applied:
        interpolation_seed = derive_notch_interpolation_seed(options.context)
        positive_floor = _minimum_positive_finite_value(power_tensor)
        power_tensor, metadata = interpolate_freq_tensor(
            power_tensor,
            metadata,
            freqs_out=prepared.freqs_model,
            axis=-2,
            method="linear",
            policy=transform_policy,
        )
        power_tensor = np.asarray(power_tensor, dtype=float)
        power_tensor = np.clip(power_tensor, a_min=positive_floor, a_max=None)
        power_tensor = _impute_notch_intervals_local_residual(
            power_tensor,
            prepared.freqs_model,
            prepared.notch_intervals,
            seed=interpolation_seed,
        )
        metadata = dict(metadata or {})
        metadata["notch_interpolation"] = {
            "method": NOTCH_INTERPOLATION_METHOD,
            "domain": "log_frequency_log_power",
            "seed": interpolation_seed,
            "donor_scope": "same_spectrum_nearest_equal_width_non_notch",
            "assignment": "balanced_within_epoch_channel_over_time",
            "orientations": ["native", "reflected"],
            "intervals_hz": [
                [float(low), float(high)] for low, high in prepared.notch_intervals
            ],
        }

    unsupported_cells = ~np.isfinite(power_tensor) | (power_tensor <= 0.0)
    unsupported_spectrum_mask = np.any(unsupported_cells, axis=-2)
    unsupported_first_freq_index = np.argmax(unsupported_cells, axis=-2)

    def smooth(data):
        if bool(options.freq_smooth_enabled):
            data = np.asarray(
                smooth_axis(
                    data,
                    method="gaussian",
                    axis=-2,
                    sigma=(
                        float(options.freq_smooth_sigma)
                        if options.freq_smooth_sigma is not None
                        else 1.5
                    ),
                    transform_mode=transform_policy.mode,
                    nan_policy="omit",
                ),
                dtype=float,
            )

        if device_filter is not None:
            return device_filter.smooth(execution, data, kernel)
        if kernel is not None:
            data = np.asarray(
                smooth_axis(
                    data,
                    kernel_size=kernel,
                    method="median",
                    axis=-1,
                    transform_mode=transform_policy.mode,
                    nan_policy="omit",
                ),
                dtype=float,
            )
        return data

    if (
        execution is not None
        and execution.threads > 1
        and power_tensor.shape[1] > 1
        and (options.freq_smooth_enabled or options.time_smooth_enabled)
    ):
        channels = power_tensor.shape[1]
        with ThreadPoolExecutor(max_workers=min(execution.threads, channels)) as pool:
            parts = list(pool.map(smooth, np.split(power_tensor, channels, axis=1)))
        power_tensor = np.concatenate(parts, axis=1)
    else:
        power_tensor = smooth(power_tensor)

    return (
        power_tensor,
        attach_transform_policy(metadata, transform_policy),
        unsupported_spectrum_mask,
        unsupported_first_freq_index,
    )


def spectrum_skip_mask(raw, channel_meta, times_meta, annotation_skip_radius_s):
    """Apply the same global or channel-local exclusion to fits and their preview."""
    if annotation_skip_radius_s is not None:
        has_channel_specific_mask = has_channel_specific_mask_annotations(raw)
        if has_channel_specific_mask:
            skip_time_mask, _ = output_time_mask_by_annotations(
                raw,
                times_s=times_meta,
                output_channels=[(str(channel),) for channel in channel_meta],
                keep=("bad", "edge"),
                mode="substring",
                pad_s=annotation_skip_radius_s,
                clip_to_raw=True,
                require_match=False,
            )
        else:
            shared_skip_time_mask = build_annotation_skip_time_mask(
                raw,
                times_s=times_meta,
                radius_s=annotation_skip_radius_s,
            )
            skip_time_mask = np.broadcast_to(
                shared_skip_time_mask[None, :],
                (len(channel_meta), times_meta.size),
            ).copy()
    else:
        skip_time_mask = np.zeros(
            (len(channel_meta), times_meta.size),
            dtype=bool,
        )
    return skip_time_mask


def _run_decomposition(
    power_tensor: np.ndarray,
    metadata: dict[str, Any],
    unsupported_spectrum_mask: np.ndarray,
    unsupported_first_freq_index: np.ndarray,
    prepared: PeriodicAperiodicPreparedInput,
    options: PeriodicAperiodicOptions,
    report_dir: Path,
    *,
    decompose_fn=None,
    make_gof_rsquared_masker_fn=None,
) -> PeriodicAperiodicOutputs:
    from lfptensorpipe.lfp.interp.freq import diff_freq_grids

    if decompose_fn is None or make_gof_rsquared_masker_fn is None:
        from lfptensorpipe.lfp.tfr.decompose import (
            decompose as tfr_decompose,
            make_gof_rsquared_masker,
        )

        if decompose_fn is None:
            decompose_fn = tfr_decompose
        if make_gof_rsquared_masker_fn is None:
            make_gof_rsquared_masker_fn = make_gof_rsquared_masker

    freqs_meta, times_meta, channel_meta = _axes_from_metadata(metadata, power_tensor)
    annotation_support = _periodic_annotation_support(prepared, options, metadata)
    annotation_skip_radius_s = annotation_support["annotation_skip_radius_s"]
    skip_time_mask = spectrum_skip_mask(
        prepared.raw, channel_meta, times_meta, annotation_skip_radius_s
    )
    finite_times = np.isfinite(times_meta)
    valid_time_mask = finite_times[None, :] & ~skip_time_mask
    unsupported_retained = unsupported_spectrum_mask & valid_time_mask[None, :, :]
    if np.any(unsupported_retained):
        unsupported_count = int(np.sum(unsupported_retained))
        epoch_index, channel_index, time_index = (
            int(item) for item in np.argwhere(unsupported_retained)[0]
        )
        frequency_index = int(
            unsupported_first_freq_index[epoch_index, channel_index, time_index]
        )
        raise ValueError(
            "Periodic/Aperiodic encountered "
            f"{unsupported_count} unsupported spectra outside the BAD/EDGE mask; "
            f"first at epoch={epoch_index}, channel={channel_meta[channel_index]!r}, "
            f"frequency={float(freqs_meta[frequency_index]):g} Hz, "
            f"time_index={time_index}, time={float(times_meta[time_index]):g} s."
        )
    n_spectra_unsupported_masked = int(np.sum(unsupported_spectrum_mask))
    n_columns_total = int(np.sum(finite_times))
    n_columns_skipped_masked = int(
        np.sum(finite_times & np.all(skip_time_mask, axis=0))
    )
    n_channel_columns_total = int(len(channel_meta) * np.sum(finite_times))
    n_channel_columns_skipped_masked = int(
        np.sum(skip_time_mask & finite_times[None, :])
    )
    valid_time_mask_for_decompose = (
        valid_time_mask[0]
        if valid_time_mask.shape[0] > 0
        and np.all(valid_time_mask == valid_time_mask[0])
        else valid_time_mask
    )
    _, tfr_periodic, _, params_tensor, params_meta = decompose_fn(
        power_tensor,
        freqs_meta,
        times=times_meta,
        ch_names=channel_meta,
        freq_range=(float(prepared.spec_low), float(prepared.spec_high)),
        aperiodic_mode=str(options.aperiodic_mode),
        peak_width_limits=options.peak_width_limits_hz,
        max_n_peaks=options.max_n_peaks,
        min_peak_height=float(options.min_peak_height),
        peak_threshold=float(options.peak_threshold),
        n_jobs=int(options.n_jobs),
        report_dir=report_dir,
        verbose=False,
        valid_time_mask=valid_time_mask_for_decompose,
        **(
            {"on_fit_batch": task_progress.fit_batch_finished}
            if task_progress.enabled()
            else {}
        ),
    )
    tensor = np.asarray(tfr_periodic, dtype=float)
    if tensor.ndim != 4:
        raise ValueError(f"Unexpected periodic tensor shape: {tensor.shape}")
    params_tensor_arr = np.asarray(params_tensor, dtype=float)
    if params_tensor_arr.ndim != 4:
        raise ValueError(
            f"Unexpected periodic params tensor shape: {params_tensor_arr.shape}"
        )
    params_meta_dict = (
        dict(params_meta)
        if isinstance(params_meta, dict)
        else {"axes": {"shape": tuple(params_tensor_arr.shape)}}
    )

    rules = active_rules(getattr(options, "fit_qc", None) or {}, options.aperiodic_mode)
    if rules:
        diagnostics = fit_diagnostics(
            params_tensor_arr, params_meta_dict["axes"]["freq"], options.aperiodic_mode,
            rules, options.fit_qc_threshold, freqs_meta, valid_time_mask,
        )
        params_meta_dict.update(diagnostics)
        for meta in (metadata, params_meta_dict):
            meta["fit_qc"] = rules
            meta["fit_qc_summary"] = diagnostics["fit_qc_summary"]
        keep = diagnostics["fit_qc_mask"][:, :, None, :]
        tensor = np.where(keep, tensor, np.nan)
        params_tensor_arr = np.where(keep, params_tensor_arr, np.nan)
    else:
        try:
            gof_masker = make_gof_rsquared_masker_fn(
                params_tensor_arr,
                params_meta_dict,
                threshold=float(options.fit_qc_threshold),
            )
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                "Periodic/APeriodic QC mask failed: missing/invalid gof_rsquared in params tensor."
            ) from exc
        tensor = np.asarray(gof_masker(tensor), dtype=float)
        params_tensor_arr = np.asarray(gof_masker(params_tensor_arr), dtype=float)

    final_subset = diff_freq_grids(prepared.freqs_final, freqs_meta)
    if not bool(final_subset.get("is_subset")):
        raise ValueError(
            "Final frequency grid is not aligned with SpecParam/model frequency grid."
        )
    keep_idx = np.asarray(final_subset.get("keep_out_idx"), dtype=int).ravel()
    if keep_idx.size < 2:
        raise ValueError("Final frequency grid requires at least two bins.")
    tensor = tensor[:, :, keep_idx, :]
    if isinstance(metadata, dict):
        axes_out = dict(metadata.get("axes", {}) or {})
        axes_out["freq"] = np.asarray(prepared.freqs_final, dtype=float)
        axes_out["shape"] = tuple(tensor.shape)
        metadata["axes"] = axes_out

    transform_policy = get_transform_policy(options.value_transform_mode)
    metadata = attach_transform_policy(metadata, transform_policy)
    params_meta_dict = attach_transform_policy(
        params_meta_dict,
        get_transform_policy("none"),
    )
    if "notch_interpolation" in metadata:
        params_meta_dict["notch_interpolation"] = dict(metadata["notch_interpolation"])
    metadata_params = dict(metadata.get("params", {}) or {})
    metadata_params.update(
        {
            **annotation_support,
            "n_columns_total": n_columns_total,
            "n_columns_skipped_masked": n_columns_skipped_masked,
            "n_channel_columns_total": n_channel_columns_total,
            "n_channel_columns_skipped_masked": n_channel_columns_skipped_masked,
            "n_spectra_unsupported_masked": n_spectra_unsupported_masked,
        }
    )
    metadata["params"] = metadata_params
    params_runtime = dict(params_meta_dict.get("params", {}) or {})
    params_runtime.update(
        {
            **annotation_support,
            "n_columns_total": n_columns_total,
            "n_columns_skipped_masked": n_columns_skipped_masked,
            "n_channel_columns_total": n_channel_columns_total,
            "n_channel_columns_skipped_masked": n_channel_columns_skipped_masked,
            "n_spectra_unsupported_masked": n_spectra_unsupported_masked,
        }
    )
    params_meta_dict["params"] = params_runtime

    if options.mask_edge_effects:
        tensor, metadata, params_tensor_arr, params_meta_dict = _apply_edge_masks(
            prepared,
            options,
            tensor,
            metadata,
            params_tensor_arr,
            params_meta_dict,
        )

    return PeriodicAperiodicOutputs(
        tensor=np.asarray(tensor, dtype=float),
        metadata=dict(metadata),
        params_tensor=np.asarray(params_tensor_arr, dtype=float),
        params_meta=dict(params_meta_dict),
    )


def _apply_edge_masks(
    prepared: PeriodicAperiodicPreparedInput,
    options: PeriodicAperiodicOptions,
    tensor: np.ndarray,
    metadata: dict[str, Any],
    params_tensor: np.ndarray,
    params_meta: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any], np.ndarray, dict[str, Any]]:
    freq_axis = np.asarray(
        (metadata.get("axes", {}) or {}).get("freq", []), dtype=float
    ).ravel()
    if freq_axis.size != tensor.shape[2]:
        raise ValueError(
            "Periodic/APeriodic edge mask failed: metadata frequency axis does not match tensor."
        )
    radii = svc._compute_mask_radii_seconds(
        freq_axis,
        method=prepared.method_norm,
        time_resolution_s=float(options.time_resolution_s),
        min_cycles=options.min_cycles,
        max_cycles=options.max_cycles,
        mt_time_bandwidth_product=float(options.mt_time_bandwidth_product),
        mt_min_cycles=float(options.mt_min_cycles),
        mt_max_cycles=options.mt_max_cycles,
    )
    tensor, metadata = svc._apply_dynamic_edge_mask_strict(
        raw=prepared.raw,
        tensor=tensor,
        metadata=metadata,
        metric_label="Periodic/APeriodic",
        freqs_lookup=[float(item) for item in freq_axis.tolist()],
        radii_s=[float(item) for item in radii.tolist()],
    )

    params_freq_axis = [
        str(item)
        for item in np.asarray(
            (params_meta.get("axes", {}) or {}).get("freq", []),
            dtype=object,
        ).ravel()
    ]
    if len(params_freq_axis) != int(params_tensor.shape[2]):
        raise ValueError(
            "Periodic/APeriodic params edge mask failed: params metadata frequency axis does not match tensor."
        )
    max_radius = float(np.max(radii)) if radii.size > 0 else 0.0
    params_tensor, params_meta = svc._apply_dynamic_edge_mask_strict(
        raw=prepared.raw,
        tensor=params_tensor,
        metadata=params_meta,
        metric_label="Periodic/APeriodic params",
        freqs_lookup=params_freq_axis,
        radii_s=[max_radius for _ in params_freq_axis],
    )
    return (
        np.asarray(tensor, dtype=float),
        dict(metadata),
        np.asarray(params_tensor, dtype=float),
        dict(params_meta),
    )


def compute_periodic_aperiodic_outputs(
    prepared: PeriodicAperiodicPreparedInput,
    options: PeriodicAperiodicOptions,
    report_dir: Path,
    *,
    tfr_grid_fn=None,
    interpolate_freq_tensor_fn=None,
    smooth_axis_fn=None,
    decompose_fn=None,
    make_gof_rsquared_masker_fn=None,
) -> PeriodicAperiodicOutputs:
    from functools import partial

    execution = current.get()
    kernel = _effective_time_smoothing_kernel_size(options)
    device_filter = None
    if (
        execution is not None
        and kernel is not None
        and smooth_axis_fn is None
        and options.value_transform_mode == "dB"
        and gpu_requested()
    ):
        decim, _ = compute_decimation(prepared.raw.info["sfreq"], hop_s=options.hop_s)
        times = len(range(0, prepared.raw.n_times, decim))
        if supports_temporal_median(kernel, times * len(prepared.freqs_model)):
            from lfptensorpipe.lfp.accelerator import median as device_filter

    calculate = partial(
        _run_tfr_grid,
        prepared,
        options,
        tfr_grid_fn=tfr_grid_fn,
        interpolate_freq_tensor_fn=interpolate_freq_tensor_fn,
        smooth_axis_fn=smooth_axis_fn,
        device_filter=device_filter,
    )
    if (
        execution is not None
        and execution.threads > 1
        and decompose_fn is None
        and make_gof_rsquared_masker_fn is None
    ):
        from dataclasses import replace
        from importlib import import_module

        # Prepare the selected device in the existing loader slot during the CPU FFT.
        def load_fitter():
            if device_filter is not None:
                device_filter.prepare()
            return import_module("lfptensorpipe.lfp.tfr.decompose")

        with ThreadPoolExecutor(max_workers=1) as loader:
            module = loader.submit(load_fitter)
            token = current.set(replace(execution, threads=execution.threads - 1))
            try:
                grid = calculate()
            finally:
                current.reset(token)
            fitter = module.result()
            decompose_fn = fitter.decompose
            make_gof_rsquared_masker_fn = fitter.make_gof_rsquared_masker
    else:
        grid = calculate()
    return _run_decomposition(
        *grid,
        prepared,
        options,
        report_dir,
        decompose_fn=decompose_fn,
        make_gof_rsquared_masker_fn=make_gof_rsquared_masker_fn,
    )
