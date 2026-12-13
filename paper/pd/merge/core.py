"""Backend helpers for merging PD feature tables."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from paper.pd.paths import (
    derivatives_root,
    is_appledouble_path,
    resolve_project_root,
    summary_table_root,
)
from paper.pd.specs import (
    LEFT_CHANNELS,
    MergeSpec,
    MERGE_PHASE_BY_NAME_TRIAL,
    NON_CONNECTIVITY_METRICS,
    ORDERED_CONNECTIVITY_METRICS,
    PHASE_FILTERS_BY_NAME,
    RIGHT_CHANNELS,
    SIMPLIFIED_OUTPUT_COLUMNS,
    TRACE_LIKE_FILE_NAMES,
    UNORDERED_CONNECTIVITY_METRICS,
)
from paper.pd.table_io import is_scalar_table_name, save_table_outputs
from lfptensorpipe.app.alignment.paths import (
    alignment_paradigm_log_path,
    alignment_warp_labels_path,
)
from lfptensorpipe.app.alignment.warper_builder import _resolve_target_duration_s
from lfptensorpipe.app.features.burst_native import (
    _load_native_burst_tensor,
    normalize_burst_reducers,
)
from lfptensorpipe.app.features.derive_axes import _rows_to_interval_mapping
from lfptensorpipe.app.features.derive_defaults import _metric_uses_auto_bands
from lfptensorpipe.app.features.indicator import features_derivatives_log_path
from lfptensorpipe.app.features.native_mapping import _latest_successful_entry
from lfptensorpipe.app.features.piecewise_native import (
    _fragment_values,
    _load_native_metric_tensor,
    _phase_percent_intervals,
    _scalar_mean,
    _spectral_mean,
)
from lfptensorpipe.app.path_resolver import PathResolver, RecordContext
from lfptensorpipe.app.runlog_store import read_run_log
from lfptensorpipe.io.pkl_io import load_pkl
from lfptensorpipe.lfp.burst.timeline import (
    BurstScalarResult,
    build_warp_segments,
    burst_event_ids,
    map_percent_intervals,
    reduce_burst_scalars,
    sample_cell_edges,
)
from lfptensorpipe.tabular.grid import parse_band_definitions, prepare_scalogram
from lfptensorpipe.utils.transforms import (
    convert_transform_domain_array,
    transform_policy_from_metadata,
)


@dataclass(frozen=True, slots=True)
class FeatureSourceKey:
    """One record-trial-relative-path bucket across subjects."""

    record: str
    trial: str
    relative_path: Path


FeatureInventory = dict[FeatureSourceKey, tuple[Path, ...]]


@dataclass(slots=True)
class MergeReport:
    """Structured merge summary for interactive review."""

    project_root: Path
    source_files: int = 0
    source_keys: int = 0
    named_outputs: list[Path] = field(default_factory=list)
    missing_selections: list[str] = field(default_factory=list)
    load_errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, int]:
        """Return a compact numeric summary."""
        return {
            "source_files": self.source_files,
            "source_keys": self.source_keys,
            "named_outputs": len(self.named_outputs),
            "missing_selections": len(self.missing_selections),
            "load_errors": len(self.load_errors),
        }


def _normalize_token(value: str) -> str:
    text = value.strip()
    if not text:
        raise ValueError("Record, trial, and merge names cannot be empty.")
    return text.lower().replace("_", "-")


def _normalize_trial_values(value: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        values = [value]
    else:
        values = list(value)
    cleaned = tuple(str(item).strip() for item in values if str(item).strip())
    if not cleaned:
        raise ValueError("Each merge spec entry must contain at least one trial.")
    return cleaned


def normalize_merge_spec(
    merge_spec: MergeSpec,
) -> dict[str, dict[str, tuple[str, ...]]]:
    """Normalize the merge spec to a uniform mapping of trial tuples."""
    normalized: dict[str, dict[str, tuple[str, ...]]] = {}
    for name, record_map in merge_spec.items():
        merge_name = str(name).strip()
        if not merge_name:
            raise ValueError("Merge names cannot be empty.")
        normalized[merge_name] = {}
        for record, trials in record_map.items():
            record_name = str(record).strip()
            if not record_name:
                raise ValueError(f"Merge '{merge_name}' contains an empty record key.")
            normalized[merge_name][record_name] = _normalize_trial_values(trials)
    return normalized


def collect_feature_inventory(project_root: str | Path | None = None) -> FeatureInventory:
    """Scan the project derivatives tree and group feature tables by source key."""
    root = derivatives_root(project_root)
    grouped: defaultdict[FeatureSourceKey, list[Path]] = defaultdict(list)
    if not root.exists():
        return {}

    for path in sorted(root.glob("sub-*/**/features/**/*.pkl")):
        if is_appledouble_path(path):
            continue
        rel = path.relative_to(root)
        parts = rel.parts
        if "features" not in parts:
            continue
        feature_idx = parts.index("features")
        if feature_idx < 2 or len(parts) <= feature_idx + 2:
            continue
        key = FeatureSourceKey(
            record=parts[feature_idx - 1],
            trial=parts[feature_idx + 1],
            relative_path=Path(*parts[feature_idx + 2 :]),
        )
        grouped[key].append(path)

    return {
        key: tuple(sorted(paths))
        for key, paths in sorted(
            grouped.items(),
            key=lambda item: (
                item[0].record,
                item[0].trial,
                item[0].relative_path.as_posix(),
            ),
        )
    }


def inventory_frame(inventory: FeatureInventory) -> pd.DataFrame:
    """Return the inventory as a compact review table."""
    rows = [
        {
            "record": key.record,
            "trial": key.trial,
            "relative_path": key.relative_path.as_posix(),
            "source_files": len(paths),
        }
        for key, paths in inventory.items()
    ]
    return pd.DataFrame(rows)


def available_record_trials(inventory: FeatureInventory) -> dict[str, tuple[str, ...]]:
    """Return available trials for each record."""
    trials_by_record: defaultdict[str, set[str]] = defaultdict(set)
    for key in inventory:
        trials_by_record[key.record].add(key.trial)
    return {
        record: tuple(sorted(trials))
        for record, trials in sorted(trials_by_record.items())
    }


def cap_first(x: Any) -> Any:
    """Capitalize the first character of a string only when it is lowercase."""
    if isinstance(x, str):
        if x == "mni_x":
            return "MNI_x"
        if x == "mni_y":
            return "MNI_y"
        if x == "mni_z":
            return "MNI_z"
        if x and x[0].islower():
            return x[0].upper() + x[1:]
    return x


def capitalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Capitalize the first character of strings in values, columns, and index."""
    out = df.map(cap_first)
    out.columns = [cap_first(column) for column in out.columns]
    out.index = [cap_first(index) for index in out.index]
    return out


def _metric_key(relative_path: Path) -> str:
    if not relative_path.parts:
        raise ValueError("Relative feature path cannot be empty.")
    return relative_path.parts[0].lower()


def _required_series(df: pd.DataFrame, *candidates: str) -> pd.Series:
    for name in candidates:
        if name in df.columns:
            return df[name]
    raise KeyError(f"None of the required columns were found: {candidates!r}")


def _optional_series(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return df[name]
    return pd.Series(pd.NA, index=df.index, dtype="object")


def _bool_series(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df.columns:
        raise KeyError(f"Column '{name}' is required for region filtering.")
    return df[name].fillna(False).astype(bool)


def _has_top_level_value(cell: Any) -> bool:
    if isinstance(cell, (pd.Series, pd.DataFrame)):
        return True
    try:
        return bool(pd.notna(cell))
    except Exception:  # noqa: BLE001
        return True


def _non_connectivity_region(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    snr = _bool_series(df, "SNr_in")
    stn = _bool_series(df, "STN_in")
    keep_snr = snr & ~stn
    keep_stn = ~snr & stn
    keep_mask = keep_snr | keep_stn
    region = pd.Series(pd.NA, index=df.index, dtype="object")
    region.loc[keep_snr] = "SNr"
    region.loc[keep_stn] = "STN"
    return keep_mask, region


def _unordered_connectivity_region(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    keep_mask = (
        _bool_series(df, "SNr-STN_in")
        & ~_bool_series(df, "SNr-SNr_in")
        & ~_bool_series(df, "STN-STN_in")
    )
    region = pd.Series(pd.NA, index=df.index, dtype="object")
    region.loc[keep_mask] = "SNr-STN"
    return keep_mask, region


def _ordered_connectivity_region(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    keep_mask = (
        _bool_series(df, "SNr-STN_in")
        & ~_bool_series(df, "STN-SNr_in")
        & ~_bool_series(df, "SNr-SNr_in")
        & ~_bool_series(df, "STN-STN_in")
    )
    region = pd.Series(pd.NA, index=df.index, dtype="object")
    region.loc[keep_mask] = "SNr->STN"
    return keep_mask, region


def _normalize_phase_token(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    return text.replace("-", "_")


def _source_context_from_path(path: Path) -> tuple[str, str, str]:
    parts = path.parts
    if "features" not in parts:
        raise ValueError(f"Could not infer source trial from path: {path}")
    feature_idx = parts.index("features")
    if feature_idx < 2 or len(parts) <= feature_idx + 1:
        raise ValueError(f"Feature path is missing subject/record/trial components: {path}")
    return (
        str(parts[feature_idx - 2]),
        str(parts[feature_idx - 1]),
        str(parts[feature_idx + 1]),
    )


def _source_trial_from_path(path: Path) -> str:
    return _source_context_from_path(path)[2]


def _canonical_channel_key(value: Any) -> Any:
    if isinstance(value, (tuple, list)) and not isinstance(value, str):
        return tuple(cap_first(str(item)) for item in value)
    return cap_first(value)


def _concat_time_indexed_values(cells: Sequence[Any]) -> Any:
    valid = [cell for cell in cells if isinstance(cell, (pd.DataFrame, pd.Series))]
    if not valid:
        return pd.NA
    if len(valid) == 1:
        return valid[0].copy()

    def _axis_step(axis: pd.Index) -> float:
        vals = np.asarray(axis, dtype=float)
        if vals.size >= 2:
            diffs = np.diff(vals)
            pos = diffs[np.isfinite(diffs) & (diffs > 0.0)]
            if pos.size:
                return float(np.median(pos))
        return 0.0

    if isinstance(valid[0], pd.DataFrame):
        parts: list[pd.DataFrame] = []
        offset = 0.0
        for idx, frame in enumerate(valid):
            part = frame.copy()
            cols = np.asarray(part.columns, dtype=float)
            step = _axis_step(part.columns)
            if idx > 0:
                part.columns = pd.Index(cols - cols[0] + offset, name=part.columns.name)
            end = float(part.columns[-1]) if len(part.columns) else offset
            offset = end + step
            parts.append(part)
        return pd.concat(parts, axis=1)

    series_parts: list[pd.Series] = []
    offset = 0.0
    for idx, ser in enumerate(valid):
        part = ser.copy()
        idx_vals = np.asarray(part.index, dtype=float)
        step = _axis_step(part.index)
        if idx > 0:
            part.index = pd.Index(idx_vals - idx_vals[0] + offset, name=part.index.name)
        end = float(part.index[-1]) if len(part.index) else offset
        offset = end + step
        series_parts.append(part)
    return pd.concat(series_parts, axis=0)


def _load_persisted_alignment_mapping(
    resolver: PathResolver,
    trial_slug: str,
) -> tuple[str, dict[str, Any], list[Any], list[int]]:
    log_payload = read_run_log(alignment_paradigm_log_path(resolver, trial_slug))
    if not isinstance(log_payload, dict):
        raise ValueError(f"Missing alignment log for trial '{trial_slug}'.")
    run_match = _latest_successful_entry(log_payload, "run_align_epochs")
    finish_match = _latest_successful_entry(log_payload, "build_raw_table")
    if run_match is None or finish_match is None or finish_match[0] <= run_match[0]:
        raise ValueError(
            f"Trial '{trial_slug}' requires completed Align Run and Finish log entries."
        )
    run_params = run_match[1].get("params") or {}
    finish_params = finish_match[1].get("params") or {}
    method = str(run_params.get("method", "")).strip()
    method_params = run_params.get("method_params")
    picks_raw = finish_params.get("picked_epoch_indices")
    if not method or not isinstance(method_params, dict) or not isinstance(picks_raw, list):
        raise ValueError(f"Incomplete alignment mapping metadata for trial '{trial_slug}'.")
    picks = sorted({int(value) for value in picks_raw if int(value) >= 0})
    labels_payload = load_pkl(alignment_warp_labels_path(resolver, trial_slug))
    epochs = labels_payload.get("ALL") if isinstance(labels_payload, dict) else None
    if not isinstance(epochs, list) or not picks:
        raise ValueError(f"Missing warp labels or picked epochs for trial '{trial_slug}'.")
    return method, method_params, epochs, picks


def _burst_sufficient_stats_for_source(
    project_root: Path,
    subject: str,
    record: str,
    trial: str,
) -> dict[tuple[Any, str], BurstScalarResult]:
    resolver = PathResolver(RecordContext(project_root, subject, record))
    method, method_params, all_epochs, picks = _load_persisted_alignment_mapping(
        resolver,
        trial,
    )
    tensor, channels, bands, source_times = _load_native_burst_tensor(resolver)
    cell_edges = sample_cell_edges(source_times)
    log_payload = read_run_log(features_derivatives_log_path(resolver, trial_slug=trial))
    times_rows = (
        ((log_payload or {}).get("params") or {})
        .get("axes_by_metric", {})
        .get("burst", {})
        .get("times")
    )
    if isinstance(times_rows, list) and times_rows:
        intervals = [
            (float(row["start"]), float(row["end"]))
            for row in times_rows
            if isinstance(row, dict)
        ]
    else:
        intervals = [(0.0, 100.0)]

    fragments = []
    for epoch_index in picks:
        segments = build_warp_segments(method, method_params, all_epochs[epoch_index])
        fragments.extend(map_percent_intervals(segments, intervals))

    stats: dict[tuple[Any, str], BurstScalarResult] = {}
    for ch_idx, channel in enumerate(channels):
        ch_key = _canonical_channel_key(channel)
        for band_idx, band_name in enumerate(bands):
            series = tensor[ch_idx, band_idx]
            event_ids = burst_event_ids(series)
            stats[(ch_key, cap_first(str(band_name)))] = reduce_burst_scalars(
                series,
                source_times,
                fragments,
                cell_edges=cell_edges,
                event_ids=event_ids,
            )
    return stats


def _combine_burst_scalar_results(
    results: Sequence[BurstScalarResult],
    *,
    reducer: str,
) -> float:
    valid_duration = float(sum(item.valid_duration for item in results))
    burst_duration = float(sum(item.burst_duration for item in results))
    event_count = int(sum(item.event_count for item in results))
    if valid_duration <= 0.0:
        return float("nan")
    if reducer == "occupancy":
        return 100.0 * burst_duration / valid_duration
    if reducer == "rate":
        return event_count / valid_duration
    if reducer == "duration":
        return burst_duration / event_count if event_count > 0 else float("nan")
    if reducer == "mean":
        if burst_duration <= 0.0:
            return float("nan")
        log_integral = sum(
            item.burst_duration * np.log10(item.mean)
            for item in results
            if item.burst_duration > 0.0 and np.isfinite(item.mean) and item.mean > 0.0
        )
        return float(np.power(10.0, log_integral / burst_duration))
    raise ValueError(f"Unsupported Burst scalar reducer for multi-record merge: {reducer}")


def _piecewise_source_state(
    project_root: Path,
    subject: str,
    record: str,
    trial: str,
    metric_key: str,
    payload: pd.DataFrame,
) -> dict[str, Any]:
    resolver = PathResolver(RecordContext(project_root, subject, record))
    policy = transform_policy_from_metadata(payload.attrs)
    method, method_params, all_epochs, picks = _load_persisted_alignment_mapping(
        resolver,
        trial,
    )
    tensor, channels, freqs, source_times = _load_native_metric_tensor(
        resolver,
        metric_key=metric_key,
        transform_policy=policy,
    )
    target_duration_s = _resolve_target_duration_s(
        method=method,
        method_params=method_params,
        epochs_by_label={"ALL": all_epochs},
    )
    log_payload = read_run_log(features_derivatives_log_path(resolver, trial_slug=trial))
    params = (log_payload or {}).get("params") or {}
    axes_node = params.get("axes_by_metric", {}).get(metric_key, {})
    collapse_cfg = params.get("collapse_settings", {})
    time_interval_mode = str(collapse_cfg.get("time_interval_mode", "percent"))
    freq_interval_mode = str(collapse_cfg.get("freq_interval_mode", "absolute"))
    inclusive = bool(collapse_cfg.get("inclusive", False))

    times_rows = axes_node.get("times")
    if isinstance(times_rows, list) and times_rows:
        time_mapping = _rows_to_interval_mapping(times_rows)
        first_phase = next(iter(time_mapping))
        phase_percent = _phase_percent_intervals(
            {first_phase: time_mapping[first_phase]},
            interval_mode=time_interval_mode,
            target_duration_s=target_duration_s,
        )[first_phase]
    else:
        phase_percent = [(0.0, 100.0)]

    if _metric_uses_auto_bands(metric_key):
        bands_mapping: dict[str, Any] = {str(f): [[str(f)]] for f in freqs}
    else:
        bands_rows = axes_node.get("bands")
        if not isinstance(bands_rows, list) or not bands_rows:
            raise ValueError(
                f"Missing band definitions in Features log for {subject}/{record}/{trial}/{metric_key}."
            )
        bands_mapping = _rows_to_interval_mapping(bands_rows)

    fragments_by_channel: dict[Any, list[tuple[np.ndarray, np.ndarray]]] = {}
    freq_index: pd.Index | None = None
    freq_axis = None
    band_defs: dict[str, Any] = {}
    for ch_idx, channel in enumerate(channels):
        source_frame = pd.DataFrame(
            tensor[ch_idx],
            index=pd.Index(freqs, name="freq"),
            columns=pd.Index(source_times, name="time"),
        )
        sorted_frame, current_freq_axis, _ = prepare_scalogram(source_frame)
        if freq_index is None:
            freq_index = sorted_frame.index
            freq_axis = current_freq_axis
            band_defs = {
                cap_first(str(band_name)): selection
                for band_name, selection in parse_band_definitions(
                    bands_mapping,
                    current_freq_axis,
                    inclusive=inclusive,
                    interval_mode=freq_interval_mode,
                )
            }
        sorted_values = sorted_frame.to_numpy(dtype=float, copy=False)
        prepared: list[tuple[np.ndarray, np.ndarray]] = []
        for epoch_index in picks:
            epoch = all_epochs[epoch_index]
            segments = build_warp_segments(method, method_params, epoch)
            seg_by_occ = {seg.occurrence: seg for seg in segments}
            boundary_padded = bool(getattr(epoch, "requested_intervals_s", None))
            for fragment in map_percent_intervals(segments, phase_percent):
                nodes, frag_vals = _fragment_values(
                    sorted_values,
                    source_times,
                    fragment,
                    seg_by_occ[fragment.occurrence],
                    boundary_padded=boundary_padded,
                )
                if nodes.size >= 2:
                    prepared.append((nodes, frag_vals))
        fragments_by_channel[_canonical_channel_key(channel)] = prepared

    return {
        "policy": policy,
        "freq_index": freq_index,
        "freq_axis": freq_axis,
        "band_defs": band_defs,
        "fragments_by_channel": fragments_by_channel,
    }


def _combine_multi_record_rows(
    entries: Sequence[tuple[str, str, str, pd.DataFrame, pd.DataFrame]],
    relative_path: Path,
    *,
    project_root: Path,
) -> pd.DataFrame:
    """Combine multiple source records mapped to the same (Subject, Phase) by duration."""
    metric_key = _metric_key(relative_path)
    file_name = relative_path.name.lower()

    indexed_frames: list[pd.DataFrame] = []
    meta_by_src: dict[int, tuple[str, str, str, pd.DataFrame]] = {}
    for src_idx, (subject, record, trial, raw_payload, simplified) in enumerate(entries):
        if simplified.empty:
            continue
        tagged = simplified.copy()
        tagged["__src_idx__"] = src_idx
        indexed_frames.append(tagged)
        meta_by_src[src_idx] = (subject, record, trial, raw_payload)

    if not indexed_frames:
        return pd.DataFrame(columns=[cap_first(col) for col in SIMPLIFIED_OUTPUT_COLUMNS])

    combined = pd.concat(indexed_frames, axis=0, ignore_index=True)
    # Fast path when no (Subject, Phase) receives rows from more than one source record.
    multi_subject_phases = {
        key
        for key, group in combined.groupby(["Subject", "Phase"], dropna=False, sort=False)
        if group["__src_idx__"].nunique() > 1
    }
    if not multi_subject_phases:
        return combined.drop(columns=["__src_idx__"]).reset_index(drop=True)

    burst_cache: dict[tuple[str, str, str], dict[tuple[Any, str], BurstScalarResult]] = {}
    piecewise_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    out_rows: list[dict[str, Any]] = []
    output_columns = [col for col in combined.columns if col != "__src_idx__"]

    for (subject_cap, channel, band, phase, lat), group in combined.groupby(
        ["Subject", "Channel", "Band", "Phase", "Lat"],
        dropna=False,
        sort=False,
    ):
        if (subject_cap, phase) not in multi_subject_phases or group["__src_idx__"].nunique() <= 1:
            for row in group[output_columns].to_dict("records"):
                out_rows.append(row)
            continue

        src_ids = list(dict.fromkeys(int(x) for x in group["__src_idx__"].tolist()))
        base_row = dict(group.iloc[0][output_columns])

        if metric_key == "burst" and file_name.endswith("-scalar.pkl"):
            raw_reducer = file_name.removesuffix("-scalar.pkl")
            reducer = normalize_burst_reducers([raw_reducer])[0]
            ch_key = _canonical_channel_key(channel)
            band_key = cap_first(str(band))
            results: list[BurstScalarResult] = []
            for src_id in src_ids:
                subject_raw, record, trial, _ = meta_by_src[src_id]
                cache_key = (subject_raw, record, trial)
                if cache_key not in burst_cache:
                    burst_cache[cache_key] = _burst_sufficient_stats_for_source(
                        project_root, subject_raw, record, trial
                    )
                results.append(burst_cache[cache_key][(ch_key, band_key)])
            base_row["Value"] = _combine_burst_scalar_results(results, reducer=reducer)
        elif metric_key != "burst" and file_name in {"mean-scalar.pkl", "mean-spectral.pkl"}:
            ch_key = _canonical_channel_key(channel)
            combined_fragments: list[tuple[np.ndarray, np.ndarray]] = []
            first_state: dict[str, Any] | None = None
            for src_id in src_ids:
                subject_raw, record, trial, raw_payload = meta_by_src[src_id]
                cache_key = (subject_raw, record, trial)
                if cache_key not in piecewise_cache:
                    piecewise_cache[cache_key] = _piecewise_source_state(
                        project_root, subject_raw, record, trial, metric_key, raw_payload
                    )
                state = piecewise_cache[cache_key]
                if first_state is None:
                    first_state = state
                combined_fragments.extend(state["fragments_by_channel"][ch_key])
            assert first_state is not None
            policy = first_state["policy"]
            if file_name == "mean-spectral.pkl":
                reduced = _spectral_mean(combined_fragments, first_state["freq_index"])
                converted = convert_transform_domain_array(
                    reduced.to_numpy(dtype=float),
                    mode=policy.mode,
                    source_domain=policy.reduction_domain,
                    target_domain=policy.feature_storage_domain,
                )
                base_row["Value"] = pd.Series(
                    converted, index=reduced.index.copy(), dtype=float
                )
            else:
                band_key = cap_first(str(band))
                reduced_val = _scalar_mean(
                    combined_fragments,
                    first_state["freq_axis"],
                    first_state["band_defs"][band_key],
                )
                converted_arr = convert_transform_domain_array(
                    np.asarray([reduced_val], dtype=float),
                    mode=policy.mode,
                    source_domain=policy.reduction_domain,
                    target_domain=policy.feature_storage_domain,
                )
                base_row["Value"] = float(converted_arr[0])
        elif file_name in TRACE_LIKE_FILE_NAMES:
            base_row["Value"] = _concat_time_indexed_values(group["Value"].tolist())
        else:
            raise ValueError(
                f"Unsupported multi-record duration-weighted merge for {relative_path.as_posix()}."
            )

        if _has_top_level_value(base_row["Value"]):
            out_rows.append(base_row)

    return pd.DataFrame(out_rows, columns=output_columns).reset_index(drop=True)


def _channel_anchor(value: Any) -> tuple[str | None, bool]:
    is_pair = isinstance(value, (tuple, list)) and not isinstance(value, str)
    anchor = value[0] if is_pair and value else value
    if pd.isna(anchor):
        return None, is_pair
    text = str(anchor).strip()
    return text or None, is_pair


def _channel_side(value: Any) -> str | Any:
    anchor, is_pair = _channel_anchor(value)
    if anchor in LEFT_CHANNELS:
        return "L"
    if anchor in RIGHT_CHANNELS:
        return "R"
    if is_pair:
        return "R"
    return pd.NA


def _split_cycle_phase(value: Any, side: Any) -> tuple[str | Any, str | Any]:
    token = _normalize_phase_token(value)
    if token is None:
        return pd.NA, pd.NA
    head, sep, tail = token.partition("_")
    phase = cap_first(head.lower()) if head else pd.NA
    if not sep or not tail:
        return phase, pd.NA
    tail_upper = tail.upper()
    if tail_upper not in {"L", "R"} or pd.isna(side):
        return phase, pd.NA
    return phase, "Ipsi" if tail_upper == side else "Contra"


def _lat_from_side(side: Any) -> str | Any:
    if side == "L":
        return "Ipsi"
    if side == "R":
        return "Contra"
    return pd.NA


def _raw_phase_series(
    df: pd.DataFrame,
    *,
    merge_name: str,
    source_trial: str,
) -> pd.Series:
    name_token = merge_name.strip().lower()
    trial_token = _normalize_token(source_trial)
    phase_map = MERGE_PHASE_BY_NAME_TRIAL.get(name_token)
    if phase_map is not None and trial_token in phase_map:
        return pd.Series(phase_map[trial_token], index=df.index, dtype="object")
    return _optional_series(df, "Phase")


def _resolve_phase_and_lat(
    df: pd.DataFrame,
    *,
    side: pd.Series,
    file_name: str,
    merge_name: str,
    source_trial: str,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    raw_phase = _raw_phase_series(df, merge_name=merge_name, source_trial=source_trial)
    name_token = merge_name.strip().lower()
    skip_phase_filter = file_name.lower() in TRACE_LIKE_FILE_NAMES

    if name_token == "cycle":
        phase_values: list[Any] = []
        lat_values: list[Any] = []
        keep_values: list[bool] = []
        allowed = PHASE_FILTERS_BY_NAME.get(name_token, frozenset())
        for value, side_value in zip(raw_phase.tolist(), side.tolist(), strict=False):
            phase, lat = _split_cycle_phase(value, side_value)
            if skip_phase_filter:
                lat = _lat_from_side(side_value)
            phase_values.append(phase)
            lat_values.append(lat)
            if skip_phase_filter:
                keep_values.append(True)
            else:
                keep_values.append(isinstance(phase, str) and phase in allowed)
        return (
            pd.Series(keep_values, index=df.index, dtype=bool),
            pd.Series(phase_values, index=df.index, dtype="object"),
            pd.Series(lat_values, index=df.index, dtype="object"),
        )

    phase_values: list[Any] = []
    keep_values: list[bool] = []
    allowed = PHASE_FILTERS_BY_NAME.get(name_token)
    for value in raw_phase.tolist():
        token = _normalize_phase_token(value)
        if token is None:
            phase = pd.NA
        else:
            phase = cap_first(token.lower())
        phase_values.append(phase)
        if skip_phase_filter or allowed is None:
            keep_values.append(True)
        else:
            keep_values.append(isinstance(phase, str) and phase in allowed)

    return (
        pd.Series(keep_values, index=df.index, dtype=bool),
        pd.Series(phase_values, index=df.index, dtype="object"),
        pd.Series(pd.NA, index=df.index, dtype="object"),
    )


def _simplify_feature_table(
    df: pd.DataFrame,
    relative_path: Path,
    *,
    merge_name: str,
    source_trial: str,
) -> pd.DataFrame:
    metric_key = _metric_key(relative_path)
    if metric_key in ORDERED_CONNECTIVITY_METRICS:
        keep_mask, region = _ordered_connectivity_region(df)
    elif metric_key in UNORDERED_CONNECTIVITY_METRICS:
        keep_mask, region = _unordered_connectivity_region(df)
    elif metric_key in NON_CONNECTIVITY_METRICS:
        keep_mask, region = _non_connectivity_region(df)
    else:
        raise ValueError(f"Unsupported metric category for '{metric_key}'.")

    channel = _required_series(df, "Channel", "channel")
    side = channel.map(_channel_side)

    phase_keep_mask, phase, lat = _resolve_phase_and_lat(
        df,
        side=side,
        file_name=relative_path.name,
        merge_name=merge_name,
        source_trial=source_trial,
    )
    keep_mask = keep_mask & phase_keep_mask

    simplified = pd.DataFrame(
        {
            "subject": _required_series(df, "subject", "Subject"),
            "channel": channel,
            "side": side,
            "mni_x": _required_series(df, "mni_x"),
            "mni_y": _required_series(df, "mni_y"),
            "mni_z": _required_series(df, "mni_z"),
            "region": region,
            "band": _optional_series(df, "Band"),
            "phase": phase,
            "lat": lat,
            "value": _required_series(df, "Value"),
        },
        columns=list(SIMPLIFIED_OUTPUT_COLUMNS),
    )

    simplified = simplified.loc[keep_mask].reset_index(drop=True)
    value_mask = simplified["value"].map(_has_top_level_value)
    simplified = simplified.loc[value_mask].reset_index(drop=True)
    return capitalize_df(simplified)


def _merge_pickled_tables(
    paths: Sequence[Path],
    relative_path: Path,
    *,
    merge_name: str,
    project_root: Path | None = None,
) -> pd.DataFrame:
    entries: list[tuple[str, str, str, pd.DataFrame, pd.DataFrame]] = []
    for path in paths:
        payload = load_pkl(path)
        if not isinstance(payload, pd.DataFrame):
            raise TypeError(f"{path} does not contain a pandas.DataFrame payload.")
        subject, record, trial = _source_context_from_path(path)
        simplified = _simplify_feature_table(
            payload,
            relative_path,
            merge_name=merge_name,
            source_trial=trial,
        )
        entries.append((subject, record, trial, payload, simplified))
    if not entries:
        raise ValueError("No tables were provided for merging.")
    if project_root is None:
        first_path = paths[0]
        parts = first_path.parts
        if "derivatives" in parts:
            deriv_idx = parts.index("derivatives")
            project_root = Path(*parts[:deriv_idx])
        else:
            project_root = first_path.parent
    return _combine_multi_record_rows(
        entries,
        relative_path,
        project_root=project_root,
    )


def _ensure_report(
    project_root: Path,
    inventory: FeatureInventory,
    report: MergeReport | None,
) -> MergeReport:
    if report is not None:
        return report
    return MergeReport(
        project_root=project_root,
        source_files=sum(len(paths) for paths in inventory.values()),
        source_keys=len(inventory),
    )


def _pair_index(
    inventory: FeatureInventory,
) -> dict[tuple[str, str], dict[Path, tuple[Path, ...]]]:
    grouped: defaultdict[tuple[str, str], dict[Path, tuple[Path, ...]]] = defaultdict(dict)
    for key, paths in inventory.items():
        grouped[(key.record, key.trial)][key.relative_path] = paths
    return dict(grouped)


def export_named_tables(
    project_root: str | Path | None,
    merge_spec: MergeSpec,
    *,
    inventory: FeatureInventory | None = None,
    report: MergeReport | None = None,
    strict_selection: bool = False,
) -> MergeReport:
    """Export named paper-level tables that flatten selected record-trial groups."""
    resolved_root = resolve_project_root(project_root)
    normalized_spec = normalize_merge_spec(merge_spec)
    current_inventory = collect_feature_inventory(resolved_root) if inventory is None else inventory
    current_report = _ensure_report(resolved_root, current_inventory, report)
    table_root = summary_table_root(resolved_root, create=True)
    pairs = _pair_index(current_inventory)

    for name, record_map in normalized_spec.items():
        selected_pairs: list[tuple[str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()

        for record, trials in record_map.items():
            record_token = _normalize_token(record)
            for trial in trials:
                trial_token = _normalize_token(trial)
                matched_pairs = [
                    pair
                    for pair in pairs
                    if _normalize_token(pair[0]) == record_token
                    and _normalize_token(pair[1]) == trial_token
                ]
                if not matched_pairs:
                    message = (
                        f"{name}: no source tables found for record={record}, trial={trial}."
                    )
                    if strict_selection:
                        raise ValueError(message)
                    current_report.missing_selections.append(message)
                    continue
                for pair in sorted(matched_pairs):
                    if pair not in seen_pairs:
                        selected_pairs.append(pair)
                        seen_pairs.add(pair)

        grouped_paths: defaultdict[Path, list[Path]] = defaultdict(list)
        for pair in selected_pairs:
            for relative_path, paths in pairs[pair].items():
                grouped_paths[relative_path].extend(paths)

        for relative_path, paths in sorted(
            grouped_paths.items(), key=lambda item: item[0].as_posix()
        ):
            try:
                merged = _merge_pickled_tables(
                    paths,
                    relative_path,
                    merge_name=name,
                    project_root=resolved_root,
                )
            except Exception as exc:  # noqa: BLE001
                current_report.load_errors.append(
                    f"name={name}, path={relative_path.as_posix()}: {exc}"
                )
                continue
            out_path = table_root / name / relative_path
            try:
                save_table_outputs(
                    merged,
                    out_path,
                    export_xlsx=is_scalar_table_name(relative_path.name),
                )
            except Exception as exc:  # noqa: BLE001
                current_report.load_errors.append(
                    f"name={name}, path={relative_path.as_posix()}: {exc}"
                )
                continue
            current_report.named_outputs.append(out_path)

    return current_report


def export_merge_tables(
    project_root: str | Path | None = None,
    *,
    merge_spec: MergeSpec,
    strict_selection: bool = False,
) -> MergeReport:
    """Run the named feature-table merge export."""
    resolved_root = resolve_project_root(project_root)
    inventory = collect_feature_inventory(resolved_root)
    report = _ensure_report(resolved_root, inventory, report=None)

    export_named_tables(
        resolved_root,
        merge_spec,
        inventory=inventory,
        report=report,
        strict_selection=strict_selection,
    )

    return report
