"""Extract features runner logic."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
import multiprocessing
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import pandas as pd

from lfptensorpipe.app.alignment.generation import (
    alignment_generation_rerun_message,
)
from lfptensorpipe.app.config_store import AppConfigStore
from lfptensorpipe.app.path_resolver import PathResolver, RecordContext
from lfptensorpipe.app.runlog_store import (
    RunLogRecord,
    read_run_log,
    write_run_log,
)
from lfptensorpipe.app.shared.atomic_outputs import (
    AtomicOutputSet,
    write_outputs_atomically,
)
from lfptensorpipe.app.shared.generation_lineage import (
    accepted_result_generation_id,
    new_result_generation_id,
    params_with_generation_lineage,
)
from lfptensorpipe.io.pkl_io import load_pkl, save_pkl
from lfptensorpipe.lfp.burst.semantics import (
    BURST_SAMPLE_SUPPORT,
    BURST_SAMPLE_SUPPORT_KEY,
)
from lfptensorpipe.stats.preproc.transform import transform_df
from lfptensorpipe.tabular.grid import (
    GridResultColumns,
    ReducerKind,
    grid_nested_values,
    split_nested_values,
)
from lfptensorpipe.utils.transforms import (
    VALUE_TRANSFORM_POLICY_KEY,
    TransformDomain,
    TransformPolicy,
    get_transform_policy,
    transform_policy_metadata,
    transform_policy_from_metadata,
)

from .burst_native import (
    LEGACY_BURST_REDUCER_WARNING,
    build_burst_scalar_tables,
    cleanup_legacy_occupation_outputs,
    normalize_burst_reducers,
)
from . import generation as feature_generation
from .generation import (
    CLIP_STITCH_MEAN_SUPPORT,
    CLIP_STITCH_MEAN_SUPPORT_KEY,
    NUMERIC_MEAN_SEMANTICS,
    NUMERIC_MEAN_SEMANTICS_KEY,
)
from .piecewise_native import build_piecewise_mean_outputs
from .indicator import _normalize_axes_node
from .phase_reuse import collapse_settings, reusable_axis_outputs
from .phase_time import (
    aligned_phase_support,
    convert_phase_rows,
    effective_phase_windows,
    resolve_stored_phase_axes,
    elapsed_feature_frame,
    elapsed_intervals,
    trial_seconds_duration,
    validate_phase_bounds,
)


@dataclass(frozen=True)
class _MetricExtractResult:
    """Result payload for one metric-level Extract Features task."""

    metric_key: str
    axes_signature: dict[str, Any] | None
    saved: int
    total_targets: int
    errors: tuple[str, ...]
    xlsx_warnings: tuple[str, ...]
    warnings: tuple[str, ...] = ()


class _FeatureInputGenerationChanged(RuntimeError):
    """Raised when captured inputs change before Feature promotion."""


_METRIC_VALUE_REDUCERS = frozenset({ReducerKind.MEAN, ReducerKind.MEDIAN})


def _resolve_metric_request(
    *,
    metric_key: str,
    derive_param_cfg: dict[str, Any],
    reducer_cfg: dict[str, Any],
    reducer_rule_by_method: dict[str, Any],
    alignment_method: str,
    override_outputs: dict[str, bool] | None,
    reducer_override: str,
) -> tuple[dict[str, bool], list[str]]:
    """Resolve the enabled outputs and reducers for one metric exactly once."""
    from . import service as svc

    outputs = svc._resolve_enabled_outputs(derive_param_cfg, metric_key)
    reducers = svc._resolve_reducers(reducer_cfg, metric_key)
    if isinstance(override_outputs, dict):
        outputs = svc._normalize_enabled_outputs_map(override_outputs)
    if reducer_override:
        reducers = [reducer_override]
    method_rule_node = reducer_rule_by_method.get(metric_key, {})
    if not isinstance(method_rule_node, dict):
        method_rule_node = {}
    if (
        metric_key != "burst"
        and alignment_method
        and alignment_method in method_rule_node
    ):
        reducers = list(
            svc._normalize_reducer_list(method_rule_node.get(alignment_method))
        )
    if metric_key == "burst":
        unsupported = [
            name for name in ("spectral", "trace") if outputs.get(name, False)
        ]
        if unsupported:
            raise ValueError("unsupported output type(s): " + ", ".join(unsupported))
        normalize_burst_reducers(reducers)
    return outputs, list(reducers)


def _metric_output_stems(
    metric_key: str,
    *,
    outputs: dict[str, bool],
    reducers: list[str],
) -> list[str]:
    """Return the fixed authoritative PKL stems for one metric request."""
    stems: list[str] = []
    if outputs.get("raw", False):
        stems.append("na-raw")
    if metric_key == "burst":
        if outputs.get("scalar", False):
            stems.extend(
                f"{reducer}-scalar" for reducer in normalize_burst_reducers(reducers)
            )
        return stems
    for reducer in reducers:
        for output_name in ("spectral", "trace", "scalar"):
            if outputs.get(output_name, False):
                stems.append(f"{reducer}-{output_name}")
    return stems


def _remove_stale_xlsx(path: Path) -> None:
    if path.exists():
        path.unlink()


def _should_export_xlsx(derived_type: str) -> bool:
    return derived_type == "scalar"


def _workbook_is_newer_than_table(table: Path) -> bool:
    try:
        return table.with_suffix(".xlsx").stat().st_mtime_ns > table.stat().st_mtime_ns
    except OSError:
        return False


def _attach_policy_attrs(
    frame: pd.DataFrame,
    policy: TransformPolicy,
) -> pd.DataFrame:
    frame.attrs[VALUE_TRANSFORM_POLICY_KEY] = transform_policy_metadata(policy)
    return frame


def _convert_payload_domain(
    payload: pd.DataFrame,
    policy: TransformPolicy,
    *,
    source_domain: TransformDomain,
    target_domain: TransformDomain,
    value_col: str = "Value",
) -> pd.DataFrame:
    """Convert nested Feature values between declared transform domains."""

    if source_domain == target_domain:
        return payload.copy()
    converted = transform_df(
        payload,
        value_col=value_col,
        mode=policy.mode,
        inverse=source_domain == "transformed",
    )
    restored = []
    for orig, cell in zip(
        payload[value_col].tolist(), converted[value_col].tolist()
    ):
        if isinstance(orig, pd.DataFrame) and not isinstance(cell, pd.DataFrame):
            restored.append(
                pd.DataFrame(np.nan, index=orig.index, columns=orig.columns, dtype=float)
            )
        elif isinstance(orig, pd.Series) and not isinstance(cell, pd.Series):
            restored.append(
                pd.Series(np.nan, index=orig.index, name=orig.name, dtype=float)
            )
        else:
            restored.append(cell)
    converted[value_col] = restored
    return converted


def _raw_feature_payload(
    payload: pd.DataFrame,
    policy: TransformPolicy,
) -> pd.DataFrame:
    converted = _convert_payload_domain(
        payload,
        policy,
        source_domain=policy.tensor_storage_domain,
        target_domain=policy.feature_storage_domain,
    )
    return _attach_policy_attrs(converted, policy)


def _reduction_payload(
    payload: pd.DataFrame,
    policy: TransformPolicy,
) -> pd.DataFrame:
    return _convert_payload_domain(
        payload,
        policy,
        source_domain=policy.tensor_storage_domain,
        target_domain=policy.reduction_domain,
    )


def _finalize_reduced_payload(
    derived: pd.DataFrame,
    policy: TransformPolicy,
    *,
    reducer: ReducerKind | str,
    value_col: str = "Value",
) -> pd.DataFrame:
    reducer_kind = (
        reducer
        if isinstance(reducer, ReducerKind)
        else ReducerKind(str(reducer).strip().lower())
    )
    if reducer_kind not in _METRIC_VALUE_REDUCERS:
        return _attach_policy_attrs(derived.copy(), get_transform_policy("none"))
    converted = _convert_payload_domain(
        derived,
        policy,
        source_domain=policy.reduction_domain,
        target_domain=policy.feature_storage_domain,
        value_col=value_col,
    )
    return _attach_policy_attrs(converted, policy)


def _feature_storage_policy(metadata: Any) -> TransformPolicy:
    """Use upstream computation domains with the current Feature storage target."""

    source_policy = transform_policy_from_metadata(metadata)
    default_policy = get_transform_policy(source_policy.mode)
    return replace(
        source_policy,
        feature_storage_domain=default_policy.feature_storage_domain,
    )


def _extract_burst_outputs(
    *,
    payload: pd.DataFrame,
    transform_policy: TransformPolicy,
    metric_out_dir: Path,
    outputs: dict[str, bool],
    reducers: list[str],
    time_axis: dict[str, list[list[float]]],
    axes_signature: dict[str, Any],
    resolver: PathResolver | None,
    trial_slug: str,
    output_paths_by_stem: dict[str, Path] | None = None,
    export_xlsx: bool = True,
) -> _MetricExtractResult:
    """Write Burst raw/scalar PKLs as one accepted metric-level set."""
    runtime_warnings = (
        (LEGACY_BURST_REDUCER_WARNING,)
        if any(str(value).strip().lower() == "occupation" for value in reducers)
        else ()
    )
    unsupported_outputs = [
        output_name
        for output_name in ("spectral", "trace")
        if outputs.get(output_name, False)
    ]
    if unsupported_outputs:
        names = ", ".join(unsupported_outputs)
        return _MetricExtractResult(
            metric_key="burst",
            axes_signature=axes_signature,
            saved=0,
            total_targets=len(unsupported_outputs),
            errors=(f"burst: unsupported output type(s): {names}",),
            xlsx_warnings=(),
            warnings=runtime_warnings,
        )
    try:
        requested_reducers = normalize_burst_reducers(reducers)
    except Exception as exc:  # noqa: BLE001
        return _MetricExtractResult(
            metric_key="burst",
            axes_signature=axes_signature,
            saved=0,
            total_targets=int(outputs.get("raw", False)) + len(reducers),
            errors=(f"burst: {exc}",),
            xlsx_warnings=(),
            warnings=runtime_warnings,
        )
    total_targets = int(outputs.get("raw", False)) + (
        len(requested_reducers) if outputs.get("scalar", False) else 0
    )
    if total_targets == 0:
        return _MetricExtractResult(
            metric_key="burst",
            axes_signature=axes_signature,
            saved=0,
            total_targets=0,
            errors=(),
            xlsx_warnings=(),
            warnings=runtime_warnings,
        )

    try:
        scalar_tables: dict[str, pd.DataFrame] = {}
        if outputs.get("scalar", False):
            if resolver is None or not trial_slug:
                raise ValueError("Burst scalar extraction requires record context.")
            scalar_tables = build_burst_scalar_tables(
                resolver,
                trial_slug=trial_slug,
                aligned_payload=payload,
                phases=time_axis,
                reducers=requested_reducers,
            )
            for table in scalar_tables.values():
                table.attrs["phase_windows"] = {
                    "time_unit": axes_signature.get("time_unit", "percent"),
                    "time_origin": "epoch_start",
                    "times": axes_signature["times"],
                }
        authoritative_outputs: list[tuple[Path, Any]] = []
        if outputs.get("raw", False):
            raw_payload = _raw_feature_payload(payload, transform_policy)
            authoritative_outputs.append(
                (
                    (
                        output_paths_by_stem.get("na-raw")
                        if output_paths_by_stem is not None
                        else metric_out_dir / "na-raw.pkl"
                    ),
                    lambda path, value=raw_payload: save_pkl(value, path),
                )
            )
        for reducer, table in scalar_tables.items():
            stem = f"{reducer}-scalar"
            authoritative_outputs.append(
                (
                    (
                        output_paths_by_stem.get(stem)
                        if output_paths_by_stem is not None
                        else metric_out_dir / f"{stem}.pkl"
                    ),
                    lambda path, value=table: save_pkl(value, path),
                )
            )
        if any(path is None for path, _writer in authoritative_outputs):
            raise ValueError("Missing assigned Burst output path.")
        resolved_outputs = [
            (Path(path), writer) for path, writer in authoritative_outputs
        ]
        if output_paths_by_stem is None:
            write_outputs_atomically(
                resolved_outputs,
                cleanup_stale_residues=True,
            )
        else:
            for path, writer in resolved_outputs:
                writer(path)
    except Exception as exc:  # noqa: BLE001
        return _MetricExtractResult(
            metric_key="burst",
            axes_signature=axes_signature,
            saved=0,
            total_targets=total_targets,
            errors=(f"burst: {exc}",),
            xlsx_warnings=(),
            warnings=runtime_warnings,
        )

    xlsx_warnings: list[str] = []
    if export_xlsx and outputs.get("raw", False):
        _remove_stale_xlsx(metric_out_dir / "na-raw.xlsx")
    for reducer, table in scalar_tables.items() if export_xlsx else ():
        xlsx_path = metric_out_dir / f"{reducer}-scalar.xlsx"
        from . import service as svc

        xlsx_ok, xlsx_message = svc._save_table_xlsx(table, xlsx_path)
        if not xlsx_ok:
            xlsx_warnings.append(f"burst/{reducer}-scalar: {xlsx_message}")
    return _MetricExtractResult(
        metric_key="burst",
        axes_signature=axes_signature,
        saved=total_targets,
        total_targets=total_targets,
        errors=(),
        xlsx_warnings=tuple(xlsx_warnings),
        warnings=runtime_warnings,
    )


def _extract_metric_outputs(
    *,
    metric_key: str,
    src_path: Path,
    deriv_root: Path,
    derive_param_cfg: dict[str, Any],
    reducer_cfg: dict[str, Any],
    reducer_rule_by_method: dict[str, Any],
    collapse_base_cfg: dict[str, Any],
    alignment_method: str,
    axis_node: dict[str, Any] | None,
    override_outputs: dict[str, bool] | None,
    reducer_override: str,
    resolver: PathResolver | None = None,
    trial_slug: str = "",
    output_paths_by_stem: dict[str, Path] | None = None,
    export_xlsx: bool = True,
    only_stems: set[str] | None = None,
) -> _MetricExtractResult:
    """Build every enabled output for one metric under its own subtree."""
    from . import service as svc

    try:
        payload = load_pkl(src_path)
        if not isinstance(payload, pd.DataFrame):
            raise ValueError("raw table payload must be a pandas.DataFrame")
    except Exception as exc:  # noqa: BLE001
        return _MetricExtractResult(
            metric_key=metric_key,
            axes_signature=None,
            saved=0,
            total_targets=0,
            errors=(f"{metric_key}: load failed ({exc})",),
            xlsx_warnings=(),
        )
    support = aligned_phase_support(payload, alignment_method)
    duration = support[1] - support[0] if support is not None else None
    if support is not None and support[0] < 0:
        payload = elapsed_feature_frame(payload, support[0], duration)
    transform_policy = _feature_storage_policy(payload.attrs)
    reduction_payload = _reduction_payload(payload, transform_policy)

    try:
        outputs, reducers = _resolve_metric_request(
            metric_key=metric_key,
            derive_param_cfg=derive_param_cfg,
            reducer_cfg=reducer_cfg,
            reducer_rule_by_method=reducer_rule_by_method,
            alignment_method=alignment_method,
            override_outputs=override_outputs,
            reducer_override=reducer_override,
        )
        if only_stems is not None:
            kinds = {s.rsplit("-", 1)[1] for s in only_stems}
            outputs = {k: active and k in kinds for k, active in outputs.items()}
            if metric_key == "burst":
                reducers = [
                    r
                    for r in normalize_burst_reducers(reducers)
                    if f"{r}-scalar" in only_stems
                ]
    except Exception as exc:  # noqa: BLE001
        return _MetricExtractResult(
            metric_key=metric_key,
            axes_signature=None,
            saved=0,
            total_targets=0,
            errors=(f"{metric_key}: {exc}",),
            xlsx_warnings=(),
        )

    axis_payload = axis_node if isinstance(axis_node, dict) else {}
    bands_rows = svc._normalize_axis_rows(
        axis_payload.get("bands"),
        allow_duplicate_names=False,
    )
    times_rows = svc._normalize_axis_rows(
        axis_payload.get("times"),
        allow_duplicate_names=True,
    )
    axes_signature = {
        **(
            {"time_unit": axis_payload["time_unit"]}
            if "time_unit" in axis_payload
            else {}
        ),
        "bands": (
            []
            if svc._metric_uses_auto_bands(metric_key)
            else [dict(item) for item in bands_rows]
        ),
        "times": [dict(item) for item in times_rows],
    }
    if svc._metric_uses_auto_bands(metric_key):
        freqs_axis = svc._bands_from_raw_value_index(payload)
    else:
        freqs_axis = svc._rows_to_interval_mapping(bands_rows)
    unit = axis_payload.get("time_unit")
    phase_windows = effective_phase_windows(
        axes_signature, metric_key, collapse_base_cfg.get("time_interval_mode"), support
    )
    calc_rows = phase_windows["times"]
    if unit is not None and times_rows:
        calc_rows = convert_phase_rows(times_rows, unit, "percent", duration)
        collapse_base_cfg = {**collapse_base_cfg, "time_interval_mode": "percent"}
    time_axis = svc._rows_to_interval_mapping(calc_rows)

    metric_out_dir = deriv_root / metric_key
    metric_out_dir.mkdir(parents=True, exist_ok=True)

    if metric_key == "burst":
        return _extract_burst_outputs(
            payload=payload,
            transform_policy=transform_policy,
            metric_out_dir=metric_out_dir,
            outputs=outputs,
            reducers=reducers,
            time_axis=time_axis,
            axes_signature=axes_signature,
            resolver=resolver,
            trial_slug=trial_slug,
            output_paths_by_stem=output_paths_by_stem,
            export_xlsx=export_xlsx,
        )

    saved = 0
    total_targets = 0
    errors: list[str] = []
    xlsx_warnings: list[str] = []

    piecewise_mean_outputs: dict[str, pd.DataFrame] = {}
    piecewise_mean_error: Exception | None = None
    uses_piecewise_native_mean = (
        alignment_method in {"pad_warper", "concat_warper"}
        and "mean" in reducers
        and any(outputs.get(name, False) for name in ("spectral", "scalar"))
        and (only_stems is None or bool({"mean-scalar", "mean-spectral"} & only_stems))
    )
    out_cols = collapse_base_cfg.get("out_cols", GridResultColumns())
    if uses_piecewise_native_mean:
        try:
            if resolver is None or not trial_slug:
                raise ValueError("Clip/Stitch mean extraction requires record context.")
            if not time_axis:
                raise ValueError("times axis is required for piecewise mean outputs.")
            if not isinstance(out_cols, GridResultColumns):
                raise ValueError("Feature output-column configuration is invalid.")
            piecewise_mean_outputs = build_piecewise_mean_outputs(
                resolver,
                trial_slug=trial_slug,
                metric_key=metric_key,
                aligned_payload=payload,
                phases=time_axis,
                bands=freqs_axis,
                transform_policy=transform_policy,
                include_spectral=bool(outputs.get("spectral", False))
                and (only_stems is None or "mean-spectral" in only_stems),
                include_scalar=bool(outputs.get("scalar", False))
                and bool(freqs_axis)
                and (only_stems is None or "mean-scalar" in only_stems),
                time_interval_mode=str(
                    collapse_base_cfg.get("time_interval_mode", "percent")
                ),
                freq_interval_mode=str(
                    collapse_base_cfg.get("freq_interval_mode", "absolute")
                ),
                inclusive=bool(collapse_base_cfg.get("inclusive", True)),
                keep_full_dim_cols=bool(
                    collapse_base_cfg.get("keep_full_dim_cols", False)
                ),
                out_cols=out_cols,
            )
        except Exception as exc:  # noqa: BLE001
            piecewise_mean_error = exc

    if (
        (outputs.get("spectral") or outputs.get("scalar"))
        and collapse_base_cfg.get("time_interval_mode") == "percent"
        and any(
            reducer != "mean" or not uses_piecewise_native_mean for reducer in reducers
        )
    ):
        if support is not None:
            time_axis = elapsed_intervals(time_axis, duration, payload)
            collapse_base_cfg = {**collapse_base_cfg, "time_interval_mode": "absolute"}

    if outputs.get("raw", False):
        total_targets += 1
        out_pkl = (
            output_paths_by_stem.get("na-raw")
            if output_paths_by_stem is not None
            else metric_out_dir / "na-raw.pkl"
        )
        out_xlsx = metric_out_dir / "na-raw.xlsx"
        try:
            if out_pkl is None:
                raise ValueError("Missing assigned output path: na-raw")
            if export_xlsx:
                _remove_stale_xlsx(out_xlsx)
            save_pkl(_raw_feature_payload(payload, transform_policy), out_pkl)
            saved += 1
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{metric_key}/na-raw: {exc}")

    for reducer in reducers:
        for enabled_output in ("spectral", "trace", "scalar"):
            if not outputs.get(enabled_output, False):
                continue
            stem = f"{reducer}-{enabled_output}"
            if only_stems is not None and stem not in only_stems:
                continue
            total_targets += 1
            out_pkl = (
                output_paths_by_stem.get(stem)
                if output_paths_by_stem is not None
                else metric_out_dir / f"{stem}.pkl"
            )
            out_xlsx = metric_out_dir / f"{stem}.xlsx"
            try:
                if out_pkl is None:
                    raise ValueError(f"Missing assigned output path: {stem}")
                if export_xlsx and not _should_export_xlsx(enabled_output):
                    _remove_stale_xlsx(out_xlsx)
                if enabled_output in {"trace", "scalar"} and not freqs_axis:
                    raise ValueError(f"bands axis is required for {enabled_output}.")
                if (
                    uses_piecewise_native_mean
                    and reducer == "mean"
                    and enabled_output in {"spectral", "scalar"}
                ):
                    if piecewise_mean_error is not None:
                        raise piecewise_mean_error
                    derived = piecewise_mean_outputs[enabled_output]
                elif enabled_output == "spectral":
                    if not time_axis:
                        raise ValueError("times axis is required for spectral.")
                    derived = split_nested_values(
                        reduction_payload,
                        bands=None,
                        times=time_axis,
                        axis="time",
                        reducer=reducer,
                        **collapse_base_cfg,
                    )
                elif enabled_output == "trace":
                    derived = split_nested_values(
                        reduction_payload,
                        bands=freqs_axis,
                        times=None,
                        axis="freq",
                        reducer=reducer,
                        **collapse_base_cfg,
                    )
                else:
                    if not time_axis:
                        raise ValueError("times axis is required for scalar.")
                    derived = grid_nested_values(
                        reduction_payload,
                        bands=freqs_axis,
                        times=time_axis,
                        reducer=reducer,
                        **collapse_base_cfg,
                    )

                derived = _finalize_reduced_payload(
                    derived,
                    transform_policy,
                    reducer=reducer,
                    value_col=out_cols.value,
                )
                if enabled_output in {"spectral", "scalar"}:
                    derived.attrs["phase_windows"] = phase_windows
                save_pkl(derived, out_pkl)
                if export_xlsx and _should_export_xlsx(enabled_output):
                    xlsx_ok, xlsx_message = svc._save_table_xlsx(derived, out_xlsx)
                    if not xlsx_ok:
                        xlsx_warnings.append(f"{metric_key}/{stem}: {xlsx_message}")
                saved += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{metric_key}/{stem}: {exc}")

    return _MetricExtractResult(
        metric_key=metric_key,
        axes_signature=axes_signature,
        saved=saved,
        total_targets=total_targets,
        errors=tuple(errors),
        xlsx_warnings=tuple(xlsx_warnings),
    )


def run_extract_features(
    context: RecordContext,
    *,
    paradigm_slug: str,
    config_store: AppConfigStore | None = None,
    axes_by_metric: dict[str, dict[str, Any]] | None = None,
    enabled_outputs_by_metric: dict[str, dict[str, bool]] | None = None,
    reducer_by_metric: dict[str, str] | None = None,
    selected_metrics: list[str] | tuple[str, ...] | None = None,
    execution: dict[str, Any] | None = None,
    reuse_from: PathResolver | None = None,
) -> tuple[bool, str]:
    """Run Extract-Features over alignment raw-table inputs for one selected trial."""
    from . import service as svc

    resolver = PathResolver(context)
    resolver.ensure_record_roots()
    slug = svc._normalize_slug(paradigm_slug)
    if not slug:
        return False, "Select one trial first."

    alignment_rerun_message = alignment_generation_rerun_message(
        resolver,
        trial_slug=slug,
        stage="finish",
    )
    if alignment_rerun_message is not None:
        return False, alignment_rerun_message

    raw_tables = svc._iter_alignment_raw_tables(resolver, trial_slug=slug)
    if not raw_tables:
        return False, "The selected trial must have a current Align Finish."
    if selected_metrics is not None:
        requested_metrics = {
            str(metric).strip() for metric in selected_metrics if str(metric).strip()
        }
        raw_tables = [item for item in raw_tables if item[0] in requested_metrics]
        if not raw_tables:
            return False, "No alignment raw-table inputs found for selected trial."

    if execution is None:
        derive_param_cfg = svc._load_derive_param_cfg(config_store)
        reducer_cfg = svc._load_reducer_cfg(config_store)
        reducer_rule_by_method = svc._load_reducer_rule_by_method(config_store)
        collapse_base_cfg = svc._load_collapse_base_cfg(config_store)
    else:
        from .execution import (
            execution_configs,
            normalized_execution_metadata,
            value_definition,
        )

        try:
            execution = normalized_execution_metadata(execution)
            derive_param_cfg, reducer_cfg, collapse_base_cfg = execution_configs(
                execution, [metric for metric, _ in raw_tables]
            )
            for metric, _ in raw_tables:
                spec = execution["metrics"][metric]
                actual = value_definition(
                    context, slug, metric, spec["outputs"], spec["reducers"]
                )
                # A plan may select fewer outputs from an exported definition.
                if spec["value_policy"] != actual["value_policy"] or any(
                    key not in spec[field] or spec[field][key] != value
                    for field in ("units", "output_domains")
                    for key, value in actual[field].items()
                ):
                    raise ValueError(
                        f"The numerical domain or units of {metric} differ from the exported definition."
                    )
        except ValueError as exc:
            return False, str(exc)
        reducer_rule_by_method = {}
    alignment_method = svc._extract_alignment_method_from_log(resolver, trial_slug=slug)
    metric_axes = axes_by_metric if isinstance(axes_by_metric, dict) else {}
    metric_outputs = (
        enabled_outputs_by_metric if isinstance(enabled_outputs_by_metric, dict) else {}
    )
    metric_reducers = reducer_by_metric if isinstance(reducer_by_metric, dict) else {}
    axes_signature_by_metric: dict[str, dict[str, Any]] = {}

    deriv_root = svc.features_derivatives_root(resolver, trial_slug=slug, create=True)
    log_path = svc.features_derivatives_log_path(resolver, trial_slug=slug)
    prior_log_path = (
        svc.features_derivatives_log_path(reuse_from, trial_slug=slug)
        if reuse_from
        else log_path
    )
    saved = 0
    total_targets = 0
    errors: list[str] = []
    warnings: list[str] = []
    xlsx_warnings: list[str] = []
    metric_results_by_key: dict[str, _MetricExtractResult] = {}
    metric_items = list(raw_tables)
    final_paths_by_metric: dict[str, dict[str, Path]] = {}
    outputs_by_metric: dict[str, list[str]] = {}
    preserve_prior_log = False
    try:
        for metric_key, _src_path in metric_items:
            reducer_override = str(metric_reducers.get(metric_key, "")).strip().lower()
            outputs, reducers = _resolve_metric_request(
                metric_key=metric_key,
                derive_param_cfg=derive_param_cfg,
                reducer_cfg=reducer_cfg,
                reducer_rule_by_method=reducer_rule_by_method,
                alignment_method=alignment_method,
                override_outputs=metric_outputs.get(metric_key),
                reducer_override=reducer_override,
            )
            stems = _metric_output_stems(
                metric_key,
                outputs=outputs,
                reducers=reducers,
            )
            final_paths_by_metric[metric_key] = {
                stem: deriv_root / metric_key / f"{stem}.pkl" for stem in stems
            }
            outputs_by_metric[metric_key] = [
                path.relative_to(deriv_root).as_posix()
                for path in final_paths_by_metric[metric_key].values()
            ]
            total_targets += len(stems)
        if total_targets == 0:
            raise ValueError("no enabled derivation targets")

        input_generations = feature_generation.capture_feature_input_generations(
            resolver,
            trial_slug=slug,
            alignment_method=alignment_method,
            outputs_by_metric=outputs_by_metric,
        )
        if input_generations is None:
            raise RuntimeError(
                "Accepted Alignment or Tensor inputs are no longer current."
            )
        try:
            prior_log_payload = read_run_log(prior_log_path)
        except Exception:
            prior_log_payload = None
        prior_log_is_accepted = (
            reuse_from is None
            and isinstance(prior_log_payload, dict)
            and prior_log_payload.get("completed") is True
        )
        planned_axes = {
            metric: _normalize_axes_node(metric, metric_axes.get(metric, {}))
            for metric, _ in metric_items
        }
        if any(value is None for value in planned_axes.values()):
            raise ValueError("Invalid Features axes or phase unit for this trial.")
        settings = collapse_settings(collapse_base_cfg)
        previous_axes = (
            (prior_log_payload or {}).get("params", {}).get("axes_by_metric", {})
        )
        duration = None
        if any(
            node.get("times") and node.get("time_unit") == "s"
            for metric, axes in planned_axes.items()
            for node in (axes, previous_axes.get(metric, {}))
        ):
            duration = trial_seconds_duration(resolver, slug)
        for metric, _ in metric_items:
            request = metric_axes.get(metric, {})
            if "time_unit" in request and request.get("times"):
                validate_phase_bounds(
                    request.get("times", []), request["time_unit"], duration
                )
        keep, relabel = reusable_axis_outputs(
            prior_log_payload,
            slug=slug,
            alignment_method=alignment_method,
            paths_by_metric=final_paths_by_metric,
            axes=planned_axes,
            settings=settings,
            input_generations=input_generations,
            duration=duration,
            source_root=prior_log_path.parent if reuse_from else None,
        )
        all_paths = {
            p for paths in final_paths_by_metric.values() for p in paths.values()
        }
        absolute_axes = {
            metric: resolve_stored_phase_axes(resolver, slug, metric, axes, "absolute")
            for metric, axes in planned_axes.items()
            if settings.get("time_interval_mode") == "absolute"
            and metric != "burst"
            and "time_unit" not in axes
            and any(
                stem.endswith(("-scalar", "-spectral"))
                for stem in final_paths_by_metric[metric]
            )
        }
        if (
            absolute_axes
            and (prior_log_payload or {}).get("params", {}).get("phase_window_metadata")
            != "effective"
        ):
            for path in tuple(keep):
                axes = absolute_axes.get(path.parent.name, {})
                if axes.get("time_unit") != "s" or not path.stem.endswith(
                    ("-spectral", "-scalar")
                ):
                    continue
                table = load_pkl(prior_log_path.parent / path.relative_to(deriv_root))
                if table.attrs.get("phase_windows") != effective_phase_windows(
                    axes, path.parent.name, "absolute", None
                ):
                    keep.remove(path)
                    relabel.add(path)
        compute_paths = all_paths - keep - relabel
        prior_export_warnings = (
            (prior_log_payload or {}).get("params", {}).get("xlsx_warnings", [])
        )
        failed_exports = {
            warning.partition(":")[0] for warning in prior_export_warnings
        }
        same_workbook_axes = {}
        if reuse_from is not None and keep:
            from .indicator import _read_payload

            destination = _read_payload(log_path) or {}
            source_generation = accepted_result_generation_id(prior_log_payload)
            if (
                source_generation
                and accepted_result_generation_id(destination) == source_generation
            ):
                dest_params = destination["params"]
                same_workbook_axes = dest_params.get("axes_by_metric", {})
                failed_exports.update(
                    w.partition(":")[0] for w in dest_params.get("xlsx_warnings", [])
                )
        workbook_exports = {
            f"{metric}/{stem}"
            for metric, paths in final_paths_by_metric.items()
            for stem, path in paths.items()
            if stem.endswith("-scalar")
            and (
                path not in keep
                or (
                    reuse_from is not None
                    and (
                        metric not in same_workbook_axes
                        or same_workbook_axes[metric] != previous_axes.get(metric)
                    )
                )
                or f"{metric}/{stem}" in failed_exports
                or not _workbook_is_newer_than_table(path)
            )
        }
        # Missing workbooks already request an export on the next Extract.
        # Mark existing targets before replacing them so an interruption is visible.
        pending_exports = [
            name
            for name in sorted(workbook_exports)
            if name in failed_exports or (deriv_root / f"{name}.xlsx").is_file()
        ]
        compute_items = [
            (metric, src)
            for metric, src in metric_items
            if any(
                path in compute_paths for path in final_paths_by_metric[metric].values()
            )
        ]
        axes_signature_by_metric.update(planned_axes)
        saved = len(keep) + len(relabel)
        with AtomicOutputSet(
            [*sorted(all_paths if reuse_from else all_paths - keep), log_path],
            cleanup_stale_residues=True,
        ) as output_set:
            staged_paths_by_metric = {
                metric_key: {
                    stem: output_set.staged_path(path)
                    for stem, path in paths_by_stem.items()
                    if path in compute_paths
                }
                for metric_key, paths_by_stem in final_paths_by_metric.items()
            }

            if reuse_from:
                for path in keep:
                    shutil.copy2(
                        prior_log_path.parent / path.relative_to(deriv_root),
                        output_set.staged_path(path),
                    )
            relabeled_axes = {
                key: absolute_axes.get(key, planned_axes[key])
                for key in {path.parent.name for path in relabel}
            }
            for path in sorted(relabel):
                axes = relabeled_axes[path.parent.name]
                table = load_pkl(prior_log_path.parent / path.relative_to(deriv_root))
                table.attrs["phase_windows"] = {
                    "time_unit": axes.get("time_unit", "percent"),
                    "time_origin": "epoch_start",
                    "times": axes["times"],
                }
                save_pkl(table, output_set.staged_path(path))

            if len(compute_items) >= 2:
                with ProcessPoolExecutor(
                    max_workers=len(compute_items),
                    mp_context=multiprocessing.get_context("spawn"),
                ) as executor:
                    future_to_metric = {
                        executor.submit(
                            _extract_metric_outputs,
                            metric_key=metric_key,
                            src_path=src_path,
                            deriv_root=deriv_root,
                            derive_param_cfg=derive_param_cfg,
                            reducer_cfg=reducer_cfg,
                            reducer_rule_by_method=reducer_rule_by_method,
                            collapse_base_cfg=collapse_base_cfg,
                            alignment_method=alignment_method,
                            axis_node=metric_axes.get(metric_key),
                            override_outputs=metric_outputs.get(metric_key),
                            reducer_override=str(metric_reducers.get(metric_key, ""))
                            .strip()
                            .lower(),
                            resolver=resolver,
                            trial_slug=slug,
                            output_paths_by_stem=staged_paths_by_metric[metric_key],
                            export_xlsx=False,
                            only_stems=(
                                set(staged_paths_by_metric[metric_key])
                                if keep or relabel
                                else None
                            ),
                        ): metric_key
                        for metric_key, src_path in compute_items
                    }
                    for future in as_completed(future_to_metric):
                        metric_key = future_to_metric[future]
                        try:
                            metric_results_by_key[metric_key] = future.result()
                        except Exception as exc:  # noqa: BLE001
                            metric_results_by_key[metric_key] = _MetricExtractResult(
                                metric_key=metric_key,
                                axes_signature=None,
                                saved=0,
                                total_targets=len(final_paths_by_metric[metric_key]),
                                errors=(f"{metric_key}: worker failed ({exc})",),
                                xlsx_warnings=(),
                            )
            else:
                for metric_key, src_path in compute_items:
                    metric_results_by_key[metric_key] = _extract_metric_outputs(
                        metric_key=metric_key,
                        src_path=src_path,
                        deriv_root=deriv_root,
                        derive_param_cfg=derive_param_cfg,
                        reducer_cfg=reducer_cfg,
                        reducer_rule_by_method=reducer_rule_by_method,
                        collapse_base_cfg=collapse_base_cfg,
                        alignment_method=alignment_method,
                        axis_node=metric_axes.get(metric_key),
                        override_outputs=metric_outputs.get(metric_key),
                        reducer_override=str(metric_reducers.get(metric_key, ""))
                        .strip()
                        .lower(),
                        resolver=resolver,
                        trial_slug=slug,
                        output_paths_by_stem=staged_paths_by_metric[metric_key],
                        export_xlsx=False,
                        only_stems=(
                            set(staged_paths_by_metric[metric_key])
                            if keep or relabel
                            else None
                        ),
                    )

            for metric_key, _src_path in compute_items:
                result = metric_results_by_key[metric_key]
                if result.axes_signature is not None:
                    axes_signature_by_metric[metric_key] = result.axes_signature
                saved += result.saved
                errors.extend(result.errors)
                warnings.extend(result.warnings)
                xlsx_warnings.extend(result.xlsx_warnings)

            if saved != total_targets or errors:
                raise RuntimeError(
                    f"{len(errors)} target error(s); generated {saved} of "
                    f"{total_targets} required output(s)"
                )
            params_payload = {
                "trial_slug": slug,
                "alignment_method": alignment_method,
                "metrics": [metric for metric, _ in raw_tables],
                "outputs_by_metric": outputs_by_metric,
                "output_work": {
                    status: sorted(path.relative_to(deriv_root).as_posix() for path in paths)
                    for status, paths in (
                        ("computed", compute_paths),
                        ("retained", keep),
                        ("relabeled", relabel),
                    )
                },
                "target_outputs": total_targets,
                "saved_outputs": saved,
                "errors": [],
                "warnings": warnings,
                "xlsx_warnings": [
                    f"{name}: Workbook export pending." for name in pending_exports
                ],
                "axes_by_metric": axes_signature_by_metric,
                "collapse_settings": settings,
                NUMERIC_MEAN_SEMANTICS_KEY: NUMERIC_MEAN_SEMANTICS,
            }
            if absolute_axes:
                params_payload["phase_window_metadata"] = "effective"
            if any(metric == "burst" for metric, _path in raw_tables):
                params_payload[BURST_SAMPLE_SUPPORT_KEY] = BURST_SAMPLE_SUPPORT
                if any(
                    feature_generation.counts_burst_pieces(alignment_method, stem)
                    for stem in final_paths_by_metric["burst"]
                ):
                    params_payload[feature_generation.BURST_EVENTS_PER_PIECE] = True
            if alignment_method in {"pad_warper", "concat_warper"} and any(
                metric != "burst"
                and any(
                    Path(relative_path).name in {"mean-spectral.pkl", "mean-scalar.pkl"}
                    for relative_path in outputs_by_metric.get(metric, [])
                )
                for metric, _path in raw_tables
            ):
                params_payload[CLIP_STITCH_MEAN_SUPPORT_KEY] = CLIP_STITCH_MEAN_SUPPORT
            params_payload = params_with_generation_lineage(
                params_payload,
                result_generation_id=(
                    prior_log_payload["params"]["result_generation_id"]
                    if not compute_paths
                    and (
                        reuse_from is not None
                        or planned_axes != previous_axes
                        or bool(relabel)
                    )
                    and (
                        {
                            k: {p.replace("\\", "/") for p in paths}
                            for k, paths in prior_log_payload["params"]["outputs_by_metric"].items()
                        }
                        == {k: set(paths) for k, paths in outputs_by_metric.items()}
                    )
                    else new_result_generation_id()
                ),
                input_generations=input_generations,
            )
            success_record = RunLogRecord(
                step="run_extract_features",
                completed=True,
                params=params_payload,
                input_path=str(resolver.alignment_root / slug),
                output_path=str(deriv_root),
                message="Extract Features completed.",
            )
            write_run_log(output_set.staged_path(log_path), success_record)
            if not feature_generation.feature_input_generations_match(
                resolver,
                trial_slug=slug,
                alignment_method=alignment_method,
                outputs_by_metric=outputs_by_metric,
                input_generations=input_generations,
            ):
                preserve_prior_log = prior_log_is_accepted
                raise _FeatureInputGenerationChanged(
                    "Accepted input generation changed while Extract Features "
                    "was running."
                )
            if keep or relabel:
                latest = read_run_log(prior_log_path) or {}
                before = prior_log_payload["params"]
                after = latest.get("params", {})
                if not latest.get("completed") or any(
                    before.get(k) != after.get(k)
                    for k in ("result_generation_id", "axes_by_metric")
                ):
                    preserve_prior_log = prior_log_is_accepted
                    raise _FeatureInputGenerationChanged(
                        "Accepted Features changed while updating phase windows."
                    )
            output_set.commit()
    except Exception as exc:  # noqa: BLE001
        failure_errors = errors or [str(exc)]
        if not preserve_prior_log:
            write_run_log(
                log_path,
                RunLogRecord(
                    step="run_extract_features",
                    completed=False,
                    params={
                        "trial_slug": slug,
                        "alignment_method": alignment_method,
                        "metrics": [metric for metric, _ in raw_tables],
                        "target_outputs": total_targets,
                        "saved_outputs": saved,
                        "errors": failure_errors,
                        "warnings": warnings,
                        "xlsx_warnings": xlsx_warnings,
                        "axes_by_metric": axes_signature_by_metric,
                    },
                    input_path=str(resolver.alignment_root / slug),
                    output_path=str(deriv_root),
                    message=f"Extract Features failed: {exc}",
                ),
            )
        if total_targets == 0:
            return False, "Extract Features failed: no enabled derivation targets."
        message = f"Extract Features failed. Saved 0, errors={len(failure_errors)}."
        if warnings:
            message += f" {len(warnings)} warning(s); see run log."
        return False, message

    for metric_key, paths_by_stem in final_paths_by_metric.items():
        for stem, path in paths_by_stem.items():
            derived_type = stem.rsplit("-", 1)[-1].strip().lower()
            xlsx_path = path.with_suffix(".xlsx")
            if derived_type != "scalar":
                try:
                    _remove_stale_xlsx(xlsx_path)
                except Exception as exc:  # noqa: BLE001
                    xlsx_warnings.append(
                        f"{metric_key}/{stem}: stale XLSX cleanup failed ({exc})"
                    )
                continue
            if f"{metric_key}/{stem}" not in workbook_exports:
                continue
            try:
                payload = load_pkl(path)
                if not isinstance(payload, pd.DataFrame):
                    raise ValueError("Accepted Feature PKL is not a DataFrame.")
                xlsx_ok, xlsx_message = svc._save_table_xlsx(
                    payload,
                    xlsx_path,
                )
                if xlsx_ok:
                    continue
                raise RuntimeError(xlsx_message)
            except Exception as exc:  # noqa: BLE001
                xlsx_warnings.append(f"{metric_key}/{stem}: {exc}")
        complete_burst_scalar_stems = {
            "mean-scalar",
            "rate-scalar",
            "duration-scalar",
            "occupancy-scalar",
        }
        if metric_key == "burst" and complete_burst_scalar_stems.issubset(
            paths_by_stem
        ):
            try:
                cleanup_legacy_occupation_outputs(deriv_root / metric_key)
            except Exception as exc:  # noqa: BLE001
                xlsx_warnings.append(f"burst: legacy occupation cleanup failed ({exc})")

    if pending_exports or xlsx_warnings:
        params_payload["xlsx_warnings"] = xlsx_warnings
        try:
            current = (read_run_log(log_path) or {}).get("params", {})
            if all(
                current.get(key) == params_payload[key]
                for key in ("result_generation_id", "axes_by_metric")
            ):
                write_run_log(log_path, success_record)
        except Exception as exc:  # noqa: BLE001
            xlsx_warnings.append(f"Feature warning-log update failed ({exc})")
    message = f"Extract Features completed. Saved {saved} table(s)."
    if warnings:
        message += f" {len(warnings)} warning(s); see run log."
    if xlsx_warnings:
        message += f" XLSX export failed for {len(xlsx_warnings)} table(s)."
    return True, message
