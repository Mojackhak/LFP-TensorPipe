"""Cancellation helpers for Build Tensor child-process runs."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml

from lfptensorpipe.app.path_resolver import PathResolver, RecordContext
from lfptensorpipe.app.preproc_service import preproc_step_raw_path
from lfptensorpipe.app.runlog_store import read_run_log
from lfptensorpipe.app.shared.generation_lineage import accepted_result_generation_id
from lfptensorpipe.app.shared.downstream_invalidation import (
    invalidate_after_tensor_result_change,
)

from .coercion import _sanitize_metric_params_for_logs
from .cpu_budget import DEFAULT_TENSOR_CPU_PERCENT, normalize_tensor_cpu_percent
from .logging import write_metric_log, write_stage_log
from .paths import (
    tensor_metric_config_path,
    tensor_metric_log_path,
    tensor_metric_tensor_path,
    tensor_output_metric_keys,
    tensor_stage_log_path,
)

CANCELLED_RUN_STATUS = "cancelled"
BUILD_TENSOR_CANCELLED_MESSAGE = "Build Tensor cancelled by user."
TENSOR_CANCEL_REQUEST_PATH_ENV = "LFPTENSORPIPE_TENSOR_CANCEL_REQUEST_PATH"
TENSOR_RUN_TERMINATE_TIMEOUT_S = 5.0

logger = logging.getLogger(__name__)


class BuildTensorCancellationRequested(RuntimeError):
    """Raised at task boundaries after the GUI requests cancellation."""


def tensor_cancellation_requested() -> bool:
    """Return whether the current Build Tensor run has a cancellation token."""
    raw_path = os.environ.get(TENSOR_CANCEL_REQUEST_PATH_ENV, "").strip()
    return bool(raw_path) and Path(raw_path).exists()


def raise_if_tensor_cancellation_requested() -> None:
    """Stop scheduling at the next task boundary after cancellation."""
    if tensor_cancellation_requested():
        raise BuildTensorCancellationRequested(BUILD_TENSOR_CANCELLED_MESSAGE)


def _log_run_id(payload: dict[str, Any] | None) -> str:
    if not isinstance(payload, dict):
        return ""
    params = payload.get("params")
    if not isinstance(params, dict):
        return ""
    return str(params.get("run_id", "")).strip()


def _finished_status(payload: dict[str, Any] | None) -> str:
    if not isinstance(payload, dict):
        return ""
    params = payload.get("params")
    run_status = ""
    if isinstance(params, dict):
        run_status = str(params.get("run_status", "")).strip()
    if run_status:
        return run_status
    return "success" if bool(payload.get("completed")) else "failed_runtime"


def backfill_cancelled_build_tensor_run(
    context: RecordContext,
    *,
    selected_metrics: list[str],
    metric_params_map: dict[str, dict[str, Any]],
    mask_edge_effects: bool,
    run_id: str,
    cpu_percent: float = DEFAULT_TENSOR_CPU_PERCENT,
    message: str = BUILD_TENSOR_CANCELLED_MESSAGE,
) -> dict[str, str]:
    """Mark unfinished selected metrics as cancelled after child-process exit."""

    resolver = PathResolver(context)
    resolver.ensure_record_roots(include_tensor=True)
    metric_statuses: dict[str, str] = {}
    sanitized_metric_params_map = {
        key: _sanitize_metric_params_for_logs(value)
        for key, value in metric_params_map.items()
    }
    cancelled_metrics: list[str] = []

    for metric_key in selected_metrics:
        payload = read_run_log(tensor_metric_log_path(resolver, metric_key))
        if _log_run_id(payload) == run_id:
            metric_statuses[metric_key] = _finished_status(payload)
            continue
        if metric_key == "trgc" and (generation := accepted_result_generation_id(payload)):
            config_path = tensor_metric_config_path(resolver, metric_key, create=False)
            if config_path.is_file():
                try:
                    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
                except (OSError, UnicodeError, yaml.YAMLError):
                    config = None
                if isinstance(config, dict) and config.get("reuse_receipt") == {
                    "run_id": run_id, "result_generation_id": generation
                }:
                    metric_statuses[metric_key] = "reused"
                    continue
        params = dict(sanitized_metric_params_map.get(metric_key, {}))
        params["run_id"] = run_id
        params["run_status"] = CANCELLED_RUN_STATUS
        params["cancelled"] = True
        write_metric_log(
            resolver,
            metric_key,
            completed=False,
            params=params,
            input_path=str(preproc_step_raw_path(resolver, "finish")),
            output_path=str(tensor_metric_tensor_path(resolver, metric_key)),
            message=message,
        )
        metric_statuses[metric_key] = CANCELLED_RUN_STATUS
        cancelled_metrics.append(metric_key)

    if not cancelled_metrics and CANCELLED_RUN_STATUS in metric_statuses.values():
        try:
            previous = read_run_log(tensor_stage_log_path(resolver))
        except (OSError, ValueError):
            previous = None
        if (
            _log_run_id(previous) == run_id
            and previous["params"].get("metric_statuses") == metric_statuses
        ):
            return metric_statuses
    if CANCELLED_RUN_STATUS in metric_statuses.values():
        stage_params = {
            "run_id": run_id,
            "selected_metrics": list(selected_metrics),
            "mask_edge_effects": bool(mask_edge_effects),
            "metric_params_map": sanitized_metric_params_map,
            "metric_statuses": metric_statuses,
            "run_status": CANCELLED_RUN_STATUS,
            "cancelled": True,
            "cpu_percent": normalize_tensor_cpu_percent(cpu_percent),
        }
        stage_input_path = str(preproc_step_raw_path(resolver, "finish"))
        stage_output_path = str(resolver.tensor_root)
        try:
            write_stage_log(
                resolver,
                completed=False,
                params=stage_params,
                input_path=stage_input_path,
                output_path=stage_output_path,
                message=message,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Build Tensor cancellation stage summary warning: %s",
                exc,
            )
    changed_metric_keys = tensor_output_metric_keys(
        [
            metric_key
            for metric_key, status in metric_statuses.items()
            if status == "success"
        ]
    )
    if changed_metric_keys:
        invalidate_after_tensor_result_change(
            context,
            metric_keys=changed_metric_keys,
        )
    return metric_statuses


__all__ = [
    "BUILD_TENSOR_CANCELLED_MESSAGE",
    "BuildTensorCancellationRequested",
    "CANCELLED_RUN_STATUS",
    "TENSOR_CANCEL_REQUEST_PATH_ENV",
    "backfill_cancelled_build_tensor_run",
    "raise_if_tensor_cancellation_requested",
    "tensor_cancellation_requested",
]
