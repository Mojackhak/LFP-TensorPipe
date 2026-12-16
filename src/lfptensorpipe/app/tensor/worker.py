"""Child-process entrypoint for Build Tensor runs."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any
from uuid import uuid4

from lfptensorpipe.app.path_resolver import PathResolver, RecordContext
from lfptensorpipe.lfp.accelerator import (
    APPLE_SILICON,
    GPU_ENV,
    gpu_requested,
    native_cpu,
)
from lfptensorpipe.desktop_runtime import (
    TENSOR_WORKER_FLAG,
    TENSOR_WORKER_MODULE,
    build_worker_command,
)

from .cancellation import (
    BUILD_TENSOR_CANCELLED_MESSAGE,
    TENSOR_CANCEL_REQUEST_PATH_ENV,
    TENSOR_RUN_TERMINATE_TIMEOUT_S,
    backfill_cancelled_build_tensor_run,
)
from .cpu_budget import DEFAULT_TENSOR_CPU_PERCENT
from .logging import TENSOR_RUN_ID_ENV
from .orchestration import run_build_tensor
from .process_tree import BuildTensorProcessTree, build_tensor_popen_kwargs
from .transaction_manifest import recover_tensor_run_transactions

TENSOR_RUN_COOPERATIVE_TIMEOUT_S = 5.0
TENSOR_RUN_DESCENDANT_DRAIN_TIMEOUT_S = 1.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="lfptensorpipe-build-tensor-worker")
    parser.add_argument("--request", required=True)
    parser.add_argument("--result", required=True)
    return parser.parse_args(argv)


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Worker payload must be a JSON object.")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _record_context(payload: dict[str, Any]) -> RecordContext:
    context = payload.get("context")
    if not isinstance(context, dict):
        raise ValueError("Worker payload is missing `context`.")
    project_root = Path(str(context.get("project_root", ""))).expanduser().resolve()
    subject = str(context.get("subject", "")).strip()
    record = str(context.get("record", "")).strip()
    if not subject or not record:
        raise ValueError("Worker payload requires non-empty `subject` and `record`.")
    return RecordContext(project_root=project_root, subject=subject, record=record)


def _metric_params_map(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw_map = payload.get("metric_params_map", {})
    if not isinstance(raw_map, dict):
        raise ValueError("Worker payload `metric_params_map` must be a JSON object.")
    metric_params_map: dict[str, dict[str, Any]] = {}
    for metric_key, params in raw_map.items():
        if not isinstance(params, dict):
            raise ValueError(
                f"Worker payload metric params must be objects: {metric_key!r}"
            )
        metric_params_map[str(metric_key)] = dict(params)
    return metric_params_map


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    request_path = Path(args.request).expanduser().resolve()
    result_path = Path(args.result).expanduser().resolve()
    payload = _read_json(request_path)
    run_id = str(payload.get("run_id", "")).strip()
    if run_id:
        os.environ[TENSOR_RUN_ID_ENV] = run_id
    cancel_path = str(payload.get("cancel_path", "")).strip()
    if cancel_path:
        os.environ[TENSOR_CANCEL_REQUEST_PATH_ENV] = cancel_path
    context = _record_context(payload)
    from_page = "cli_page" in payload
    if from_page:
        from lfptensorpipe.app.cli import (
            ConfigError,
            _patch_state,
            prepare_tensor_config,
        )
        from lfptensorpipe.io.atomic_file import atomic_binary_file

        page = payload.pop("cli_page")
        try:
            snapshot = prepare_tensor_config(context, page["tensor"], page["version"])
            _patch_state(context, ("tensor",), snapshot)
        except ConfigError as exc:
            _write_json(
                result_path, {"ok": False, "config_error": True, "message": str(exc)}
            )
            return 2
        keys = snapshot["selected_metrics"]
        payload.update(
            selected_metrics=keys,
            metric_params_map={key: snapshot["metric_params"][key] for key in keys},
            mask_edge_effects=snapshot["mask_edge_effects"],
            cpu_percent=snapshot["cpu_percent"],
        )
        # On interruption the supervisor needs the validated settings,
        # including supported infinite peak limits, for cancellation logs.
        with atomic_binary_file(request_path, create_mode=0o600) as stream:
            stream.write(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    selected_metrics = [str(item) for item in list(payload.get("selected_metrics", []))]
    metric_params_map = _metric_params_map(payload)
    mask_edge_effects = bool(payload.get("mask_edge_effects", True))
    cpu_percent = payload.get("cpu_percent", DEFAULT_TENSOR_CPU_PERCENT)
    try:
        ok, message = run_build_tensor(
            context,
            selected_metrics=selected_metrics,
            metric_params_map=metric_params_map,
            mask_edge_effects=mask_edge_effects,
            cpu_percent=cpu_percent,
        )
    except Exception as exc:  # noqa: BLE001
        _write_json(
            result_path,
            {
                "ok": False,
                "message": str(exc),
                "exception_type": type(exc).__name__,
            },
        )
        return 2
    if from_page and ok:
        message = f"Metrics: {', '.join(selected_metrics)}\n{message}"
    _write_json(result_path, {"ok": bool(ok), "message": str(message)})
    return 0 if ok else 1


def tensor_worker_env(*, use_gpu: bool | None = None) -> dict[str, str]:
    """Apply the GUI choice only to the worker. CLI callers inherit the flag."""
    if use_gpu is None:
        use_gpu = gpu_requested()
    if use_gpu or native_cpu():
        # The device worker also owns the numerical plans. Apply the
        # same nested thread limits used by the CPU plan processes.
        from .orchestration_execution import _runtime_plan_worker_env

        env = _runtime_plan_worker_env()
        if APPLE_SILICON:
            env["VECLIB_MAXIMUM_THREADS"] = "1"
            env.setdefault("KMP_BLOCKTIME", "0")
        if use_gpu:
            env[GPU_ENV] = "1"
        else:
            env.pop(GPU_ENV, None)
        # MNE's float64 arange/divide avoids compiling a time-axis loop
        # for every short-lived worker. Honor explicit runtime choices.
        env.setdefault("MNE_USE_NUMBA", "false")
        return env
    env = dict(os.environ)
    env.pop(GPU_ENV, None)
    pythonpath_entries: list[str] = []
    for entry in sys.path:
        token = str(entry).strip()
        if token and token not in pythonpath_entries:
            pythonpath_entries.append(token)
    for entry in env.get("PYTHONPATH", "").split(os.pathsep):
        token = entry.strip()
        if token and token not in pythonpath_entries:
            pythonpath_entries.append(token)
    if pythonpath_entries:
        env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)
    env["MPLBACKEND"] = "Agg"
    return env


def tensor_temp_json_path(stem: str) -> Path:
    fd, raw_path = tempfile.mkstemp(prefix=f"lfptensorpipe_{stem}_", suffix=".json")
    os.close(fd)
    path = Path(raw_path)
    path.unlink(missing_ok=True)
    return path


def write_tensor_worker_request(payload: dict[str, Any]) -> tuple[Path, Path, Path]:
    request_path = tensor_temp_json_path("tensor_request")
    result_path = tensor_temp_json_path("tensor_result")
    cancel_path = tensor_temp_json_path("tensor_cancel")
    payload = dict(payload)
    payload["cancel_path"] = str(cancel_path)
    request_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return request_path, result_path, cancel_path


def read_tensor_worker_result(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    return payload if isinstance(payload, dict) else None


def run_tensor_subprocess(
    context: RecordContext,
    *,
    selected_metrics: list[str],
    metric_params_map: dict[str, dict[str, Any]],
    mask_edge_effects: bool,
    cpu_percent: float,
) -> tuple[bool, str]:
    """Run the CLI worker on the main thread and own its descendants until exit."""
    return _supervise_tensor_worker(
        context,
        {
            "selected_metrics": selected_metrics,
            "metric_params_map": metric_params_map,
            "mask_edge_effects": mask_edge_effects,
            "cpu_percent": cpu_percent,
        },
    )


def run_tensor_page_subprocess(
    context: RecordContext, node: dict[str, Any], version: int
) -> tuple[bool, str]:
    """Prepare a CLI page inside the same worker that opens its Finish data."""
    return _supervise_tensor_worker(
        context, {"cli_page": {"tensor": node, "version": version}}
    )


def _supervise_tensor_worker(
    context: RecordContext, request: dict[str, Any]
) -> tuple[bool, str]:
    if threading.current_thread() is not threading.main_thread():
        raise ValueError("The synchronous Tensor worker must run on the main thread.")
    run_id = uuid4().hex
    request_path, result_path, cancel_path = write_tensor_worker_request(
        {
            "context": {
                "project_root": str(context.project_root),
                "subject": context.subject,
                "record": context.record,
            },
            **request,
            "run_id": run_id,
        }
    )
    process = None
    tree = None
    recovered = False
    cancelled = False
    stop_message = ""
    previous_sigint = signal.getsignal(signal.SIGINT)
    try:
        launch = build_tensor_popen_kwargs()
        if os.name == "nt":
            # Only the supervisor should receive console Ctrl+C. The
            # worker observes the same cancellation token as a GUI Stop.
            launch["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        process = subprocess.Popen(
            build_worker_command(
                module_name=TENSOR_WORKER_MODULE,
                embedded_flag=TENSOR_WORKER_FLAG,
                worker_args=[
                    "--request",
                    str(request_path),
                    "--result",
                    str(result_path),
                ],
                python_exec=sys.executable,
            ),
            env=tensor_worker_env(),
            stdin=subprocess.DEVNULL,
            **launch,
        )
        try:
            tree = BuildTensorProcessTree.attach(process)
        except BaseException:
            # Attachment can fail after launch; reap the leader we already own.
            process.kill()
            process.wait(timeout=TENSOR_RUN_TERMINATE_TIMEOUT_S)
            raise
        try:
            # An unbounded Windows handle wait delays Python signal
            # dispatch until the worker exits.
            while True:
                try:
                    process.wait(timeout=0.1 if os.name == "nt" else None)
                    break
                except subprocess.TimeoutExpired:
                    continue
        except KeyboardInterrupt:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            cancelled = True
            stop_message = BUILD_TENSOR_CANCELLED_MESSAGE
            cancel_path.write_text(run_id, encoding="utf-8")
            tree.wait_for_quiescence(TENSOR_RUN_COOPERATIVE_TIMEOUT_S)
        finally:
            # Repeated Ctrl+C must not interrupt owned-process recovery.
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            if not tree.wait_for_quiescence(TENSOR_RUN_DESCENDANT_DRAIN_TIMEOUT_S):
                stop_message = (
                    stop_message
                    or "Build Tensor worker exited with active descendants."
                )
                tree.terminate()
                if not tree.wait_for_quiescence(TENSOR_RUN_TERMINATE_TIMEOUT_S):
                    tree.force_kill()
                if not tree.wait_for_quiescence(TENSOR_RUN_DESCENDANT_DRAIN_TIMEOUT_S):
                    raise RuntimeError(
                        f"Build Tensor descendants are still active; recovery request retained at {request_path}."
                    )
            # TerminateJobObject may report zero active processes before
            # the Windows leader handle is signalled.
            process.wait(
                timeout=TENSOR_RUN_TERMINATE_TIMEOUT_S if os.name == "nt" else 0.0
            )
            tensor_root = PathResolver(context).tensor_root
            recover_tensor_run_transactions(
                tensor_root, validation_root=tensor_root, run_id=run_id
            )
            result = read_tensor_worker_result(result_path)
            if result is None:
                stop_message = (
                    stop_message
                    or f"Build Tensor worker exited without a result (code {process.returncode})."
                )
            if stop_message and "cli_page" in request:
                request = _read_json(request_path)
            if stop_message and "cli_page" not in request:
                backfill_cancelled_build_tensor_run(
                    context,
                    selected_metrics=request["selected_metrics"],
                    metric_params_map=request["metric_params_map"],
                    mask_edge_effects=request["mask_edge_effects"],
                    run_id=run_id,
                    cpu_percent=request["cpu_percent"],
                    message=stop_message,
                )
            recovered = True
        if cancelled:
            raise KeyboardInterrupt
        if stop_message:
            return False, stop_message
        if result.get("config_error"):
            from lfptensorpipe.app.cli import ConfigError

            raise ConfigError(result["message"])
        return process.returncode == 0 and result.get("ok") is True, str(
            result.get("message") or "Build Tensor worker exited without a message."
        )
    finally:
        try:
            if tree is not None:
                tree.close()
            if recovered or tree is None:
                for path in (request_path, result_path, cancel_path):
                    path.unlink(missing_ok=True)
        finally:
            signal.signal(signal.SIGINT, previous_sigint)


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint guard
    raise SystemExit(main())
