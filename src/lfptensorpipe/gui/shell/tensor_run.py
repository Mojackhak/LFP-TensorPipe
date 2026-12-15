"""Tensor run orchestration MainWindow methods."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from lfptensorpipe.app.path_resolver import PathResolver
from lfptensorpipe.app.tensor import service as tensor_service
from lfptensorpipe.app.tensor.cancellation import (
    BUILD_TENSOR_CANCELLED_MESSAGE,
    backfill_cancelled_build_tensor_run,
)
from lfptensorpipe.app.tensor.connectivity_coordinator import (
    preview_trgc_frequency_group_count,
)
from lfptensorpipe.app.tensor.cpu_budget import (
    DEFAULT_TENSOR_CPU_PERCENT,
    normalize_tensor_cpu_percent,
)
from lfptensorpipe.app.tensor.orchestration_plan_validation import (
    prepare_metric_plan_inputs,
)
from lfptensorpipe.app.tensor.process_tree import (
    BuildTensorProcessTree,
    build_tensor_popen_kwargs,
)
from lfptensorpipe.app.tensor.transaction_manifest import (
    recover_tensor_run_transactions,
)
from lfptensorpipe.app.tensor.task_progress import PROGRESS_DIR_ENV, RunProgress
from lfptensorpipe.app.tensor.worker import (
    TENSOR_RUN_COOPERATIVE_TIMEOUT_S,
    TENSOR_RUN_DESCENDANT_DRAIN_TIMEOUT_S,
    TENSOR_RUN_TERMINATE_TIMEOUT_S,
    read_tensor_worker_result,
    tensor_temp_json_path,
    tensor_worker_env,
    write_tensor_worker_request,
)
from lfptensorpipe.desktop_runtime import (
    TENSOR_WORKER_FLAG,
    TENSOR_WORKER_MODULE,
    build_worker_command,
)
from lfptensorpipe.gui.shell.common import (
    Any,
    QApplication,
    RecordContext,
    set_control_validation_error,
)
from lfptensorpipe.lfp.burst.semantics import (
    BURST_NATIVE_DECIM,
    BURST_NATIVE_HOP_S,
)

TENSOR_RUN_SUCCESS_LABEL = "Build Tensor"
TENSOR_STOP_LABEL = "Stop"
TENSOR_RETRY_RECOVERY_LABEL = "Retry Recovery"
TRGC_BUSY_SUFFIX = "This may take several hours."


class MainWindowTensorRunMixin:
    @staticmethod
    def _tensor_run_busy_suffix(selected_metrics: list[str]) -> str | None:
        return TRGC_BUSY_SUFFIX if "trgc" in selected_metrics else None

    def _selected_tensor_metrics_snapshot(self) -> list[str]:
        selected: list[str] = []
        for metric_key, checkbox in self._tensor_metric_checks.items():
            if checkbox.isChecked():
                selected.append(metric_key)
        return selected

    def _selected_tensor_metrics(self) -> list[str]:
        selected: list[str] = []
        for metric_key, checkbox in self._tensor_metric_checks.items():
            if checkbox.isEnabled() and checkbox.isChecked():
                selected.append(metric_key)
        return selected

    def _collect_tensor_pairs_for_metrics(
        self,
        selected_metrics: list[str],
    ) -> dict[str, list[tuple[str, str]]]:
        pairs_map: dict[str, list[tuple[str, str]]] = {}
        for metric_key in selected_metrics:
            mode = self._tensor_metric_pair_mode(metric_key)
            if mode is None:
                continue
            pairs_map[metric_key] = [
                tuple(pair)
                for pair in self._tensor_selected_pairs_by_metric.get(metric_key, ())
            ]
        return pairs_map

    def _collect_tensor_runtime_metric_params(
        self, context: RecordContext, selected_metrics: list[str]
    ) -> dict[str, dict[str, Any]]:
        _ = context
        self._commit_active_tensor_panel_to_params()
        self._sync_tensor_selector_maps_into_metric_params()
        return self._tensor_selected_params(selected_metrics)

    def _tensor_preview_params(self, selected_metrics):
        params = self._tensor_selected_params(selected_metrics)
        key = self._tensor_active_metric_key
        if key in params:
            draft = self._active_tensor_panel_indicator_params()
            # A numeric control and its stored value describe the same task.
            for field in self._tensor_basic_param_widgets:
                value = draft.get(field)
                if isinstance(value, str) and isinstance(
                    params[key].get(field), (int, float)
                ):
                    try:
                        draft[field] = float(value)
                    except ValueError:
                        pass  # Keep the invalid draft available to the preview.
            params[key].update(draft)
        return params

    def _tensor_selected_params(self, selected_metrics):
        metric_params_map: dict[str, dict[str, Any]] = {}
        for metric_key in selected_metrics:
            params = dict(self._tensor_metric_params.get(metric_key, {}))
            if metric_key == "burst":
                params["hop_s"] = BURST_NATIVE_HOP_S
                params["decim"] = BURST_NATIVE_DECIM
            if metric_key in self._tensor_selected_channels_by_metric:
                params["selected_channels"] = list(
                    self._tensor_selected_channels_by_metric.get(metric_key, ())
                )
            if metric_key in self._tensor_selected_pairs_by_metric:
                params["selected_pairs"] = [
                    [a, b]
                    for a, b in self._tensor_selected_pairs_by_metric.get(
                        metric_key, ()
                    )
                ]
            metric_params_map[metric_key] = params
        return metric_params_map

    def _collect_tensor_runtime_params(
        self,
        context: RecordContext,
    ) -> tuple[list[str], bool, float, dict[str, dict[str, Any]]]:
        selected_metrics = self._selected_tensor_metrics()
        if not selected_metrics:
            raise ValueError("Select at least one metric.")
        mask_edge_effects = (
            bool(self._tensor_mask_edge_checkbox.isChecked())
            if self._tensor_mask_edge_checkbox is not None
            else True
        )
        metric_params_map = self._collect_tensor_runtime_metric_params(
            context, selected_metrics
        )
        errors: list[tuple[str, str]] = []
        cpu_raw = (
            self._tensor_cpu_percent_edit.text().strip()
            if self._tensor_cpu_percent_edit is not None
            else DEFAULT_TENSOR_CPU_PERCENT
        )
        try:
            cpu_percent = normalize_tensor_cpu_percent(cpu_raw)
        except ValueError as exc:
            cpu_percent = DEFAULT_TENSOR_CPU_PERCENT
            errors.append(("cpu_percent", str(exc)))
            set_control_validation_error(self._tensor_cpu_percent_edit, str(exc))
        else:
            set_control_validation_error(self._tensor_cpu_percent_edit, None)

        first_metric_error: tuple[str, str] | None = None
        for metric_key in selected_metrics:
            params = dict(metric_params_map.get(metric_key, {}))
            try:
                prepared = prepare_metric_plan_inputs(
                    tensor_service,
                    context,
                    metric_key=metric_key,
                    metric_label=self._tensor_metric_display_name(metric_key),
                    metric_params=params,
                )
            except Exception as exc:  # noqa: BLE001
                message = str(exc)
                errors.append((metric_key, message))
                if first_metric_error is None:
                    first_metric_error = (metric_key, message)
            else:
                metric_params_map[metric_key] = dict(prepared.metric_params)

        if errors:
            if first_metric_error is not None:
                metric_key, message = first_metric_error
                if metric_key != self._tensor_active_metric_key:
                    self._set_active_tensor_metric(metric_key)
                self._set_tensor_metric_validation_marks(metric_key, message)
                keys = self._tensor_error_control_keys(message)
                widgets = dict(self._tensor_basic_param_widgets)
                widgets["selected_channels"] = self._tensor_channels_button
                widgets["selected_pairs"] = self._tensor_pairs_button
                focus_widget = next(
                    (
                        widgets[key]
                        for key in keys
                        if key in widgets and widgets[key] is not None
                    ),
                    self._tensor_advance_button,
                )
                if focus_widget is not None:
                    focus_widget.setFocus()
            elif self._tensor_cpu_percent_edit is not None:
                self._tensor_cpu_percent_edit.setFocus()
            lines = []
            for key, message in errors:
                label = (
                    "CPU (%)"
                    if key == "cpu_percent"
                    else self._tensor_metric_display_name(key)
                )
                lines.append(f"- {label}: {message}")
            raise ValueError("\n".join(lines))
        return selected_metrics, mask_edge_effects, cpu_percent, metric_params_map

    def _tensor_run_is_active(self) -> bool:
        return isinstance(self._tensor_run_state, dict)

    def _refresh_tensor_controls_for_active_run(self) -> None:
        for checkbox in self._tensor_metric_checks.values():
            checkbox.setEnabled(False)
        for button in self._tensor_metric_name_buttons.values():
            button.setEnabled(False)
        for widget in self._tensor_basic_param_widgets.values():
            widget.setEnabled(False)
        if self._tensor_channels_button is not None:
            self._tensor_channels_button.setEnabled(False)
        if self._tensor_pairs_button is not None:
            self._tensor_pairs_button.setEnabled(False)
        if self._tensor_advance_button is not None:
            self._tensor_advance_button.setEnabled(False)
        if self._tensor_mask_edge_checkbox is not None:
            self._tensor_mask_edge_checkbox.setEnabled(False)
        gpu = getattr(self, "_tensor_gpu_checkbox", None)
        if gpu is not None:
            gpu.setEnabled(False)
        if self._tensor_import_button is not None:
            self._tensor_import_button.setEnabled(False)
        if self._tensor_export_button is not None:
            self._tensor_export_button.setEnabled(False)
        if self._tensor_cpu_percent_edit is not None:
            self._tensor_cpu_percent_edit.setEnabled(False)
        if self._tensor_run_button is not None:
            label = (
                TENSOR_RETRY_RECOVERY_LABEL
                if isinstance(self._tensor_run_state, dict)
                and self._tensor_run_state.get("recovery_error")
                else TENSOR_STOP_LABEL
            )
            self._tensor_run_button.setText(label)
            self._tensor_run_button.setEnabled(True)

    def _start_tensor_run_busy(self, label: str, *, suffix: str | None = None) -> None:
        self._busy_label = label
        self._busy_suffix = str(suffix).strip() if suffix else None
        self._busy_frame_idx = 0
        if getattr(self, "_tensor_task_status", None) is not None:
            return
        self._busy_timer.start()
        self._render_busy_message()
        app = QApplication.instance()
        if app is not None:
            app.processEvents()

    def _stop_tensor_run_busy(self) -> None:
        self._busy_timer.stop()
        self._busy_label = None
        self._busy_suffix = None
        self._busy_frame_idx = 0

    def _set_tensor_run_ui_lock(self, lock: bool) -> None:
        exempt_widgets = (
            (self._tensor_run_button,) if self._tensor_run_button is not None else ()
        )
        self._set_global_ui_lock(
            "tensor",
            lock,
            exempt_widgets=exempt_widgets,
        )

    _tensor_worker_env = staticmethod(tensor_worker_env)

    _tensor_temp_json_path = staticmethod(tensor_temp_json_path)

    _write_tensor_worker_request = staticmethod(write_tensor_worker_request)

    _read_tensor_worker_result = staticmethod(read_tensor_worker_result)

    def _cleanup_tensor_run_files(self, state: dict[str, Any] | None) -> None:
        if not isinstance(state, dict):
            return
        if state.get("progress_files") is not None:
            state["progress_files"].cleanup()
        for key in ("request_path", "result_path", "cancel_path"):
            path = state.get(key)
            if not isinstance(path, Path):
                continue
            path.unlink(missing_ok=True)

    def _launch_tensor_run_process(
        self,
        *,
        context: RecordContext,
        selected_metrics: list[str],
        metric_params_map: dict[str, dict[str, Any]],
        mask_edge_effects: bool,
        cpu_percent: float,
    ) -> None:
        run_id = uuid4().hex
        request_payload = {
            "context": {
                "project_root": str(context.project_root),
                "subject": context.subject,
                "record": context.record,
            },
            "selected_metrics": list(selected_metrics),
            "metric_params_map": metric_params_map,
            "mask_edge_effects": bool(mask_edge_effects),
            "cpu_percent": float(cpu_percent),
            "run_id": run_id,
        }
        request_path, result_path, cancel_path = self._write_tensor_worker_request(
            request_payload
        )
        process = None
        process_tree = None
        progress_files = None
        started_at = time.monotonic()
        try:
            progress_files = tempfile.TemporaryDirectory(
                prefix="lfptensorpipe_tensor_progress_"
            )
            env = self._tensor_worker_env(use_gpu=self._tensor_gpu_checkbox.isChecked())
            env[PROGRESS_DIR_ENV] = progress_files.name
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
                cwd=str(Path.cwd()),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                **build_tensor_popen_kwargs(),
            )
            process_tree = BuildTensorProcessTree.attach(process)
        except Exception:
            if process_tree is not None:
                process_tree.force_kill()
                process_tree.wait_for_quiescence(TENSOR_RUN_TERMINATE_TIMEOUT_S)
                process_tree.close()
            elif process is not None:
                try:
                    process.kill()
                    process.wait(timeout=TENSOR_RUN_TERMINATE_TIMEOUT_S)
                except Exception:  # noqa: BLE001
                    pass
            if progress_files is not None:
                progress_files.cleanup()
            request_path.unlink(missing_ok=True)
            result_path.unlink(missing_ok=True)
            cancel_path.unlink(missing_ok=True)
            raise

        self._tensor_run_state = {
            "process": process,
            "started_at": started_at,
            "progress_files": progress_files,
            "task_progress": RunProgress(selected_metrics),
            "process_tree": process_tree,
            "request_path": request_path,
            "result_path": result_path,
            "cancel_path": cancel_path,
            "context": context,
            "selected_metrics": list(selected_metrics),
            "metric_params_map": dict(metric_params_map),
            "mask_edge_effects": bool(mask_edge_effects),
            "cpu_percent": float(cpu_percent),
            "run_id": run_id,
            "stop_requested": False,
            "stop_phase": None,
            "stop_deadline_monotonic": None,
            "cancelled_by_user": False,
            "stop_message": BUILD_TENSOR_CANCELLED_MESSAGE,
        }
        task_status = getattr(self, "_tensor_task_status", None)
        if task_status is not None:
            task_status.started(self._tensor_run_state)
        self._set_tensor_run_ui_lock(True)
        self._start_tensor_run_busy(
            TENSOR_RUN_SUCCESS_LABEL,
            suffix=self._tensor_run_busy_suffix(selected_metrics),
        )
        self._refresh_tensor_controls()
        self._tensor_run_poll_timer.start()

    def _finish_tensor_run(
        self,
        *,
        ok: bool,
        message: str,
        cancelled: bool,
    ) -> None:
        state = self._tensor_run_state
        self._tensor_run_poll_timer.stop()
        task_status = getattr(self, "_tensor_task_status", None)
        if task_status is not None and state and "task_progress" in state:
            task_status.finished(state, ok, cancelled, message)
        self._tensor_run_state = None
        self._cleanup_tensor_run_files(state)
        if isinstance(state, dict):
            process_tree = state.get("process_tree")
            if isinstance(process_tree, BuildTensorProcessTree):
                process_tree.close()
        self._set_tensor_run_ui_lock(False)
        self._stop_tensor_run_busy()
        self._refresh_stage_states_from_context()
        self._refresh_tensor_controls()
        prefix = "Build Tensor cancelled" if cancelled else "Build Tensor OK"
        if not cancelled and not ok:
            prefix = "Build Tensor failed"
        if task_status is None or task_status.isHidden():
            self.statusBar().showMessage(f"{prefix}: {message}")
        else:
            self.statusBar().clearMessage()
        self._post_step_action_sync(reason="tensor_run")

    def _request_stop_tensor_run(self) -> None:
        state = self._tensor_run_state
        if not isinstance(state, dict):
            return
        process_tree = state.get("process_tree")
        if not isinstance(process_tree, BuildTensorProcessTree):
            return
        if state.get("recovery_error"):
            state.pop("recovery_error", None)
            if self._tensor_run_button is not None:
                self._tensor_run_button.setText(TENSOR_STOP_LABEL)
            self._start_tensor_run_busy("Recovering Build Tensor")
            return
        if bool(state.get("stop_requested")):
            try:
                process_tree.force_kill()
            except Exception:  # noqa: BLE001
                pass
            state["stop_phase"] = "force_killed"
            state["stop_deadline_monotonic"] = None
            state.pop("recovery_error", None)
            return
        cancel_path = state.get("cancel_path")
        if isinstance(cancel_path, Path):
            cancel_path.write_text(str(state.get("run_id", "")), encoding="utf-8")
        state["stop_requested"] = True
        state["cancelled_by_user"] = True
        state["stop_message"] = BUILD_TENSOR_CANCELLED_MESSAGE
        state["stop_phase"] = "cooperative"
        state["stop_deadline_monotonic"] = (
            time.monotonic() + TENSOR_RUN_COOPERATIVE_TIMEOUT_S
        )
        self._start_tensor_run_busy("Stopping Build Tensor")

    def _recover_reap_and_backfill_tensor_run(
        self,
        state: dict[str, Any],
    ) -> dict[str, str]:
        context = state["context"]
        run_id = str(state["run_id"])
        stop_message = str(state.get("stop_message") or BUILD_TENSOR_CANCELLED_MESSAGE)
        self._recover_tensor_run_transactions(state)
        return backfill_cancelled_build_tensor_run(
            context,
            selected_metrics=state["selected_metrics"],
            metric_params_map=state["metric_params_map"],
            mask_edge_effects=bool(state["mask_edge_effects"]),
            run_id=run_id,
            cpu_percent=float(state.get("cpu_percent", DEFAULT_TENSOR_CPU_PERCENT)),
            message=stop_message,
        )

    def _recover_tensor_run_transactions(self, state: dict[str, Any]) -> None:
        if bool(state.get("transactions_recovered")):
            return
        context = state["context"]
        tensor_root = PathResolver(context).tensor_root
        process = state.get("process")
        if process is not None:
            # The Windows job can be empty just before its handle is signalled.
            process.wait(
                timeout=TENSOR_RUN_TERMINATE_TIMEOUT_S
                if sys.platform == "win32"
                else 0.0
            )
        recover_tensor_run_transactions(
            tensor_root,
            validation_root=tensor_root,
            run_id=str(state["run_id"]),
        )
        state["transactions_recovered"] = True

    def _complete_stopped_tensor_run(self, state: dict[str, Any]) -> None:
        try:
            metric_statuses = self._recover_reap_and_backfill_tensor_run(state)
        except Exception as exc:  # noqa: BLE001
            state["recovery_error"] = str(exc)
            if self._tensor_run_button is not None:
                self._tensor_run_button.setText(TENSOR_RETRY_RECOVERY_LABEL)
            self.statusBar().showMessage(
                "Stopping Build Tensor: artifact recovery failed; "
                f"controls remain locked ({exc})"
            )
            return

        if any(status == "cancelled" for status in metric_statuses.values()):
            stop_message = str(
                state.get("stop_message") or BUILD_TENSOR_CANCELLED_MESSAGE
            )
            self._finish_tensor_run(
                ok=False,
                message=stop_message,
                cancelled=bool(state.get("cancelled_by_user", True)),
            )
            return

        result_path = state.get("result_path")
        result_payload = (
            self._read_tensor_worker_result(result_path)
            if isinstance(result_path, Path)
            else None
        )
        if isinstance(result_payload, dict):
            message = str(result_payload.get("message", "")).strip()
            self._finish_tensor_run(
                ok=bool(result_payload.get("ok", False)),
                message=message or "Build Tensor worker exited without a message.",
                cancelled=False,
            )
            return
        self._finish_tensor_run(
            ok=False,
            message=str(state.get("stop_message") or BUILD_TENSOR_CANCELLED_MESSAGE),
            cancelled=bool(state.get("cancelled_by_user", True)),
        )

    def _poll_tensor_run_process(self) -> None:
        state = self._tensor_run_state
        if not isinstance(state, dict):
            self._tensor_run_poll_timer.stop()
            return
        process = state.get("process")
        process_tree = state.get("process_tree")
        if process is None or not isinstance(process_tree, BuildTensorProcessTree):
            self._finish_tensor_run(
                ok=False,
                message="Build Tensor process-tree handle is missing.",
                cancelled=False,
            )
            return
        task_status = getattr(self, "_tensor_task_status", None)
        if task_status is not None and "task_progress" in state:
            task_status.poll(state)
        if state.get("recovery_error"):
            return

        if bool(state.get("stop_requested")):
            if process_tree.is_quiescent():
                self._complete_stopped_tensor_run(state)
                return
            deadline = state.get("stop_deadline_monotonic")
            phase = str(state.get("stop_phase") or "")
            if not isinstance(deadline, (int, float)) or time.monotonic() < float(
                deadline
            ):
                return
            if phase == "cooperative":
                try:
                    process_tree.terminate()
                except Exception:  # noqa: BLE001
                    pass
                state["stop_phase"] = "terminated"
                state["stop_deadline_monotonic"] = (
                    time.monotonic() + TENSOR_RUN_TERMINATE_TIMEOUT_S
                )
                return
            if phase == "terminated":
                try:
                    process_tree.force_kill()
                except Exception:  # noqa: BLE001
                    pass
                state["stop_phase"] = "force_killed"
                state["stop_deadline_monotonic"] = None
            return

        try:
            exit_code = process.poll()
        except Exception:  # noqa: BLE001
            exit_code = None
        if exit_code is None:
            return

        if not process_tree.is_quiescent():
            drain_deadline = state.get("descendant_drain_deadline_monotonic")
            if not isinstance(drain_deadline, (int, float)):
                state["descendant_drain_deadline_monotonic"] = (
                    time.monotonic() + TENSOR_RUN_DESCENDANT_DRAIN_TIMEOUT_S
                )
                return
            if time.monotonic() < float(drain_deadline):
                return
            state["stop_requested"] = True
            state["cancelled_by_user"] = False
            state["stop_message"] = (
                f"Build Tensor worker exited unexpectedly (code {exit_code}) "
                "with active descendants."
            )
            state["stop_phase"] = "terminated"
            state["stop_deadline_monotonic"] = (
                time.monotonic() + TENSOR_RUN_TERMINATE_TIMEOUT_S
            )
            self._start_tensor_run_busy("Stopping Build Tensor")
            try:
                process_tree.terminate()
            except Exception:  # noqa: BLE001
                pass
            return

        state.pop("descendant_drain_deadline_monotonic", None)

        try:
            self._recover_tensor_run_transactions(state)
        except Exception as exc:  # noqa: BLE001
            state["recovery_error"] = str(exc)
            if self._tensor_run_button is not None:
                self._tensor_run_button.setText(TENSOR_RETRY_RECOVERY_LABEL)
            self.statusBar().showMessage(
                "Build Tensor artifact recovery failed; controls remain locked "
                f"({exc})"
            )
            return

        result_path = state.get("result_path")
        result_payload = (
            self._read_tensor_worker_result(result_path)
            if isinstance(result_path, Path)
            else None
        )
        if not isinstance(result_payload, dict):
            state["stop_requested"] = True
            state["cancelled_by_user"] = False
            state["stop_message"] = (
                f"Build Tensor worker exited unexpectedly (code {exit_code})."
            )
            state["stop_phase"] = "force_killed"
            state["stop_deadline_monotonic"] = None
            self._complete_stopped_tensor_run(state)
            return
        ok = bool(result_payload.get("ok", False))
        message = str(result_payload.get("message", "")).strip()
        if not message:
            message = "Build Tensor worker exited without a message."
        self._finish_tensor_run(ok=ok, message=message, cancelled=False)

    def _shutdown_tensor_run(self) -> bool:
        state = self._tensor_run_state
        if not isinstance(state, dict):
            return True
        process = state.get("process")
        process_tree = state.get("process_tree")
        self._tensor_run_poll_timer.stop()
        if process is None or not isinstance(process_tree, BuildTensorProcessTree):
            self._tensor_run_poll_timer.start()
            return False

        was_active = process.poll() is None or not process_tree.is_quiescent()
        try:
            if was_active:
                cancel_path = state.get("cancel_path")
                if isinstance(cancel_path, Path):
                    cancel_path.write_text(
                        str(state.get("run_id", "")), encoding="utf-8"
                    )
                if not process_tree.wait_for_quiescence(
                    TENSOR_RUN_COOPERATIVE_TIMEOUT_S
                ):
                    process_tree.terminate()
                if not process_tree.wait_for_quiescence(TENSOR_RUN_TERMINATE_TIMEOUT_S):
                    process_tree.force_kill()
                if not process_tree.wait_for_quiescence(1.0):
                    state["stop_requested"] = True
                    state["cancelled_by_user"] = True
                    state["stop_phase"] = "force_killed"
                    state["stop_deadline_monotonic"] = None
                    self._start_tensor_run_busy("Stopping Build Tensor")
                    self._tensor_run_poll_timer.start()
                    return False
                self._recover_reap_and_backfill_tensor_run(state)
            else:
                self._recover_tensor_run_transactions(state)
        except Exception as exc:  # noqa: BLE001
            state["recovery_error"] = str(exc)
            if self._tensor_run_button is not None:
                self._tensor_run_button.setText(TENSOR_RETRY_RECOVERY_LABEL)
            self._start_tensor_run_busy("Stopping Build Tensor")
            self.statusBar().showMessage(
                "Stopping Build Tensor: shutdown recovery failed; "
                f"window remains open ({exc})"
            )
            self._tensor_run_poll_timer.start()
            return False
        else:
            self._cleanup_tensor_run_files(state)
            process_tree.close()
            self._tensor_run_state = None
            self._set_tensor_run_ui_lock(False)
            self._stop_tensor_run_busy()
            return True

    def _on_tensor_run(self) -> None:
        if self._tensor_run_is_active():
            self._request_stop_tensor_run()
            return
        if self._global_ui_lock_owner is not None:
            self.statusBar().showMessage(
                f"{self._global_ui_lock_owner} lock is active; Build Tensor ignored."
            )
            return
        if self._busy_label is not None:
            self.statusBar().showMessage(
                f"{self._busy_label} is running; duplicate action ignored."
            )
            return

        context = self._record_context()
        if context is None:
            self.statusBar().showMessage(
                "Run Build Tensor unavailable: select project/subject/record."
            )
            return
        if self._stage_states.get("preproc") != "green":
            self._show_warning(
                "Run Build Tensor",
                "Preprocess Signal must be green before Build Tensor can run.",
            )
            return

        try:
            (
                selected_metrics,
                mask_edge_effects,
                cpu_percent,
                metric_params_map,
            ) = self._collect_tensor_runtime_params(context)
        except Exception as exc:  # noqa: BLE001
            self._show_warning(
                "Run Build Tensor",
                f"Invalid tensor parameters:\n{exc}",
            )
            self.statusBar().showMessage(
                f"Build Tensor failed: invalid parameters ({exc})"
            )
            return

        warnings_by_metric: dict[str, list[str]] = {}
        for metric_key in selected_metrics:
            try:
                warnings = self._tensor_metric_notch_warnings(
                    context,
                    metric_key,
                    dict(metric_params_map.get(metric_key, {})),
                )
            except ValueError:
                continue
            if warnings:
                warnings_by_metric[metric_key] = warnings
        if warnings_by_metric and not self._confirm_tensor_preflight_notch_warnings(
            warnings_by_metric
        ):
            self.statusBar().showMessage("Build Tensor cancelled before launch.")
            return

        if "trgc" in selected_metrics:
            try:
                task_status = getattr(self, "_tensor_task_status", None)
                trgc_group_count = (
                    task_status.trgc_group_count() if task_status else None
                )
                if trgc_group_count is None:
                    trgc_group_count = preview_trgc_frequency_group_count(
                        context,
                        metric_params=dict(metric_params_map.get("trgc", {})),
                        mask_edge_effects=mask_edge_effects,
                    )
            except Exception as exc:  # noqa: BLE001
                self.statusBar().showMessage(
                    "TRGC grouping preview unavailable; Build Tensor will "
                    f"continue ({exc})"
                )
            else:
                if (
                    trgc_group_count > 1
                    and not self._confirm_trgc_grouped_estimation_warning()
                ):
                    self.statusBar().showMessage(
                        "Build Tensor cancelled before launch."
                    )
                    return

        try:
            self._launch_tensor_run_process(
                context=context,
                selected_metrics=selected_metrics,
                metric_params_map=metric_params_map,
                mask_edge_effects=mask_edge_effects,
                cpu_percent=cpu_percent,
            )
        except Exception as exc:  # noqa: BLE001
            self._show_warning(
                "Run Build Tensor",
                f"Failed to start Build Tensor:\n{exc}",
            )
            self.statusBar().showMessage(f"Build Tensor failed to start: {exc}")
