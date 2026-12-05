"""Preprocess apply/edit action MainWindow methods."""

from __future__ import annotations

from PySide6.QtWidgets import QMessageBox

from lfptensorpipe.gui.shell.busy_state import global_ui_lock_owner
from lfptensorpipe.app.preproc.paths import (
    preproc_filter_preview_log_path,
    rawdata_input_fif_path,
)
from lfptensorpipe.gui.dialogs.cleanline_qc import CleanLineQCDialog

from lfptensorpipe.app.preproc.lineage import (
    filter_edge_marking_available,
)
from lfptensorpipe.app.preproc.service import annotations_update_available
from lfptensorpipe.gui.shell.common import (
    Any,
    Path,
    PathResolver,
    QDialog,
    normalize_filter_advance_params,
    normalize_ecg_method_params,
    normalize_ecg_review_params,
    preproc_step_log_path,
    preproc_step_raw_path,
    read_run_log,
    resolve_preproc_step_source,
)
from lfptensorpipe.gui.state import filter_cleanline_channel_thresholds


class MainWindowPreprocActionsMixin:
    def _on_preproc_raw_restore(self) -> None:
        context = self._record_context()
        if context is None or global_ui_lock_owner(self) is not None:
            return
        resolver = PathResolver(context)
        source = rawdata_input_fif_path(context)
        target = resolver.preproc_step_dir("raw", create=False) / "raw.fif"
        if not source.is_file() or not target.is_file():
            self.statusBar().showMessage(
                "Raw Restore unavailable: original rawdata or current Raw is missing."
            )
            return
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Restore Raw")
        dialog.setIcon(QMessageBox.Question)
        dialog.setText(
            f"{context.subject} / {context.record}\n\n"
            "Replace the current Raw with the original data from rawdata?"
        )
        dialog.setInformativeText(
            "Edits made in Raw Plot will be discarded. Signal samples, annotations, "
            "and bad channels will return to their original state. "
            "Existing downstream results will become stale."
        )
        restore = dialog.addButton("Restore", QMessageBox.AcceptRole)
        cancel = dialog.addButton(QMessageBox.Cancel)
        dialog.setDefaultButton(cancel)
        dialog.exec()
        if dialog.clickedButton() is not restore:
            return
        if self._record_context() != context or global_ui_lock_owner(self) is not None:
            self.statusBar().showMessage(
                "Raw Restore cancelled: record context changed or is busy."
            )
            return
        ok, message = self._run_with_busy(
            "Raw Restore", lambda: self._restore_raw_step_from_rawdata_runtime(context)
        )
        if ok:
            self._refresh_stage_states_from_context()
            self._refresh_preproc_controls()
        else:
            self._show_warning("Restore Raw", message)
        self.statusBar().showMessage(message)

    def _on_preproc_skip(self, step: str) -> None:
        context = self._record_context()
        display_name = self._preproc_step_display_name(step)
        if context is None:
            self.statusBar().showMessage(
                f"{display_name} Skip unavailable: select project/subject/record."
            )
            return
        ok, message = self._run_with_busy(
            f"{display_name} Skip",
            lambda: self._skip_preproc_step_runtime(context, step),
        )
        self._refresh_stage_states_from_context()
        self._refresh_preproc_controls()
        status = message if ok else f"{display_name} Skip failed: {message}"
        self.statusBar().showMessage(status)
        self._post_step_action_sync(reason=f"preproc_{step}_skip")

    def _on_preproc_filter_advance(self) -> None:
        context = self._record_context()
        if context is None:
            self.statusBar().showMessage(
                "Filter Advance unavailable: select project/subject/record."
            )
            return

        default_params = self._load_filter_advance_defaults()
        default_basic_params = self._load_filter_basic_defaults()
        restored_basic = False

        def _restore_basic_draft() -> None:
            nonlocal restored_basic
            restored_basic = True

        def _save_filter_defaults(advance_params: dict[str, Any]) -> None:
            notches = self._filter_manual_notches_text()
            low_freq = self._preproc_filter_low_freq_edit.text()
            high_freq = self._preproc_filter_high_freq_edit.text()
            self._save_filter_basic_defaults(
                default_basic_params
                if restored_basic
                else {"notches": notches, "l_freq": low_freq, "h_freq": high_freq}
            )
            self._save_filter_advance_defaults(advance_params)
            self.statusBar().showMessage(
                "Filter Advance defaults saved to app storage."
            )
            self._persist_record_params_snapshot(
                reason="preproc_filter_advance_default"
            )

        raw_path = preproc_step_raw_path(PathResolver(context), "raw", create=False)
        if not raw_path.is_file():
            raw_path = rawdata_input_fif_path(context)
        channel_names = self._read_channel_names_from_raw(raw_path) if raw_path.is_file() else None
        dialog = self._create_filter_advance_dialog(
            channel_names=channel_names,
            session_params=self._preproc_filter_advance_params,
            default_params=default_params,
            set_default_callback=_save_filter_defaults,
            parent=self,
        )
        if hasattr(dialog, "set_restore_callback"):
            dialog.set_restore_callback(_restore_basic_draft)
        if dialog.exec() != QDialog.Accepted:
            return
        if dialog.selected_params is None:
            return

        if restored_basic:
            self._apply_filter_basic_params_to_fields(default_basic_params)
        self._preproc_filter_advance_params = dict(dialog.selected_params)
        self.statusBar().showMessage("Filter Advance session parameters updated.")
        self._refresh_preproc_controls()
        self._persist_record_params_snapshot(reason="preproc_filter_advance_save")

    def _on_preproc_filter_qc(self) -> None:
        context = self._record_context()
        if context is None:
            return
        resolver = PathResolver(context)
        preview = self._preproc_filter_review_required_runtime(resolver)
        path = (
            preproc_filter_preview_log_path(resolver)
            if preview
            else preproc_step_log_path(resolver, "filter", create=False)
        )
        payload = read_run_log(path) or {}
        rows = payload.get("params", {}).get("cleanline_adaptive", [])
        if not rows:
            self.statusBar().showMessage(
                "No CleanLine measurements were recorded for this Filter result."
            )
            return
        CleanLineQCDialog(rows, "Preview" if preview else "Finalized", self).exec()

    def _on_preproc_filter_apply(self) -> None:
        context = self._record_context()
        if context is None:
            self.statusBar().showMessage(
                "Filter Apply unavailable: select project/subject/record."
            )
            return
        try:
            notches, low_freq, high_freq = self._collect_filter_runtime_params()
            valid_advance, normalized_advance, advance_message = (
                normalize_filter_advance_params(self._preproc_filter_advance_params)
            )
            if not valid_advance:
                raise ValueError(advance_message)
            raw_path = preproc_step_raw_path(PathResolver(context), "raw")
            raw = self._read_raw_fif(raw_path, preload=False, verbose="ERROR")
            try:
                raw_ch_names = getattr(raw, "ch_names", None)
                nyquist_warning = self._filter_nyquist_warning_runtime(
                    sfreq_hz=raw.info["sfreq"],
                    notches=notches,
                    h_freq=high_freq,
                )
            finally:
                if hasattr(raw, "close"):
                    raw.close()
        except Exception as exc:  # noqa: BLE001
            self._show_warning(
                "Filter Apply",
                f"Invalid filter parameters:\n{exc}",
            )
            self.statusBar().showMessage(
                f"Filter Apply failed: invalid parameters ({exc})"
            )
            return
        if nyquist_warning:
            self._show_warning("Filter Apply", nyquist_warning)
            self.statusBar().showMessage(
                "Filter Apply cancelled: unsupported frequency."
            )
            return
        normalized_advance = filter_cleanline_channel_thresholds(
            normalized_advance, raw_ch_names
        )
        self._preproc_filter_advance_params = normalized_advance
        ok, message = self._run_with_busy(
            "Filter Apply",
            lambda: self._apply_filter_step_runtime(
                context,
                advance_params=self._preproc_filter_advance_params,
                notches=notches,
                l_freq=low_freq,
                h_freq=high_freq,
            ),
        )
        self._refresh_stage_states_from_context()
        self._refresh_preproc_controls()
        prefix = "Filter OK" if ok else "Filter failed"
        self.statusBar().showMessage(f"{prefix}: {message}")
        self._post_step_action_sync(reason="preproc_filter_apply")

    def _on_preproc_annotations_edit(self) -> None:
        if self._preproc_annotations_table is None:
            return
        context = self._record_context()
        dialog = self._create_annotation_configure_dialog(
            session_rows=self._collect_annotations_rows_for_params(),
            project_root=(context.project_root if context is not None else None),
            context=context,
            read_only=bool(
                context
                and self._demo_data_source_readonly is not None
                and context.project_root.resolve()
                == self._demo_data_source_readonly.resolve()
            ),
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted:
            return
        self._preproc_annotations_table.blockSignals(True)
        self._preproc_annotations_table.setRowCount(0)
        self._append_annotation_rows(list(dialog.selected_rows))
        self._preproc_annotations_table.blockSignals(False)
        self._highlight_annotation_rows([])
        self._mark_record_param_dirty("preproc.annotations")
        self._refresh_preproc_controls()
        self.statusBar().showMessage("Annotations configured.")

    def _on_preproc_annotations_advance(self) -> None:
        context = self._record_context()
        if context is None:
            self.statusBar().showMessage(
                "Annotations Advance unavailable: select project/subject/record."
            )
            return
        dialog = self._create_annotations_advance_dialog(
            session_params={
                "mark_filter_edges": self._preproc_annotations_mark_filter_edges,
            },
            mark_filter_edges_available=filter_edge_marking_available(
                PathResolver(context)
            ),
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted:
            return
        if dialog.selected_params is None:
            return
        self._preproc_annotations_mark_filter_edges = bool(
            dialog.selected_params["mark_filter_edges"]
        )
        self._mark_record_param_dirty("preproc.annotations")
        self._refresh_preproc_controls()
        self._persist_record_params_snapshot(reason="preproc_annotations_advance_save")
        self.statusBar().showMessage("Annotations Advance parameters updated.")

    def _on_preproc_annotations_save(self) -> None:
        self._run_preproc_annotations_apply(update_finish=False)

    def _on_preproc_annotations_update(self) -> None:
        self._run_preproc_annotations_apply(update_finish=True)

    def _run_preproc_annotations_apply(self, *, update_finish: bool) -> None:
        """Apply Annotations; Update also re-applies Finish from them."""
        action = "Update" if update_finish else "Apply"
        context = self._record_context()
        if context is None:
            self.statusBar().showMessage(
                f"Annotations {action} unavailable: select project/subject/record."
            )
            return

        rows, invalid_rows = self._annotations_table_rows()
        self._highlight_annotation_rows(invalid_rows)
        if invalid_rows:
            self._mark_annotations_validation_failure(
                action=action,
                invalid_rows=invalid_rows,
            )
            self._show_warning(
                f"Annotations {action}",
                "Invalid rows highlighted. Ensure description is non-empty, "
                "onset is finite, and duration is finite and >= 0.",
            )
            self.statusBar().showMessage(
                f"Annotations {action} failed: invalid rows highlighted."
            )
            self._refresh_preproc_controls()
            return

        clean_rows = [
            {key: value for key, value in row.items() if key != "_row_idx"}
            for row in rows
        ]
        if update_finish and not annotations_update_available(PathResolver(context)):
            self._refresh_preproc_controls()
            self.statusBar().showMessage(
                "Annotations Update unavailable: Finish must be current and built "
                "from Annotations. Use Apply, then Finish Apply."
            )
            return

        def _apply() -> tuple[bool, bool, str]:
            applied, apply_message = self._apply_annotations_step_runtime(
                context,
                rows=clean_rows,
                mark_filter_edges=self._preproc_annotations_mark_filter_edges,
            )
            if not applied or not update_finish:
                return applied, applied, apply_message
            finished, finish_message = self._apply_finish_step_runtime(context)
            if not finished:
                return (
                    True,
                    False,
                    f"Annotations applied, but Finish was not updated: "
                    f"{finish_message}",
                )
            return True, True, "Annotations and Finish updated."

        annotations_applied, ok, message = self._run_with_busy(
            f"Annotations {action}",
            _apply,
        )
        if annotations_applied and self._preproc_annotations_table is not None:
            resolver = PathResolver(context)
            csv_path = resolver.preproc_root / "annotations" / "annotations.csv"
            rows_ok, effective_rows, _ = self._load_annotations_csv_rows_runtime(
                csv_path
            )
            if rows_ok:
                self._preproc_annotations_table.blockSignals(True)
                self._preproc_annotations_table.setRowCount(0)
                self._append_annotation_rows(effective_rows)
                self._preproc_annotations_table.blockSignals(False)
                self._highlight_annotation_rows([])
        self._refresh_stage_states_from_context()
        self._refresh_preproc_controls()
        label = "Annotations Update" if update_finish else "Annotations"
        prefix = f"{label} OK" if ok else f"{label} failed"
        self.statusBar().showMessage(f"{prefix}: {message}")
        self._post_step_action_sync(reason="preproc_annotations_apply")

    def _mark_annotations_validation_failure(
        self,
        *,
        action: str,
        invalid_rows: list[int],
    ) -> None:
        context = self._record_context()
        if context is None:
            return
        resolver = PathResolver(context)
        source = resolve_preproc_step_source(context, "annotations")
        src = source[1] if source is not None else None
        dst = preproc_step_raw_path(resolver, "annotations")
        self._mark_preproc_step_runtime(
            resolver=resolver,
            step="annotations",
            completed=False,
            input_path=str(src) if src is not None else "",
            output_path=str(dst),
            message=f"Annotations {action} blocked: invalid rows {invalid_rows}.",
        )

    def _on_preproc_annotations_import_csv(self) -> None:
        selected_file, _ = self._open_file_name(
            "Import Annotations CSV",
            (
                str(self._current_project)
                if self._current_project is not None
                else str(Path.home())
            ),
            "CSV Files (*.csv);;All Files (*)",
        )
        if not selected_file:
            return
        ok, rows, message = self._load_annotations_csv_rows_runtime(
            Path(selected_file), force_manual=True
        )
        if not ok:
            self._show_warning("Import CSV", message)
            return
        self._append_annotation_rows(
            [{k: row[k] for k in ("description", "onset", "duration")} for row in rows]
        )
        self._highlight_annotation_rows([])
        self._refresh_preproc_controls()
        self.statusBar().showMessage("Annotations CSV imported.")

    def _on_preproc_ecg_advance(self) -> None:
        context = self._record_context()
        if context is None:
            self.statusBar().showMessage(
                "ECG Advance unavailable: select project/subject/record."
            )
            return
        method = "svd"
        if self._preproc_ecg_method_combo is not None:
            method = str(self._preproc_ecg_method_combo.currentData() or "svd")
        defaults_by_method = self._load_ecg_advance_defaults()
        default_review_params = self._load_ecg_review_defaults()
        mark_filter_edges_available = filter_edge_marking_available(
            PathResolver(context)
        )

        def _save_ecg_defaults(
            params: dict[str, Any],
            review_params: dict[str, bool],
        ) -> None:
            self._save_ecg_method_defaults(method, params)
            if mark_filter_edges_available:
                self._save_ecg_review_defaults(review_params)
            self.statusBar().showMessage(f"ECG Advance defaults saved for {method}.")

        dialog = self._create_ecg_advance_dialog(
            method=method,
            session_params=self._preproc_ecg_params_by_method[method],
            default_params=defaults_by_method[method],
            session_review_params=self._preproc_ecg_review_params,
            default_review_params=default_review_params,
            mark_filter_edges_available=mark_filter_edges_available,
            set_default_callback=_save_ecg_defaults,
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted:
            return
        if dialog.selected_params is None:
            return
        self._preproc_ecg_params_by_method[method] = dict(dialog.selected_params)
        selected_review_params = getattr(dialog, "selected_review_params", None)
        if isinstance(selected_review_params, dict):
            self._preproc_ecg_review_params = dict(selected_review_params)
        self._mark_record_param_dirty("preproc.ecg")
        self._refresh_preproc_controls()
        self._persist_record_params_snapshot(reason="preproc_ecg_advance_save")
        self.statusBar().showMessage(f"ECG Advance parameters updated for {method}.")

    def _on_preproc_ecg_apply(self) -> None:
        context = self._record_context()
        if context is None:
            self.statusBar().showMessage(
                "ECG Apply unavailable: select project/subject/record."
            )
            return
        method = "svd"
        if self._preproc_ecg_method_combo is not None:
            method = str(self._preproc_ecg_method_combo.currentData() or "svd")
        picks = list(self._preproc_ecg_selected_channels)
        valid_params, normalized_params, params_message = normalize_ecg_method_params(
            method,
            self._preproc_ecg_params_by_method.get(method),
        )
        valid_review, normalized_review, review_message = normalize_ecg_review_params(
            self._preproc_ecg_review_params
        )
        errors: list[str] = []
        if not valid_params:
            errors.append(params_message)
        if not valid_review:
            errors.append(review_message)
        if not picks:
            errors.append("Select at least one ECG channel.")
        if errors:
            self._show_warning(
                "ECG Apply",
                "Invalid ECG parameters:\n- " + "\n- ".join(errors),
            )
            self._refresh_preproc_controls()
            return
        ok, message = self._run_with_busy(
            "ECG Apply",
            lambda: self._apply_ecg_step_runtime(
                context,
                method=method,
                picks=picks,
                method_kwargs=normalized_params,
                mark_filter_edges=normalized_review["mark_filter_edges"],
            ),
        )
        self._refresh_stage_states_from_context()
        self._refresh_preproc_controls()
        prefix = "ECG OK" if ok else "ECG failed"
        self.statusBar().showMessage(f"{prefix}: {message}")
        self._post_step_action_sync(reason="preproc_ecg_apply")
        if ok:
            payload = read_run_log(
                preproc_step_log_path(
                    PathResolver(context),
                    "ecg_artifact_removal",
                )
            )
            unchanged = payload["params"].get("unchanged_channels", [])
            if unchanged:
                details = [
                    f"- {item['channel']}: {item['reason']}" for item in unchanged
                ]
                self._show_warning(
                    "ECG Apply",
                    "ECG removal completed, but these selected channels were "
                    "passed through unchanged:\n\n" + "\n".join(details),
                )

    def _on_preproc_finish_apply(self) -> None:
        context = self._record_context()
        if context is None:
            self.statusBar().showMessage(
                "Finish Apply unavailable: select project/subject/record."
            )
            return
        ok, message = self._run_with_busy(
            "Finish Apply",
            lambda: self._apply_finish_step_runtime(context),
        )
        self._refresh_stage_states_from_context()
        self._refresh_preproc_controls()
        prefix = "Finish OK" if ok else "Finish failed"
        self._post_step_action_sync(reason="preproc_finish_apply")
        if ok and hasattr(self, "_inherit_tensor_metric_notches_from_filter"):
            try:
                if self._inherit_tensor_metric_notches_from_filter(context):
                    self._persist_record_params_snapshot(
                        reason="preproc_finish_apply_tensor_notches"
                    )
            except Exception as exc:  # noqa: BLE001
                self._show_warning(
                    "Finish Apply",
                    f"Finish succeeded, but Tensor notch inheritance failed:\n{exc}",
                )
        self.statusBar().showMessage(f"{prefix}: {message}")

    def _on_preproc_signal_repair_toggle(self, kind: str, checked: bool) -> None:
        self._preproc_signal_repair_params[kind]["enabled"] = checked
        self._mark_record_param_dirty("preproc.signal_repair")
        self._refresh_preproc_controls()

    def _on_preproc_signal_repair_advance(self) -> None:
        from lfptensorpipe.gui.dialogs.signal_repair_advance import (
            SignalRepairAdvanceDialog,
        )

        context = self._record_context()
        if context is None:
            return
        raw = self._read_raw_fif(
            preproc_step_raw_path(PathResolver(context), "raw"),
            preload=False,
            verbose="ERROR",
        )
        try:
            sfreq = float(raw.info["sfreq"])
        finally:
            raw.close()
        dialog = SignalRepairAdvanceDialog(
            params=self._preproc_signal_repair_params,
            sfreq=sfreq,
            default_params=self._load_signal_repair_defaults(),
            set_default_callback=self._save_signal_repair_defaults,
            parent=self,
        )
        if dialog.exec() == QDialog.Accepted:
            self._preproc_signal_repair_params = dialog.selected_params
            self._mark_record_param_dirty("preproc.signal_repair")
            self._refresh_preproc_controls()
            self._persist_record_params_snapshot(reason="preproc_signal_repair_advance")

    def _on_preproc_signal_repair_apply(self) -> None:
        from lfptensorpipe.app.preproc.service import apply_signal_repair_step
        from lfptensorpipe.app.preproc.lineage import PreprocInputGenerationChanged

        context = self._record_context()
        if context is None:
            return
        try:
            ok, message = self._run_with_busy(
                "Signal Repair Apply",
                lambda: apply_signal_repair_step(
                    context, params=self._preproc_signal_repair_params
                ),
            )
        except (ValueError, OSError, PreprocInputGenerationChanged) as exc:
            self._show_warning("Signal Repair", str(exc))
            return
        self._refresh_stage_states_from_context()
        self._refresh_preproc_controls()
        self.statusBar().showMessage(
            ("Signal Repair OK: " if ok else "Signal Repair failed: ") + message
        )
        self._post_step_action_sync(reason="preproc_signal_repair_apply")

    def _on_preproc_signal_repair_plot(self) -> None:
        from lfptensorpipe.gui.shell.preproc_plotting_steps import _open_step_plot

        _open_step_plot(
            self,
            step="signal_repair",
            missing_message="Signal Repair Plot unavailable: no saved result.",
            title_prefix="Signal Repair",
            autosave_step="signal_repair",
        )
