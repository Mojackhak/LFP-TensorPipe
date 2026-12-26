"""Tensor dialog and interactive configuration MainWindow methods."""

from __future__ import annotations

from lfptensorpipe.app.tensor.frequency import (
    validate_burst_notch_bounds,
    load_tensor_frequency_defaults,
    validate_periodic_aperiodic_notch_bounds,
    validate_trgc_notch_bounds,
)

from lfptensorpipe.gui.dialogs.tensor_bands import TensorBandsConfigureDialog
from lfptensorpipe.app.tensor import service as tensor_service
from lfptensorpipe.app.tensor.orchestration_plan_validation import (
    prepare_metric_plan_inputs,
)
from lfptensorpipe.app.shared.runlog_store import run_log_read_snapshot
from lfptensorpipe.app.tensor.trgc_lag import preview_trgc_lag_range
from lfptensorpipe.gui.shell.common import (
    Any,
    build_tensor_metric_notch_payload,
    compute_tensor_metric_filter_notch_warnings,
    QDialog,
    QMessageBox,
    load_tensor_filter_metric_notch_params,
    TENSOR_UNDIRECTED_METRIC_KEYS,
)

TRGC_GROUPED_ESTIMATION_WARNING = """Current settings divide TRGC into multiple frequency groups with
different estimation windows and/or model frequency ranges.

Results remain comparable for the same frequency across runs only when
all TRGC settings and group assignments remain unchanged.

Do not:
• interpret the concatenated output as one continuous TRGC spectrum;
• extract a frequency band that crosses a group boundary.

You may continue for within-frequency comparisons using identical settings."""


class MainWindowTensorDialogsMixin:
    def _inherit_tensor_metric_notches_from_filter(self, context: Any) -> bool:
        inherited_payload = load_tensor_filter_metric_notch_params(context)
        if inherited_payload is None:
            return False
        self._ensure_tensor_metric_state_from_defaults(context)
        changed = False
        for spec in self._stage_tensor_metric_specs():
            params = dict(self._tensor_metric_params.get(spec.key, {}))
            params.update(inherited_payload)
            normalized = dict(params)
            normalized.update(
                build_tensor_metric_notch_payload(
                    normalized.get("notches"),
                    normalized.get("notch_radii"),
                )
            )
            if normalized != self._tensor_metric_params.get(spec.key, {}):
                self._apply_tensor_metric_payload(spec.key, normalized)
                changed = True
        if changed:
            self._apply_active_tensor_params_to_panel()
            self._refresh_tensor_controls()
            self._mark_record_param_dirty("tensor.metric_params")
        return changed

    def _tensor_metric_notch_warnings(
        self,
        context: Any,
        metric_key: str,
        params: dict[str, Any],
    ) -> list[str]:
        return compute_tensor_metric_filter_notch_warnings(
            context,
            metric_key,
            params,
        )

    def _show_tensor_metric_notch_warning(
        self,
        metric_key: str,
        warnings: list[str],
    ) -> None:
        if not warnings:
            return
        self._show_warning(
            "Tensor Advance",
            (
                f"{self._tensor_metric_display_name(metric_key)} diverges from the "
                "completed Preprocess filter notch baseline:\n- "
                + "\n- ".join(warnings)
            ),
        )

    def _confirm_tensor_preflight_notch_warnings(
        self,
        warnings_by_metric: dict[str, list[str]],
    ) -> bool:
        if not warnings_by_metric:
            return True

        lines = [
            "Selected metrics diverge from the completed Preprocess filter notch baseline:",
            "",
        ]
        for metric_key, warnings in warnings_by_metric.items():
            lines.append(f"{self._tensor_metric_display_name(metric_key)}:")
            lines.extend(f"- {item}" for item in warnings)
            lines.append("")
        lines.append("Continue anyway?")

        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Warning)
        dialog.setWindowTitle("Run Build Tensor")
        dialog.setText("\n".join(lines))
        continue_button = dialog.addButton("Continue", QMessageBox.AcceptRole)
        dialog.addButton("Cancel", QMessageBox.RejectRole)
        dialog.exec()
        return dialog.clickedButton() is continue_button

    def _confirm_trgc_grouped_estimation_warning(self) -> bool:
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Warning)
        dialog.setWindowTitle("TRGC uses multiple estimation groups")
        dialog.setText(TRGC_GROUPED_ESTIMATION_WARNING)
        return_button = dialog.addButton("Return", QMessageBox.RejectRole)
        continue_button = dialog.addButton("Continue", QMessageBox.AcceptRole)
        dialog.setDefaultButton(return_button)
        dialog.setEscapeButton(return_button)
        dialog.exec()
        return dialog.clickedButton() is continue_button

    def _on_tensor_channels_select(self) -> None:
        metric_key = self._tensor_active_metric_key
        self._commit_active_tensor_panel_to_params()
        if not self._tensor_metric_requires_channel_selector(metric_key):
            self._show_information(
                "Tensor Channels",
                "Channels are only available for power and burst metrics.",
            )
            return
        if not self._tensor_available_channels:
            self._show_warning(
                "Tensor Channels",
                "No channels available for selection.",
            )
            return

        default_channels = self._tensor_default_selected_channels_for_metric(
            metric_key,
            available_channels=self._tensor_available_channels,
        )

        def _save_channel_defaults(chosen_channels: tuple[str, ...]) -> None:
            self._tensor_save_default_channels(chosen_channels)
            metric_defaults = self._tensor_prepare_metric_default_payload(
                metric_key,
                {
                    **self._tensor_metric_params.get(metric_key, {}),
                    "selected_channels": list(chosen_channels),
                },
            )
            self._save_tensor_metric_default_params(metric_key, metric_defaults)
            self.statusBar().showMessage("Tensor channel defaults updated.")

        dialog = self._create_tensor_channel_select_dialog(
            title="Tensor Channels",
            channels=self._tensor_available_channels,
            session_selected=self._tensor_selected_channels_by_metric.get(
                metric_key, ()
            ),
            default_selected=default_channels,
            set_default_callback=_save_channel_defaults,
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted:
            return
        chosen = tuple(dialog.selected_channels)
        self._tensor_selected_channels_by_metric[metric_key] = chosen
        self._mark_record_param_dirty("tensor.selectors")
        if self._tensor_channels_button is not None:
            self._tensor_channels_button.setText(
                self._format_channel_button_text(
                    "Select Channels",
                    chosen,
                    self._tensor_available_channels,
                )
            )
        self._commit_active_tensor_panel_to_params()
        self._validate_active_tensor_draft()
        self._refresh_tensor_metric_indicators_from_draft()

    def _on_tensor_pairs_select(self) -> None:
        metric_key = self._tensor_active_metric_key
        self._commit_active_tensor_panel_to_params()
        mode = self._tensor_metric_pair_mode(metric_key)
        if mode is None:
            self._show_information(
                "Tensor Pairs",
                "Pairs are only available for connectivity metrics.",
            )
            return
        if not self._tensor_available_channels:
            self._show_warning(
                "Tensor Pairs",
                "No channels available for pair selection.",
            )
            return

        directed = mode == "directed"
        session_pairs = self._tensor_selected_pairs_by_metric.get(metric_key, ())
        default_pairs = self._tensor_default_selected_pairs_for_metric(
            metric_key,
            directed=directed,
            available_channels=self._tensor_available_channels,
        )

        def _save_pair_defaults(
            chosen_pairs: tuple[tuple[str, str], ...],
        ) -> None:
            self._tensor_save_default_pairs(chosen_pairs, directed=directed)
            metric_defaults = self._tensor_prepare_metric_default_payload(
                metric_key,
                {
                    **self._tensor_metric_params.get(metric_key, {}),
                    "selected_pairs": [
                        [source, target] for source, target in chosen_pairs
                    ],
                },
            )
            self._save_tensor_metric_default_params(metric_key, metric_defaults)
            self.statusBar().showMessage("Tensor pair defaults updated.")

        dialog = self._create_tensor_pair_select_dialog(
            title="Tensor Pairs",
            channel_names=self._tensor_available_channels,
            session_pairs=session_pairs,
            default_pairs=default_pairs,
            directed=directed,
            set_default_callback=_save_pair_defaults,
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted:
            return
        chosen = self._filter_tensor_pairs(
            dialog.selected_pairs,
            available_channels=self._tensor_available_channels,
            directed=directed,
        )
        self._tensor_selected_pairs_by_metric[metric_key] = chosen
        self._mark_record_param_dirty("tensor.selectors")
        self._refresh_tensor_pair_button_text()
        self._commit_active_tensor_panel_to_params()
        self._validate_active_tensor_draft()
        self._refresh_tensor_metric_indicators_from_draft()

    @staticmethod
    def _tensor_metric_advanced_keys(metric_key: str) -> tuple[str, ...]:
        if metric_key == "raw_power":
            return (
                "method",
                "min_cycles",
                "max_cycles",
                "mt_time_bandwidth_product",
                "mt_min_cycles",
                "mt_max_cycles",
                "notches",
                "notch_radii",
            )
        if metric_key == "periodic_aperiodic":
            return (
                "method",
                "min_cycles",
                "max_cycles",
                "mt_time_bandwidth_product",
                "mt_min_cycles",
                "mt_max_cycles",
                "freq_smooth_enabled",
                "freq_smooth_sigma",
                "time_smooth_enabled",
                "time_smooth_kernel_size",
                "aperiodic_mode",
                "peak_width_limits_hz",
                "max_n_peaks",
                "min_peak_height",
                "peak_threshold",
                "fit_qc_threshold",
                "fit_qc",
                "notches",
                "notch_radii",
            )
        if metric_key in TENSOR_UNDIRECTED_METRIC_KEYS:
            return (
                "method",
                "mt_time_bandwidth_product",
                "mt_min_cycles",
                "mt_max_cycles",
                "min_cycles",
                "max_cycles",
                "notches",
                "notch_radii",
            )
        if metric_key == "trgc":
            return (
                "method",
                "mt_time_bandwidth_product",
                "mt_min_cycles",
                "mt_max_cycles",
                "min_cycles",
                "max_cycles",
                "gc_lag_ms",
                "group_by_samples",
                "round_ms",
                "notches",
                "notch_radii",
            )
        if metric_key == "psi":
            return (
                "method",
                "mt_time_bandwidth_product",
                "mt_min_cycles",
                "mt_max_cycles",
                "min_cycles",
                "max_cycles",
                "notches",
                "notch_radii",
            )
        if metric_key == "burst":
            return (
                "thresholds_source_path",
                "thresholds",
                "boundary_isolated_filter",
                "method",
                "hilbert_filter_method",
                "freq_step_hz",
                "morlet_n_cycles",
                "mt_n_cycles",
                "mt_time_bandwidth_product",
                "hilbert_edge_tolerance_pct",
                "min_cycles",
                "max_cycles",
                "notches",
                "notch_radii",
            )
        return ()

    def _on_tensor_metric_advance(self) -> None:
        metric_key = self._tensor_active_metric_key
        self._commit_active_tensor_panel_to_params()
        session_params = dict(self._tensor_metric_params.get(metric_key, {}))
        default_params = self._tensor_effective_metric_defaults(
            metric_key,
            context=self._record_context(),
            available_channels=self._tensor_available_channels,
        )

        def _validate_metric_params(full_params: dict[str, Any]) -> str | None:
            context = self._record_context()
            if context is None:
                raise ValueError("Select a record before saving Tensor parameters.")
            prepared = self._tensor_prepare_metric_default_payload(
                metric_key,
                full_params,
            )
            with run_log_read_snapshot():
                plan = prepare_metric_plan_inputs(
                    tensor_service,
                    context,
                    metric_key=metric_key,
                    metric_label=self._tensor_metric_display_name(metric_key),
                    metric_params=prepared,
                    allow_empty_selectors=metric_key == "trgc",
                )
                if metric_key != "trgc":
                    return None
                lag_range = preview_trgc_lag_range(context, plan.metric_params)
            if lag_range is None:
                return None
            low, high = (f"{value:.2f}" for value in lag_range)
            return f"{low} ms" if low == high else f"{low}–{high} ms"

        def _validate_notch_bounds(params):
            if not params.get("notches"):
                return
            if (
                metric_key == "burst"
                and params.get("notch_interp_method", "none") != "none"
            ):
                validate_burst_notch_bounds(
                    params, *load_tensor_frequency_defaults(self._record_context())[:2]
                )
            elif metric_key == "periodic_aperiodic":
                validate_periodic_aperiodic_notch_bounds(params)
            elif metric_key == "trgc":
                validate_trgc_notch_bounds(params)

        def _save_metric_defaults(full_params: dict[str, Any]) -> None:
            prepared = self._tensor_prepare_metric_default_payload(
                metric_key, full_params
            )
            self._save_tensor_metric_default_params(metric_key, prepared)
            self.statusBar().showMessage("Tensor metric defaults updated.")

        burst_baseline_annotations: tuple[str, ...] = ()
        if metric_key == "burst":
            context = self._record_context()
            if context is not None:
                loaded_labels = self._load_burst_baseline_annotation_labels_runtime(
                    context
                )
                if isinstance(loaded_labels, list):
                    burst_baseline_annotations = tuple(
                        str(item).strip() for item in loaded_labels if str(item).strip()
                    )
        dialog = self._create_tensor_metric_advance_dialog(
            metric_key=metric_key,
            metric_label=self._tensor_metric_display_name(metric_key),
            session_params=session_params,
            default_params=default_params,
            burst_baseline_annotations=burst_baseline_annotations,
            mask_edge_effects=(
                bool(self._tensor_mask_edge_checkbox.isChecked())
                if self._tensor_mask_edge_checkbox is not None
                else True
            ),
            set_default_callback=_save_metric_defaults,
            validate_callback=_validate_metric_params,
            validate_notch_bounds_callback=_validate_notch_bounds,
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted:
            return
        payload = dialog.selected_params or {}
        self._apply_tensor_metric_payload(metric_key, payload)
        if self._tensor_metric_requires_channel_selector(metric_key) or (
            self._tensor_metric_pair_mode(metric_key) is not None
        ):
            self._mark_record_param_dirty("tensor.selectors")
        self._mark_record_param_dirty("tensor.metric_params")
        context = self._record_context()
        self._refresh_tensor_editor_controls(context)
        self._refresh_tensor_metric_indicators_from_draft()
        if context is not None and getattr(dialog, "selected_action", "save") == "save":
            try:
                warnings = self._tensor_metric_notch_warnings(
                    context,
                    metric_key,
                    dict(self._tensor_metric_params.get(metric_key, {})),
                )
            except ValueError:
                warnings = []
            self._show_tensor_metric_notch_warning(metric_key, warnings)

    def _refresh_tensor_bands_button_text(self) -> None:
        if self._tensor_bands_configure_button is None:
            return
        metric_key = self._tensor_active_metric_key
        if metric_key not in {"psi", "burst"}:
            self._tensor_bands_configure_button.setText("Bands Configure...")
            return
        params = self._tensor_metric_params.get(metric_key, {})
        bands = self._normalize_tensor_bands_rows(params.get("bands"))
        self._tensor_bands_configure_button.setText(
            f"Bands Configure... ({len(bands)})"
        )

    def _on_tensor_bands_configure(self) -> None:
        metric_key = self._tensor_active_metric_key
        self._commit_active_tensor_panel_to_params()
        if metric_key not in {"psi", "burst"}:
            self._show_information(
                "Bands Configure",
                "Bands are only editable for PSI and Burst.",
            )
            return
        params = dict(self._tensor_metric_params.get(metric_key, {}))
        current_bands = self._normalize_tensor_bands_rows(params.get("bands"))
        if "bands" not in params:
            current_bands = self._load_tensor_metric_bands_defaults(metric_key)
        default_params = self._tensor_effective_metric_defaults(
            metric_key,
            context=self._record_context(),
            available_channels=self._tensor_available_channels,
        )
        default_bands = self._normalize_tensor_bands_rows(default_params.get("bands"))
        if not default_bands:
            default_bands = self._load_tensor_metric_bands_defaults(metric_key)

        def _save_bands_defaults(
            chosen_bands: tuple[dict[str, float | str], ...],
        ) -> None:
            metric_defaults = self._tensor_prepare_metric_default_payload(
                metric_key,
                {
                    **self._tensor_metric_params.get(metric_key, {}),
                    "bands": [dict(item) for item in chosen_bands],
                },
            )
            self._save_tensor_metric_default_params(metric_key, metric_defaults)
            self.statusBar().showMessage("Tensor bands defaults updated.")

        dialog = TensorBandsConfigureDialog(
            title=f"{self._tensor_metric_display_name(metric_key)} Bands",
            current_bands=tuple(dict(item) for item in current_bands),
            default_bands=tuple(dict(item) for item in default_bands),
            set_default_callback=_save_bands_defaults,
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted:
            return
        params["bands"] = [dict(item) for item in dialog.selected_bands]
        self._tensor_metric_params[metric_key] = params
        self._refresh_tensor_bands_button_text()
        self._mark_record_param_dirty("tensor.metric_params")
        self._validate_active_tensor_draft()
        self._refresh_tensor_metric_indicators_from_draft()
