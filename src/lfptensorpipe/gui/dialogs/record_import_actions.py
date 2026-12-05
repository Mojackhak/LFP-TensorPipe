"""Action helpers for the record import dialog."""

from __future__ import annotations

import math
import sys
from typing import Any

from lfptensorpipe.io.pins.brainsense import is_pins_record_filename
from lfptensorpipe.io.source_metadata import MEDTRONIC_STIM_SOURCE, SourceMetadata, SourceRecording
from lfptensorpipe.app.dataset.record_info import RecordProvenance

from .common import (
    MNE_SUPPORTED_RECOMMENDED_EXTENSIONS,
    Path,
    QDialog,
    QFileDialog,
    QMessageBox,
    Qt,
    parse_record_source,
    validate_record_name,
)
from .dataset_types import ParsedImportPreview
from .record_import_state import (
    _invalidate_parse_state,
    _update_confirm_button_state,
    _update_sync_configure_button_state,
)
from .reset_reference import ResetReferenceDialog


def _main_file_filter(dialog, import_type: str) -> str:
    if import_type == "Medtronic":
        return "Medtronic JSON (*.json);;All Files (*.*)"
    if import_type == "PINS":
        return "PINS TXT (EEGRealTime_*.txt);;Text Files (*.txt);;All Files (*.*)"
    if import_type == "Sceneray":
        return "Sceneray CSV (*_uv.csv *_uv_reorg.csv);;CSV Files (*.csv);;All Files (*.*)"
    if import_type == "Legacy (CSV)":
        return "CSV Files (*.csv);;All Files (*.*)"
    ext_tokens = " ".join(f"*{ext}" for ext in MNE_SUPPORTED_RECOMMENDED_EXTENSIONS)
    return f"Recommended ({ext_tokens});;All Files (*.*)"


def _macos_pins_file_filter() -> str:
    # Cocoa combines glob matches with OR. These stems are shorter than the
    # excluded ending or differ at a character in it.
    stems = ("", "a", "ra", "ara", "*[!a]", "*[!r]a", "*[!a]ra", "*[!P]ara", "*[!_]Para")
    recordings = " ".join(f"EEGRealTime_{stem}.txt" for stem in stems)
    return (
        rf"PINS TXT (EEGRealTime_.*(?<!_Para)\.txt$) ({recordings});;"
        "Text Files (*.txt) (*.txt);;"
        "All Files (*.*) (*.*)"
    )


def _on_browse_main_file(dialog) -> None:
    import_type = dialog.selected_import_type
    if sys.platform == "darwin" and import_type == "PINS":
        name_filter = _macos_pins_file_filter()
        options = QFileDialog.HideNameFilterDetails
    else:
        name_filter = _main_file_filter(dialog, import_type)
        options = QFileDialog.Option(0)
    selected, _ = QFileDialog.getOpenFileName(
        dialog,
        "Select source file",
        str(dialog._project_root),
        name_filter,
        options=options,
    )
    if not selected:
        return
    path = Path(selected).expanduser().resolve()
    if import_type == "PINS" and not is_pins_record_filename(path.name):
        QMessageBox.warning(
            dialog,
            "Select PINS recording",
            "Choose an EEGRealTime_*.txt recording. "
            "Use Advanced → Metadata for *_Para.txt.",
        )
        return
    dialog._file_path_edit.setText(str(path))
    if not dialog._record_name_edited and not dialog._record_name_edit.text().strip():
        dialog._record_name_edit.setText(path.stem)
    _invalidate_parse_state(dialog)
    dialog._refresh_input_validation()


def _browse_sidecar(dialog, *, title: str) -> str:
    selected, _ = QFileDialog.getOpenFileName(
        dialog,
        title,
        str(dialog._project_root),
        "Text Files (*.txt);;All Files (*.*)",
    )
    return selected


def _on_browse_metadata(dialog) -> None:
    selected = _browse_sidecar(dialog, title="Select metadata sidecar")
    if not selected:
        return
    dialog._metadata_path_edit.setText(str(Path(selected).expanduser().resolve()))
    _invalidate_parse_state(dialog)
    dialog._refresh_input_validation()


def _on_browse_marker(dialog) -> None:
    selected = _browse_sidecar(dialog, title="Select marker sidecar")
    if not selected:
        return
    dialog._marker_path_edit.setText(str(Path(selected).expanduser().resolve()))
    _invalidate_parse_state(dialog)
    dialog._refresh_input_validation()


def _collect_parse_request(
    dialog,
) -> tuple[str, dict[str, str], dict[str, Any] | None, Path]:
    import_type = dialog.selected_import_type
    file_path_text = dialog._file_path_edit.text().strip()
    if not file_path_text:
        raise ValueError("File Path is required.")
    source_path = Path(file_path_text).expanduser().resolve()
    paths: dict[str, str] = {"file_path": str(source_path)}
    options: dict[str, Any] | None = None

    if import_type == "PINS" and dialog._advanced_check.isChecked():
        metadata = dialog._metadata_path_edit.text().strip()
        marker = dialog._marker_path_edit.text().strip()
        if metadata:
            paths["metadata_path"] = str(Path(metadata).expanduser().resolve())
        if marker:
            paths["marker_path"] = str(Path(marker).expanduser().resolve())
    elif import_type == "Sceneray" and dialog._advanced_check.isChecked():
        metadata = dialog._metadata_path_edit.text().strip()
        if metadata:
            paths["metadata_path"] = str(Path(metadata).expanduser().resolve())
    elif import_type == "Legacy (CSV)":
        sr_text = dialog._csv_sr_edit.text().strip()
        if not sr_text:
            raise ValueError("Sampling rate is required for Legacy (CSV).")
        try:
            sr_val = float(sr_text)
        except Exception as exc:  # noqa: BLE001
            raise ValueError("Sampling rate must be numeric.") from exc
        if not math.isfinite(sr_val) or sr_val <= 0:
            raise ValueError("Sampling rate must be finite and > 0.")
        options = {"sr": sr_val, "unit": dialog._csv_unit_combo.currentText().strip()}

    return import_type, paths, options, source_path


def _show_parse_error(dialog, exc: Exception) -> None:
    code = str(getattr(exc, "code", "PARSE_INTERNAL_ERROR"))
    vendor = str(getattr(exc, "vendor", "unknown"))
    version = str(getattr(exc, "version", "unknown"))
    message = str(getattr(exc, "message", str(exc)))
    title = dialog.ERROR_TITLE_BY_CODE.get(code, "Import Failed")
    popup_body = (
        f"{title}. {message}\n\n"
        f"code: {code}\n"
        f"vendor: {vendor}\n"
        f"version: {version}"
    )
    QMessageBox.warning(dialog, "Import Failed", popup_body)


def _format_parse_result(dialog, preview: ParsedImportPreview) -> str:
    raw = preview.base_raw
    if dialog._sync_check.isChecked() and preview.synced_raw is not None:
        raw = preview.synced_raw
    report = preview.report
    sfreq = float(raw.info["sfreq"]) if raw is not None else 0.0
    duration = float(raw.n_times / sfreq) if sfreq > 0 else 0.0
    lines = [
        f"vendor: {report.get('vendor', 'unknown')}",
        f"version: {report.get('version', 'unknown')}",
        f"status: {report.get('status', 'ok')}",
        f"n_channels: {len(raw.ch_names)}",
        f"sfreq: {sfreq:.2f}",
        f"duration: {duration:.3f} s",
    ]
    if report.get("timeline"):
        lines.append(f"timeline: {report['timeline']}")
    if preview.import_type == "Medtronic":
        count = sum(
            row.get("source") == MEDTRONIC_STIM_SOURCE for row in raw.annotations.extras
        )
        lines.append(f"stimulation intervals: {count}")
    if dialog._sync_check.isChecked():
        if dialog._sync_state is None:
            lines.append("sync: needs config")
        else:
            estimate = dialog._sync_state.estimate
            lines.extend(
                [
                    "sync: ready",
                    f"pairs: {estimate.pair_count}",
                    f"lag: {estimate.lag_s:.6f} s",
                    f"sfreq_sync: {estimate.sfreq_after_hz:.6f}",
                    "figure: summary.png",
                ]
            )
    else:
        lines.append("sync: off")
    return "\n".join(lines)


def _on_parse(dialog) -> None:
    dialog._refresh_input_validation()
    try:
        import_type, paths, options, source_path = _collect_parse_request(dialog)
    except Exception as exc:  # noqa: BLE001
        QMessageBox.warning(dialog, "Import Failed", str(exc))
        return

    try:
        metadata = SourceMetadata()
        raw, report, is_fif_input = parse_record_source(
            import_type=import_type,
            paths=paths,
            options=options,
            source_metadata=metadata,
        )
    except Exception as exc:  # noqa: BLE001
        if import_type == "Medtronic":
            _invalidate_parse_state(dialog)
        _show_parse_error(dialog, exc)
        return

    dialog._medtronic_source = None
    combo = dialog._recording_combo
    combo.clear()
    if import_type == "Medtronic" and metadata.recordings:
        combo.addItem(f"All recordings ({len(metadata.recordings)})")
        rate = float(raw.info["sfreq"])
        for rec in metadata.recordings:
            sides = "/".join(
                side
                for side in ("L", "R")
                if any(ch.endswith("_" + side) for ch in rec.channels)
            )
            label = f"{rec.number:02d} · {rec.start_utc:%H:%M:%S} UTC · {rec.n_times / rate:.3f} s"
            combo.addItem(f"{label} · {sides}" if sides else label)
            combo.setItemData(
                combo.count() - 1,
                f"{rec.start_utc:%Y-%m-%d %H:%M:%S} UTC\n{', '.join(rec.channels)}",
                Qt.ToolTipRole,
            )
        dialog._medtronic_source = (raw, metadata)
    combo.setVisible(dialog._medtronic_source is not None)
    dialog._recording_label.setVisible(dialog._medtronic_source is not None)
    if dialog._medtronic_source is not None:
        combo.setMinimumWidth(combo.sizeHint().width())
    _set_preview(dialog, raw, report, is_fif_input, import_type, source_path, metadata)


def _on_recording_changed(dialog, index: int) -> None:
    if dialog._medtronic_source is None or dialog._parsed is None or index < 0:
        return
    from lfptensorpipe.io.medtronic import select_recording

    full_raw, metadata = dialog._medtronic_source
    recording = metadata.recordings[index - 1] if index else None
    raw = select_recording(full_raw, recording) if recording is not None else full_raw
    preview = dialog._parsed
    _set_preview(
        dialog,
        raw,
        preview.report,
        preview.is_fif_input,
        preview.import_type,
        preview.source_path,
        metadata,
        recording,
    )


def _set_preview(
    dialog,
    raw,
    report,
    is_fif_input,
    import_type,
    source_path,
    metadata,
    recording: SourceRecording | None = None,
) -> None:
    if import_type == "Medtronic":
        dialog._sync_state = None
    current_signature = tuple(str(ch) for ch in raw.ch_names)
    if (
        dialog._parsed_channel_signature
        and current_signature != dialog._parsed_channel_signature
        and dialog._reset_rows
    ):
        dialog._reset_rows = ()
        dialog._reset_summary_label.setText("Configured outputs: 0")
        QMessageBox.warning(
            dialog,
            "Reset Reference",
            "The selected channel list changed. Configure the outputs again.",
        )

    provenance = RecordProvenance.from_parsed(import_type, source_path, raw, metadata)
    if recording is not None:
        provenance.recording_number = recording.number
        provenance.recording_start_utc = recording.start_utc.isoformat().replace("+00:00", "Z")
    old = ((dialog._parsed.source_path, dialog._parsed.provenance) if dialog._parsed else dialog._previous_acquisition)
    if old and old[0] == source_path and old[1] and old[1].import_type == import_type:
        old_inputs = {row.name: row for row in old[1].inputs}
        for row in provenance.inputs:
            previous = old_inputs.get(row.name)
            if previous and previous.source_label == row.source_label:
                for field in ("recording_contact", "reference_contact"):
                    if getattr(previous, field + "_source") == "operator":
                        setattr(row, field, getattr(previous, field))
                        setattr(row, field + "_source", "operator")
    dialog._previous_acquisition = None
    dialog._parsed = ParsedImportPreview(
        base_raw=raw,
        report=report,
        source_path=source_path,
        is_fif_input=bool(is_fif_input),
        import_type=import_type,
        provenance=provenance,
    )
    dialog._acquisition_button.setEnabled(True)
    dialog._parsed_channel_signature = current_signature
    dialog._result_label.setText(_format_parse_result(dialog, dialog._parsed))
    _update_sync_configure_button_state(dialog)
    dialog._set_sync_summary()
    dialog._reset_configure_button.setEnabled(dialog._reset_check.isChecked())
    _update_confirm_button_state(dialog)
    dialog._refresh_input_validation()


def _on_sync_configure(dialog) -> None:
    if dialog._parsed is None:
        return
    sync_dialog = dialog._create_import_sync_dialog(
        raw=dialog._parsed.base_raw,
        current_state=dialog._sync_state,
    )
    if sync_dialog.exec() != QDialog.Accepted:
        return
    state = sync_dialog.selected_state
    if state is None:
        return
    dialog._sync_state = state
    dialog._parsed.synced_raw = dialog._build_import_synced_raw(
        dialog._parsed.base_raw,
        state.estimate,
    )
    dialog._parsed.sync_estimate = state.estimate
    dialog._parsed.sync_state = state
    dialog._parsed.sync_figure_data = (
        state.external_figure_data or state.lfp_figure_data
    )
    dialog._set_sync_summary()
    dialog._result_label.setText(_format_parse_result(dialog, dialog._parsed))
    _update_confirm_button_state(dialog)
    dialog._refresh_input_validation()


def _on_reset_configure(dialog) -> None:
    if dialog._parsed is None:
        return
    channels = tuple(str(ch) for ch in dialog._parsed.raw.ch_names)
    if not channels:
        QMessageBox.warning(dialog, "Reset Reference", "No channels detected.")
        return
    reset_dialog = ResetReferenceDialog(
        channel_names=channels,
        current_rows=dialog._reset_rows,
        default_rows=dialog._load_reset_reference_defaults(),
        set_default_callback=dialog._save_reset_reference_defaults,
        parent=dialog,
    )
    if reset_dialog.exec() != QDialog.Accepted:
        return
    dialog._reset_rows = reset_dialog.selected_rows
    dialog._set_reset_summary()
    _update_confirm_button_state(dialog)
    dialog._refresh_input_validation()


def _on_confirm(dialog) -> None:
    dialog._refresh_input_validation()
    if dialog._parsed is None:
        return
    ok, normalized = validate_record_name(dialog.selected_record_name)
    if not ok:
        QMessageBox.warning(dialog, "Import Failed", normalized)
        return
    if dialog._record_name_is_occupied(normalized):
        occupied_paths = dialog._occupied_paths_for_record(normalized)
        if occupied_paths:
            paths = "\n".join(f"- {path}" for path in occupied_paths)
            message = f"Record name is occupied by:\n{paths}"
        else:
            message = f"Record name already exists: {normalized}"
        QMessageBox.warning(
            dialog,
            "Import Failed",
            message,
        )
        return
    if dialog._reset_check.isChecked() and len(dialog._reset_rows) == 0:
        QMessageBox.warning(
            dialog,
            "Import Failed",
            "Configure at least one output or disable Reset reference.",
        )
        return
    dialog.accept()
