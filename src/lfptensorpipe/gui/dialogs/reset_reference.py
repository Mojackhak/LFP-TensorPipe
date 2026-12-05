"""Reset-reference dialog."""

from __future__ import annotations

from typing import Callable

from .common import (
    ACTION_PAYLOAD_ROLE,
    QAbstractItemView,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    Qt,
    QVBoxLayout,
    QWidget,
    make_action_table_item,
    set_control_validation_error,
)
from .dataset_types import ResetReferenceRow


def _display_endpoint(value: str, *, inverted: bool = False) -> str:
    """Render a reset-reference endpoint for table display."""
    if not value:
        return "-"
    return f"−{value}" if inverted else value


class ResetReferenceDialog(QDialog):
    """Configure reset-reference rows for record import."""

    def __init__(
        self,
        *,
        channel_names: tuple[str, ...],
        current_rows: tuple[ResetReferenceRow, ...],
        default_rows: tuple[ResetReferenceRow, ...] = (),
        set_default_callback: (
            Callable[[tuple[ResetReferenceRow, ...]], None] | None
        ) = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Reset Reference")
        self.resize(680, 390)
        self._channel_names = tuple(channel_names)
        self._set_default_callback = set_default_callback
        self._default_rows = self._normalize_rows(default_rows)
        self._rows: list[ResetReferenceRow] = list(self._normalize_rows(current_rows))

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        top = QWidget()
        top_layout = QHBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(6)
        top_layout.addWidget(QLabel(f"Parsed channels: {len(self._channel_names)}"))
        top_layout.addStretch(1)
        top_layout.addWidget(QLabel("Search"))
        self._search_edit = QLineEdit()
        self._search_edit.textChanged.connect(self._on_search_changed)
        self._search_edit.setToolTip("Filter channels and configured outputs.")
        top_layout.addWidget(self._search_edit)
        root.addWidget(top)

        splitter = QSplitter(Qt.Horizontal)
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(4)
        self._channel_list = QListWidget()
        self._channel_list.itemClicked.connect(self._on_channel_clicked)
        self._channel_list.setToolTip(
            "Select the signal channel first, then the reference channel to subtract."
        )
        left_layout.addWidget(QLabel("Input channels"))
        left_layout.addWidget(self._channel_list, stretch=1)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)
        right_layout.addWidget(QLabel("Configured outputs"))
        self._pair_table = QTableWidget(0, 5)
        self._pair_table.setHorizontalHeaderLabels(
            ["#", "Signal channel", "Reference channel", "Output name", "Action"]
        )
        self._pair_table.verticalHeader().setVisible(False)
        self._pair_table.setSelectionMode(QAbstractItemView.NoSelection)
        self._pair_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._pair_table.cellClicked.connect(self._on_pair_table_clicked)
        self._pair_table.setToolTip("Configured output channels for this import.")
        header = self._pair_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        header.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        right_layout.addWidget(self._pair_table, stretch=1)

        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 4)
        splitter.setSizes([90, 360])
        root.addWidget(splitter, stretch=1)

        draft = QFrame()
        draft_layout = QGridLayout(draft)
        draft_layout.setContentsMargins(0, 0, 0, 0)
        draft_layout.setHorizontalSpacing(6)
        draft_layout.setVerticalSpacing(4)
        draft_layout.setColumnStretch(1, 1)
        draft_layout.addWidget(QLabel("Signal channel"), 0, 0)
        self._draft_anode_edit = QLineEdit()
        self._draft_anode_edit.textChanged.connect(self._on_draft_anode_changed)
        self._draft_anode_edit.setToolTip("The waveform to keep or subtract from.")
        draft_layout.addWidget(self._draft_anode_edit, 0, 1)
        self._draft_anode_invert_button = QPushButton("Invert")
        self._draft_anode_invert_button.setAutoDefault(False)
        self._draft_anode_invert_button.setCheckable(True)
        self._draft_anode_invert_button.setEnabled(False)
        self._draft_anode_invert_button.setToolTip(
            "Negate the signal channel waveform (-Signal)."
        )
        draft_layout.addWidget(self._draft_anode_invert_button, 0, 2)
        draft_layout.addWidget(QLabel("Reference channel"), 1, 0)
        self._draft_cathode_edit = QLineEdit()
        self._draft_cathode_edit.textChanged.connect(self._update_apply_state)
        self._draft_cathode_edit.setToolTip(
            "Subtract this waveform. Used alone, it is sign-reversed."
        )
        draft_layout.addWidget(self._draft_cathode_edit, 1, 1)
        self._draft_cathode_invert_button = QPushButton("Invert")
        self._draft_cathode_invert_button.setAutoDefault(False)
        self._draft_cathode_invert_button.setCheckable(True)
        self._draft_cathode_invert_button.setEnabled(False)
        self._draft_cathode_invert_button.setToolTip(
            "Negate the reference channel waveform before subtraction "
            "(Signal - (-Reference) = Signal + Reference)."
        )
        draft_layout.addWidget(self._draft_cathode_invert_button, 1, 2)
        draft_layout.addWidget(QLabel("Output name"), 2, 0)
        self._draft_name_edit = QLineEdit()
        self._draft_name_edit.textChanged.connect(self._update_apply_state)
        self._draft_name_edit.setToolTip("Name of the imported output channel.")
        draft_layout.addWidget(self._draft_name_edit, 2, 1)
        self._draft_apply_button = QPushButton("Apply")
        self._draft_apply_button.clicked.connect(self._on_apply_draft)
        self._draft_apply_button.setToolTip("Add this output to the configuration.")
        draft_layout.addWidget(self._draft_apply_button, 2, 2)
        root.addWidget(draft)

        footer = QWidget()
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(0, 0, 0, 0)
        footer_layout.setSpacing(6)
        self._clear_draft_button = QPushButton("Clear Draft")
        self._clear_all_button = QPushButton("Clear All")
        self._set_default_button = QPushButton("Set as Default")
        self._restore_default_button = QPushButton("Restore Default")
        self._clear_draft_button.clicked.connect(self._on_clear_draft)
        self._clear_all_button.clicked.connect(self._on_clear_all)
        self._set_default_button.clicked.connect(self._on_set_default)
        self._restore_default_button.clicked.connect(self._on_restore_default)
        self._clear_draft_button.setToolTip("Clear the current draft output.")
        self._clear_all_button.setToolTip("Remove all configured outputs.")
        self._set_default_button.setToolTip("Save configured outputs as defaults.")
        self._restore_default_button.setToolTip("Restore the default outputs.")
        cancel_button = QPushButton("Cancel")
        save_button = QPushButton("Save")
        cancel_button.clicked.connect(self.reject)
        save_button.clicked.connect(self._on_save)
        cancel_button.setToolTip("Discard edits to the current outputs.")
        save_button.setToolTip("Use the configured outputs for this import.")
        footer_layout.addWidget(self._clear_draft_button)
        footer_layout.addWidget(self._clear_all_button)
        footer_layout.addWidget(self._set_default_button)
        footer_layout.addWidget(self._restore_default_button)
        footer_layout.addStretch(1)
        footer_layout.addWidget(cancel_button)
        footer_layout.addWidget(save_button)
        root.addWidget(footer)

        self._render_channels()
        self._render_pairs()
        self._update_apply_state()
        self._update_footer_states()

    @property
    def selected_rows(self) -> tuple[ResetReferenceRow, ...]:
        return tuple(self._rows)

    def _show_warning(self, title: str, message: str) -> int:
        return QMessageBox.warning(self, title, message)

    def _normalize_rows(
        self,
        rows: tuple[ResetReferenceRow, ...],
    ) -> tuple[ResetReferenceRow, ...]:
        valid_channels = set(self._channel_names)
        seen_names: set[str] = set()
        normalized: list[ResetReferenceRow] = []
        for row in rows:
            anode = row.anode.strip()
            cathode = row.cathode.strip()
            name = row.name.strip()
            if not name or (not anode and not cathode):
                continue
            if anode and anode not in valid_channels:
                continue
            if cathode and cathode not in valid_channels:
                continue
            if anode and cathode and anode == cathode:
                continue
            if name in seen_names:
                continue
            seen_names.add(name)
            normalized.append(
                ResetReferenceRow(
                    anode=anode,
                    cathode=cathode,
                    name=name,
                    invert_anode=bool(row.invert_anode) if anode else False,
                    invert_cathode=bool(row.invert_cathode) if cathode else False,
                )
            )
        return tuple(normalized)

    def _on_search_changed(self, _text: str) -> None:
        self._render_channels()
        self._render_pairs()

    def _search_token(self) -> str:
        return self._search_edit.text().strip().lower()

    def _render_channels(self) -> None:
        token = self._search_token()
        draft_anode = self._draft_anode_edit.text().strip()
        self._channel_list.clear()
        for channel in self._channel_names:
            if token and token not in channel.lower():
                continue
            item = QListWidgetItem(channel)
            if channel == draft_anode:
                item.setForeground(Qt.red)
            self._channel_list.addItem(item)

    def _render_pairs(self) -> None:
        token = self._search_token()
        rows: list[ResetReferenceRow] = []
        for row in self._rows:
            if not token:
                rows.append(row)
                continue
            anode_display = _display_endpoint(row.anode, inverted=row.invert_anode)
            cathode_display = _display_endpoint(row.cathode, inverted=row.invert_cathode)
            joined = (
                f"{row.anode} {anode_display} {row.cathode} {cathode_display} "
                f"{row.name}"
            ).lower()
            if token in joined:
                rows.append(row)

        self._pair_table.setRowCount(len(rows))
        for row_idx, row in enumerate(rows, start=0):
            idx_item = QTableWidgetItem(str(row_idx + 1))
            idx_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self._pair_table.setItem(row_idx, 0, idx_item)
            self._pair_table.setItem(
                row_idx,
                1,
                QTableWidgetItem(
                    _display_endpoint(row.anode, inverted=row.invert_anode)
                ),
            )
            self._pair_table.setItem(
                row_idx,
                2,
                QTableWidgetItem(
                    _display_endpoint(row.cathode, inverted=row.invert_cathode)
                ),
            )
            self._pair_table.setItem(row_idx, 3, QTableWidgetItem(row.name))
            self._pair_table.setItem(
                row_idx,
                4,
                make_action_table_item(
                    "Del",
                    (
                        row.anode,
                        row.cathode,
                        row.name,
                        row.invert_anode,
                        row.invert_cathode,
                    ),
                    tool_tip="Delete this output.",
                ),
            )
        set_control_validation_error(
            self._pair_table,
            None if self._rows else "Configure at least one output before import.",
        )
        self._update_footer_states()

    def _on_draft_anode_changed(self, _text: str) -> None:
        self._render_channels()
        self._update_apply_state()

    def _on_channel_clicked(self, item: QListWidgetItem) -> None:
        channel = item.text().strip()
        draft_anode = self._draft_anode_edit.text().strip()
        if not draft_anode:
            self._draft_anode_edit.setText(channel)
            if not self._draft_name_edit.text().strip():
                self._draft_name_edit.setText(channel)
            return
        if channel == draft_anode:
            self._on_clear_draft()
            return
        self._draft_cathode_edit.setText(channel)
        self._update_apply_state()

    def _update_apply_state(self) -> None:
        anode = self._draft_anode_edit.text().strip()
        cathode = self._draft_cathode_edit.text().strip()
        name = self._draft_name_edit.text().strip()
        if not anode:
            self._draft_anode_invert_button.setChecked(False)
        self._draft_anode_invert_button.setEnabled(bool(anode))
        if not cathode:
            self._draft_cathode_invert_button.setChecked(False)
        self._draft_cathode_invert_button.setEnabled(bool(cathode))
        self._draft_apply_button.setEnabled(bool((anode or cathode) and name))
        has_draft = bool(anode or cathode or name)
        set_control_validation_error(
            self._draft_anode_edit,
            (
                "Enter a signal channel or a reference channel."
                if has_draft and not (anode or cathode)
                else None
            ),
        )
        set_control_validation_error(
            self._draft_cathode_edit,
            (
                "Enter a signal channel or a reference channel."
                if has_draft and not (anode or cathode)
                else None
            ),
        )
        set_control_validation_error(
            self._draft_name_edit,
            "Output name is required." if has_draft and not name else None,
        )

    def _update_footer_states(self) -> None:
        has_rows = len(self._rows) > 0
        self._clear_all_button.setEnabled(has_rows)
        self._clear_draft_button.setEnabled(True)
        self._set_default_button.setEnabled(True)
        self._restore_default_button.setEnabled(True)

    def _on_apply_draft(self) -> None:
        anode = self._draft_anode_edit.text().strip()
        cathode = self._draft_cathode_edit.text().strip()
        name = self._draft_name_edit.text().strip()
        if not anode and not cathode:
            self._show_warning(
                "Reset Reference", "Enter a signal channel or a reference channel."
            )
            return
        if not name:
            self._show_warning("Reset Reference", "Output name is required.")
            return
        if anode and anode not in self._channel_names:
            self._show_warning("Reset Reference", f"Unknown signal channel: {anode}")
            return
        if cathode and cathode not in self._channel_names:
            self._show_warning(
                "Reset Reference", f"Unknown reference channel: {cathode}"
            )
            return
        if cathode and cathode == anode:
            self._show_warning(
                "Reset Reference",
                "Signal channel and reference channel must be different.",
            )
            return
        existing_names = {row.name for row in self._rows}
        if name in existing_names:
            self._show_warning(
                "Reset Reference", "Duplicate output channel name is not allowed."
            )
            return
        invert_anode = bool(anode) and self._draft_anode_invert_button.isChecked()
        invert_cathode = bool(cathode) and self._draft_cathode_invert_button.isChecked()
        self._rows.append(
            ResetReferenceRow(
                anode=anode,
                cathode=cathode,
                name=name,
                invert_anode=invert_anode,
                invert_cathode=invert_cathode,
            )
        )
        self._on_clear_draft()
        self._render_pairs()

    def _on_pair_table_clicked(self, row: int, column: int) -> None:
        if column != 4:
            return
        action_item = self._pair_table.item(row, column)
        if action_item is None:
            return
        payload = action_item.data(ACTION_PAYLOAD_ROLE)
        if not isinstance(payload, (tuple, list)) or len(payload) != 5:
            return
        self._on_remove_row(
            ResetReferenceRow(
                anode=str(payload[0]),
                cathode=str(payload[1]),
                name=str(payload[2]),
                invert_anode=bool(payload[3]),
                invert_cathode=bool(payload[4]),
            )
        )

    def _on_remove_row(self, row: ResetReferenceRow) -> None:
        self._rows = [current for current in self._rows if current != row]
        self._render_pairs()

    def _on_clear_draft(self) -> None:
        self._draft_anode_edit.clear()
        self._draft_cathode_edit.clear()
        self._draft_name_edit.clear()
        self._draft_anode_invert_button.setChecked(False)
        self._draft_cathode_invert_button.setChecked(False)
        self._render_channels()
        self._update_apply_state()
        self._update_footer_states()

    def _on_clear_all(self) -> None:
        self._rows = []
        self._render_pairs()
        self._update_footer_states()

    def _on_set_default(self) -> None:
        rows = self.selected_rows
        if not rows:
            self._show_warning(
                "Reset Reference",
                "Configure at least one output before setting defaults.",
            )
            return
        if self._set_default_callback is not None:
            try:
                self._set_default_callback(rows)
            except Exception as exc:  # noqa: BLE001
                self._show_warning(
                    "Reset Reference",
                    f"Failed to save defaults:\n{exc}",
                )
                return
        self._default_rows = rows

    def _on_restore_default(self) -> None:
        self._rows = list(self._default_rows)
        self._on_clear_draft()
        self._render_pairs()

    def _on_save(self) -> None:
        self.accept()
