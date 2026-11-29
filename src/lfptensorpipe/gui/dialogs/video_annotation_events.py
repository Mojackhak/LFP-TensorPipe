"""Event-type selection, frame marking and the saved-event table."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from .video_annotation_player import control, event_color


class EventForm(QDialog):
    def __init__(self, document, event, current_type, frame, can_time, parent):
        super().__init__(parent)
        self.setWindowTitle("Edit event" if event else "Add event")
        self.grid = document.frame_grid()
        self.name = QComboBox()
        self.name.setEditable(True)
        self.name.addItems(document.event_types)
        self.name.setCurrentText(event.description if event else current_type or "")
        self.start = QLineEdit(str(event.onset_frame if event else frame))
        self.end = QLineEdit(str(event.offset_frame if event else frame))
        self.start.setReadOnly(not can_time)
        self.end.setReadOnly(not can_time)
        self.times = QLabel()
        layout = QFormLayout(self)
        layout.addRow("Description", self.name)
        layout.addRow("Start frame", self.start)
        layout.addRow("End frame (inclusive)", self.end)
        layout.addRow(self.times)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        layout.addRow(self.buttons)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        for button in self.buttons.buttons():
            button.setAutoDefault(False)
            button.setDefault(False)
        self.name.currentTextChanged.connect(self._update)
        self.start.textChanged.connect(self._update)
        self.end.textChanged.connect(self._update)
        self._update()

    def _update(self, *_):
        try:
            s, e = int(self.start.text()), int(self.end.text())
            if not 0 <= s <= e:
                raise ValueError
            onset = self.grid.seconds(s)
            offset = self.grid.seconds(e if e == s else e + 1)
            self.times.setText(f"{onset:.3f} s – {offset:.3f} s")
            valid = bool(self.name.currentText().strip())
        except (ValueError, OverflowError):
            self.times.setText("Enter integers with 0 ≤ start ≤ end.")
            valid = False
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(valid)


class VideoEventPane(QWidget):
    changed = Signal()
    selection_changed = Signal()
    message = Signal(str)

    def __init__(self, document, player, support, read_only, parent=None):
        super().__init__(parent)
        self.document = document
        self.player = player
        self.support = support
        self.read_only = read_only
        self.pending = None
        self.setMinimumWidth(380)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(QLabel("Event types"))
        self.types = QListWidget()
        self.types.setViewMode(QListView.IconMode)
        self.types.setMovement(QListView.Static)
        self.types.setMaximumHeight(82)
        self.types.setToolTip("Select a type or press its number key (1–9).")
        root.addWidget(self.types)
        type_row = QHBoxLayout()
        self.new_type = QLineEdit()
        self.new_type.setPlaceholderText("New event type")
        self.new_type.setReadOnly(read_only)
        type_row.addWidget(self.new_type, 1)
        self.add_type_button = control("Add", "Add the event type.", self.add_type)
        self.delete_type_button = control(
            "Delete Type", "Remove an unused event type.", self.delete_type
        )
        type_row.addWidget(self.add_type_button)
        type_row.addWidget(self.delete_type_button)
        root.addLayout(type_row)
        mark_row = QHBoxLayout()
        self.mark_button = control(
            "Mark Start (M)", "Mark the displayed frame while paused.", self.mark
        )
        self.cancel_button = control(
            "Cancel Mark", "Discard the pending onset.", self.cancel
        )
        mark_row.addWidget(self.mark_button)
        mark_row.addWidget(self.cancel_button)
        root.addLayout(mark_row)
        self.pending_label = QLabel()
        root.addWidget(self.pending_label)
        search_row = QHBoxLayout()
        self.count_label = QLabel()
        search_row.addWidget(self.count_label)
        search_row.addStretch()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search events")
        self.search.setToolTip("Filter events by description.")
        search_row.addWidget(self.search)
        root.addLayout(search_row)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            ["Description", "Onset", "Offset", "Duration"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.verticalHeader().hide()
        root.addWidget(self.table, 1)
        actions = QHBoxLayout()
        self.add_button = control(
            "Add Event...",
            "Enter event bounds on the record frame grid.",
            lambda: self.edit(True),
        )
        self.goto_button = control(
            "Go To", "Seek to onset. Hold Shift for the inclusive end frame.", self.goto
        )
        self.onset_button = control(
            "Set Onset",
            "Use the paused frame as the selected event onset.",
            lambda: self.set_bound(True),
        )
        self.offset_button = control(
            "Set Offset",
            "Use the paused frame as the inclusive end.",
            lambda: self.set_bound(False),
        )
        self.edit_button = control(
            "Edit...", "Edit the selected video event.", lambda: self.edit(False)
        )
        self.delete_button = control(
            "Delete", "Remove the selected events.", self.delete
        )
        for button in (
            self.add_button,
            self.goto_button,
            self.onset_button,
            self.offset_button,
            self.edit_button,
            self.delete_button,
        ):
            actions.addWidget(button)
        root.addLayout(actions)
        self.delete_key = QShortcut(
            QKeySequence(Qt.Key_Delete), self.table, context=Qt.WidgetShortcut
        )
        self.delete_key.activated.connect(self.delete_button.click)
        self.table.cellDoubleClicked.connect(lambda *_: self.goto(onset_only=True))
        self.table.itemSelectionChanged.connect(self._selected)
        self.types.currentRowChanged.connect(self.update_controls)
        self.search.textChanged.connect(self.render)
        self.new_type.textChanged.connect(self.update_controls)
        self.render_types()
        self.render()

    def current_type(self):
        item = self.types.currentItem()
        return item.data(Qt.UserRole) if item else None

    def render_types(self, choose=None):
        current = choose or self.current_type()
        self.types.clear()
        for i, name in enumerate(self.document.event_types):
            item = QListWidgetItem((f"{i + 1} " if i < 9 else "") + name)
            item.setData(Qt.UserRole, name)
            item.setForeground(event_color(name, self.document.event_types))
            self.types.addItem(item)
            if name == current:
                self.types.setCurrentItem(item)

    def add_type(self):
        name = self.new_type.text().strip()
        if name and name not in self.document.event_types and not self.read_only:
            self.document.event_types.append(name)
            self.new_type.clear()
            self.render_types(name)
            self.changed.emit()

    def delete_type(self):
        name = self.current_type()
        if name and self.delete_type_button.isEnabled():
            self.document.event_types.remove(name)
            self.render_types()
            self.changed.emit()

    def selected_ids(self):
        return {
            self.table.item(i.row(), 0).data(Qt.UserRole)
            for i in self.table.selectionModel().selectedRows()
        }

    def selected_event(self):
        ids = self.selected_ids()
        if len(ids) == 1:
            return next((e for e in self.document.events if e.event_id in ids), None)
        return None

    def select(self, event_id):
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).data(Qt.UserRole) == event_id:
                self.table.selectRow(row)
                self.table.scrollToItem(self.table.item(row, 0))
                break

    def render(self, *_):
        selected = self.selected_ids()
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        token = self.search.text().casefold()
        for e in sorted(self.document.events, key=lambda e: (e.onset_s, e.offset_s)):
            if token not in e.description.casefold():
                continue
            row = self.table.rowCount()
            self.table.insertRow(row)
            duration = (
                "instant"
                if e.offset_frame == e.onset_frame
                else f"{e.offset_frame - e.onset_frame + 1} f"
            )
            outside = self.support is not None and (
                e.onset_s >= self.support or e.offset_s > self.support
            )
            for col, text in enumerate(
                (
                    e.description,
                    f"{e.onset_s:.3f} s · f{e.onset_frame}",
                    f"{e.offset_s:.3f} s · f{e.offset_frame}",
                    f"{e.duration_s:.3f} s · {duration}",
                )
            ):
                item = QTableWidgetItem(text)
                item.setData(Qt.UserRole, e.event_id)
                if outside:
                    item.setForeground(QColor("#ac5520"))
                    item.setToolTip(
                        "Outside signal support. Apply clips overlapping intervals and omits disjoint events."
                    )
                self.table.setItem(row, col, item)
                if e.event_id in selected:
                    item.setSelected(True)
        self.table.blockSignals(False)
        self.count_label.setText(f"Events ({len(self.document.events)})")
        self._selected()

    def _selected(self):
        self.update_controls()
        self.selection_changed.emit()

    def update_controls(self, *_):
        name = self.current_type()
        frame = self.player.shown
        ready = (
            frame is not None
            and self.player.target == frame
            and not self.player.direction
        )
        editable = not self.read_only
        pending = self.pending
        selected = self.selected_event()
        has_video = self.player.probe is not None
        self.add_type_button.setEnabled(
            editable
            and bool(self.new_type.text().strip())
            and self.new_type.text().strip() not in self.document.event_types
        )
        self.delete_type_button.setEnabled(
            editable
            and bool(name)
            and not any(e.description == name for e in self.document.events)
            and (not pending or pending[0] != name)
        )
        self.mark_button.setText("Mark End (M)" if pending else "Mark Start (M)")
        self.mark_button.setEnabled(
            editable
            and ready
            and bool(pending or name)
            and (not pending or frame >= pending[1])
        )
        self.cancel_button.setEnabled(bool(pending))
        hint = ""
        if pending:
            hint = f"Pending: {pending[0]} · start f{pending[1]} ({self.document.frame_grid().seconds(pending[1]):.3f} s)"
            if self.player.direction:
                hint += " · Pause to mark"
            elif frame is not None and frame < pending[1]:
                hint += " · End must be ≥ start"
        self.pending_label.setText(hint)
        self.add_button.setEnabled(editable and has_video)
        self.goto_button.setEnabled(has_video and selected is not None)
        for button in (self.onset_button, self.offset_button):
            button.setEnabled(editable and ready and selected is not None)
        self.edit_button.setEnabled(editable and selected is not None)
        self.delete_button.setEnabled(editable and bool(self.selected_ids()))

    def mark(self):
        if not self.mark_button.isEnabled():
            return
        if self.pending is None:
            self.pending = (self.current_type(), self.player.shown)
        else:
            name, start = self.pending
            event = self.document.set_event(name, start, self.player.shown)
            self.pending = None
            self.render()
            self.select(event.event_id)
        self.update_controls()
        self.changed.emit()

    def cancel(self):
        self.pending = None
        self.update_controls()
        self.changed.emit()

    def goto(self, checked=False, *, onset_only=False):
        event = self.selected_event()
        if event and self.player.probe:
            end = not onset_only and QApplication.keyboardModifiers() & Qt.ShiftModifier
            self.player.seek(event.offset_frame if end else event.onset_frame)

    def edit(self, new):
        event = None if new else self.selected_event()
        if (
            self.read_only
            or (not new and event is None)
            or (new and self.player.probe is None)
        ):
            return
        form = EventForm(
            self.document,
            event,
            self.current_type(),
            self.player.shown or 0,
            self.player.probe is not None,
            self,
        )
        if form.exec() == QDialog.Accepted:
            updated = self.document.set_event(
                form.name.currentText(),
                int(form.start.text()),
                int(form.end.text()),
                event.event_id if event else None,
            )
            self.render_types(updated.description)
            self.render()
            self.select(updated.event_id)
            self.changed.emit()

    def set_bound(self, onset):
        event = self.selected_event()
        if event and (self.onset_button if onset else self.offset_button).isEnabled():
            start = self.player.shown if onset else event.onset_frame
            end = event.offset_frame if onset else self.player.shown
            if end < start:
                self.message.emit("End frame must be greater than or equal to start.")
                return
            self.document.set_event(event.description, start, end, event.event_id)
            self.render()
            self.changed.emit()

    def delete(self):
        if self.delete_button.isEnabled():
            self.document.delete_events(self.selected_ids())
            self.render()
            self.changed.emit()
