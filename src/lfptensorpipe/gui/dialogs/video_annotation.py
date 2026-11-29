"""Modal editor coordinating video playback, the signal view and imported rows."""

from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from lfptensorpipe.app.path_resolver import PathResolver
from lfptensorpipe.app.preproc.video_annotations import VideoDocument
from .video_annotation_events import VideoEventPane
from .video_annotation_player import VideoPlayer, control
from .video_annotation_signal import VideoSignalPane

VIDEO_FILTER = "Video Files (*.mp4 *.mov *.avi *.mkv *.m4v);;All Files (*)"


class VideoAnnotationDialog(QDialog):
    def __init__(self, context, configure, *, read_only=False):
        super().__init__(configure)
        self.configure = configure
        self.read_only = read_only
        self.context = context
        self.document = VideoDocument(
            PathResolver(context).lfp_root / "video",
            [r["description"] for r in configure.selected_rows],
        )
        self._closed = False
        self._probes = {}
        self.notice = ""
        self.setWindowTitle(f"Video Annotations — {context.subject} / {context.record}")
        self.resize(1400, 900)
        self.setMinimumSize(1100, 700)
        root = QVBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        left = QSplitter(Qt.Vertical)
        split.addWidget(left)
        video = QWidget()
        vl = QVBoxLayout(video)
        vl.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        header.addWidget(QLabel("Video"))
        self.cameras = QComboBox()
        self.cameras.setToolTip("Choose the active camera on the shared frame grid.")
        header.addWidget(self.cameras, 1)
        self.add_button = control(
            "Add Video...",
            "Register constant-frame-rate video files by path.",
            self.add_files,
        )
        self.locate_button = control(
            "Locate...", "Relink the selected video.", self.locate
        )
        self.remove_button = control(
            "Remove", "Unregister this camera from the record.", self.remove
        )
        for button in (self.add_button, self.locate_button, self.remove_button):
            header.addWidget(button)
        vl.addLayout(header)
        self.signal_pane = VideoSignalPane(context, self.document)
        self.player = VideoPlayer()
        vl.addWidget(self.player, 1)
        left.addWidget(video)
        left.addWidget(self.signal_pane)
        left.setSizes([505, 335])
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.events = VideoEventPane(
            self.document, self.player, self.signal_pane.support, read_only, self
        )
        rl.addWidget(self.events, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        rl.addWidget(self.status)
        footer = QHBoxLayout()
        self.import_button = control(
            "Import", "Save and replace the video rows in Configure.", self.import_rows
        )
        self.close_button = control("Close", "Close the video editor.", self.reject)
        self.save_button = control(
            "Save", "Save video registrations and changed annotations.", self.save
        )
        footer.addWidget(self.import_button)
        footer.addStretch()
        footer.addWidget(self.close_button)
        footer.addWidget(self.save_button)
        rl.addLayout(footer)
        split.addWidget(right)
        split.setSizes([830, 550])
        root.addWidget(split)
        self.player.frame_shown.connect(self._frame)
        self.player.state_changed.connect(self.events.update_controls)
        self.player.message.connect(self.tell)
        self.events.message.connect(self.tell)
        self.events.changed.connect(self._changed)
        self.events.selection_changed.connect(self._overlays)
        self.player.strip.selected.connect(self.events.select)
        self.signal_pane.seek_requested.connect(self._seek_signal)
        self.cameras.currentIndexChanged.connect(self.switch_camera)
        self.shortcuts = []
        for key, slot in (
            ("Space", self.player.toggle),
            ("Left", lambda: self.player.step(-1)),
            ("Right", lambda: self.player.step(1)),
            ("Shift+Left", lambda: self.player.step(-10)),
            ("Shift+Right", lambda: self.player.step(10)),
            ("J", lambda: self.player.play(-1, True)),
            ("K", self.player.pause),
            ("L", lambda: self.player.play(1, True)),
            ("[", lambda: self.player.change_speed(-1)),
            ("]", lambda: self.player.change_speed(1)),
            ("M", self.events.mark_button.click),
            ("Escape", self._escape),
            (QKeySequence.StandardKey.Save, self.save_button.click),
        ):
            self._shortcut(key, slot)
        for i in range(9):
            self._shortcut(
                str(i + 1),
                lambda i=i: (
                    self.events.types.setCurrentRow(i)
                    if i < self.events.types.count()
                    else None
                ),
            )
        self._refresh_cameras()
        self._changed()

    def _shortcut(self, key, slot):
        hotkey = QShortcut(QKeySequence(key), self, context=Qt.WindowShortcut)
        hotkey.activated.connect(slot)
        self.shortcuts.append(hotkey)

    def _active(self):
        return next(
            (
                v
                for v in self.document.videos
                if v.video_id == self.document.active_video_id
            ),
            None,
        )

    def _refresh_cameras(self):
        doc = self.document
        with QSignalBlocker(self.cameras):
            self.cameras.clear()
            for entry in doc.videos:
                label = entry.display_name
                if sum(v.display_name == label for v in doc.videos) > 1:
                    label += f" · {Path(entry.path).parent}"
                if not Path(entry.path).is_file():
                    label += " · Missing"
                self.cameras.addItem(label, entry.video_id)
            index = self.cameras.findData(doc.active_video_id)
            self.cameras.setCurrentIndex(max(0, index) if doc.videos else -1)
        self.switch_camera()
        self.events.render()

    def switch_camera(self, *_):
        old_frame = (
            self.player.shown if self.player.shown is not None else self.player.target
        )
        self.document.active_video_id = self.cameras.currentData()
        entry = self._active()
        self.notice = ""
        if entry is None:
            self.player.set_video(None, None)
        elif not Path(entry.path).is_file():
            self.player.set_video(None, None, message=f"Missing · {entry.display_name}")
        else:
            try:
                probe = self._probes.get(entry.video_id)
                stamp = Path(entry.path).stat().st_mtime_ns
                if probe is None or probe.mtime_ns != stamp:
                    self.player.set_video(None, None, message="Loading…")
                    self.player.worker.command("forget", entry.video_id)
                    probe = self.player.inspect(entry.path)
                    if (
                        probe.stream != entry.stream
                        or probe.size_bytes != entry.size_bytes
                    ):
                        raise ValueError(
                            f"Media changed at {entry.path}. Use Locate... to relink it."
                        )
                    self._probes[entry.video_id] = probe
                self.player.set_video(
                    entry.video_id, probe, old_frame, fps=self.document.frame_grid().fps
                )
            except (OSError, ValueError) as exc:
                self.player.set_video(None, None, message=str(exc))
                self.notice = str(exc)
        self._changed()

    def _choose_files(self):
        return QFileDialog.getOpenFileNames(
            self, "Add Video", str(self.context.project_root), VIDEO_FILTER
        )[0]

    def _choose_location(self, entry):
        return QFileDialog.getOpenFileName(
            self, "Locate Video", str(Path(entry.path).parent), VIDEO_FILTER
        )[0]

    def _accept_replacement(self, action):
        if action == "accept":
            return "keep"
        box = QMessageBox(self)
        box.setWindowTitle("Replace video")
        box.setIcon(QMessageBox.Question)
        descriptions = {
            "confirm": "The selected file differs from the registered video.",
            "confirm_keep": "Replace this camera and keep all events on the shared frame grid?",
            "keep_or_clear": "This replacement uses the same frame rate. Choose what to do with the saved frame bounds.",
            "clear_only": "The replacement uses a different frame rate. Loading it requires clearing the existing events.",
        }
        box.setText(descriptions[action])
        keep = clear = None
        if action != "clear_only":
            label = (
                "Keep Events"
                if action == "keep_or_clear"
                else (
                    "Replace & Keep Events" if action == "confirm_keep" else "Replace"
                )
            )
            keep = box.addButton(label, QMessageBox.AcceptRole)
        if action in ("keep_or_clear", "clear_only"):
            clear = box.addButton("Clear Events & Load", QMessageBox.DestructiveRole)
        cancel = box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(cancel)
        box.exec()
        button = box.clickedButton()
        if keep is not None and button is keep:
            return "keep"
        if clear is not None and button is clear:
            return "clear"
        return "cancel"

    def _register_path(self, path, replacing=None):
        resolved = Path(path).expanduser().resolve()
        if not replacing and any(v.path == str(resolved) for v in self.document.videos):
            return False
        probe = self.player.inspect(resolved)
        action = self.document.registration_action(probe, replacing)
        if action == "duplicate":
            if replacing:
                raise ValueError(f"Already registered: {resolved}")
            return False
        response = self._accept_replacement(action)
        if response == "cancel":
            return False
        if replacing:
            self.player.worker.command("forget", replacing)
        entry = self.document.register(
            probe, replacing, clear_events=response == "clear"
        )
        self._probes[entry.video_id] = probe
        return True

    def add_files(self):
        if self.read_only or self.events.pending:
            return
        paths = self._choose_files()
        if not paths:
            return
        self.player.pause()
        errors = []
        added = False
        for path in paths:
            try:
                added |= self._register_path(path)
            except (OSError, ValueError) as exc:
                errors.append(f"{path}: {exc}")
        if added:
            self._refresh_cameras()
        if errors:
            QMessageBox.warning(self, "Add Video", "\n".join(errors))

    def locate(self):
        entry = self._active()
        if self.read_only or self.events.pending or entry is None:
            return
        path = self._choose_location(entry)
        if path:
            self.player.pause()
            try:
                if self._register_path(path, entry.video_id):
                    self._refresh_cameras()
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Locate Video", str(exc))

    def remove(self):
        entry = self._active()
        if self.read_only or self.events.pending or entry is None:
            return
        self.document.remove_video(entry.video_id)
        self._probes.pop(entry.video_id, None)
        self.player.worker.command("forget", entry.video_id)
        self._refresh_cameras()

    def _seek_signal(self, seconds):
        if self.player.probe:
            self.player.seek(round(seconds * self.player.fps))

    def _frame(self, index):
        self.signal_pane.move_playhead(
            index / self.player.fps, bool(self.player.direction or self.player.follow)
        )
        self.events.update_controls()

    def _overlays(self):
        doc, pane = self.document, self.events
        ids = pane.selected_ids()
        self.player.strip.events = doc.events
        self.player.strip.names = doc.event_types
        self.player.strip.selection = ids
        self.player.strip.update()
        pending = pane.pending
        self.player.view.badge = (
            f"● START {pending[0]} @ f{pending[1]}" if pending else ""
        )
        self.player.view.update()
        self.signal_pane.set_overlays(
            doc.events,
            doc.event_types,
            ids,
            doc.frame_grid().seconds(pending[1]) if pending else None,
            self.configure.selected_rows,
        )

    def _changed(self):
        editing = not self.read_only
        self.add_button.setEnabled(editing and not self.events.pending)
        registered = self._active() is not None
        for button in (self.locate_button, self.remove_button):
            button.setEnabled(editing and registered and not self.events.pending)
        self.import_button.setEnabled(editing)
        self.save_button.setEnabled(editing)
        self.events.update_controls()
        self._overlays()
        self._status()

    def _status(self):
        doc = self.document
        parent_rows = [
            r for r in self.configure.selected_rows if r.get("source") == "video"
        ]

        def signature(rows):
            return {
                (
                    r["source_ref"],
                    r["description"],
                    float(r["onset"]),
                    float(r["duration"]),
                )
                for r in rows
            }

        if not parent_rows:
            sync = "none"
        elif signature(parent_rows) == signature(doc.saved_rows()):
            sync = "current"
        elif all(r["source_ref"].split("/")[0] == doc.revision_id for r in parent_rows):
            sync = "modified"
        else:
            sync = "outdated"
        saved = (
            f"Saved rev {doc.revision_id[:8]} · {doc.saved_at[11:16]} UTC"
            if doc.revision_id
            else "No saved revision"
        )
        parts = [saved]
        if doc.dirty:
            parts.append("Unsaved changes")
        parts.append(f"Configure rows: {sync}")
        if self.notice:
            parts.append(self.notice)
        self.status.setText("   ·   ".join(parts))

    def tell(self, message):
        self.notice = message
        self._status()

    def save(self):
        if self.read_only:
            return False
        try:
            self.document.save()
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Save video annotations", str(exc))
            return False
        self.notice = ""
        self._status()
        return True

    def import_rows(self):
        if self.read_only or (self.document.dirty and not self.save()):
            return
        try:
            rows = self.document.rows_for_import()
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Import video annotations", str(exc))
            return
        self.configure.replace_video_rows(rows)
        self._changed()

    def _escape(self):
        if self.events.pending:
            self.events.cancel()
        else:
            self.reject()

    def _close_choice(self):
        return QMessageBox.question(
            self,
            "Unsaved changes",
            "Save changes to video registrations and events?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Cancel,
        )

    def _finish(self):
        if self._closed:
            return True
        if not self.read_only:
            if self.document.dirty:
                choice = self._close_choice()
                if choice == QMessageBox.Cancel or (
                    choice == QMessageBox.Save and not self.save()
                ):
                    return False
            elif (self.document.directory / "videos.json").exists() and not self.save():
                return False
        self._closed = True
        self.player.shutdown()
        self.signal_pane.shutdown()
        return True

    def done(self, result):
        if self._finish():
            super().done(result)

    def closeEvent(self, event):
        if self._finish():
            super().reject()
            event.accept()
        else:
            event.ignore()
