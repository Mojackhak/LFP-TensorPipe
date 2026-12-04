"""A record-relative, read-only MNE Qt signal pane for the video editor."""

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)
import mne
import pyqtgraph as pg

from lfptensorpipe.app.preproc.service import resolve_preproc_step_source
from lfptensorpipe.gui.shell.preproc_plotting_backend import plot_preproc_raw
from .channel_select import ChannelSelectDialog
from .video_annotation_player import control, event_color


class VideoSignalPane(QWidget):
    seek_requested = Signal(float)

    def __init__(self, context, document):
        super().__init__()
        self.document = document
        self.raw = self.view_raw = self.browser = None
        self.items = []
        self.overlay_data = ([], [], set(), None, [])
        self.playhead = None
        self.programmatic = False
        self.layout_box = QVBoxLayout(self)
        self.layout_box.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        self.label = QLabel("Signal unavailable")
        header.addWidget(self.label)
        header.addStretch()
        self.channels_button = control(
            "Channels...", "Choose signal channels to display.", self.choose_channels
        )
        header.addWidget(self.channels_button)
        self.layout_box.addLayout(header)
        src = resolve_preproc_step_source(context, "annotations")
        self.channels_button.setEnabled(src is not None)
        if src is not None:
            self.raw = mne.io.read_raw_fif(src[1], preload=False, verbose="ERROR")
            self.label.setText(f"Signal: {src[0]}/{src[1].name}")
            channels = [
                ch for ch in document.channels if ch in self.raw.ch_names
            ] or list(self.raw.ch_names)
            try:
                self._build(channels, 0.0, document.signal_duration, 1.0)
            except BaseException:
                self.shutdown()
                raise

    @property
    def support(self):
        return (
            self.raw.n_times / self.raw.info["sfreq"] if self.raw is not None else None
        )

    def _build(self, channels, start, duration, scale):
        self.view_raw = self.raw.copy().pick(channels)
        with mne.viz.use_browser_backend("qt"):
            browser = plot_preproc_raw(
                self.view_raw, title="Signal", show=False, precompute=False
            )
        self.browser = browser
        state = browser.mne
        browser.setWindowFlags(Qt.Widget)
        self.layout_box.addWidget(browser, 1)
        overview = state.overview_bar
        overview.setFixedHeight(max(1, overview.maximumHeight() // 2))
        overview.set_background()
        if overview.bad_line_dict:
            for line in overview.bad_line_dict.values():
                overview.scene().removeItem(line)
            overview.bad_line_dict.clear()
            overview.update_bad_channels()
        # The Qt close handler releases the plot and child windows. Its MNE
        # base hook only writes back Raw edits and global standalone window size.
        browser._close = lambda event=None: None
        browser._save_setting = lambda key, value: None
        for action in state.toolbar.actions():
            if action.text().lower() in {"toggle annotations mode", "settings", "help"}:
                state.toolbar.removeAction(action)
                action.setEnabled(False)
        for key in ("a", "?", "escape"):
            state.keyboard_shortcuts.pop(key, None)

        def disable_trace_clicks(*_):
            for trace in state.traces:
                trace.setClickable(False)

        disable_trace_clicks()
        # The Qt browser creates new trace items at the end of its Y-range slot.
        state.plt.sigYRangeChanged.connect(disable_trace_clicks)
        state.channel_axis.mouseClickEvent = lambda event: event.accept()

        def click(event):
            if event.button() == Qt.LeftButton and not self.programmatic:
                pos = state.viewbox.mapSceneToView(event.scenePos())
                self.seek_requested.emit(float(pos.x()))
            event.accept()

        state.viewbox.mouseClickEvent = click
        self._page(start, duration)
        if scale != 1.0:
            browser.scale_all(step=scale)
        self.document.channels = list(channels)
        self.channels_button.setText(
            f"Channels... ({len(channels)}/{len(self.raw.ch_names)})"
        )
        state.plt.sigXRangeChanged.connect(self._duration_changed)
        self._duration_changed()
        self.set_overlays(*self.overlay_data)
        if self.playhead is not None:
            self.move_playhead(self.playhead, False)

    def _duration_changed(self, *_):
        self.document.signal_duration = float(self.browser.mne.duration)

    def _page(self, start, duration):
        state = self.browser.mne
        duration = min(duration, state.xmax)
        if duration <= 0:
            return
        start = max(0.0, min(start, state.xmax - duration))
        state.plt.setXRange(start, start + duration, padding=0)
        with QSignalBlocker(state.ax_hscroll):
            state.ax_hscroll.update_duration()
            state.ax_hscroll.update_value(state.t_start)

    def move_playhead(self, seconds, follow):
        self.playhead = seconds
        if self.browser is None:
            return
        state = self.browser.mne
        left, right = state.viewbox.viewRange()[0]
        if follow and not left <= seconds <= right:
            self._page(
                seconds if seconds > right else seconds - state.duration, state.duration
            )
        self.programmatic = True
        try:
            if state.vline is None:
                self.browser._add_vline(seconds)
                state.vline.setMovable(False)
                state.vline.label.movable = False
            else:
                state.vline.setPos(seconds)
                state.overview_bar.update_vline()
        finally:
            self.programmatic = False

    def choose_channels(self):
        dialog = ChannelSelectDialog(
            title="Signal channels",
            channels=self.raw.ch_names,
            selected_channels=tuple(self.document.channels),
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted:
            return
        selected = list(dialog.selected_channels)
        if not selected:
            QMessageBox.warning(self, "Signal channels", "Select at least one channel.")
            return
        state = self.browser.mne
        start, duration, scale = state.t_start, state.duration, state.scale_factor
        self._close_browser()
        self._build(selected, start, duration, scale)

    def set_overlays(self, events, names, selected, pending_s, reference):
        self.overlay_data = (events, names, selected, pending_s, reference)
        if self.browser is None:
            return
        plot = self.browser.mne.plt
        for item in self.items:
            plot.removeItem(item)
        self.items.clear()

        def overlay(start, end, color, *, dashed=False, active=False):
            pen = pg.mkPen(
                color,
                width=2 if active else 1,
                style=Qt.DashLine if dashed else Qt.SolidLine,
            )
            if end == start:
                item = pg.InfiniteLine(pos=start, angle=90, pen=pen, movable=False)
            else:
                fill = pg.mkColor(color)
                fill.setAlpha(60 if active else 26)
                item = pg.LinearRegionItem(
                    (start, end), movable=False, brush=fill, pen=pen
                )
            item.setAcceptedMouseButtons(Qt.NoButton)
            item.setZValue(2 if active else -1)
            plot.addItem(item, ignoreBounds=True)
            self.items.append(item)

        for r in reference:
            if r.get("source") != "video":
                start = float(r["onset"])
                overlay(start, start + float(r["duration"]), "#8b8e92", dashed=True)
        for e in events:
            overlay(
                e.onset_s,
                e.offset_s,
                event_color(e.description, names),
                active=e.event_id in selected,
            )
        if pending_s is not None:
            overlay(pending_s, pending_s, "#c04e38", dashed=True, active=True)

    def _close_browser(self):
        if self.browser is not None:
            self.layout_box.removeWidget(self.browser)
            self.browser.close()
            self.browser = None
            self.items.clear()
        if self.view_raw is not None:
            self.view_raw.close()
            self.view_raw = None

    def shutdown(self):
        self._close_browser()
        if self.raw is not None:
            self.raw.close()
            self.raw = None
