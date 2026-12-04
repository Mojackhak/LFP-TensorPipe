"""Clock-driven transport with one worker owning PyAV and its bounded image cache."""

from collections import OrderedDict, deque
from queue import Empty, SimpleQueue
from threading import Condition, Thread
from time import monotonic
import av

from PySide6.QtCore import (
    QEventLoop,
    QPointF,
    QRectF,
    QSignalBlocker,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lfptensorpipe.io.video.reader import VideoFrameReader, probe_video


def control(text, tooltip, slot):
    button = QPushButton(text)
    button.setToolTip(tooltip)
    button.setAutoDefault(False)
    button.setDefault(False)
    button.clicked.connect(slot)
    return button


def event_color(name, names):
    colors = (
        "#4682c8",
        "#dc7e38",
        "#458963",
        "#a666ac",
        "#c65555",
        "#538d99",
        "#a18639",
        "#6676b3",
    )
    return QColor(
        colors[names.index(name) % len(colors)] if name in names else colors[0]
    )


def time_text(seconds):
    millis = round(seconds * 1000)
    minutes, remainder = divmod(millis, 60000)
    return f"{minutes:02d}:{remainder / 1000:06.3f}"


class DecodeWorker(Thread):
    def __init__(self):
        super().__init__(name="Video annotation decoder", daemon=True)
        self.condition = Condition()
        self.commands = deque()
        self.latest = None
        self.stopping = False
        self.results = SimpleQueue()
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.reader = None
        self.reader_id = None

    def command(self, kind, *args):
        with self.condition:
            if kind == "frame":
                self.latest = (kind, args)
            else:
                if kind == "forget" and self.latest and self.latest[1][1] == args[0]:
                    self.latest = None
                self.commands.append((kind, args))
            self.condition.notify()

    def stop(self):
        with self.condition:
            self.stopping = True
            self.condition.notify()

    def run(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(
                        lambda: self.stopping or self.commands or self.latest
                    )
                    if self.stopping:
                        return
                    if self.commands:
                        kind, args = self.commands.popleft()
                    else:
                        kind, args = self.latest
                        self.latest = None
                if kind == "forget":
                    self._forget(args[0])
                    continue
                try:
                    if kind == "probe":
                        value = probe_video(args[1])
                    else:
                        value = self._frame(*args[1:])
                    self.results.put((kind, args[0], value, None))
                except (OSError, ValueError, av.FFmpegError) as exc:
                    self.results.put((kind, args[0], None, str(exc)))
        finally:
            if self.reader is not None:
                self.reader.close()
            self.cache.clear()

    def _forget(self, video_id):
        if self.reader_id == video_id:
            self.reader.close()
            self.reader = self.reader_id = None
        for key in [k for k in self.cache if k[0] == video_id]:
            self.cache_bytes -= self.cache.pop(key).nbytes

    def _frame(self, video_id, probe, index, backwards):
        key = (video_id, index)
        if key not in self.cache:
            if self.reader_id != video_id:
                if self.reader is not None:
                    self.reader.close()
                self.reader = None
                self.reader_id = None
                self.reader = VideoFrameReader(probe)
                self.reader_id = video_id
            frames = (
                self.reader.reverse_chunk(index)
                if backwards
                else {index: self.reader.read_frame(index)}
            )
            for i, rgb in frames.items():
                item = (video_id, i)
                if item in self.cache:
                    self.cache_bytes -= self.cache.pop(item).nbytes
                self.cache[item] = rgb
                self.cache_bytes += rgb.nbytes
                while self.cache_bytes > 256 * 1024 * 1024:
                    self.cache_bytes -= self.cache.popitem(last=False)[1].nbytes
        self.cache.move_to_end(key)
        return index, self.cache[key]


class FrameView(QWidget):
    def __init__(self):
        super().__init__()
        self.image = QImage()
        self.caption = ""
        self.badge = ""
        self.message = "Add Video..."
        self.setMinimumSize(160, 100)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#16191c"))
        painter.setPen(Qt.white)
        if self.image.isNull():
            painter.drawText(self.rect(), Qt.AlignCenter, self.message)
            return
        size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
        target = QRectF(
            (self.width() - size.width()) / 2,
            (self.height() - size.height()) / 2,
            size.width(),
            size.height(),
        )
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.drawImage(target, self.image)
        for text, right in ((self.caption, False), (self.badge, True)):
            if text:
                width = painter.fontMetrics().horizontalAdvance(text) + 12
                x = self.width() - width - 6 if right else 6
                painter.fillRect(x, 6, width, 23, QColor(0, 0, 0, 170))
                painter.drawText(QPointF(x + 6, 22), text)


class EventStrip(QWidget):
    selected = Signal(str)

    def __init__(self):
        super().__init__()
        self.events = []
        self.names = []
        self.count = 0
        self.selection = set()
        self.setFixedHeight(19)
        self.setToolTip("Click an event to select it.")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().base())
        scale = self.width() / max(1, self.count)
        for e in self.events:
            if e.onset_frame >= self.count:
                continue
            color = event_color(e.description, self.names)
            x = e.onset_frame * scale
            painter.setPen(QPen(color, 3 if e.event_id in self.selection else 1))
            if e.onset_frame == e.offset_frame:
                painter.drawLine(QPointF(x, 2), QPointF(x, 17))
            else:
                painter.setBrush(color.lighter(150))
                painter.drawRect(
                    QRectF(
                        x, 5, max(1, (e.offset_frame + 1 - e.onset_frame) * scale), 9
                    )
                )

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton or not self.count:
            return
        k = event.position().x() * self.count / max(1, self.width())
        tolerance = 4 * self.count / max(1, self.width())
        hits = [
            (max(e.onset_frame - k, k - e.offset_frame, 0), e)
            for e in self.events
            if e.onset_frame < self.count
        ]
        if hits:
            delta, evt = min(
                hits,
                key=lambda pair: (pair[0], pair[1].offset_frame - pair[1].onset_frame),
            )
            if delta <= tolerance:
                self.selected.emit(evt.event_id)


class VideoPlayer(QWidget):
    frame_shown = Signal(int)
    state_changed = Signal()
    message = Signal(str)
    speeds = tuple(round(step / 10, 1) for step in range(1, 101))

    def __init__(self):
        super().__init__()
        self.worker = DecodeWorker()
        self.probe_callback = None
        self.epoch = 0
        self.probe = self.video_id = None
        self.shown = None
        self.target = 0
        self.direction = 0
        self.speed_index = 9
        self.fps = 1.0
        self.anchor_frame = 0
        self.anchor_time = 0.0
        self.follow = True
        self.view = FrameView()
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setToolTip("Seek to a video frame.")
        self.slider.valueChanged.connect(self.seek)
        self.strip = EventStrip()
        self.buttons = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.slider)
        layout.addWidget(self.strip)
        transport = QHBoxLayout()
        for name, tip, slot in (
            ("|◀", "First frame", lambda: self.seek(0)),
            ("−10", "Back ten frames", lambda: self.step(-10)),
            ("−1", "Previous frame", lambda: self.step(-1)),
            ("◀", "Reverse playback", lambda: self._toggle_direction(-1)),
            ("▶", "Forward playback", lambda: self._toggle_direction(1)),
            ("+1", "Next frame", lambda: self.step(1)),
            ("+10", "Forward ten frames", lambda: self.step(10)),
            ("▶|", "Last frame", lambda: self.seek(self.strip.count - 1)),
        ):
            button = control(name, tip, slot)
            self.buttons.append(button)
            transport.addWidget(button)
        self.reverse_button = self.buttons[3]
        self.forward_button = self.buttons[4]
        layout.addLayout(transport)
        options = QHBoxLayout()
        self.speed_label = QLabel("1.0×")
        self.slower_button = control(
            "Slower", "Decrease playback speed", lambda: self.change_speed(-1)
        )
        self.faster_button = control(
            "Faster", "Increase playback speed", lambda: self.change_speed(1)
        )
        options.addWidget(self.slower_button)
        options.addWidget(self.speed_label)
        options.addWidget(self.faster_button)
        options.addStretch()
        options.addWidget(QLabel("Frame"))
        self.frame_box = QSpinBox()
        self.frame_box.setKeyboardTracking(False)
        self.frame_box.setToolTip("Seek to a displayed frame number.")
        self.frame_box.valueChanged.connect(self.seek)
        options.addWidget(self.frame_box)
        self.clock_label = QLabel()
        options.addWidget(self.clock_label)
        layout.addLayout(options)
        self.state_changed.connect(self._sync_transport_buttons)
        self.timer = QTimer(self)
        self.timer.setInterval(12)
        self.timer.timeout.connect(self._tick)
        self.worker.start()
        self.timer.start()
        self.set_video(None, None)

    def inspect(self, path):
        # Continue repaint and decoder delivery while indexing a cold external file.
        loop = QEventLoop(self)
        result = []

        def finish(probe, error):
            result.extend((probe, error))
            loop.quit()

        self.probe_callback = finish
        self.worker.command("probe", None, path)
        loop.exec(QEventLoop.ExcludeUserInputEvents)
        self.probe_callback = None
        if result[1]:
            raise ValueError(result[1])
        return result[0]

    def set_video(self, video_id, probe, index=0, *, fps=None, message="Add Video..."):
        self.epoch += 1
        self.direction = 0
        self.probe, self.video_id = probe, video_id
        self.shown = None
        self.target = 0
        self.view.image = QImage()
        self.view.message = "Loading…" if probe else message
        self.view.update()
        self.strip.count = probe.stream.frame_count if probe else 0
        self.strip.update()
        for control_widget in (*self.buttons, self.slider, self.frame_box):
            control_widget.setEnabled(probe is not None)
        self.clock_label.clear()
        for widget in (self.slider, self.frame_box):
            with QSignalBlocker(widget):
                widget.setRange(0, max(0, self.strip.count - 1))
                widget.setValue(0)
        if probe:
            self.fps = float(fps)
            self.seek(index)
        self.state_changed.emit()

    def _request(self, index, backwards):
        self.target = index
        self.worker.command(
            "frame", self.epoch, self.video_id, self.probe, index, backwards
        )

    def seek(self, index):
        if self.probe is None:
            return
        self.direction = 0
        self.epoch += 1
        actual = min(max(0, index), self.strip.count - 1)
        self.follow = True
        if actual != index:
            self.message.emit(
                f"Requested f{index} · displayed f{actual} on this camera"
            )
        self._request(actual, actual < self.target)
        self.state_changed.emit()

    def step(self, delta):
        self.seek(self.target + delta)

    def pause(self):
        if self.direction:
            self.direction = 0
            self.epoch += 1
            self.target = self.shown if self.shown is not None else self.target
            if self.shown is None:
                self._request(self.target, False)
            self.state_changed.emit()

    def _sync_transport_buttons(self):
        if self.direction < 0:
            self.reverse_button.setText("⏸")
            self.reverse_button.setToolTip("Pause on the displayed frame")
        else:
            self.reverse_button.setText("◀")
            self.reverse_button.setToolTip("Reverse playback")
        if self.direction > 0:
            self.forward_button.setText("⏸")
            self.forward_button.setToolTip("Pause on the displayed frame")
        else:
            self.forward_button.setText("▶")
            self.forward_button.setToolTip("Forward playback")

    def _toggle_direction(self, direction):
        if self.direction == direction:
            self.pause()
        else:
            self.play(direction)

    def change_speed(self, step):
        self.speed_index = min(len(self.speeds) - 1, max(0, self.speed_index + step))
        self.speed_label.setText(f"{self.speeds[self.speed_index]:.1f}×")
        self._anchor()

    def _anchor(self):
        self.anchor_frame = self.shown if self.shown is not None else self.target
        self.anchor_time = monotonic()

    def play(self, direction, accelerate=False):
        if self.probe is None:
            return
        if accelerate and self.direction == direction:
            self.change_speed(1)
        else:
            self.epoch += 1
            self.direction = direction
            self._anchor()
            self._request(self.anchor_frame, direction < 0)
        self.follow = True
        self.state_changed.emit()

    def toggle(self):
        if self.direction:
            self.pause()
        else:
            self.play(1)

    def _tick(self):
        while True:
            try:
                kind, epoch, data, error = self.worker.results.get_nowait()
            except Empty:
                break
            if kind == "probe":
                if self.probe_callback:
                    self.probe_callback(data, error)
                continue
            if epoch != self.epoch:
                continue
            if error:
                self.direction = 0
                self.epoch += 1
                self.shown = None
                self.view.image = QImage()
                self.view.message = error
                self.view.update()
                self.message.emit(error)
                self.state_changed.emit()
                continue
            index, rgb = data
            self.shown = index
            self.view.image = QImage(
                rgb.data,
                rgb.shape[1],
                rgb.shape[0],
                rgb.strides[0],
                QImage.Format_RGB888,
            ).copy()
            time = time_text(index / self.fps)
            self.view.caption = f"f{index} · {time}"
            self.view.update()
            for widget in (self.frame_box, self.slider):
                with QSignalBlocker(widget):
                    widget.setValue(index)
            self.clock_label.setText(
                f"/ {self.strip.count - 1}   {time} / {time_text(self.strip.count / self.fps)}   {self.fps:g} fps"
            )
            self.frame_shown.emit(index)
            self.follow = False
            if (self.direction == 1 and index == self.strip.count - 1) or (
                self.direction == -1 and index == 0
            ):
                self.pause()
        if self.direction:
            elapsed = (monotonic() - self.anchor_time) * self.speeds[self.speed_index]
            desired = self.anchor_frame + self.direction * int(elapsed * self.fps)
            desired = min(self.strip.count - 1, max(0, desired))
            if desired != self.target:
                self._request(desired, self.direction < 0)

    def shutdown(self):
        self.timer.stop()
        self.worker.stop()
        self.worker.join()
