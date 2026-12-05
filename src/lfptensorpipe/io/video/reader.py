"""Verify a CFR presentation grid and decode exact images on that grid."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class StreamInfo:
    codec: str
    width: int
    height: int
    avg_frame_rate: str
    time_base: str
    start_time_s: float
    frame_count: int
    duration_s: float
    is_cfr: bool
    rotation_deg: int


@dataclass(frozen=True)
class VideoProbe:
    path: Path
    size_bytes: int
    stream: StreamInfo
    pts: tuple[int, ...]
    key_pts: tuple[int, ...]
    mtime_ns: int | None = None
    key_seek_stamps: tuple[tuple[int, int], ...] = ()


def _rate_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def probe_video(path: Path) -> VideoProbe:
    """Index presentation timestamps by demux and inspect the first decoded image."""
    import av

    path = Path(path).expanduser().resolve()
    if path.name.startswith("._"):
        raise ValueError(f"AppleDouble sidecar is not a video: {path}")
    file_stat = path.stat()
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError(f"No video stream in {path}")
            stream = container.streams.video[0]
            rate = stream.average_rate or stream.guessed_rate
            base = stream.time_base
            if rate is None or rate <= 0 or base is None or base <= 0:
                raise ValueError(
                    f"Cannot establish a positive video frame rate: {path}"
                )
            pts = []
            keys = []
            seek_stamps = []
            first = None
            for packet in container.demux(stream):
                if first is None:
                    frames = packet.decode()
                    if frames:
                        first = frames[0]
                if packet.size and packet.is_keyframe and packet.pts is not None:
                    seek_stamps.append((packet.pts, min(packet.pts, packet.dts) if packet.dts is not None else packet.pts))
                if not packet.size or packet.is_discard:
                    continue
                if packet.pts is None:
                    raise ValueError(
                        f"Cannot verify CFR: missing presentation timestamp in {path}"
                    )
                pts.append(packet.pts)
                if packet.is_keyframe:
                    keys.append(packet.pts)
            pts.sort()
            if first is None or len(pts) < 2 or first.pts != pts[0]:
                raise ValueError(
                    f"Cannot verify the display-order frame grid in {path}"
                )
            # Work in units of the rational frame step denominator to keep the
            # one-tick (at most one millisecond) comparison exact.
            step = 1 / (base * rate)
            tolerance = int(step.denominator * min(1, Fraction(1, 1000) / base))
            for index, stamp in enumerate(pts):
                error = (stamp - pts[0]) * step.denominator - index * step.numerator
                if (index and stamp <= pts[index - 1]) or abs(error) > tolerance:
                    raise ValueError(
                        f"Variable frame rate or inconsistent timestamps: {path}"
                    )
            try:
                rotation = first.rotation or int(float(stream.metadata.get("rotate", 0)))
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid display rotation in {path}") from exc
            info = StreamInfo(
                stream.codec_context.name,
                first.width,
                first.height,
                _rate_text(rate),
                _rate_text(base),
                float(pts[0] * base),
                len(pts),
                float(len(pts) / rate),
                True,
                rotation,
            )
    except av.FFmpegError as exc:
        raise ValueError(f"Cannot read video {path}: {exc}") from exc
    return VideoProbe(
        path,
        file_stat.st_size,
        info,
        tuple(pts),
        tuple(sorted(keys)),
        file_stat.st_mtime_ns,
        tuple(sorted(seek_stamps)),
    )


class VideoFrameReader:
    """Own one decoder on its calling thread; retained arrays own their pixels."""

    def __init__(self, probe: VideoProbe):
        import av

        self.probe = probe
        self.container = av.open(str(probe.path))
        try:
            if not self.container.streams.video:
                raise ValueError(f"No video stream in {probe.path}")
            self.stream = self.container.streams.video[0]
            self.stream.thread_type = "AUTO"
            self._frames = self.container.decode(self.stream)
        except BaseException:
            self.container.close()
            raise
        self._seek_stamps = dict(probe.key_seek_stamps)
        self._last = -1

    def close(self) -> None:
        self.container.close()

    def _key_index(self, index: int) -> int:
        pos = bisect_right(self.probe.key_pts, self.probe.pts[index]) - 1
        if pos < 0:
            return 0
        return bisect_left(self.probe.pts, self.probe.key_pts[pos])

    def _images(self, start: int, end: int):
        key = self._key_index(start)
        last = self._last
        self._last = None
        if last is None or start <= last or last + 1 < key:
            stamp = self.probe.pts[key]
            first_seek = self.probe.key_seek_stamps[0][1] if self.probe.key_seek_stamps else stamp
            self.container.seek(self._seek_stamps.get(stamp, min(stamp, first_seek)),
                                stream=self.stream, backward=True)
            self._frames = self.container.decode(self.stream)
        expected = start
        for frame in self._frames:
            stamp = frame.pts
            if stamp is None or stamp < self.probe.pts[expected]:
                continue
            if stamp != self.probe.pts[expected]:
                break
            image = self._rgb(frame)
            self._last = expected
            yield expected, image
            if expected == end:
                return
            self._last = None
            expected += 1
        raise ValueError(f"Could not decode frame {expected} in {self.probe.path}")

    def _rgb(self, frame) -> np.ndarray:
        scale = min(1.0, 1280 / max(frame.width, frame.height))
        image = frame.to_ndarray(
            format="rgb24",
            width=max(1, round(frame.width * scale)),
            height=max(1, round(frame.height * scale)),
        )
        angle = self.probe.stream.rotation_deg
        if angle % 90 == 0:
            return np.ascontiguousarray(np.rot90(image, (angle // 90) % 4))
        from PIL import Image

        rotated = Image.fromarray(image).rotate(
            angle, Image.Resampling.BILINEAR, expand=True
        )
        rotated.thumbnail((1280, 1280))
        return np.asarray(rotated)

    def read_frame(self, index: int) -> np.ndarray:
        if not 0 <= index < len(self.probe.pts):
            raise IndexError(index)
        return next(self._images(index, index))[1]

    def reverse_chunk(self, target: int) -> dict[int, np.ndarray]:
        if not 0 <= target < len(self.probe.pts):
            raise IndexError(target)
        start = max(self._key_index(target), target - 49)
        return dict(self._images(start, target))
