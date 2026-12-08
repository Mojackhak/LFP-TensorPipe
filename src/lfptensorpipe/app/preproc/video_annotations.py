"""Record-local video registration, event revisions and portable source references."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path, PurePosixPath, PureWindowsPath
from uuid import uuid4

from lfptensorpipe.app.shared.atomic_outputs import AtomicOutputSet
from lfptensorpipe.app.shared.generation_lineage import new_result_generation_id
from lfptensorpipe.app.shared.runlog_store import read_run_log
from lfptensorpipe.app.shared.software_info import software_identity
from lfptensorpipe.io.atomic_file import strict_json_text
from lfptensorpipe.io.source_metadata import split_video_reference, video_identifier
from lfptensorpipe.io.video.reader import StreamInfo, VideoProbe

REGISTRY_SCHEMA = "lfptensorpipe.video_registry"
ANNOTATION_SCHEMA = "lfptensorpipe.video_annotations"
TIME_MAPPING = "video_frame0_equals_record_time_0"
CSV_FIELDS = (
    "description",
    "onset",
    "offset",
    "duration",
    "onset_frame",
    "offset_frame",
    "event_id",
)


@dataclass(frozen=True)
class FrameGrid:
    fps: Fraction

    def matches(self, rate: str) -> bool:
        return abs(self.fps - Fraction(rate)) <= Fraction(1, 1000)

    def seconds(self, k: int) -> float:
        return float(k / self.fps)

    def payload(self) -> dict:
        return {
            "is_cfr": True,
            "avg_frame_rate": f"{self.fps.numerator}/{self.fps.denominator}",
        }


@dataclass(frozen=True)
class VideoEntry:
    video_id: str
    display_name: str
    path: str
    size_bytes: int
    stream: StreamInfo

    @classmethod
    def from_probe(cls, probe: VideoProbe, video_id: str | None = None):
        return cls(
            video_id or uuid4().hex,
            probe.path.name,
            str(probe.path),
            probe.size_bytes,
            probe.stream,
        )

    @classmethod
    def parse(cls, row: dict):
        stream = StreamInfo(**row["stream"])
        if (
            stream.is_cfr is not True
            or Fraction(stream.avg_frame_rate) <= 0
            or Fraction(stream.time_base) <= 0
            or stream.frame_count < 2
            or min(stream.width, stream.height) < 1
            or not all(
                math.isfinite(x) for x in (stream.start_time_s, stream.duration_s)
            )
            or stream.duration_s <= 0
            or not isinstance(stream.rotation_deg, int)
        ):
            raise ValueError("Invalid CFR stream metadata")
        if (
            not isinstance(row["path"], str)
            or not row["path"]
            or not isinstance(row["display_name"], str)
        ):
            raise ValueError("Invalid registered video path or name")
        if type(row["size_bytes"]) is not int or row["size_bytes"] <= 0:
            raise ValueError("Invalid video file size")
        return cls(
            video_identifier(row["video_id"]),
            row["display_name"],
            row["path"],
            row["size_bytes"],
            stream,
        )


@dataclass(frozen=True)
class VideoEvent:
    event_id: str
    description: str
    onset_frame: int
    offset_frame: int
    onset_s: float
    offset_s: float
    duration_s: float

    @classmethod
    def on_grid(
        cls,
        grid: FrameGrid,
        name: str,
        start: int,
        end: int,
        event_id: str | None = None,
    ):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("An event type is required.")
        if type(start) is not int or type(end) is not int or not 0 <= start <= end:
            raise ValueError("Frames must be integers with 0 <= start <= end.")
        onset = grid.seconds(start)
        offset = onset if start == end else grid.seconds(end + 1)
        return cls(
            event_id or uuid4().hex,
            name.strip(),
            start,
            end,
            onset,
            offset,
            offset - onset,
        )

    def csv_row(self) -> dict:
        return {
            "description": self.description,
            "onset": self.onset_s,
            "offset": self.offset_s,
            "duration": self.duration_s,
            "onset_frame": self.onset_frame,
            "offset_frame": self.offset_frame,
            "event_id": self.event_id,
        }


def video_event_rows(events, revision_id: str | None) -> list[dict]:
    return [
        {
            "description": e.description,
            "onset": e.onset_s,
            "duration": e.duration_s,
            "source": "video",
            "source_ref": f"{revision_id}/{e.event_id}",
        }
        for e in sorted(events, key=lambda e: (e.onset_s, e.offset_s))
    ]


def merge_video_rows(existing, video_rows) -> list[dict]:
    return [r for r in existing if r.get("source") != "video"] + sorted(
        video_rows, key=lambda r: r["onset"]
    )


def _read_document(path, parser):
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        return parser(data)
    except (ValueError, KeyError, TypeError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"Invalid video document {path}: {exc}") from exc


def _entries(data):
    if not isinstance(data, list):
        raise ValueError("Expected a video list")
    entries = [VideoEntry.parse(item) for item in data]
    if len({v.video_id for v in entries}) != len(entries) or len(
        {v.path for v in entries}
    ) != len(entries):
        raise ValueError("Duplicate video registration")
    if entries:
        grid = FrameGrid(Fraction(entries[0].stream.avg_frame_rate))
        if any(not grid.matches(v.stream.avg_frame_rate) for v in entries):
            raise ValueError("Incompatible camera frame rates")
    return entries


def _parse_revision(data):
    if (
        data["schema"] != ANNOTATION_SCHEMA
        or data["time_mapping"] != TIME_MAPPING
        or data["interval_end"] != "end_frame_inclusive"
    ):
        raise ValueError("Unknown video annotation format or time grid")
    video_identifier(data["revision_id"])
    if not isinstance(data["saved_at_utc"], str) or not isinstance(
        data["software"], dict
    ):
        raise ValueError("Missing revision identity")
    names = data["event_types"]
    if (
        not isinstance(names, list)
        or not all(isinstance(n, str) and n.strip() for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Invalid event types")
    entries = _entries(data["videos"])
    events = data["events"]
    if not isinstance(events, list) or bool(events) != (data["frame_grid"] is not None):
        raise ValueError("Event frame grid does not match the event list")
    grid = None
    by_id = {}
    if events:
        settings = data["frame_grid"]
        grid = FrameGrid(Fraction(settings["avg_frame_rate"]))
        if (
            grid.fps <= 0
            or settings["is_cfr"] is not True
            or any(not grid.matches(v.stream.avg_frame_rate) for v in entries)
        ):
            raise ValueError("Invalid event frame grid")
        for row in events:
            event = VideoEvent(**row)
            key = video_identifier(event.event_id)
            expected = VideoEvent.on_grid(
                grid, event.description, event.onset_frame, event.offset_frame, key
            )
            if key in by_id or not all(
                math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                for a, b in (
                    (event.onset_s, expected.onset_s),
                    (event.offset_s, expected.offset_s),
                    (event.duration_s, expected.duration_s),
                )
            ):
                raise ValueError(f"Duplicate event or invalid timing for {key}")
            by_id[key] = event
    return data, grid, by_id


def _stored_path(value):
    windows = PureWindowsPath(value)
    if windows.drive or value.startswith("\\"):
        return windows
    return PurePosixPath(value.replace("\\", "/"))


def _recorded_project_roots(directory, project):
    """Recover producer roots from this record's own published output paths."""
    for step in ("raw", "finish"):
        output = directory.parent / "preproc" / step / "raw.fif"
        try:
            receipt = read_run_log(output.with_name("lfptensorpipe_log.json"))
        except (ValueError, OSError):
            # A missing readable origin leaves an external registration eligible for Locate.
            continue
        if not receipt:
            continue
        suffix = output.relative_to(project).parts
        for event in (receipt, *reversed(receipt.get("history", ()))):
            if value := event.get("output_path"):
                stored = _stored_path(value)
                if stored.is_absolute() and (
                    type(stored)(*stored.parts[-len(suffix):]) == type(stored)(*suffix)
                ):
                    root = stored.parents[len(suffix) - 1]
                    yield root
                    software = event.get("software") or receipt.get("software") or {}
                    platform = software.get("platform", "")
                    if platform.startswith(("macOS", "Darwin")):
                        # PyAV stores the resolved path. Darwin's /var and /tmp
                        # links can appear in the very same record's run log.
                        if root.parts[1:2] in (("var",), ("tmp",)):
                            yield PurePosixPath("/private", *root.parts[1:])
                        elif root.parts[1:3] in (("private", "var"), ("private", "tmp")):
                            yield PurePosixPath("/", *root.parts[2:])


def project_video_paths(locations, directory, project):
    """Yield project-relative media names or None for external registrations."""
    paths = [_stored_path(value) for value in locations]
    roots = [project]
    if any(path.is_absolute() and not path.is_relative_to(project) for path in paths):
        roots.extend(dict.fromkeys(_recorded_project_roots(directory, project)))
    for path in paths:
        if path.is_absolute():
            root = next((root for root in roots if path.is_relative_to(root)), None)
            if root is None:
                yield None
                continue
            path = path.relative_to(root)
        if not path.parts or ".." in path.parts or path.anchor:
            raise ValueError(f"Invalid project-relative video path: {path}")
        yield path.as_posix()


class VideoDocument:
    def __init__(self, directory: Path, suggestions=()):
        self.directory = directory
        location = directory.resolve()
        self.project = (
            location.parents[4]
            if location.parts[-5:-3] == ("derivatives", "lfptensorpipe")
            and location.name == "video"
            else None
        )
        self.active_video_id = None
        self.channels = []
        self.signal_duration = 10.0
        self.videos = []
        self.events = []
        self.event_types = []
        self.grid = None
        self.revision_id = None
        self.saved_at = None
        registry = directory / "videos.json"
        saved_registry = (
            _read_document(registry, self._load_registry) if registry.exists() else None
        )
        latest = directory / "annotations.json"
        if latest.exists():
            data, self.grid, by_id = _read_document(latest, _parse_revision)
            self.events = list(by_id.values())
            self.event_types = list(data["event_types"])
            self.revision_id, self.saved_at = data["revision_id"], data["saved_at_utc"]
            if self.grid and any(
                not self.grid.matches(v.stream.avg_frame_rate) for v in self.videos
            ):
                raise ValueError(
                    f"Incompatible registry and event frame grids: {registry}, {latest}"
                )
        self.event_types = list(
            dict.fromkeys(
                [*self.event_types, *suggestions, *(e.description for e in self.events)]
            )
        )
        self._saved_state = self._semantic_state()
        self._saved_registry = saved_registry or self._registry()
        self._saved_videos = tuple(self.videos)

    def _load_registry(self, data):
        if data["schema"] != REGISTRY_SCHEMA:
            raise ValueError("Unknown video registry format")
        self.videos = _entries(data["videos"])
        if self.project is not None:
            paths = project_video_paths(
                (v.path for v in self.videos), self.directory.resolve(), self.project
            )
            self.videos = [
                video if path is None else replace(video, path=str(self.project / path))
                for video, path in zip(self.videos, paths)
            ]
            if len({v.path for v in self.videos}) != len(self.videos):
                raise ValueError("Duplicate video registration in the current project")
        self.active_video_id = data["active_video_id"]
        if self.active_video_id is not None and self.active_video_id not in {
            v.video_id for v in self.videos
        }:
            raise ValueError("Unknown active video")
        self.channels = data["view"]["selected_channels"]
        self.signal_duration = data["view"]["signal_duration_s"]
        if (
            not isinstance(self.channels, list)
            or not all(isinstance(c, str) for c in self.channels)
            or not math.isfinite(self.signal_duration)
            or self.signal_duration <= 0
        ):
            raise ValueError("Invalid video view settings")
        self.channels = list(self.channels)
        return data

    def _registry(self):
        videos = [asdict(v) for v in self.videos]
        if self.project is not None:
            for row in videos:
                path = Path(row["path"])
                if path.is_relative_to(self.project):
                    row["path"] = path.relative_to(self.project).as_posix()
        return {
            "schema": REGISTRY_SCHEMA,
            "active_video_id": self.active_video_id,
            "view": {
                "selected_channels": list(self.channels),
                "signal_duration_s": self.signal_duration,
            },
            "videos": videos,
        }

    def _semantic_state(self):
        return tuple(self.event_types), tuple(self.events)

    def view_changed(self):
        view = self._saved_registry["view"]
        return (
            self.active_video_id != self._saved_registry["active_video_id"]
            or self.channels != view["selected_channels"]
            or self.signal_duration != view["signal_duration_s"]
        )

    @property
    def dirty(self):
        return (
            self._semantic_state() != self._saved_state
            or tuple(self.videos) != self._saved_videos
        )

    def frame_grid(self):
        if self.grid is not None:
            return self.grid
        if not self.videos:
            raise ValueError("Register a video before entering frame numbers.")
        return FrameGrid(Fraction(self.videos[0].stream.avg_frame_rate))

    def registration_action(self, probe, replacing=None):
        others = [v for v in self.videos if v.video_id != replacing]
        if any(v.path == str(probe.path) for v in others):
            return "duplicate"
        rate = probe.stream.avg_frame_rate
        for other in others:
            if not FrameGrid(Fraction(other.stream.avg_frame_rate)).matches(rate):
                raise ValueError(
                    f"Expected CFR {other.stream.avg_frame_rate} fps, got {rate} fps: {probe.path}"
                )
        if others and self.grid is not None and not self.grid.matches(rate):
            raise ValueError(
                f"Expected event grid {self.grid.fps} fps, got {rate} fps: {probe.path}"
            )
        if replacing:
            old = next(v for v in self.videos if v.video_id == replacing)
            if old.size_bytes == probe.size_bytes and old.stream == probe.stream:
                return "accept"
            if not self.events:
                return "confirm"
            if others:
                return "confirm_keep"
        if self.events and not others:
            return "keep_or_clear" if self.grid.matches(rate) else "clear_only"
        return "accept"

    def register(self, probe, replacing=None, *, clear_events=False):
        entry = VideoEntry.from_probe(probe, replacing)
        if replacing:
            self.videos = [entry if v.video_id == replacing else v for v in self.videos]
        else:
            self.videos.append(entry)
        if clear_events:
            self.events.clear()
            self.grid = None
        self.active_video_id = entry.video_id
        return entry

    def remove_video(self, video_id):
        self.videos = [v for v in self.videos if v.video_id != video_id]
        if self.active_video_id == video_id:
            self.active_video_id = self.videos[0].video_id if self.videos else None

    def set_event(self, name, start, end, event_id=None):
        grid = self.frame_grid()
        event = VideoEvent.on_grid(grid, name, start, end, event_id)
        if event_id is None:
            self.events.append(event)
        else:
            idx = next(i for i, e in enumerate(self.events) if e.event_id == event_id)
            self.events[idx] = event
        self.grid = grid
        if event.description not in self.event_types:
            self.event_types.append(event.description)
        return event

    def delete_events(self, ids):
        self.events = [e for e in self.events if e.event_id not in ids]
        if not self.events:
            self.grid = None

    def saved_rows(self):
        return video_event_rows(self._saved_state[1], self.revision_id)

    def rows_for_import(self):
        rows = self.saved_rows()
        _resolve_revisions(rows, self.directory / "revisions")
        return rows

    def save(self):
        directory = self.directory
        registry = self._registry()
        files = {}
        if registry != self._saved_registry and (
            self.videos or (directory / "videos.json").exists()
        ):
            files[directory / "videos.json"] = strict_json_text(registry)
        state = self._semantic_state()
        revision, saved_at = self.revision_id, self.saved_at
        if state != self._saved_state:
            revision = new_result_generation_id()
            snapshot_path = directory / "revisions" / f"{revision}.json"
            if snapshot_path.exists():
                raise FileExistsError(f"Video revision already exists: {snapshot_path}")
            saved_at = datetime.now(timezone.utc).isoformat()
            snapshot = {
                "schema": ANNOTATION_SCHEMA,
                "revision_id": revision,
                "saved_at_utc": saved_at,
                "software": software_identity(),
                "time_mapping": TIME_MAPPING,
                "interval_end": "end_frame_inclusive",
                "frame_grid": self.grid.payload() if self.grid else None,
                "event_types": self.event_types,
                "events": [asdict(e) for e in self.events],
                "videos": registry["videos"],
            }
            files[directory / "annotations.json"] = strict_json_text(snapshot)
            files[snapshot_path] = files[directory / "annotations.json"]
            files[directory / "annotations.csv"] = None
        if files:
            with AtomicOutputSet(files) as outputs:
                for path, content in files.items():
                    staged = outputs.staged_path(path)
                    if content is None:
                        with staged.open("w", newline="", encoding="utf-8") as handle:
                            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
                            writer.writeheader()
                            writer.writerows(e.csv_row() for e in self.events)
                    else:
                        staged.write_text(content, encoding="utf-8")
                outputs.commit()
        self.revision_id, self.saved_at = revision, saved_at
        self._saved_state, self._saved_registry = state, registry
        self._saved_videos = tuple(self.videos)


def recipe_revisions_dir(recipe: Path) -> Path:
    return recipe.with_suffix(".revisions")


def _revision_content(snapshot):
    """Media locations can move while the immutable video and event IDs stay fixed."""
    return {
        **snapshot,
        "videos": [{k: v for k, v in video.items() if k != "path"} for video in snapshot["videos"]],
    }


def _resolve_revisions(rows, directory, supplied=()):
    references: dict[str, set[str]] = {}
    for row in rows:
        if row.get("source") == "video":
            rev, event = split_video_reference(row["source_ref"])
            references.setdefault(rev, set()).add(event)
    result = {}
    missing = {}
    for rev, ids in references.items():
        ref = f"{rev}/{min(ids)}"
        chosen = None
        for root in dict.fromkeys((directory, *supplied)):
            path = root / f"{rev}.json"
            if path.resolve().parent != root.resolve():
                raise ValueError(
                    f"Video reference {ref} leaves its revision directory."
                )
            if not path.exists():
                continue
            try:
                candidate, _, by_id = _read_document(path, _parse_revision)
            except (ValueError, OSError) as exc:
                raise ValueError(
                    f"Cannot resolve video reference {ref}: {exc}"
                ) from exc
            if candidate["revision_id"] != rev or (
                chosen is not None and _revision_content(chosen) != _revision_content(candidate)
            ):
                raise ValueError(f"Conflicting video revision for {ref} in {path}")
            if chosen is None:
                chosen = candidate
        if chosen is None:
            raise ValueError(f"Missing video revision for {ref}")
        absent = ids.difference(by_id)
        if absent:
            raise ValueError(f"Missing video event {rev}/{min(absent)}")
        result[rev] = chosen
        path = directory / f"{rev}.json"
        if not path.exists():
            missing[path] = chosen
    return result, missing


def install_video_revisions(rows, target: Path, supplied=()) -> None:
    """Resolve all references before installing any missing immutable snapshots."""
    _, missing = _resolve_revisions(rows, target, supplied)
    if missing:
        with AtomicOutputSet(missing) as outputs:
            for path, data in missing.items():
                outputs.staged_path(path).write_text(
                    strict_json_text(data), encoding="utf-8"
                )
            outputs.commit()


def export_video_recipe(path: Path, payload: dict, revisions: Path) -> None:
    from lfptensorpipe.io.atomic_file import write_json_atomically

    rows = payload["preprocess"]["annotations"].get("rows", ())
    snapshots, _ = _resolve_revisions(rows, revisions)
    if not snapshots:
        write_json_atomically(path, payload)
        return
    companion = recipe_revisions_dir(path)
    if companion.exists() or companion.is_symlink():
        raise ValueError(
            f"Choose a new export destination. Revision directory exists: {companion}"
        )
    with AtomicOutputSet([companion, path], directory_targets=[companion]) as outputs:
        staged = outputs.staged_path(companion)
        staged.mkdir()
        for rev, data in snapshots.items():
            (staged / f"{rev}.json").write_text(
                strict_json_text(data), encoding="utf-8"
            )
        outputs.staged_path(path).write_text(
            strict_json_text(payload), encoding="utf-8"
        )
        outputs.commit()
