"""Recording identities captured while parsing a vendor export."""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import re

MEDTRONIC_STIM_SOURCE = "Medtronic.BrainSenseLfp"
VIDEO_ANNOTATION_SOURCE = "LFPTensorPipe.VideoAnnotation"
_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]+", re.ASCII)


def video_identifier(value: str) -> str:
    """Validate an ID used as a local video revision or event name."""
    if not isinstance(value, str) or not _VIDEO_ID.fullmatch(value):
        raise ValueError(f"Invalid video identifier {value!r}")
    return value


def split_video_reference(ref: str) -> tuple[str, str]:
    if not isinstance(ref, str) or ref.count("/") != 1:
        raise ValueError(f"Invalid video event reference {ref!r}")
    revision, event = ref.split("/")
    return video_identifier(revision), video_identifier(event)


def video_row_provenance(row: dict) -> dict[str, str]:
    """Project optional provenance from an annotation row."""
    if row.get("source") == "video":
        return {"source": "video", "source_ref": row.get("source_ref", "")}
    return {}


@dataclass(frozen=True, slots=True)
class SourceRecording:
    """A recording's sample bounds and acquired channels in the parsed session."""

    number: int
    start_utc: datetime
    start_sample: int
    n_times: int
    channels: tuple[str, ...]


@dataclass
class SourceMetadata:
    """Original source labels keyed by parsed channel name, and sidecars used."""

    labels: dict[str, str] = field(default_factory=dict)
    metadata_file: str | None = None
    marker_file: str | None = None
    sampling_rate_hz: float | None = None
    recordings: tuple[SourceRecording, ...] = ()
    sidecar_paths: tuple[Path, Path | None] | None = None
