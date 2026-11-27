"""Recording identities captured while parsing a vendor export."""

from dataclasses import dataclass, field
from datetime import datetime


MEDTRONIC_STIM_SOURCE = "Medtronic.BrainSenseLfp"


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
