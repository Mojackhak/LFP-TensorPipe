from __future__ import annotations

import datetime as dt
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lfptensorpipe.io.source_metadata import SourceMetadata, SourceRecording

from ._packets import packet_timeline

VENDOR_NAME = "Medtronic"
SECTION_NAME = "BrainSenseTimeDomain"
MICROVOLTS_TO_VOLTS = 1e-6
CANONICAL_CHANNEL_RE = re.compile(r"^\d+[A-Za-z]*_\d+[A-Za-z]*(_[LR])?$")
_CONTACT_TOKEN_RE = re.compile(r"^\d+[A-Z]*$")
_LETTER_TOKEN_RE = re.compile(r"^[A-Z]+$")

_NUMBER_WORDS: dict[str, str] = {
    "ZERO": "0",
    "ONE": "1",
    "TWO": "2",
    "THREE": "3",
    "FOUR": "4",
    "FIVE": "5",
    "SIX": "6",
    "SEVEN": "7",
    "EIGHT": "8",
    "NINE": "9",
    "TEN": "10",
    "ELEVEN": "11",
    "TWELVE": "12",
    "THIRTEEN": "13",
    "FOURTEEN": "14",
    "FIFTEEN": "15",
}


@dataclass(slots=True)
class ParseError(Exception):
    code: str
    message: str
    vendor: str = VENDOR_NAME
    version: str = "unknown"
    status: str = "error"

    def __post_init__(self) -> None:
        Exception.__init__(self, self.code, self.message)

    def __reduce__(
        self,
    ) -> tuple[
        type[ParseError],
        tuple[str, str, str, str, str],
        dict[str, object],
    ]:
        return (
            type(self),
            (self.code, self.message, self.vendor, self.version, self.status),
            self.__dict__,
        )

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"

    @property
    def report(self) -> dict[str, str]:
        return {
            "vendor": self.vendor,
            "version": self.version,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class _Entry:
    order: int
    run_start_utc: dt.datetime
    sfreq_hz: float
    channel: str
    data_v: np.ndarray
    gaps: tuple[tuple[int, int], ...]
    first_delivery: tuple[int, int] | None

    @property
    def n_times(self) -> int:
        return int(self.data_v.size) + sum(stop - start for start, stop in self.gaps)


@dataclass(frozen=True, slots=True)
class _Run:
    run_start_utc: dt.datetime
    start_sample: int
    n_times: int
    channels: dict[str, _Entry]


# Recording-relative half-open sample bounds, description and channel scope.
_GapSpec = tuple[int, int, str, tuple[str, ...]]


def _require_file_path(paths: dict[str, str], key: str) -> Path:
    raw = paths.get(key)
    if raw is None or not str(raw).strip():
        raise ParseError(
            code="PARSE_INPUT_MISSING_KEY",
            message=f"Missing required key in paths: {key}",
        )
    path = Path(str(raw))
    if not path.exists() or not path.is_file():
        raise ParseError(
            code="PARSE_INPUT_FILE_NOT_FOUND",
            message=f"Input file not found: {path}",
        )
    return path


def _load_session_json(file_path: Path) -> dict[str, Any]:
    try:
        with file_path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
    except json.JSONDecodeError as exc:
        raise ParseError(
            code="PARSE_SCHEMA_INVALID",
            message=f"Invalid JSON: {file_path}",
        ) from exc

    if not isinstance(obj, dict):
        raise ParseError(
            code="PARSE_SCHEMA_INVALID",
            message="Top-level JSON must be an object.",
        )
    return obj


def _extract_version(session: dict[str, Any]) -> str:
    raw = session.get("ProgrammerVersion")
    if raw is None:
        return "unknown"
    text = str(raw).strip()
    return text if text else "unknown"


def _parse_iso8601_to_utc(value: Any, *, version: str, field: str) -> dt.datetime:
    raw = str(value).strip()
    if not raw:
        raise ParseError(
            code="PARSE_SCHEMA_INVALID",
            message=f"Missing {field}.",
            version=version,
        )
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        parsed = dt.datetime.fromisoformat(normalized)
    except Exception as exc:
        raise ParseError(
            code="PARSE_SCHEMA_INVALID",
            message=f"Invalid ISO datetime in {field}: {raw!r}",
            version=version,
        ) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def _consume_contact(
    tokens: list[str], start: int, *, version: str, original: str
) -> tuple[str, int]:
    if start >= len(tokens):
        raise ParseError(
            code="PARSE_CHANNEL_MAP_INVALID",
            message=f"Incomplete channel token in {original!r}.",
            version=version,
        )

    token = tokens[start]
    if _CONTACT_TOKEN_RE.fullmatch(token) is None:
        raise ParseError(
            code="PARSE_CHANNEL_MAP_INVALID",
            message=f"Invalid contact token {token!r} in channel {original!r}.",
            version=version,
        )

    contact = token
    idx = start + 1
    while idx < len(tokens) and _LETTER_TOKEN_RE.fullmatch(tokens[idx]) is not None:
        contact = f"{contact}{tokens[idx]}"
        idx += 1
    return contact, idx


def _normalize_channel_name(value: Any, *, version: str) -> str:
    original = str(value).strip()
    if not original:
        raise ParseError(
            code="PARSE_CHANNEL_MAP_INVALID",
            message="Missing Channel value.",
            version=version,
        )

    text = original.upper()
    side: str | None = None
    for suffix, mapped in (("_LEFT", "L"), ("_RIGHT", "R"), ("_L", "L"), ("_R", "R")):
        if text.endswith(suffix):
            side = mapped
            text = text[: -len(suffix)]
            break

    text = text.replace("_AND_", "_")
    raw_tokens = [tok for tok in re.split(r"[_\s]+", text) if tok and tok != "AND"]
    mapped_tokens = [_NUMBER_WORDS.get(tok, tok) for tok in raw_tokens]

    contact_1, idx = _consume_contact(
        mapped_tokens, 0, version=version, original=original
    )
    contact_2, idx = _consume_contact(
        mapped_tokens, idx, version=version, original=original
    )
    if idx != len(mapped_tokens):
        extra = "_".join(mapped_tokens[idx:])
        raise ParseError(
            code="PARSE_CHANNEL_MAP_INVALID",
            message=f"Unsupported extra channel tokens in {original!r}: {extra!r}",
            version=version,
        )

    out = f"{contact_1}_{contact_2}"
    if side is not None:
        out = f"{out}_{side}"
    if CANONICAL_CHANNEL_RE.fullmatch(out) is None:
        raise ParseError(
            code="PARSE_CHANNEL_MAP_INVALID",
            message=(
                f"Invalid normalized channel name: {out!r}. "
                "Expected pattern ^\\d+[A-Za-z]*_\\d+[A-Za-z]*(_[LR])?$"
            ),
            version=version,
        )
    return out


def _parse_entries(session: dict[str, Any], *, version: str) -> list[_Entry]:
    section = session.get(SECTION_NAME)
    if not isinstance(section, list) or not section:
        raise ParseError(
            code="PARSE_SCHEMA_INVALID",
            message=f"{SECTION_NAME} must be a non-empty list.",
            version=version,
        )

    entries: list[_Entry] = []
    for order, entry in enumerate(section):
        if not isinstance(entry, dict):
            raise ParseError(
                code="PARSE_SCHEMA_INVALID",
                message=f"{SECTION_NAME}[{order}] must be an object.",
                version=version,
            )

        run_start_utc = _parse_iso8601_to_utc(
            entry.get("FirstPacketDateTime"),
            version=version,
            field="FirstPacketDateTime",
        )

        try:
            sfreq_hz = float(entry["SampleRateInHz"])
        except Exception as exc:
            raise ParseError(
                code="PARSE_SCHEMA_INVALID",
                message=f"Invalid SampleRateInHz at {SECTION_NAME}[{order}].",
                version=version,
            ) from exc
        if sfreq_hz <= 0:
            raise ParseError(
                code="PARSE_SCHEMA_INVALID",
                message=f"SampleRateInHz must be > 0 at {SECTION_NAME}[{order}].",
                version=version,
            )
        if not np.isfinite(sfreq_hz):
            raise ParseError(
                code="PARSE_SCHEMA_INVALID",
                message=(
                    f"SampleRateInHz must be finite and > 0 at {SECTION_NAME}[{order}]."
                ),
                version=version,
            )

        if "Gain" not in entry:
            raise ParseError(
                code="PARSE_SCHEMA_INVALID",
                message=f"Missing Gain at {SECTION_NAME}[{order}].",
                version=version,
            )
        try:
            float(entry["Gain"])
        except Exception as exc:
            raise ParseError(
                code="PARSE_SCHEMA_INVALID",
                message=f"Invalid Gain at {SECTION_NAME}[{order}].",
                version=version,
            ) from exc

        channel = _normalize_channel_name(entry.get("Channel"), version=version)
        td = entry.get("TimeDomainData")
        if not isinstance(td, list) or len(td) == 0:
            raise ParseError(
                code="PARSE_SCHEMA_INVALID",
                message=f"TimeDomainData must be a non-empty list at {SECTION_NAME}[{order}].",
                version=version,
            )
        try:
            data_uV = np.asarray(td, dtype=float)
        except Exception as exc:
            raise ParseError(
                code="PARSE_SCHEMA_INVALID",
                message=f"Non-numeric TimeDomainData at {SECTION_NAME}[{order}].",
                version=version,
            ) from exc
        if data_uV.ndim != 1 or data_uV.size == 0:
            raise ParseError(
                code="PARSE_SCHEMA_INVALID",
                message=(
                    "TimeDomainData must be a non-empty one-dimensional list "
                    f"at {SECTION_NAME}[{order}]."
                ),
                version=version,
            )

        try:
            gaps, first_delivery = packet_timeline(entry, int(data_uV.size), sfreq_hz)
        except ValueError as exc:
            raise ParseError(
                code="PARSE_TIMELINE_INVALID",
                message=f"{SECTION_NAME}[{order}] for {channel}: {exc}",
                version=version,
            ) from exc
        entries.append(
            _Entry(
                order=order,
                run_start_utc=run_start_utc,
                sfreq_hz=sfreq_hz,
                channel=channel,
                data_v=data_uV * MICROVOLTS_TO_VOLTS,
                gaps=gaps,
                first_delivery=first_delivery,
            )
        )

    if not entries:
        raise ParseError(
            code="PARSE_SCHEMA_INVALID",
            message=f"No valid entries in {SECTION_NAME}.",
            version=version,
        )
    return entries


def _collect_channel_order(entries: list[_Entry]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for entry in sorted(entries, key=lambda item: item.order):
        if entry.channel in seen:
            continue
        seen.add(entry.channel)
        out.append(entry.channel)
    return out


def _build_runs(
    entries: list[_Entry], *, channel_order: list[str], sfreq_hz: float, version: str
) -> tuple[list[_Run], list[_GapSpec]]:
    grouped: dict[dt.datetime, dict[str, _Entry]] = {}
    for entry in entries:
        channel_map = grouped.setdefault(entry.run_start_utc, {})
        if entry.channel in channel_map:
            raise ParseError(
                code="PARSE_CHANNEL_MAP_INVALID",
                message=f"Duplicate channel {entry.channel!r} within run {entry.run_start_utc.isoformat()}.",
                version=version,
            )
        channel_map[entry.channel] = entry

    sorted_starts = sorted(grouped.keys())
    global_start_utc = sorted_starts[0]
    runs: list[_Run] = []
    gap_specs: list[_GapSpec] = []

    prev_end_sample = 0
    for idx, run_start_utc in enumerate(sorted_starts):
        offset_sec = (run_start_utc - global_start_utc).total_seconds()
        start_sample = int(round(offset_sec * sfreq_hz))
        if start_sample < 0:
            raise ParseError(
                code="PARSE_TIMELINE_INVALID",
                message="Run start time is earlier than global start after sorting.",
                version=version,
            )

        channels = grouped[run_start_utc]
        run_len = max(entry.n_times for entry in channels.values())

        if idx > 0:
            if start_sample < prev_end_sample:
                raise ParseError(
                    code="PARSE_TIMELINE_INVALID",
                    message=(
                        "Run overlap detected: "
                        f"{run_start_utc.isoformat()} starts before previous run ends."
                    ),
                    version=version,
                )
            if start_sample > prev_end_sample:
                gap_specs.append((prev_end_sample, start_sample, "BAD_empty", ()))

        run = _Run(run_start_utc, start_sample, run_len, channels)
        gap_specs.extend(_within_run_gaps(run, channel_order))
        runs.append(run)
        prev_end_sample = start_sample + run_len

    return runs, gap_specs


def _within_run_gaps(run: _Run, channel_order: list[str]) -> list[_GapSpec]:
    # Each endpoint toggles the missing status of that channel. Splitting at
    # these endpoints gives one annotation per interval of identical support.
    endpoints: dict[int, list[str]] = defaultdict(list)
    result: list[_GapSpec] = []
    for name in channel_order:
        entry = run.channels.get(name)
        if entry is None:
            result.append(
                (run.start_sample, run.start_sample + run.n_times, "BAD_empty", (name,))
            )
            continue
        length = entry.n_times
        for start, stop in entry.gaps:
            endpoints[start].append(name)
            endpoints[stop].append(name)
        if length < run.n_times:
            endpoints[length].append(name)
            endpoints[run.n_times].append(name)

    missing: set[str] = set()
    previous = 0
    for boundary in sorted(endpoints):
        if missing:
            scope = (
                ()
                if len(missing) == len(channel_order)
                else tuple(name for name in channel_order if name in missing)
            )
            result.append(
                (
                    run.start_sample + previous,
                    run.start_sample + boundary,
                    "BAD_gap",
                    scope,
                )
            )
        missing.symmetric_difference_update(endpoints[boundary])
        previous = boundary
    return result


def _build_raw(
    runs: list[_Run],
    channel_order: list[str],
    *,
    sfreq_hz: float,
    ch_type: str,
    version: str,
) -> Any:
    import mne

    n_channels = len(channel_order)
    total_n_times = max(run.start_sample + run.n_times for run in runs)
    data = np.zeros((n_channels, total_n_times), dtype=float)
    ch_index = {name: idx for idx, name in enumerate(channel_order)}

    for run in runs:
        for name, entry in run.channels.items():
            dst = data[
                ch_index[name], run.start_sample : run.start_sample + entry.n_times
            ]
            source_start = dest_start = 0
            for start, stop in entry.gaps:
                source_stop = source_start + start - dest_start
                dst[dest_start:start] = entry.data_v[source_start:source_stop]
                source_start, dest_start = source_stop, stop
            dst[dest_start:] = entry.data_v[source_start:]

    try:
        info = mne.create_info(
            ch_names=channel_order, sfreq=sfreq_hz, ch_types=[ch_type] * n_channels
        )
    except (KeyError, ValueError) as exc:
        raise ParseError(
            code="PARSE_SCHEMA_INVALID",
            message=f"Unsupported Medtronic ch_type: {ch_type!r}.",
            version=version,
        ) from exc

    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_meas_date(runs[0].run_start_utc)
    return raw


def _append_gap_annotations(raw: Any, gap_specs: list[_GapSpec]) -> None:
    if not gap_specs:
        return
    import mne

    starts, stops, labels, channels = zip(*gap_specs)
    rate = raw.info["sfreq"]
    raw.set_annotations(
        raw.annotations
        + mne.Annotations(
            np.asarray(starts) / rate,
            (np.asarray(stops) - starts) / rate,
            list(labels),
            ch_names=channels,
            orig_time=raw.annotations.orig_time,
        )
    )


def select_recording(raw: Any, recording: SourceRecording) -> Any:
    """Extract one recording from the original parsed Raw on its source UTC clock."""
    import mne

    rate = float(raw.info["sfreq"])
    start = recording.start_sample
    picks = [raw.ch_names.index(name) for name in recording.channels]
    data = raw.get_data(picks=picks, start=start, stop=start + recording.n_times)
    selected = mne.io.RawArray(data, mne.pick_info(raw.info, picks), verbose=False)
    selected.set_meas_date(recording.start_utc)
    stop = start + recording.n_times
    rows = []
    annotations = raw.annotations
    for i, (onset, duration, label, scope) in enumerate(
        zip(
            annotations.onset,
            annotations.duration,
            annotations.description,
            annotations.ch_names,
        )
    ):
        # A single recording contains only acquired channels and no inter-run time.
        if label == "BAD_empty":
            continue
        left = max(start, round(onset * rate))
        right = min(stop, round((onset + duration) * rate))
        channels = tuple(name for name in scope if name in recording.channels)
        if left >= right or (scope and not channels):
            continue
        if label == "BAD_gap" and len(channels) == len(recording.channels):
            channels = ()
        rows.append(
            (
                (left - start) / rate,
                (right - left) / rate,
                label,
                channels,
                annotations.extras[i],
            )
        )
    if rows:
        onsets, durations, labels, scopes, extras = zip(*rows)
        selected.set_annotations(
            mne.Annotations(
                onsets,
                durations,
                list(labels),
                ch_names=scopes,
                extras=list(extras),
                orig_time=recording.start_utc,
            )
        )
    return selected


def parse(
    paths: dict[str, str],
    options: dict[str, Any] | None = None,
    *,
    source_metadata: SourceMetadata | None = None,
) -> tuple[Any, dict[str, str]]:
    version = "unknown"

    try:
        file_path = _require_file_path(paths, "file_path")
        if file_path.suffix.lower() != ".json":
            raise ParseError(
                code="PARSE_INPUT_FILE_TYPE_MISMATCH",
                message=f"Medtronic file must be .json: {file_path.name}",
            )

        session = _load_session_json(file_path)
        version = _extract_version(session)
        return parse_session(
            session, options=options, source_metadata=source_metadata, version=version
        )
    except ParseError:
        raise
    except Exception as exc:
        raise ParseError(
            code="PARSE_INTERNAL_ERROR",
            message=f"Failed to parse Medtronic record: {exc}",
            version=version,
        ) from exc


def parse_session(
    session: dict[str, Any],
    *,
    options: dict[str, Any] | None = None,
    source_metadata: SourceMetadata | None = None,
    version: str | None = None,
) -> tuple[Any, dict[str, str]]:
    """Parse an already decoded BrainSense session report."""
    version = version or _extract_version(session)

    entries = _parse_entries(session, version=version)
    sfreq_set = {round(entry.sfreq_hz, 8) for entry in entries}
    if len(sfreq_set) != 1:
        raise ParseError(
            code="PARSE_TIMELINE_INVALID",
            message=f"Mixed SampleRateInHz values found: {sorted(sfreq_set)}",
            version=version,
        )
    sfreq_hz = float(next(iter(sfreq_set)))

    channel_order = _collect_channel_order(entries)
    runs, gap_specs = _build_runs(
        entries, channel_order=channel_order, sfreq_hz=sfreq_hz, version=version
    )

    ch_type = "dbs"
    if options is not None and options.get("ch_type") is not None:
        ch_type = str(options.get("ch_type")).strip() or "dbs"

    raw = _build_raw(
        runs,
        channel_order,
        sfreq_hz=sfreq_hz,
        ch_type=ch_type,
        version=version,
    )
    _append_gap_annotations(raw, gap_specs)
    if session.get("BrainSenseLfp"):
        from ._stimulation import append_stimulation

        append_stimulation(raw, session["BrainSenseLfp"], runs, version=version)
    if source_metadata is not None:
        source_metadata.sampling_rate_hz = sfreq_hz
        source_metadata.recordings = tuple(
            SourceRecording(
                number,
                run.run_start_utc,
                run.start_sample,
                run.n_times,
                tuple(name for name in channel_order if name in run.channels),
            )
            for number, run in enumerate(runs, 1)
        )
        for entry in entries:
            source_metadata.labels.setdefault(
                entry.channel,
                str(session[SECTION_NAME][entry.order]["Channel"]).strip(),
            )
    report = {"vendor": VENDOR_NAME, "version": version, "status": "ok"}
    return raw, report
