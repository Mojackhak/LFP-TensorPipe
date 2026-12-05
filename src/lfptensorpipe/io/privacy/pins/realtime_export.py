"""De-identification helpers for PINS real-time LFP export bundles."""

from __future__ import annotations

import re
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

PINS_FILENAME_PATTERN = re.compile(
    r"^(?P<prefix>EEGRealTime|RealTimeMarker)"
    r"_(?P<patient>.+?)"
    r"(?:_(?P<rate>\d+Hz))?"
    r"_(?P<timestamp>\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}(?:-\d{3})?)"
    r"(?P<suffix>_Para)?"
    r"(?P<ext>\.txt|\.data)$"
)

TEXT_TIMESTAMP_PATTERN = re.compile(
    r"(?P<label>Sampling start time|EEG sampling start time|Marker start time): "
    r"(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d{3})?)"
)

SERIAL_PATTERNS: dict[str, re.Pattern[str]] = {
    "IPG SN": re.compile(r"(?m)^(IPG SN:\s*)([^\r\n]+)"),
    "PCBA SN": re.compile(r"(?m)^(PCBA SN:\s*)([^\r\n]+)"),
}

TRAILING_DIGITS_PATTERN = re.compile(r"(\d+)$")

PINS_DATA_HEADER_SIZE = 313
PINS_DATA_IPG_SLICE = slice(0x2A, 0x2D)
PINS_DATA_PCBA_SLICE = slice(0x2E, 0x31)
PINS_DATA_TIME_SLICE = slice(0x31, 0x37)


@dataclass(frozen=True)
class PinsDeidConfig:
    """Configuration for PINS export de-identification."""

    patient_token: str = "PATIENT_REDACTED"
    ipg_serial_token: str = "IPG_SERIAL_REDACTED"
    pcba_serial_token: str = "PCBA_SERIAL_REDACTED"
    anchor_datetime: datetime = field(
        default_factory=lambda: datetime(2000, 1, 1, 0, 0, 0)
    )
    include_data_files: bool = True
    ipg_serial_binary: bytes | None = None
    pcba_serial_binary: int | None = None


def deidentify_pins_filename(
    name: str,
    *,
    timestamp_offset: timedelta | None = None,
    config: PinsDeidConfig | None = None,
) -> str:
    """Return a de-identified filename for a recognized PINS export file."""

    cfg = config or PinsDeidConfig()
    match = _match_recognized_filename(name, include_data_files=True)
    if match is None:
        return name

    parts = match.groupdict()
    shifted_timestamp = parts["timestamp"]
    if timestamp_offset is not None:
        raw_ts = parts["timestamp"]
        shifted_timestamp = _format_filename_timestamp(
            _parse_filename_timestamp(raw_ts) + timestamp_offset,
            include_ms=len(raw_ts) == 23,
        )

    segments = [parts["prefix"], cfg.patient_token]
    if parts["rate"]:
        segments.append(parts["rate"])
    segments.append(shifted_timestamp)
    if parts["suffix"]:
        segments.append(parts["suffix"].lstrip("_"))
    return "_".join(segments) + parts["ext"]


def deidentify_pins_text(
    text: str,
    *,
    timestamp_offset: timedelta | None = None,
    config: PinsDeidConfig | None = None,
) -> str:
    """Return de-identified text for a PINS export file."""

    cfg = config or PinsDeidConfig()
    transformed = text

    transformed = SERIAL_PATTERNS["IPG SN"].sub(
        lambda match: f"{match.group(1)}{cfg.ipg_serial_token}", transformed
    )
    transformed = SERIAL_PATTERNS["PCBA SN"].sub(
        lambda match: f"{match.group(1)}{cfg.pcba_serial_token}", transformed
    )

    if timestamp_offset is not None:
        transformed = TEXT_TIMESTAMP_PATTERN.sub(
            lambda match: f"{match.group('label')}: "
            f"{_shift_text_timestamp(match.group('timestamp'), timestamp_offset)}",
            transformed,
        )

    return transformed


def deidentify_pins_data_bytes(
    payload: bytes,
    *,
    timestamp_offset: timedelta | None = None,
    config: PinsDeidConfig | None = None,
) -> bytes:
    """Return de-identified bytes for a PINS binary ``.data`` export file."""

    if len(payload) < PINS_DATA_HEADER_SIZE:
        raise ValueError(
            f"PINS .data payload too short ({len(payload)} bytes; "
            f"expected at least {PINS_DATA_HEADER_SIZE} header bytes)."
        )

    cfg = config or PinsDeidConfig()
    ipg_bytes = _resolve_ipg_binary(cfg)
    pcba_bytes = _resolve_pcba_binary(cfg)

    buf = bytearray(payload)
    buf[PINS_DATA_IPG_SLICE] = ipg_bytes
    buf[PINS_DATA_PCBA_SLICE] = pcba_bytes

    if timestamp_offset is not None:
        orig_dt = _parse_data_header_timestamp(bytes(buf[PINS_DATA_TIME_SLICE]))
        shifted_dt = orig_dt + timestamp_offset
        if not (2000 <= shifted_dt.year <= 2255):
            raise ValueError(
                f"Shifted PINS .data timestamp year out of range: {shifted_dt.year}"
            )
        buf[PINS_DATA_TIME_SLICE] = bytes(
            [
                shifted_dt.year - 2000,
                shifted_dt.month,
                shifted_dt.day,
                shifted_dt.hour,
                shifted_dt.minute,
                shifted_dt.second,
            ]
        )

    return bytes(buf)


def compute_pins_timestamp_offset(
    source_paths: Sequence[str | Path],
    *,
    config: PinsDeidConfig | None = None,
) -> timedelta | None:
    """Compute a single timestamp offset anchoring the earliest timestamp."""

    cfg = config or PinsDeidConfig()
    candidates: list[datetime] = []

    for raw_path in source_paths:
        path = Path(raw_path)
        match = _match_recognized_filename(
            path.name, include_data_files=cfg.include_data_files
        )
        if match is None:
            continue
        candidates.append(_parse_filename_timestamp(match.group("timestamp")))
        if match.group("ext") == ".txt":
            if _is_header_metadata_text(path.name):
                with path.open("r", encoding="utf-8", newline="") as handle:
                    candidates.extend(_extract_text_datetimes(handle.read()))
        else:
            with path.open("rb") as handle:
                header = handle.read(PINS_DATA_HEADER_SIZE)
            if len(header) >= PINS_DATA_HEADER_SIZE:
                candidates.append(_parse_data_header_timestamp(header[PINS_DATA_TIME_SLICE]))

    if not candidates:
        return None
    return cfg.anchor_datetime.replace(microsecond=0) - min(candidates).replace(microsecond=0)


def deidentify_pins_files(
    source_paths: Sequence[str | Path],
    output_dir: str | Path,
    *,
    config: PinsDeidConfig | None = None,
    timestamp_offset: timedelta | None = None,
) -> list[Path]:
    """De-identify an explicit sequence of recognized PINS export files."""

    cfg = config or PinsDeidConfig()
    recognized = sorted(
        (
            Path(p)
            for p in source_paths
            if _match_recognized_filename(
                Path(p).name, include_data_files=cfg.include_data_files
            )
            is not None
        ),
        key=lambda p: p.name,
    )
    if not recognized:
        raise FileNotFoundError("No recognized PINS export files provided.")

    effective_offset = (
        timestamp_offset
        if timestamp_offset is not None
        else compute_pins_timestamp_offset(recognized, config=cfg)
    )

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []
    with ExitStack() as rollback:
        for source_path in recognized:
            target_path = target_dir / deidentify_pins_filename(
                source_path.name, timestamp_offset=effective_offset, config=cfg
            )
            if source_path.suffix == ".data":
                data = deidentify_pins_data_bytes(
                    source_path.read_bytes(), timestamp_offset=effective_offset, config=cfg
                )
                with target_path.open("xb") as handle:
                    rollback.callback(target_path.unlink, missing_ok=True)
                    handle.write(data)
            else:
                with source_path.open("r", encoding="utf-8", newline="") as handle:
                    text = deidentify_pins_text(
                        handle.read(), timestamp_offset=effective_offset, config=cfg
                    )
                with target_path.open("x", encoding="utf-8", newline="") as handle:
                    rollback.callback(target_path.unlink, missing_ok=True)
                    handle.write(text)
            written_paths.append(target_path)
        rollback.pop_all()

    return written_paths


def deidentify_pins_bundle(
    input_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    config: PinsDeidConfig | None = None,
    timestamp_offset: timedelta | None = None,
) -> list[Path]:
    """De-identify all recognized PINS export files in one folder."""

    cfg = config or PinsDeidConfig()
    source_dir = Path(input_dir)
    target_dir = (
        Path(output_dir) if output_dir is not None else source_dir / "deidentified"
    )

    source_files = sorted(
        path
        for path in source_dir.iterdir()
        if path.is_file()
        and _match_recognized_filename(
            path.name, include_data_files=cfg.include_data_files
        )
        is not None
    )
    if not source_files:
        raise FileNotFoundError(
            f"No recognized PINS export files found in: {source_dir}"
        )

    return deidentify_pins_files(
        source_files,
        target_dir,
        config=cfg,
        timestamp_offset=timestamp_offset,
    )


def _match_recognized_filename(
    name: str,
    *,
    include_data_files: bool,
) -> re.Match[str] | None:
    if name.startswith("._"):
        return None
    match = PINS_FILENAME_PATTERN.match(name)
    if match is None:
        return None
    if match.group("ext") == ".data":
        if not include_data_files:
            return None
        if match.group("prefix") != "EEGRealTime" or match.group("suffix") is not None:
            return None
    return match


def _is_header_metadata_text(name: str) -> bool:
    return name.endswith("_Para.txt") or name.startswith("RealTimeMarker_")


def _resolve_ipg_binary(cfg: PinsDeidConfig) -> bytes:
    if cfg.ipg_serial_binary is not None:
        if len(cfg.ipg_serial_binary) != 3:
            raise ValueError(
                f"ipg_serial_binary must be exactly 3 bytes, "
                f"got {len(cfg.ipg_serial_binary)}."
            )
        return cfg.ipg_serial_binary

    match = TRAILING_DIGITS_PATTERN.search(cfg.ipg_serial_token)
    if match is None:
        return b"\x00\x00\x00"
    seq = int(match.group(1)) & 0x0FFF
    return bytes([seq & 0xFF, 0x10 | ((seq >> 8) & 0x0F), 0x00])


def _resolve_pcba_binary(cfg: PinsDeidConfig) -> bytes:
    if cfg.pcba_serial_binary is not None:
        value = cfg.pcba_serial_binary
    elif cfg.pcba_serial_token.isascii() and cfg.pcba_serial_token.isdigit():
        value = int(cfg.pcba_serial_token)
    else:
        value = 0

    if not (0 <= value <= 0xFFFFFF):
        raise ValueError(
            f"pcba_serial_binary must be in [0, 0xFFFFFF], got {value}."
        )
    return value.to_bytes(3, "little")


def _parse_data_header_timestamp(raw: bytes) -> datetime:
    return datetime(2000 + raw[0], raw[1], raw[2], raw[3], raw[4], raw[5])


def _extract_text_datetimes(text: str) -> list[datetime]:
    return [
        _parse_text_timestamp(match.group("timestamp"))
        for match in TEXT_TIMESTAMP_PATTERN.finditer(text)
    ]


def _parse_filename_timestamp(value: str) -> datetime:
    if len(value) == 23:
        return datetime.strptime(value, "%Y-%m-%d-%H-%M-%S-%f")
    return datetime.strptime(value, "%Y-%m-%d-%H-%M-%S")


def _format_filename_timestamp(value: datetime, *, include_ms: bool = False) -> str:
    if include_ms:
        return value.strftime("%Y-%m-%d-%H-%M-%S-%f")[:-3]
    return value.strftime("%Y-%m-%d-%H-%M-%S")


def _parse_text_timestamp(value: str) -> datetime:
    if "." in value:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S.%f")
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")


def _shift_text_timestamp(value: str, offset: timedelta) -> str:
    shifted = _parse_text_timestamp(value) + offset
    if "." in value:
        return shifted.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    return shifted.strftime("%Y-%m-%d %H:%M:%S")
