"""De-identification helpers for Medtronic session report JSON files."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

JsonValue = dict[str, Any] | list[Any] | str | int | float | bool | None

PATIENT_NAME_KEYS = frozenset({"PatientFirstName", "PatientLastName"})
PATIENT_SUBTREE_ROOT = "PatientInformation"
DEVICE_NAME_KEYS = frozenset({"DeviceName"})
DEVICE_SERIAL_KEYWORD = "serialnumber"
DATETIME_KEYWORDS = ("date", "datetime")


@dataclass(frozen=True)
class MedtronicDeidConfig:
    """Configuration for Medtronic JSON de-identification."""

    shift_datetimes: bool = True
    anchor_datetime: datetime = field(
        default_factory=lambda: datetime(2000, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    )
    patient_name_token: str = "PATIENT_NAME_REDACTED"
    patient_field_token: str = "PATIENT_FIELD_REDACTED"
    device_serial_token: str = "DEVICE_SERIAL_REDACTED"
    device_name_token: str = "DEVICE_NAME_REDACTED"


def deidentify_session_report(
    report: Mapping[str, JsonValue],
    *,
    config: MedtronicDeidConfig | None = None,
) -> dict[str, JsonValue]:
    """Return a de-identified copy of a Medtronic session report."""

    if not isinstance(report, Mapping):
        raise TypeError("`report` must be a mapping parsed from a JSON object.")

    cfg = config or MedtronicDeidConfig()
    shifted_report: dict[str, JsonValue] = deepcopy(dict(report))
    datetime_offset = _compute_datetime_offset(shifted_report, cfg=cfg)
    result = _transform_node(
        shifted_report,
        path=(),
        datetime_offset=datetime_offset,
        cfg=cfg,
    )
    if not isinstance(result, dict):
        raise TypeError("The de-identified report must remain a JSON object.")
    _redact_event_names(result)
    if datetime_offset is not None:
        for groups in _hemisphere_trend_logs(result):
            shifted_groups = {
                (_shift_iso_datetime_string(key, offset=datetime_offset) or key): rows
                for key, rows in groups.items()
            }
            if len(shifted_groups) != len(groups):
                raise ValueError(
                    "Shifting LFP timestamps would merge distinct trend groups."
                )
            groups.clear()
            groups.update(shifted_groups)
    return result


def deidentify_session_report_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    config: MedtronicDeidConfig | None = None,
) -> Path:
    """Write a new de-identified report. An existing destination raises FileExistsError."""

    source_path = Path(input_path)
    target_path = (
        Path(output_path)
        if output_path is not None
        else _default_output_path(source_path)
    )

    loaded = json.loads(source_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, Mapping):
        raise TypeError("Medtronic session report JSON root must be an object.")
    deidentified = deidentify_session_report(loaded, config=config)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    output = target_path.open("x", encoding="utf-8")
    completed = False
    try:
        with output:
            json.dump(deidentified, output, indent=2, ensure_ascii=False)
            output.write("\n")
        completed = True
    finally:
        if not completed:
            target_path.unlink(missing_ok=True)
    return target_path


def _default_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}-deid{input_path.suffix}")


def _redact_event_names(report: dict[str, JsonValue]) -> None:
    aliases: dict[str, str] = {}
    for section_name, list_name in (
        ("PatientEvents", "Initial"),
        ("PatientEvents", "Final"),
        ("DiagnosticData", "LfpFrequencySnapshotEvents"),
    ):
        section = report.get(section_name)
        rows = section.get(list_name) if isinstance(section, dict) else None
        if not isinstance(rows, list):
            continue
        for row in rows:
            if isinstance(row, dict):
                name = row.get("EventName")
                if isinstance(name, str) and name:
                    row["EventName"] = aliases.setdefault(
                        name, f"Event {len(aliases) + 1}"
                    )


def _hemisphere_trend_logs(report: Mapping[str, JsonValue]) -> Iterator[dict[str, Any]]:
    diagnostic = report.get("DiagnosticData")
    trends = diagnostic.get("LFPTrendLogs") if isinstance(diagnostic, dict) else None
    if isinstance(trends, dict):
        for groups in trends.values():
            if isinstance(groups, dict):
                yield groups


def _transform_node(
    node: JsonValue,
    *,
    path: tuple[str, ...],
    datetime_offset: timedelta | None,
    cfg: MedtronicDeidConfig,
) -> JsonValue:
    if isinstance(node, dict):
        return {
            key: _transform_node(
                value,
                path=path + (key,),
                datetime_offset=datetime_offset,
                cfg=cfg,
            )
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [
            _transform_node(
                value,
                path=path,
                datetime_offset=datetime_offset,
                cfg=cfg,
            )
            for value in node
        ]
    return _transform_scalar(
        node,
        path=path,
        datetime_offset=datetime_offset,
        cfg=cfg,
    )


def _transform_scalar(
    value: JsonValue,
    *,
    path: tuple[str, ...],
    datetime_offset: timedelta | None,
    cfg: MedtronicDeidConfig,
) -> JsonValue:
    if not path:
        return value

    key = path[-1]
    key_normalized = key.lower()

    if _is_patient_field(path):
        if isinstance(value, str) and value:
            if key in PATIENT_NAME_KEYS:
                return cfg.patient_name_token
            return cfg.patient_field_token
        return value

    if DEVICE_SERIAL_KEYWORD in key_normalized and isinstance(value, str) and value:
        return cfg.device_serial_token

    if key in DEVICE_NAME_KEYS and isinstance(value, str) and value:
        return cfg.device_name_token

    if datetime_offset is not None and isinstance(value, str) and _is_datetime_key(key):
        shifted = _shift_iso_datetime_string(value, offset=datetime_offset)
        if shifted is not None:
            return shifted

    return value


def _is_patient_field(path: tuple[str, ...]) -> bool:
    return (
        bool(path)
        and path[0] == PATIENT_SUBTREE_ROOT
        and path[-1] not in {"Initial", "Final"}
    )


def _is_datetime_key(key: str) -> bool:
    lowered = key.lower()
    return any(keyword in lowered for keyword in DATETIME_KEYWORDS)


def _compute_datetime_offset(
    report: Mapping[str, JsonValue],
    *,
    cfg: MedtronicDeidConfig,
) -> timedelta | None:
    if not cfg.shift_datetimes:
        return None

    earliest: datetime | None = None
    retained = {key: value for key, value in report.items() if key != PATIENT_SUBTREE_ROOT}
    for key, value in _iter_datetime_candidates(retained):
        if not _is_datetime_key(key) or not isinstance(value, str):
            continue
        parsed = _parse_iso_datetime(value)
        if parsed is None:
            continue
        if earliest is None or parsed < earliest:
            earliest = parsed

    if earliest is None:
        keys = (key for groups in _hemisphere_trend_logs(report) for key in groups)
        timestamps = (_parse_iso_datetime(key) for key in keys)
        earliest = min(
            (stamp for stamp in timestamps if stamp is not None), default=None
        )
    anchor = cfg.anchor_datetime
    if anchor.tzinfo is None:
        anchor = anchor.replace(tzinfo=timezone.utc)
    return anchor - earliest if earliest is not None else None


def _iter_datetime_candidates(node: JsonValue) -> list[tuple[str, JsonValue]]:
    candidates: list[tuple[str, JsonValue]] = []
    _collect_datetime_candidates(node, candidates)
    return candidates


def _collect_datetime_candidates(
    node: JsonValue,
    candidates: list[tuple[str, JsonValue]],
) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            candidates.append((key, value))
            _collect_datetime_candidates(value, candidates)
        return
    if isinstance(node, list):
        for value in node:
            _collect_datetime_candidates(value, candidates)


def _shift_iso_datetime_string(value: str, *, offset: timedelta) -> str | None:
    parsed = _parse_iso_datetime(value)
    if parsed is None:
        return None

    shifted = parsed + offset
    if shifted.microsecond % 1000:
        timespec = "microseconds"
    elif shifted.microsecond or "." in value:
        timespec = "milliseconds"
    else:
        timespec = "seconds"
    if value.endswith("Z"):
        shifted = shifted.astimezone(timezone.utc)
        return shifted.isoformat(timespec=timespec).replace("+00:00", "Z")
    return shifted.isoformat(timespec=timespec)


def _parse_iso_datetime(value: str) -> datetime | None:
    if not value or "T" not in value:
        return None

    normalized = value.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None

    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed
