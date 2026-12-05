"""De-identification helpers for Sceneray LFP export bundles."""

from __future__ import annotations

import re
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

SCENERAY_FILENAME_PATTERN = re.compile(
    r"^(?P<serial>.+)_(?P<timestamp>\d{14})(?P<suffix>_uv(?:_reorg)?\.csv|\.txt)$"
)

TEXT_DATETIME_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d{3})?")
TEXT_IPG_BLOCK_PATTERN = re.compile(r"(?ms)(\[\s*IPG SN\s*\]\s*\r?\n)([^\r\n]+)")
CSV_IPG_ROW_PATTERN = re.compile(r"(?m)^(\ufeff?IPG SN,)([^,\r\n]+)(.*)$")
STUDY_RECORD_LABEL = re.compile(
    r"(?:gait|rest|walk|sit|stand|turn|cycle|motor|med)(?:[-_]?\d+)?"
    r"|r\d+_(?:adj|bipolar|case|far)(?:_(?:orig|bip))?|record-\d{3,}",
    re.IGNORECASE | re.ASCII,
)


@dataclass(frozen=True)
class ScenerayDeidConfig:
    """Configuration for Sceneray export de-identification."""

    serial_token: str = "IPG_SERIAL_REDACTED"
    anchor_datetime: datetime = field(
        default_factory=lambda: datetime(2000, 1, 1, 0, 0, 0)
    )

    def __post_init__(self) -> None:
        if not self.serial_token.strip() or re.search(
            r'[/\\,"\r\n\x00]', self.serial_token
        ):
            raise ValueError(
                "The serial token must be one filename component and one unquoted CSV field."
            )


def deidentify_sceneray_filename(
    name: str,
    *,
    timestamp_offset: timedelta | None = None,
    config: ScenerayDeidConfig | None = None,
) -> str:
    """Return a de-identified filename for a recognized Sceneray export file."""

    cfg = config or ScenerayDeidConfig()
    match = _match_recognized_filename(name)
    if match is None:
        return name

    shifted_timestamp = match.group("timestamp")
    if timestamp_offset is not None:
        shifted_timestamp = _format_filename_timestamp(
            _parse_filename_timestamp(match.group("timestamp")) + timestamp_offset
        )

    return f"{cfg.serial_token}_{shifted_timestamp}{match.group('suffix')}"


def deidentify_sceneray_text(
    text: str,
    *,
    suffix: str,
    timestamp_offset: timedelta | None = None,
    config: ScenerayDeidConfig | None = None,
) -> str:
    """Return de-identified payload text for a Sceneray export file."""

    cfg = config or ScenerayDeidConfig()
    transformed = text

    if suffix == ".txt":
        transformed = TEXT_IPG_BLOCK_PATTERN.sub(
            lambda match: f"{match.group(1)}{cfg.serial_token}", transformed
        )
    elif suffix in ("_uv.csv", "_uv_reorg.csv"):
        transformed = CSV_IPG_ROW_PATTERN.sub(
            lambda match: f"{match.group(1)}{cfg.serial_token}{match.group(3)}",
            transformed,
        )

    if timestamp_offset is not None:
        transformed = TEXT_DATETIME_PATTERN.sub(
            lambda match: _shift_text_timestamp(match.group(0), timestamp_offset),
            transformed,
        )

    return transformed


def _read_text(path: Path) -> str:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return handle.read()


def _recording_files(source_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in source_dir.iterdir()
        if path.is_file() and _match_recognized_filename(path.name) is not None
    )


def compute_sceneray_timestamp_offset(
    source_paths: Iterable[str | Path], *, config: ScenerayDeidConfig | None = None
) -> timedelta | None:
    """Compute one whole-second offset across the supplied SceneRay recording files."""
    paths = (Path(path) for path in source_paths)
    texts = (
        (path, _read_text(path))
        for path in paths
        if _match_recognized_filename(path.name) is not None
    )
    return _compute_timestamp_offset(texts, cfg=config or ScenerayDeidConfig())


def deidentify_sceneray_bundle(
    input_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    config: ScenerayDeidConfig | None = None,
    timestamp_offset: timedelta | None = None,
) -> list[Path]:
    """De-identify all recognized Sceneray export files in one folder."""

    cfg = config or ScenerayDeidConfig()
    source_dir = Path(input_dir)
    target_dir = (
        Path(output_dir) if output_dir is not None else source_dir / "deidentified"
    )

    source_files = _recording_files(source_dir)
    if not source_files:
        raise FileNotFoundError(
            f"No recognized Sceneray export files found in: {source_dir}"
        )

    source_texts = {path: _read_text(path) for path in source_files}

    effective_offset = (
        timestamp_offset
        if timestamp_offset is not None
        else _compute_timestamp_offset(source_texts.items(), cfg=cfg)
    )

    target_dir.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []
    with ExitStack() as rollback:
        for source_path, source_text in source_texts.items():
            target_name = deidentify_sceneray_filename(
                source_path.name, timestamp_offset=effective_offset, config=cfg
            )
            target_path = target_dir / target_name
            target_text = deidentify_sceneray_text(
                source_text,
                suffix=_sceneray_file_suffix(source_path.name),
                timestamp_offset=effective_offset,
                config=cfg,
            )
            with target_path.open("x", encoding="utf-8", newline="") as handle:
                rollback.callback(target_path.unlink, missing_ok=True)
                handle.write(target_text)
            written_paths.append(target_path)
        rollback.pop_all()

    return written_paths


def deidentify_sceneray_subject(
    input_dir: str | Path, output_dir: str | Path, *, config: ScenerayDeidConfig
) -> list[Path]:
    """Export matched recording trios for one device to a new study-subject directory."""
    source_dir, target_dir = Path(input_dir), Path(output_dir)
    recordings = sorted(
        p for p in source_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if not recordings:
        raise FileNotFoundError(
            f"No SceneRay recording directories found in: {source_dir}"
        )
    sidecars: list[Path] = []
    for recording in recordings:
        files = _recording_files(recording)
        metadata = [p for p in files if p.suffix == ".txt"]
        if len(metadata) != 1 or {p.name for p in files} != {
            metadata[0].stem + suffix for suffix in (".txt", "_uv.csv", "_uv_reorg.csv")
        }:
            raise ValueError(
                f"Expected one matched SceneRay recording trio in: {recording}"
            )
        sidecars.append(metadata[0])
    if len({p.stem.rsplit("_", 1)[0] for p in sidecars}) != 1:
        raise ValueError("A SceneRay subject export requires one source device.")
    offset = compute_sceneray_timestamp_offset(sidecars, config=config)
    written: list[Path] = []
    reserved = {p.name.casefold() for p in recordings if STUDY_RECORD_LABEL.fullmatch(p.name)}
    next_number = 1
    with ExitStack() as rollback:
        target_dir.mkdir(parents=True, exist_ok=False)
        rollback.callback(target_dir.rmdir)
        for sidecar in sorted(sidecars, key=lambda p: p.stem.rsplit("_", 1)[-1]):
            recording = sidecar.parent
            label = recording.name
            if not STUDY_RECORD_LABEL.fullmatch(label):
                while f"record-{next_number:03d}" in reserved:
                    next_number += 1
                label = f"record-{next_number:03d}"
                next_number += 1
            target = target_dir / label
            target.mkdir()
            rollback.callback(target.rmdir)
            exported = deidentify_sceneray_bundle(
                recording, target, config=config, timestamp_offset=offset
            )
            for path in exported:
                rollback.callback(path.unlink, missing_ok=True)
            written.extend(exported)
        rollback.pop_all()
    return written


def _match_recognized_filename(name: str) -> re.Match[str] | None:
    if name.startswith("._"):
        return None
    return SCENERAY_FILENAME_PATTERN.match(name)


def _sceneray_file_suffix(name: str) -> str:
    match = _match_recognized_filename(name)
    if match is None:
        raise ValueError(f"Unrecognized Sceneray export filename: {name}")
    return match.group("suffix")


def _compute_timestamp_offset(
    source_texts: Iterable[tuple[Path, str]],
    *,
    cfg: ScenerayDeidConfig,
) -> timedelta | None:
    candidates: list[datetime] = []

    for source_path, text in source_texts:
        match = _match_recognized_filename(source_path.name)
        if match is not None:
            candidates.append(_parse_filename_timestamp(match.group("timestamp")))
        candidates.extend(_extract_text_datetimes(text))

    if not candidates:
        return None
    return cfg.anchor_datetime.replace(microsecond=0) - min(candidates).replace(
        microsecond=0
    )


def _extract_text_datetimes(text: str) -> list[datetime]:
    return [
        _parse_text_timestamp(match.group(0))
        for match in TEXT_DATETIME_PATTERN.finditer(text)
    ]


def _parse_filename_timestamp(value: str) -> datetime:
    return datetime.strptime(value, "%Y%m%d%H%M%S")


def _format_filename_timestamp(value: datetime) -> str:
    return value.strftime("%Y%m%d%H%M%S")


def _parse_text_timestamp(value: str) -> datetime:
    if "." in value:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S.%f")
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")


def _shift_text_timestamp(value: str, offset: timedelta) -> str:
    shifted = _parse_text_timestamp(value) + offset
    if "." in value:
        return shifted.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    return shifted.strftime("%Y-%m-%d %H:%M:%S")
