from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import pandas as pd

from lfptensorpipe.io.converter import df2mne

VENDOR_NAME = "Legacy (CSV)"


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


class _InvalidChannelHeaderError(ValueError):
    """A rejected header and its GUI parser error code."""

    def __init__(self, message: str, *, code: str = "PARSE_CHANNEL_MAP_INVALID"):
        super().__init__(message)
        self.code = code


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


def _resolve_sr_and_unit(options: dict[str, Any] | None) -> tuple[float, str]:
    if options is None:
        raise ParseError(
            code="PARSE_SCHEMA_INVALID",
            message="Legacy (CSV) requires options with keys: 'sr' and 'unit'.",
        )

    if options.get("sr") is None:
        raise ParseError(
            code="PARSE_SCHEMA_INVALID",
            message="Missing required options['sr'] for Legacy (CSV).",
        )
    if options.get("unit") is None or not str(options.get("unit")).strip():
        raise ParseError(
            code="PARSE_SCHEMA_INVALID",
            message="Missing required options['unit'] for Legacy (CSV).",
        )

    try:
        sr = float(options.get("sr"))
    except Exception as exc:
        raise ParseError(
            code="PARSE_SCHEMA_INVALID",
            message=f"Invalid options['sr']: {options.get('sr')!r}",
        ) from exc

    if not math.isfinite(sr) or sr <= 0:
        raise ParseError(
            code="PARSE_SCHEMA_INVALID",
            message=f"options['sr'] must be finite and > 0, got {sr}",
        )

    unit = str(options.get("unit")).strip()
    return sr, unit


def _validate_legacy_csv_header(csv_path: Path) -> list[str]:
    header_row = pd.read_csv(
        csv_path,
        header=None,
        nrows=2,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    channel_names = [str(value).strip() for value in header_row.iloc[0]]
    if any(not name for name in channel_names):
        raise _InvalidChannelHeaderError(
            "CSV channel names must be non-empty after trimming."
        )
    name_index = pd.Index(channel_names)
    duplicate_mask = name_index.duplicated()
    if duplicate_mask.any():
        duplicates = list(name_index[duplicate_mask])
        raise _InvalidChannelHeaderError(
            f"Duplicated channel columns in CSV: {duplicates}"
        )
    if any(name.lower() == "time" for name in channel_names):
        raise _InvalidChannelHeaderError(
            "Legacy (CSV) expects channel-only CSV. 'Time' column is not allowed.",
            code="PARSE_SCHEMA_INVALID",
        )
    return channel_names


def _read_legacy_csv_table(csv_path: Path) -> tuple[list[str], pd.DataFrame]:
    # Treat the header as a row during the width check. Otherwise pandas can
    # silently make an extra field in the first data row the index.
    names = _validate_legacy_csv_header(csv_path)
    return names, pd.read_csv(csv_path, float_precision="round_trip")


def _read_channel_df(csv_path: Path) -> pd.DataFrame:
    try:
        channel_names, df = _read_legacy_csv_table(csv_path)
        df.columns = channel_names
    except _InvalidChannelHeaderError as exc:
        raise ParseError(
            code=exc.code,
            message=str(exc),
        ) from exc
    except Exception as exc:
        raise ParseError(
            code="PARSE_SCHEMA_INVALID",
            message=f"Failed to read CSV: {csv_path}",
        ) from exc

    if df.empty:
        raise ParseError(
            code="PARSE_SCHEMA_INVALID",
            message=f"CSV has no rows: {csv_path}",
        )

    numeric_cols: list[str] = []
    for col in df.columns:
        series_raw = df[col]
        series_num = pd.to_numeric(series_raw, errors="coerce")
        if int(series_num.notna().sum()) == int(series_raw.notna().sum()):
            numeric_cols.append(col)

    if not numeric_cols:
        raise ParseError(
            code="PARSE_SCHEMA_INVALID",
            message="No numeric channel columns found in CSV.",
        )

    channel_df = df.loc[:, numeric_cols].apply(pd.to_numeric, errors="raise")
    return channel_df


def parse(
    paths: dict[str, str],
    options: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, str]]:
    version = "unknown"

    try:
        csv_path = _require_file_path(paths, "file_path")
        if csv_path.suffix.lower() != ".csv":
            raise ParseError(
                code="PARSE_INPUT_FILE_TYPE_MISMATCH",
                message=f"Legacy (CSV) file must be .csv: {csv_path.name}",
                version=version,
            )

        sr, unit = _resolve_sr_and_unit(options)
        channel_df = _read_channel_df(csv_path)

        try:
            raw = df2mne(channel_df, sr=sr, unit=unit)
        except Exception as exc:
            code = (
                "PARSE_UNIT_NORMALIZATION_FAILED"
                if "Unsupported voltage unit" in str(exc)
                else "PARSE_SCHEMA_INVALID"
            )
            raise ParseError(
                code=code,
                message=f"Failed to convert CSV to MNE Raw: {exc}",
                version=version,
            ) from exc

        # Legacy CSV contract: meas_date is always unset.
        raw.set_meas_date(None)
        report = {"vendor": VENDOR_NAME, "version": version, "status": "ok"}
        return raw, report
    except ParseError:
        raise
    except Exception as exc:
        raise ParseError(
            code="PARSE_INTERNAL_ERROR",
            message=f"Failed to parse legacy CSV record: {exc}",
            version=version,
        ) from exc
