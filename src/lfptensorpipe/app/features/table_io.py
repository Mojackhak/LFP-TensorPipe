"""Table I/O and discovery helpers for features stage."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import zipfile

import numpy as np
import pandas as pd

from lfptensorpipe.app.alignment.generation import (
    accepted_alignment_artifact_paths,
)
from lfptensorpipe.app.path_resolver import PathResolver
from lfptensorpipe.io.pkl_io import load_pkl

from .generation import outputs_from_features_entry
from .indicator import _normalize_slug
from lfptensorpipe.app.runlog_store import read_run_log


def _flatten_value_for_xlsx(value: Any) -> Any:
    if isinstance(value, pd.DataFrame):
        return value.to_json(orient="split")
    if isinstance(value, pd.Series):
        return value.to_json(orient="split")
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        if np.isnan(value):
            return None
        return value if np.isfinite(value) else str(value)
    return str(value)


def _save_table_xlsx(df: pd.DataFrame, out_path: Path) -> tuple[bool, str]:
    """Save the result table and any associated phase definitions."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xlsx_df = df.copy()
    if "Value" in xlsx_df.columns:
        xlsx_df["Value"] = xlsx_df["Value"].map(_flatten_value_for_xlsx)
    if "Value_grid" in xlsx_df.columns:
        xlsx_df["Value_grid"] = xlsx_df["Value_grid"].map(_flatten_value_for_xlsx)
    tmp_path = out_path.with_name(f"{out_path.stem}.tmp{out_path.suffix}")
    if tmp_path.exists():
        try:
            tmp_path.unlink()
        except Exception:
            pass
    try:
        phases = df.attrs.get("phase_windows")
        if phases:
            definitions = pd.DataFrame(phases["times"]).assign(
                time_unit=phases["time_unit"], time_origin=phases["time_origin"]
            )
            with pd.ExcelWriter(tmp_path) as writer:
                xlsx_df.to_excel(writer, sheet_name="Sheet1", index=False)
                definitions.to_excel(writer, sheet_name="Phases", index=False)
        else:
            xlsx_df.to_excel(tmp_path, index=False)
        with zipfile.ZipFile(tmp_path, mode="r") as archive:
            names = set(archive.namelist())
        if "[Content_Types].xml" not in names or "xl/workbook.xml" not in names:
            raise ValueError("Generated xlsx payload is invalid.")
        tmp_path.replace(out_path)
        return True, ""
    except Exception as exc:  # noqa: BLE001
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
        return False, str(exc)


def _detect_derived_type(df: pd.DataFrame) -> str:
    value_col = "Value"
    if value_col not in df.columns:
        if "Value_grid" in df.columns:
            value_col = "Value_grid"
        else:
            raise ValueError("Missing required column: Value")
    has_df = False
    has_series = False
    has_scalar = False
    for item in df[value_col].tolist():
        if item is None:
            continue
        if isinstance(item, float) and np.isnan(item):
            continue
        if isinstance(item, pd.DataFrame):
            has_df = True
            continue
        if isinstance(item, pd.Series):
            has_series = True
            continue
        if np.isscalar(item):
            has_scalar = True
            continue
        raise ValueError(f"Unsupported nested Value type: {type(item)!r}")
    kinds = int(has_df) + int(has_series) + int(has_scalar)
    if kinds == 0:
        raise ValueError("Value column has no valid cells.")
    if kinds > 1:
        raise ValueError("Mixed nested Value types are not supported.")
    if has_df:
        return "raw"
    if has_series:
        return "trace"
    return "scalar"


def _iter_raw_tables(
    resolver: PathResolver,
    *,
    paradigm_slug: str,
) -> list[tuple[str, str, Path]]:
    """
    Deprecated compatibility helper.

    New workflow reads alignment-side raw tables and maps each metric to one pseudo
    `subparam=default` row for compatibility with older tests.
    """
    rows: list[tuple[str, str, Path]] = []
    slug = _normalize_slug(paradigm_slug)
    if not slug:
        return rows
    for metric_key, path in accepted_alignment_artifact_paths(
        resolver,
        trial_slug=slug,
        stage="finish",
    ):
        if not path.is_file():
            return []
        rows.append((metric_key, "default", path))
    return rows


def _iter_feature_source_tables(
    root: Path,
) -> tuple[list[tuple[Path, Path, pd.DataFrame]], list[str]]:
    """Load only files declared by the accepted Feature generation."""
    tables: list[tuple[Path, Path, pd.DataFrame]] = []
    errors: list[str] = []
    if not root.exists():
        return tables, errors
    try:
        log_payload = read_run_log(root / "lfptensorpipe_log.json")
    except Exception as exc:  # noqa: BLE001
        return tables, [f"lfptensorpipe_log.json: {exc}"]
    outputs = (
        outputs_from_features_entry(log_payload)
        if isinstance(log_payload, dict)
        else None
    )
    if outputs is None:
        return tables, errors
    for relative_paths in outputs.values():
        for rel in relative_paths:
            path = root / rel
            if not path.is_file():
                return [], [f"{rel}: declared artifact is missing"]
            try:
                payload = load_pkl(path)
                if not isinstance(payload, pd.DataFrame):
                    continue
                derived_type = _detect_derived_type(payload)
                if derived_type == "scalar":
                    continue
                tables.append((path, rel, payload))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{rel}: {exc}")
    return tables, errors


def _iter_alignment_raw_tables(
    resolver: PathResolver,
    *,
    trial_slug: str,
) -> list[tuple[str, Path]]:
    rows: list[tuple[str, Path]] = []
    for metric_key, path in accepted_alignment_artifact_paths(
        resolver,
        trial_slug=trial_slug,
        stage="finish",
    ):
        if not path.exists():
            return []
        rows.append((metric_key, path))
    return rows
