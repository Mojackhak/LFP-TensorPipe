"""Dataset mutation services for project/subject/record actions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Any

from lfptensorpipe.app.dataset_index import discover_subjects
from lfptensorpipe.io.source_metadata import SourceMetadata
from .delete_runner import delete_record as _delete_record_impl
from .import_runner import (
    import_record as _import_record_impl,
    import_record_from_raw as _import_record_from_raw_impl,
)
from .import_sync import (
    build_import_sync_seed as _build_import_sync_seed_impl,
    build_import_synced_raw as _build_import_synced_raw_impl,
    estimate_import_sync as _estimate_import_sync_impl,
    persist_import_sync_artifacts as _persist_import_sync_artifacts_impl,
)
from .source_parser import (
    ResetReferenceSpec,
    _apply_bipolar_reference as _apply_bipolar_reference_impl,
    _is_fif_like_path as _is_fif_like_path_impl,
    _load_raw_from_source as _load_raw_from_source_impl,
    _validate_bipolar_pairs as _validate_bipolar_pairs_impl,
    apply_reset_reference as _apply_reset_reference_impl,
    load_import_channel_names as _load_import_channel_names_impl,
    parse_record_source as _parse_record_source_impl,
)
from .record_info import RecordProvenance
from .rename_runner import (
    RecordRenameRecoveryResult,
    RecordRenameResult,
    recover_record_rename as _recover_record_rename_impl,
    rename_record as _rename_record_impl,
)
from .validation import (
    RECORD_DELETE_SCOPES as _RECORD_DELETE_SCOPES,
    create_subject as _create_subject_impl,
    derivatives_record_root as _derivatives_record_root_impl,
    rawdata_record_fif_path as _rawdata_record_fif_path_impl,
    record_artifact_roots as _record_artifact_roots_impl,
    record_delete_scope_paths as _record_delete_scope_paths_impl,
    sourcedata_record_raw_dir as _sourcedata_record_raw_dir_impl,
    validate_record_name as _validate_record_name_impl,
    validate_subject_name as _validate_subject_name_impl,
)

RECORD_DELETE_SCOPES = _RECORD_DELETE_SCOPES


@dataclass(frozen=True)
class RecordImportResult:
    """Result payload for one record import action."""

    ok: bool
    message: str
    raw_fif_path: Path | None = None
    sourcedata_copy_path: Path | None = None


@dataclass(frozen=True)
class RecordDeleteResult:
    """Result payload for one record deletion action."""

    ok: bool
    message: str
    deleted_paths: tuple[Path, ...] = ()


def _is_fif_like_path(path: Path) -> bool:
    return _is_fif_like_path_impl(path)


def validate_subject_name(subject: str) -> tuple[bool, str]:
    return _validate_subject_name_impl(subject)


def validate_record_name(record: str) -> tuple[bool, str]:
    return _validate_record_name_impl(record)


def create_subject(project_root: Path, subject: str) -> tuple[bool, str]:
    return _create_subject_impl(project_root, subject)


def record_artifact_roots(
    project_root: Path, subject: str, record: str
) -> tuple[Path, ...]:
    return _record_artifact_roots_impl(project_root, subject, record)


def record_delete_scope_paths(
    project_root: Path, subject: str, record: str
) -> dict[str, Path]:
    return _record_delete_scope_paths_impl(project_root, subject, record)


def rawdata_record_fif_path(project_root: Path, subject: str, record: str) -> Path:
    return _rawdata_record_fif_path_impl(project_root, subject, record)


def derivatives_record_root(project_root: Path, subject: str, record: str) -> Path:
    return _derivatives_record_root_impl(project_root, subject, record)


def sourcedata_record_raw_dir(project_root: Path, subject: str, record: str) -> Path:
    return _sourcedata_record_raw_dir_impl(project_root, subject, record)


def _validate_bipolar_pairs(
    raw: Any,
    bipolar_pairs: tuple[tuple[str, str], ...],
    bipolar_names: tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    return _validate_bipolar_pairs_impl(raw, bipolar_pairs, bipolar_names)


def _apply_bipolar_reference(
    raw: Any,
    bipolar_pairs: tuple[tuple[str, str], ...],
    bipolar_names: tuple[str, ...] | None = None,
    *,
    set_bipolar_reference_fn: Any | None = None,
) -> Any:
    return _apply_bipolar_reference_impl(
        raw,
        bipolar_pairs,
        bipolar_names,
        set_bipolar_reference_fn=set_bipolar_reference_fn,
    )


def _load_raw_from_source(
    source_path: Path,
    *,
    csv_sr: float | None,
    csv_unit: str,
) -> tuple[Any, bool]:
    return _load_raw_from_source_impl(source_path, csv_sr=csv_sr, csv_unit=csv_unit)


def parse_record_source(
    *,
    import_type: str,
    paths: dict[str, str],
    options: dict[str, Any] | None = None,
    source_metadata: SourceMetadata | None = None,
) -> tuple[Any, dict[str, str], bool]:
    return _parse_record_source_impl(
        import_type=import_type,
        paths=paths,
        options=options,
        source_metadata=source_metadata,
    )


def apply_reset_reference(
    raw: Any,
    reset_rows: tuple[ResetReferenceSpec, ...],
) -> Any:
    return _apply_reset_reference_impl(raw, reset_rows)


def load_import_channel_names(
    source_path: Path,
    *,
    csv_sr: float | None = None,
    csv_unit: str = "V",
) -> list[str]:
    return _load_import_channel_names_impl(
        source_path,
        csv_sr=csv_sr,
        csv_unit=csv_unit,
    )


def import_record_from_raw(
    *,
    project_root: Path,
    subject: str,
    record: str,
    raw: Any,
    source_path: Path,
    is_fif_input: bool,
    sync_state: Any | None = None,
    record_info: RecordProvenance | None = None,
    read_only_project_root: Path | None = None,
) -> RecordImportResult:
    return _import_record_from_raw_impl(
        project_root=project_root,
        subject=subject,
        record=record,
        raw=raw,
        source_path=source_path,
        is_fif_input=is_fif_input,
        sync_state=sync_state,
        record_info=record_info,
        result_cls=RecordImportResult,
        validate_subject_name_fn=validate_subject_name,
        validate_record_name_fn=validate_record_name,
        discover_subjects_fn=discover_subjects,
        record_scope_paths_fn=record_delete_scope_paths,
        rawdata_record_fif_path_fn=rawdata_record_fif_path,
        sourcedata_record_raw_dir_fn=sourcedata_record_raw_dir,
        persist_import_sync_artifacts_fn=_persist_import_sync_artifacts_impl,
        read_only_project_root=read_only_project_root,
    )


def import_record(
    *,
    project_root: Path,
    subject: str,
    record: str,
    source_path: Path,
    csv_sr: float | None = None,
    csv_unit: str = "V",
    bipolar_pairs: tuple[tuple[str, str], ...] = (),
    bipolar_names: tuple[str, ...] = (),
    read_only_project_root: Path | None = None,
    load_raw_from_source_fn: Any | None = None,
    apply_bipolar_reference_fn: Any | None = None,
) -> RecordImportResult:
    return _import_record_impl(
        project_root=project_root,
        subject=subject,
        record=record,
        source_path=source_path,
        csv_sr=csv_sr,
        csv_unit=csv_unit,
        bipolar_pairs=bipolar_pairs,
        bipolar_names=bipolar_names,
        result_cls=RecordImportResult,
        validate_subject_name_fn=validate_subject_name,
        validate_record_name_fn=validate_record_name,
        discover_subjects_fn=discover_subjects,
        record_scope_paths_fn=record_delete_scope_paths,
        load_raw_from_source_fn=load_raw_from_source_fn or _load_raw_from_source,
        apply_bipolar_reference_fn=apply_bipolar_reference_fn
        or _apply_bipolar_reference,
        rawdata_record_fif_path_fn=rawdata_record_fif_path,
        sourcedata_record_raw_dir_fn=sourcedata_record_raw_dir,
        read_only_project_root=read_only_project_root,
    )


def build_import_sync_seed(raw: Any) -> list[Any]:
    return _build_import_sync_seed_impl(raw)


def estimate_import_sync(
    *,
    lfp_markers: Any,
    external_markers: Any,
    pairs: Any,
    sfreq_before_hz: float,
    correct_sfreq: bool,
) -> Any:
    return _estimate_import_sync_impl(
        lfp_markers=lfp_markers,
        external_markers=external_markers,
        pairs=pairs,
        sfreq_before_hz=sfreq_before_hz,
        correct_sfreq=correct_sfreq,
    )


def build_import_synced_raw(raw: Any, estimate: Any) -> Any:
    return _build_import_synced_raw_impl(raw, estimate)


def persist_import_sync_artifacts(
    *,
    project_root: Path,
    subject: str,
    record: str,
    raw_fif_path: Path,
    sync_state: Any,
) -> Any:
    return _persist_import_sync_artifacts_impl(
        project_root=project_root,
        subject=subject,
        record=record,
        raw_fif_path=raw_fif_path,
        sync_state=sync_state,
    )


def delete_record(
    *,
    project_root: Path,
    subject: str,
    record: str,
    scopes: tuple[str, ...] | None = None,
    read_only_project_root: Path | None = None,
    record_artifact_roots_fn: Any | None = None,
    rmtree_fn: Any | None = None,
) -> RecordDeleteResult:
    requested_scopes = RECORD_DELETE_SCOPES if scopes is None else tuple(scopes)
    unknown_scopes = sorted(set(requested_scopes) - set(RECORD_DELETE_SCOPES))
    if unknown_scopes:
        return RecordDeleteResult(
            ok=False,
            message=f"Unknown record delete scope(s): {', '.join(unknown_scopes)}.",
        )
    normalized_scopes = tuple(
        scope for scope in RECORD_DELETE_SCOPES if scope in requested_scopes
    )
    if not normalized_scopes:
        return RecordDeleteResult(
            ok=False,
            message="Select at least one record delete scope.",
        )

    if record_artifact_roots_fn is None:

        def selected_roots_fn(
            root: Path,
            normalized_subject: str,
            normalized_record: str,
        ) -> tuple[Path, ...]:
            paths = record_delete_scope_paths(
                root,
                normalized_subject,
                normalized_record,
            )
            return tuple(paths[scope] for scope in normalized_scopes)

        roots_fn = selected_roots_fn
    else:
        roots_fn = record_artifact_roots_fn

    return _delete_record_impl(
        project_root=project_root,
        subject=subject,
        record=record,
        result_cls=RecordDeleteResult,
        validate_subject_name_fn=validate_subject_name,
        validate_record_name_fn=validate_record_name,
        record_artifact_roots_fn=roots_fn,
        rmtree_fn=rmtree_fn or shutil.rmtree,
        read_only_project_root=read_only_project_root,
    )


def rename_record(
    *,
    project_root: Path,
    subject: str,
    record: str,
    new_record: str,
    read_only_project_root: Path | None = None,
    record_artifact_roots_fn: Any | None = None,
    move_path_fn: Any | None = None,
    delete_marker_fn: Any | None = None,
) -> RecordRenameResult:
    kwargs: dict[str, Any] = {}
    if delete_marker_fn is not None:
        kwargs["delete_marker_fn"] = delete_marker_fn
    return _rename_record_impl(
        project_root=project_root,
        subject=subject,
        record=record,
        new_record=new_record,
        result_cls=RecordRenameResult,
        validate_subject_name_fn=validate_subject_name,
        validate_record_name_fn=validate_record_name,
        record_artifact_roots_fn=record_artifact_roots_fn or record_artifact_roots,
        move_path_fn=move_path_fn or Path.rename,
        read_only_project_root=read_only_project_root,
        **kwargs,
    )


def recover_record_rename(
    *,
    project_root: Path,
    subject: str,
    read_only_project_root: Path | None = None,
    record_artifact_roots_fn: Any | None = None,
    move_path_fn: Any | None = None,
    delete_marker_fn: Any | None = None,
) -> RecordRenameRecoveryResult:
    kwargs: dict[str, Any] = {}
    if delete_marker_fn is not None:
        kwargs["delete_marker_fn"] = delete_marker_fn
    return _recover_record_rename_impl(
        project_root=project_root,
        subject=subject,
        validate_subject_name_fn=validate_subject_name,
        validate_record_name_fn=validate_record_name,
        record_artifact_roots_fn=record_artifact_roots_fn or record_artifact_roots,
        move_path_fn=move_path_fn or Path.rename,
        read_only_project_root=read_only_project_root,
        **kwargs,
    )
