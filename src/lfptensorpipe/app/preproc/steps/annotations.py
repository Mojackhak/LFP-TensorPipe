"""Annotations-step helpers for preprocess stage."""

from __future__ import annotations

from pathlib import Path
import csv
import math
from tempfile import TemporaryDirectory
from typing import Any, Callable

from lfptensorpipe.app.path_resolver import PathResolver, RecordContext
from lfptensorpipe.io.source_metadata import (
    VIDEO_ANNOTATION_SOURCE,
    split_video_reference,
    video_row_provenance,
)
from lfptensorpipe.app.shared.atomic_outputs import AtomicOutputSet
from lfptensorpipe.app.shared.generation_lineage import (
    accepted_result_generation_id,
    new_result_generation_id,
    params_with_generation_lineage,
)

from ..paths import (
    preproc_step_config_path,
    preproc_step_log_path,
    preproc_step_raw_path,
    write_preproc_step_config,
)
from ..review_edits import ReviewReplayError, write_reviewed_fif
from ..lineage import (
    PreprocInputGenerationChanged,
    capture_preproc_input_generation,
    preproc_accepted_ancestor_payload,
    preproc_input_generation_matches,
)
from .raw import _copy_raw_fif_set

MarkStepFn = Callable[..., Any]
InvalidateFn = Callable[[RecordContext, str], list[Any]]

ANNOTATION_SUPPORT_SEMANTICS = "clip_overlap_omit_disjoint_half_open_support"
_ANNOTATION_SUPPORT_SEMANTICS_KEY = "annotation_support_semantics"
_LEGACY_ANNOTATION_SUPPORT_SEMANTICS = "fully_within_half_open_source_support"


def _accepted_filter_support(
    resolver: PathResolver,
    source_step: str,
) -> tuple[str, int]:
    payload = preproc_accepted_ancestor_payload(resolver, source_step, "filter")
    if payload is None:
        raise ValueError(
            "mark filter edges requires a current Filter ancestor in the "
            "Annotations source lineage."
        )
    generation_id = accepted_result_generation_id(payload)
    params = payload.get("params")
    from lfptensorpipe.preproc.notch import model_uses_whole_segment

    if isinstance(params, dict) and model_uses_whole_segment(params.get("notch_model")):
        raise ValueError(
            "mark_filter_edges is unavailable for a whole-segment Filter ancestor."
        )
    radius = (
        params.get("filter_support_radius_samples")
        if isinstance(params, dict)
        else None
    )
    if not isinstance(generation_id, str):
        raise ValueError("The Filter ancestor does not have an accepted generation ID.")
    if isinstance(radius, bool) or not isinstance(radius, int) or radius < 0:
        raise ValueError(
            "The Filter ancestor does not contain a valid integer "
            "filter_support_radius_samples value. Re-apply Filter first."
        )
    return generation_id, int(radius)


def prepare_annotations_plot_review(
    resolver: PathResolver,
    reviewed_raw: Any,
    *,
    source_step: str,
    mark_filter_edges: bool,
    read_raw_fif_fn: Callable[..., Any] | None = None,
) -> Any:
    """Validate Annotations plot BAD edits and rebuild owned edge marks."""
    from lfptensorpipe.preproc.ecg_remover import (
        ANNOTATIONS_FILTER_EDGE_DESCRIPTION,
        finalize_reviewed_bad_annotations,
    )

    if not isinstance(mark_filter_edges, bool):
        raise ValueError("mark_filter_edges must be a boolean.")
    radius: int | None = None
    if mark_filter_edges:
        _, radius = _accepted_filter_support(resolver, str(source_step))
    source_path = preproc_step_raw_path(resolver, str(source_step))
    if read_raw_fif_fn is None:
        import mne

        read_raw_fif_fn = mne.io.read_raw_fif
    source_raw = read_raw_fif_fn(str(source_path), preload=False, verbose="ERROR")
    try:
        return finalize_reviewed_bad_annotations(
            source_raw,
            reviewed_raw,
            mark_filter_edges=mark_filter_edges,
            edge_description=ANNOTATIONS_FILTER_EDGE_DESCRIPTION,
            review_label="Annotations",
            filter_support_radius_samples=radius,
        )
    finally:
        close = getattr(source_raw, "close", None)
        if callable(close):
            close()


def annotation_log_has_current_support_semantics(payload: Any) -> bool:
    """Return whether one Annotations log uses the current support contract."""
    if not isinstance(payload, dict):
        return False
    params = payload.get("params")
    return bool(
        isinstance(params, dict)
        and params.get(_ANNOTATION_SUPPORT_SEMANTICS_KEY)
        in {
            ANNOTATION_SUPPORT_SEMANTICS,
            _LEGACY_ANNOTATION_SUPPORT_SEMANTICS,
        }
    )


def load_annotations_csv_rows(
    csv_path: Path, *, force_manual: bool = False
) -> tuple[bool, list[dict[str, Any]], str]:
    """Load effective rows or import their scientific fields as manual annotations."""
    if not csv_path.exists():
        return False, [], f"CSV file does not exist: {csv_path}"

    rows: list[dict[str, Any]] = []
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            required = {"description", "onset", "duration"}
            fieldnames = set(reader.fieldnames or [])
            if not required.issubset(fieldnames):
                return (
                    False,
                    [],
                    "CSV header must contain description,onset,duration.",
                )
            for row in reader:
                fields = {
                    key: str(row.get(key, "")).strip()
                    for key in ("description", "onset", "duration")
                }
                if not force_manual and (
                    row.get("source", "manual") != "manual" or row.get("source_ref")
                ):
                    fields.update(
                        source=row.get("source", "manual"),
                        source_ref=row.get("source_ref", ""),
                    )
                rows.append(fields)
    except Exception as exc:
        return False, [], f"Failed to read CSV: {exc}"

    _, invalid_rows = _normalize_annotation_rows(rows)
    if invalid_rows:
        return False, [], f"CSV contains invalid rows: {invalid_rows}"

    return True, rows, "CSV loaded."


def _normalize_annotation_rows(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[int]]:
    normalized: list[dict[str, Any]] = []
    invalid_rows: list[int] = []
    for idx, row in enumerate(rows):
        label = row.get("description")
        description = label.strip() if isinstance(label, str) else ""
        onset_raw = row.get("onset", "")
        duration_raw = row.get("duration", "")
        source = row.get("source", "manual")
        ref = row.get("source_ref", "")
        try:
            onset = float(onset_raw)
            duration = float(duration_raw)
            if source == "video":
                split_video_reference(ref)
        except (ValueError, TypeError, OverflowError):
            invalid_rows.append(idx)
            continue
        if (
            not description
            or source not in ("manual", "video")
            or (source == "manual" and ref != "")
            or isinstance(onset_raw, bool)
            or isinstance(duration_raw, bool)
            or not math.isfinite(onset)
            or not math.isfinite(duration)
            or duration < 0.0
        ):
            invalid_rows.append(idx)
            continue
        normalized.append(
            {
                "description": description,
                "onset": onset,
                "duration": duration,
                **video_row_provenance(row),
            }
        )
    normalized.sort(key=lambda item: float(item["onset"]))
    return normalized, invalid_rows


def _clip_annotation_rows_to_raw_support(
    rows: list[dict[str, Any]],
    raw: Any,
) -> tuple[list[dict[str, Any]], int, int]:
    """Clip rows to Raw-relative support and omit rows with no intersection."""
    support_stop = float(raw.n_times) / float(raw.info["sfreq"])
    positive_stop_limit = math.nextafter(support_stop, math.inf)
    effective_rows: list[dict[str, Any]] = []
    clipped_count = 0
    omitted_count = 0
    for row in rows:
        onset = float(row["onset"])
        duration = float(row["duration"])
        if duration == 0.0:
            if 0.0 <= onset < support_stop:
                effective_rows.append(dict(row))
            else:
                omitted_count += 1
            continue

        stop = onset + duration
        clipped_onset = max(onset, 0.0)
        clipped_stop = (
            min(stop, support_stop)
            if onset < 0.0 or stop > positive_stop_limit
            else stop
        )
        if clipped_stop <= clipped_onset:
            omitted_count += 1
            continue
        was_clipped = clipped_onset != onset or clipped_stop != stop
        clipped_duration = clipped_stop - clipped_onset if was_clipped else duration
        if was_clipped:
            clipped_count += 1
        effective_rows.append(
            {
                "description": str(row["description"]),
                "onset": clipped_onset,
                "duration": clipped_duration,
                **video_row_provenance(row),
            }
        )
    effective_rows.sort(key=lambda item: float(item["onset"]))
    return effective_rows, clipped_count, omitted_count


def apply_annotations_step(
    context: RecordContext,
    *,
    source: tuple[str, Path] | None,
    rows: list[dict[str, Any]],
    mark_filter_edges: bool = False,
    review_edits=None,
    mark_preproc_step_fn: MarkStepFn,
    invalidate_downstream_fn: InvalidateFn,
    read_raw_fif_fn: Callable[..., Any] | None = None,
    copy2_fn: Callable[..., Any] | None = None,
) -> tuple[bool, str]:
    """Apply annotations onto the nearest valid preceding artifact."""
    resolver = PathResolver(context)
    dst = preproc_step_raw_path(resolver, "annotations")
    csv_path = resolver.preproc_step_dir("annotations", create=True) / "annotations.csv"

    if source is None:
        mark_preproc_step_fn(
            resolver=resolver,
            step="annotations",
            completed=False,
            input_path="",
            output_path=str(dst),
            message="No valid preprocess input for annotations step.",
        )
        return False, "No valid preprocess input for annotations step."

    source_step, src = source
    captured = capture_preproc_input_generation(resolver, "annotations")
    if captured is None or captured[0] != source_step:
        return False, "Annotations source changed before input read."
    _, input_generations = captured
    result_generation_id = new_result_generation_id()

    normalized_rows, invalid_rows = _normalize_annotation_rows(rows)
    if invalid_rows:
        mark_preproc_step_fn(
            resolver=resolver,
            step="annotations",
            completed=False,
            input_path=str(src),
            output_path=str(dst),
            message=f"Invalid annotation rows: {invalid_rows}",
        )
        return False, f"Invalid annotation rows: {invalid_rows}"

    try:
        import mne
        from lfptensorpipe.preproc.ecg_remover import (
            ANNOTATIONS_FILTER_EDGE_DESCRIPTION,
            finalize_reviewed_bad_annotations,
        )

        if read_raw_fif_fn is None:
            read_raw_fif_fn = mne.io.read_raw_fif
        if not isinstance(mark_filter_edges, bool):
            raise ValueError("mark_filter_edges must be a boolean.")
        edge_params: dict[str, Any] = {"mark_filter_edges": mark_filter_edges}
        filter_support_radius_samples: int | None = None
        if mark_filter_edges:
            filter_generation_id, filter_support_radius_samples = (
                _accepted_filter_support(resolver, source_step)
            )
            edge_params.update(
                {
                    "filter_generation_id": filter_generation_id,
                    "filter_support_radius_samples": filter_support_radius_samples,
                }
            )

        config_path = preproc_step_config_path(resolver, "annotations")
        log_path = preproc_step_log_path(resolver, "annotations")
        with AtomicOutputSet(
            [dst, csv_path, config_path, log_path],
            cleanup_stale_residues=True,
        ) as output_set:
            staged_raw = output_set.staged_path(dst)
            if copy2_fn is None:
                raw = read_raw_fif_fn(str(src), preload=True, verbose="ERROR")
            else:
                # Keep an explicitly requested input copy outside the output FIF set.
                with TemporaryDirectory(dir=staged_raw.parent) as directory:
                    input_copy = Path(directory) / src.name
                    _copy_raw_fif_set(src, input_copy, copy2_fn=copy2_fn)
                    raw = read_raw_fif_fn(
                        str(input_copy), preload=True, verbose="ERROR"
                    )
            source_raw = raw.copy()
            effective_rows, clipped_count, omitted_count = (
                _clip_annotation_rows_to_raw_support(normalized_rows, raw)
            )
            first_time_s = float(raw.first_samp) / float(raw.info["sfreq"])
            new_onsets = [float(item["onset"]) for item in effective_rows]
            inherited_annotations = raw.annotations.copy()
            if inherited_annotations.orig_time is None:
                inherited_annotations.onset -= first_time_s
            else:
                new_onsets = [onset + first_time_s for onset in new_onsets]
            annotations = mne.Annotations(
                onset=new_onsets,
                duration=[float(item["duration"]) for item in effective_rows],
                description=[str(item["description"]) for item in effective_rows],
                orig_time=inherited_annotations.orig_time,
                extras=[
                    (
                        {
                            "source": VIDEO_ANNOTATION_SOURCE,
                            "source_ref": row["source_ref"],
                        }
                        if row.get("source") == "video"
                        else {}
                    )
                    for row in effective_rows
                ],
            )
            raw.set_annotations(inherited_annotations + annotations)

            reviewed_raw = raw
            raw = finalize_reviewed_bad_annotations(
                source_raw,
                reviewed_raw,
                mark_filter_edges=mark_filter_edges,
                edge_description=ANNOTATIONS_FILTER_EDGE_DESCRIPTION,
                review_label="Annotations",
                filter_support_radius_samples=filter_support_radius_samples,
            )
            close = getattr(source_raw, "close", None)
            if callable(close):
                close()
            if raw is not reviewed_raw:
                close = getattr(reviewed_raw, "close", None)
                if callable(close):
                    close()

            replay_params = write_reviewed_fif(
                staged_raw,
                lambda path: raw.save(str(path), overwrite=True),
                review_edits,
                resolver=resolver,
                step="annotations",
                source_step=source_step,
                mark_filter_edges=mark_filter_edges,
            )

            with output_set.staged_path(csv_path).open(
                "w",
                encoding="utf-8",
                newline="",
            ) as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "description",
                        "onset",
                        "duration",
                        "source",
                        "source_ref",
                    ],
                )
                writer.writeheader()
                for item in effective_rows:
                    writer.writerow(
                        {
                            "description": str(item["description"]),
                            "onset": float(item["onset"]),
                            "duration": float(item["duration"]),
                            "source": item.get("source", "manual"),
                            "source_ref": item.get("source_ref", ""),
                        }
                    )

            video_count = sum(row.get("source") == "video" for row in effective_rows)
            provenance_params = {
                "source_row_counts": {
                    "manual": len(effective_rows) - video_count,
                    "video": video_count,
                },
                "video_annotation_revisions": sorted(
                    {
                        row["source_ref"].split("/")[0]
                        for row in normalized_rows
                        if row.get("source") == "video"
                    }
                ),
            }
            write_preproc_step_config(
                resolver=resolver,
                step="annotations",
                path=output_set.staged_path(config_path),
                config={
                    "row_count": len(effective_rows),
                    "submitted_row_count": len(normalized_rows),
                    "clipped_row_count": clipped_count,
                    "omitted_row_count": omitted_count,
                    "csv_path": str(csv_path),
                    **provenance_params,
                    **edge_params,
                    _ANNOTATION_SUPPORT_SEMANTICS_KEY: (ANNOTATION_SUPPORT_SEMANTICS),
                },
            )
            mark_preproc_step_fn(
                resolver=resolver,
                step="annotations",
                completed=True,
                params=params_with_generation_lineage(
                    {
                        "row_count": len(effective_rows),
                        "submitted_row_count": len(normalized_rows),
                        "clipped_row_count": clipped_count,
                        "omitted_row_count": omitted_count,
                        "source_step": source_step,
                        **provenance_params,
                        **replay_params,
                        **edge_params,
                        _ANNOTATION_SUPPORT_SEMANTICS_KEY: (
                            ANNOTATION_SUPPORT_SEMANTICS
                        ),
                    },
                    result_generation_id=result_generation_id,
                    input_generations=input_generations,
                ),
                input_path=str(src),
                output_path=str(dst),
                message=f"Annotations step completed using source: {source_step}.",
                log_path=output_set.staged_path(log_path),
            )
            if not preproc_input_generation_matches(
                resolver,
                "annotations",
                source_step=source_step,
                input_generations=input_generations,
            ):
                raise PreprocInputGenerationChanged(
                    "Annotations source changed during execution."
                )
            output_set.commit()
    except ReviewReplayError:
        raise
    except PreprocInputGenerationChanged as exc:
        return False, f"Annotations step failed: {exc}"
    except Exception as exc:
        if not review_edits:
            mark_preproc_step_fn(
                resolver=resolver,
                step="annotations",
                completed=False,
                input_path=str(src),
                output_path=str(dst),
                message=f"Annotations step failed: {exc}",
            )
        return False, f"Annotations step failed: {exc}"

    invalidate_downstream_fn(context, "annotations")
    return True, "Annotations step completed."
