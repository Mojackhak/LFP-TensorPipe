"""Standalone CLI for single-record and batch Lead-DBS Localize apply and inspection."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

from lfptensorpipe.anat.lead_config import discover_regions
from lfptensorpipe.app.config_store import AppConfigStore
from lfptensorpipe.app.dataset.validation import (
    validate_record_name,
    validate_subject_name,
)
from lfptensorpipe.app.path_resolver import PathResolver, RecordContext
from lfptensorpipe.io.atomic_file import write_json_atomically

from .cli import ConfigError, RunFailed, _patch_state
from .localize import service as svc
from .localize.config import (
    OVERLAP,
    POINT,
    build_lead_signature,
    normalize_localize_match_payload,
    validate_match_contacts,
)
from .localize.paths import (
    CONTACT_STEM,
    LEAD_DBS,
    TABLE_STEMS,
    applied_source,
    discover_atlases,
    infer_subject_space,
    localize_indicator_state,
    localize_log_path,
    localize_panel_state,
    localize_record_dir,
    record_channel_fif,
    source_directory,
    source_results,
)
from .shared.runlog_store import read_run_log, read_ui_state
from .tensor.selectors import load_tensor_channel_inventory


def _read_json_file(path: Path) -> Any:
    try:
        return json.loads(path.expanduser().resolve().read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Could not read JSON file {path}: {exc}") from exc


def _discover_subjects(project_root: Path) -> list[str]:
    deriv_root = project_root / "derivatives" / "lfptensorpipe"
    if not deriv_root.is_dir():
        raise ConfigError(f"Derivatives directory not found: {deriv_root}")
    subjects = sorted(
        item.name
        for item in deriv_root.iterdir()
        if item.is_dir() and not item.name.startswith(".") and item.name.startswith("sub-")
    )
    if not subjects:
        raise ConfigError(f"No subjects found under {deriv_root}")
    return subjects


def _discover_records(project_root: Path, subject: str) -> list[str]:
    subject_root = project_root / "derivatives" / "lfptensorpipe" / subject
    if not subject_root.is_dir():
        raise ConfigError(f"Subject directory not found: {subject_root}")
    records: list[str] = []
    for item in sorted(subject_root.iterdir()):
        if not item.is_dir() or item.name.startswith("."):
            continue
        ctx = RecordContext(project_root, subject, item.name)
        if record_channel_fif(ctx).is_file():
            records.append(item.name)
    return records


def _resolve_subject_path(subject_path_arg: Path) -> tuple[Path, str]:
    subject_path = subject_path_arg.expanduser().resolve()
    if (
        not subject_path.is_dir()
        or subject_path.parent.name != "lfptensorpipe"
        or subject_path.parent.parent.name != "derivatives"
    ):
        raise ConfigError(
            "--subject-path must be an existing <project>/derivatives/lfptensorpipe/<subject> directory."
        )
    ok, message = validate_subject_name(subject_path.name)
    if not ok:
        raise ConfigError(message)
    return subject_path.parents[2], subject_path.name


def _resolve_targets(args: argparse.Namespace) -> tuple[Path, list[RecordContext]]:
    has_sub_path = args.subject_path is not None
    has_proj = args.project_root is not None
    if has_sub_path and has_proj:
        raise ConfigError("Specify either --subject-path or --project-root, not both.")
    if not has_sub_path and not has_proj:
        raise ConfigError("Provide --subject-path or --project-root.")

    if has_sub_path:
        if args.all_subjects or args.subject:
            raise ConfigError(
                "--subject and --all-subjects cannot be combined with --subject-path."
            )
        project_root, subject = _resolve_subject_path(args.subject_path)
        subjects = [subject]
    else:
        project_root = args.project_root.expanduser().resolve()
        if not (project_root / "derivatives" / "lfptensorpipe").is_dir():
            raise ConfigError(
                f"--project-root does not contain derivatives/lfptensorpipe: {project_root}"
            )
        if args.all_subjects and args.subject:
            raise ConfigError("Specify either --all-subjects or --subject, not both.")
        if args.all_subjects:
            subjects = _discover_subjects(project_root)
        elif args.subject:
            subjects = list(dict.fromkeys(args.subject))
            for sub in subjects:
                ok, msg = validate_subject_name(sub)
                if not ok:
                    raise ConfigError(msg)
        else:
            raise ConfigError(
                "With --project-root, provide --all-subjects or --subject."
            )

    if args.all_records and args.record:
        raise ConfigError("Specify either --all-records or --record, not both.")
    if not args.all_records and not args.record:
        raise ConfigError("Provide --record or --all-records.")

    targets: list[RecordContext] = []
    for subject in subjects:
        if args.all_records:
            records = _discover_records(project_root, subject)
        else:
            records = list(dict.fromkeys(args.record))
            for rec in records:
                ok, msg = validate_record_name(rec)
                if not ok:
                    raise ConfigError(msg)
        for record in records:
            ctx = RecordContext(project_root, subject, record)
            if not record_channel_fif(ctx).is_file():
                raise ConfigError(
                    f"Imported channel FIF not found for {subject}/{record}."
                )
            targets.append(ctx)

    if not targets:
        raise ConfigError("No imported records matched the requested target flags.")
    return project_root, targets


def _extract_match_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ConfigError("Localize match JSON must be an object.")
    if "localize" in payload and isinstance(payload["localize"], dict):
        nested = payload["localize"].get("match")
        if isinstance(nested, dict):
            return deepcopy(nested)
    if "match" in payload and isinstance(payload["match"], dict):
        return deepcopy(payload["match"])
    if isinstance(payload.get("mappings"), list):
        return deepcopy(payload)
    raise ConfigError(
        "Localize match JSON must contain a 'mappings' list or 'localize.match'."
    )


def _load_saved_match(context: RecordContext) -> dict[str, Any] | None:
    resolver = PathResolver(context)
    ui_state = read_ui_state(resolver.record_ui_state_path(create=False)) or {}
    loc_ui = ui_state.get("localize") if isinstance(ui_state, dict) else None
    if isinstance(loc_ui, dict) and isinstance(loc_ui.get("match"), dict):
        return deepcopy(loc_ui["match"])
    log = read_run_log(
        localize_log_path(context.project_root, context.subject, context.record)
    )
    saved = source_results(log).get(LEAD_DBS, {})
    match_sig = saved.get("match_signature")
    if isinstance(match_sig, list) and match_sig:
        return {"completed": True, "mappings": deepcopy(match_sig)}
    return None


def _cmd_localize_apply(
    args: argparse.Namespace,
    *,
    config_store: AppConfigStore | None = None,
) -> int:
    project_root, targets = _resolve_targets(args)
    if args.match is not None and len(targets) != 1:
        raise ConfigError("--match can only be used with a single target record.")

    atlas = str(args.atlas).strip()
    if not atlas:
        raise ConfigError("--atlas must be non-empty.")
    assignment = str(args.region_assignment)
    regions = list(dict.fromkeys(str(item).strip() for item in args.regions if str(item).strip()))
    if not regions:
        raise ConfigError("--regions must contain at least one region name.")

    match_override = (
        _extract_match_payload(_read_json_file(args.match))
        if args.match is not None
        else None
    )

    store = config_store or AppConfigStore()
    store.ensure_core_files()
    paths = svc.load_localize_paths(store)

    # Validate space, atlas, regions, and saved matches upfront before starting MATLAB.
    subject_spaces: dict[str, str] = {}
    record_channels: dict[tuple[str, str], tuple[str, ...]] = {}
    record_raw_matches: dict[tuple[str, str], dict[str, Any]] = {}
    for ctx in targets:
        if ctx.subject not in subject_spaces:
            space, msg = infer_subject_space(project_root, ctx.subject)
            if space is None:
                raise RunFailed(f"{ctx.subject}: {msg}")
            if atlas not in discover_atlases(paths.leaddbs_dir, space):
                raise ConfigError(
                    f"Unavailable Localize atlas for {ctx.subject} ({space}): {atlas!r}"
                )
            available_regions = set(
                discover_regions(
                    paths.leaddbs_dir / "templates" / "space" / space / "atlases" / atlas
                )
            )
            missing_regions = [r for r in regions if r not in available_regions]
            if missing_regions:
                raise ConfigError(
                    f"Unavailable region(s) in atlas {atlas!r}: {missing_regions}"
                )
            subject_spaces[ctx.subject] = space

        channels = load_tensor_channel_inventory(record_channel_fif(ctx)).all_channels
        raw_match = (
            deepcopy(match_override)
            if match_override is not None
            else _load_saved_match(ctx)
        )
        if raw_match is None:
            raise ConfigError(
                f"No saved Localize contact match found for {ctx.subject}/{ctx.record}; "
                "configure contact pairings first or pass --match."
            )
        if args.rep_coord is not None and isinstance(raw_match.get("mappings"), list):
            for row in raw_match["mappings"]:
                if isinstance(row, dict):
                    row["rep_coord"] = args.rep_coord
        try:
            normalized_match = normalize_localize_match_payload(
                raw_match, expected_channels=channels, strict=True
            )
        except ValueError as exc:
            raise ConfigError(
                f"Invalid Localize match for {ctx.subject}/{ctx.record}: {exc}"
            ) from exc
        record_channels[(ctx.subject, ctx.record)] = channels
        record_raw_matches[(ctx.subject, ctx.record)] = normalized_match

    recon_cache: dict[str, dict[str, Any]] = {}
    sig_cache: dict[str, list[dict[str, Any]]] = {}
    failed_subjects: dict[str, str] = {}
    completed = 0
    failed: list[tuple[str, str]] = []
    matlab_started = False

    try:
        for ctx in targets:
            key = (ctx.subject, ctx.record)
            space = subject_spaces[ctx.subject]
            channels = record_channels[key]
            match = deepcopy(record_raw_matches[key])

            if ctx.subject in failed_subjects:
                msg_rec = failed_subjects[ctx.subject]
                failed.append((f"{ctx.subject}/{ctx.record}", msg_rec))
                print(f"FAIL {ctx.subject}/{ctx.record}: {msg_rec}", file=sys.stderr)
                continue

            if ctx.subject not in recon_cache:
                matlab_started = True
                ok_rec, msg_rec, recon = svc.load_reconstruction_contacts(
                    project_root, ctx.subject, paths
                )
                if not ok_rec or not isinstance(recon, dict):
                    err_text = msg_rec or "Failed to load reconstruction."
                    failed_subjects[ctx.subject] = err_text
                    failed.append((f"{ctx.subject}/{ctx.record}", err_text))
                    print(
                        f"FAIL {ctx.subject}/{ctx.record}: {err_text}",
                        file=sys.stderr,
                    )
                    if svc.matlab_runtime_status()[0] == "failed":
                        raise RunFailed(err_text)
                    continue
                recon_cache[ctx.subject] = recon
                sig_cache[ctx.subject] = build_lead_signature(recon["leads"])

            recon = recon_cache[ctx.subject]
            signature = sig_cache[ctx.subject]
            try:
                validate_match_contacts(match, signature)
            except ValueError as exc:
                failed.append((f"{ctx.subject}/{ctx.record}", str(exc)))
                print(
                    f"FAIL {ctx.subject}/{ctx.record}: {exc}",
                    file=sys.stderr,
                )
                continue

            match.update(
                subject=ctx.subject,
                record=ctx.record,
                space=space,
                atlas=atlas,
                lead_signature=signature,
            )
            ok, message = svc.run_localize_apply(
                project_root=project_root,
                subject=ctx.subject,
                record=ctx.record,
                space=space,
                atlas=atlas,
                selected_regions=regions,
                region_assignment=assignment,
                paths=paths,
                channels=channels,
                load_match_payload_fn=lambda *_args, _m=match: _m,
                load_reconstruction_contacts_fn=lambda *_args, _r=recon: (True, "", _r),
            )
            if not ok:
                failed.append((f"{ctx.subject}/{ctx.record}", message))
                print(
                    f"FAIL {ctx.subject}/{ctx.record}: {message}",
                    file=sys.stderr,
                )
                continue

            _patch_state(
                ctx,
                ("localize",),
                {
                    "atlas": atlas,
                    "selected_regions": list(regions),
                    "match": match,
                    "selected_source": LEAD_DBS,
                    "region_assignment": assignment,
                },
            )
            completed += 1
            print(f"OK {ctx.subject}/{ctx.record}: {message}")
    finally:
        if matlab_started and not svc.shutdown_matlab_runtime():
            raise RunFailed("Localize could not shut down its owned MATLAB runtime.")

    print(
        f"localize apply summary: completed={completed}/{len(targets)}, "
        f"failed={len(failed)}"
    )
    if failed:
        return 1
    return 0


def _cmd_localize_inspect(args: argparse.Namespace) -> int:
    project_root, targets = _resolve_targets(args)
    records_out: list[dict[str, Any]] = []
    unconfirmed_records: list[str] = []
    non_green_records: list[str] = []

    for ctx in targets:
        indicator = localize_indicator_state(project_root, ctx.subject, ctx.record)
        log = read_run_log(
            localize_log_path(project_root, ctx.subject, ctx.record)
        )
        active = applied_source(log)
        params = source_results(log).get(active, {}) if active else {}
        resolver = PathResolver(ctx)
        ui = read_ui_state(resolver.record_ui_state_path(create=False)) or {}
        loc_ui = ui.get("localize") if isinstance(ui, dict) else {}
        if not isinstance(loc_ui, dict):
            loc_ui = {}
        panel_state = localize_panel_state(
            project_root,
            ctx.subject,
            ctx.record,
            atlas=loc_ui.get("atlas"),
            selected_regions=loc_ui.get("selected_regions"),
            match_payload=loc_ui.get("match"),
            source=loc_ui.get("selected_source") or active,
            region_assignment=str(loc_ui.get("region_assignment", POINT)),
        )
        if indicator != "green" or panel_state != "green":
            non_green_records.append(f"{ctx.subject}/{ctx.record}")

        root_dir = localize_record_dir(project_root, ctx.subject, ctx.record)
        src_dir = source_directory(root_dir, active or LEAD_DBS)
        ch_csv = src_dir / (TABLE_STEMS[0] + ".csv")
        overlap_csv = src_dir / (CONTACT_STEM + ".csv")
        channel_rows = (
            pd.read_csv(ch_csv)
            .astype(object)
            .where(lambda df: pd.notna(df), None)
            .to_dict("records")
            if ch_csv.is_file()
            else []
        )
        overlap_rows = (
            pd.read_csv(overlap_csv)
            .astype(object)
            .where(lambda df: pd.notna(df), None)
            .to_dict("records")
            if overlap_csv.is_file()
            else []
        )
        unconfirmed = bool(params.get("unconfirmed_orientation", False))
        if unconfirmed:
            unconfirmed_records.append(f"{ctx.subject}/{ctx.record}")

        records_out.append(
            {
                "subject": ctx.subject,
                "record": ctx.record,
                "indicator_state": indicator,
                "panel_state": panel_state,
                "active_source": active,
                "atlas": params.get("atlas"),
                "region_assignment": params.get("region_assignment", POINT),
                "selected_regions": params.get("selected_regions_signature", []),
                "point_transform": params.get("point_transform"),
                "unconfirmed_orientation": unconfirmed,
                "channels": channel_rows,
                "contacts": overlap_rows,
            }
        )

    payload = {
        "schema": "lfptensorpipe.localize-inspect",
        "project_root": str(project_root),
        "record_count": len(records_out),
        "green_count": len(records_out) - len(non_green_records),
        "non_green_records": non_green_records,
        "unconfirmed_orientation_records": unconfirmed_records,
        "records": records_out,
    }
    if args.output is not None:
        write_json_atomically(args.output.expanduser().resolve(), payload)
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"localize inspect: {payload['green_count']}/{payload['record_count']} green | "
            f"unconfirmed_orientation={len(unconfirmed_records)}"
        )
        print(
            f"{'Record':28s} {'Ind':>6s} {'Pnl':>6s} {'Mode':>24s} {'Regions':>10s} {'Unconf':>6s}"
        )
        for row in records_out:
            label = f"{row['subject']}/{row['record']}"
            regs = ",".join(row["selected_regions"] or [])
            print(
                f"{label:28s} {row['indicator_state']:>6s} {row['panel_state']:>6s} "
                f"{str(row['region_assignment']):>24s} {regs:>10s} "
                f"{'YES' if row['unconfirmed_orientation'] else 'no':>6s}"
            )
    return 0


def _add_target_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--subject-path",
        type=Path,
        help="Path to <project>/derivatives/lfptensorpipe/<subject>.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        help="Project root containing derivatives/lfptensorpipe/.",
    )
    parser.add_argument(
        "--subject",
        nargs="+",
        help="One or more subject IDs under --project-root.",
    )
    parser.add_argument(
        "--all-subjects",
        action="store_true",
        help="Process every subject under --project-root/derivatives/lfptensorpipe.",
    )
    parser.add_argument(
        "--record",
        nargs="+",
        help="One or more imported record names.",
    )
    parser.add_argument(
        "--all-records",
        action="store_true",
        help="Process every imported record under each selected subject.",
    )


def _build_localize_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lfptp localize")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_apply = sub.add_parser(
        "apply",
        help="Configure and run Lead-DBS Localize for one or more imported records.",
    )
    _add_target_flags(p_apply)
    p_apply.add_argument(
        "--atlas",
        required=True,
        help="Exact Lead-DBS atlas folder name in the subject MNI space.",
    )
    p_apply.add_argument(
        "--region-assignment",
        choices=(POINT, OVERLAP),
        default=POINT,
        help="Region assignment method (default: representative_point).",
    )
    p_apply.add_argument(
        "--regions",
        nargs="+",
        required=True,
        help="One or more interested region names in --atlas.",
    )
    p_apply.add_argument(
        "--rep-coord",
        choices=("Anode", "Cathode", "Mid"),
        default=None,
        help="Optional rep_coord override applied to every channel mapping.",
    )
    p_apply.add_argument(
        "--match",
        type=Path,
        default=None,
        help="Optional match JSON override (single-record runs only).",
    )

    p_inspect = sub.add_parser(
        "inspect",
        help="Inspect Localize indicator/panel states and contact overlap tables.",
    )
    _add_target_flags(p_inspect)
    p_inspect.add_argument("--output", type=Path, help="Output JSON summary path.")
    p_inspect.add_argument("--json", action="store_true")
    return parser


def localize_main(argv: list[str] | None = None) -> int:
    parser = _build_localize_parser()
    args = parser.parse_args(argv)
    try:
        if args.subcommand == "apply":
            return _cmd_localize_apply(args)
        return _cmd_localize_inspect(args)
    except (ConfigError, ValueError) as exc:
        print(f"Invalid configuration: {exc}", file=sys.stderr)
        return 2
    except (OSError, RunFailed) as exc:
        print(f"localize failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        svc.shutdown_matlab_runtime()
        print("localize interrupted.", file=sys.stderr)
        return 130
