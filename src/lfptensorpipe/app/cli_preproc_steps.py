"""Standalone CLI commands for Signal Repair and Filter configuration & QC review."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from lfptensorpipe.cli import record_context, target_arguments
from lfptensorpipe.io.atomic_file import write_json_atomically

from .cli import ConfigError, RunFailed, _checked_result, _patch_state
from .cli_preprocess import step_entry, sync_preproc_step_ui_state
from .path_resolver import PathResolver
from .preproc import service as svc
from .preproc.lineage import preproc_step_lineage_is_current
from .preproc.paths import (
    preproc_filter_preview_raw_path,
    preproc_step_raw_path,
)
from .preproc.review_edits import apply_edits, current_state
from .shared.runlog_store import read_ui_state


def _read_json_file(path: Path) -> Any:
    try:
        return json.loads(path.expanduser().resolve().read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Could not read JSON file {path}: {exc}") from exc


def _resolve_context(args: argparse.Namespace):
    if getattr(args, "trial", None) is not None:
        raise ConfigError("--trial is not accepted for preprocessing commands.")
    try:
        return record_context(args)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def _extract_signal_repair_settings(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ConfigError("Signal Repair settings JSON must be an object.")
    if "preprocess" in payload and isinstance(payload["preprocess"], dict):
        sr = payload["preprocess"].get("signal_repair")
        if isinstance(sr, dict) and isinstance(sr.get("settings"), dict):
            return deepcopy(sr["settings"])
    if "settings" in payload and isinstance(payload["settings"], dict):
        return deepcopy(payload["settings"])
    return deepcopy(payload)


def _extract_signal_repair_decisions(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return deepcopy(payload)
    if isinstance(payload, dict):
        if isinstance(payload.get("decisions"), list):
            return deepcopy(payload["decisions"])
        preproc = payload.get("preprocess")
        if isinstance(preproc, dict):
            sr = preproc.get("signal_repair")
            if isinstance(sr, dict) and isinstance(sr.get("decisions"), list):
                return deepcopy(sr["decisions"])
    raise ConfigError(
        "Signal Repair decisions JSON must be a list or contain a 'decisions' list."
    )


def _extract_filter_edits(payload: Any) -> list[dict[str, Any]] | dict[str, Any]:
    if isinstance(payload, list):
        return deepcopy(payload)
    if isinstance(payload, dict):
        if isinstance(payload.get("edits"), list):
            return deepcopy(payload["edits"])
        if isinstance(payload.get("review_edits"), list):
            return deepcopy(payload["review_edits"])
        if "accepted_state" in payload:
            return deepcopy(payload)
        preproc = payload.get("preprocess")
        if isinstance(preproc, dict):
            flt = preproc.get("filter")
            if isinstance(flt, dict) and "review" in flt:
                review = flt["review"]
                if review == "detected":
                    return []
                if isinstance(review, (list, dict)):
                    return deepcopy(review)
    raise ConfigError(
        "Filter edits JSON must be a review_edits list or exported preprocess recipe."
    )


def _build_signal_repair_settings(args: argparse.Namespace) -> dict[str, Any]:
    from lfptensorpipe.preproc.signal_repair import (
        default_signal_repair_params,
        normalize_signal_repair_params,
    )

    merged = default_signal_repair_params()
    if args.settings is not None:
        loaded = _extract_signal_repair_settings(_read_json_file(args.settings))
        for kind in ("gaps", "peaks"):
            section = loaded.get(kind)
            if section is not None:
                if not isinstance(section, dict):
                    raise ConfigError(f"{kind} settings must be an object.")
                merged[kind].update(section)

    gap_overrides = {
        "enabled": args.gaps_enabled,
        "method": args.gaps_method,
        "max_samples": args.gaps_max_samples,
        "per_channel": args.gaps_per_channel,
        "context_samples": args.gaps_context_samples,
    }
    for key, value in gap_overrides.items():
        if value is not None:
            merged["gaps"][key] = value

    peak_overrides = {
        "enabled": args.peaks_enabled,
        "method": args.peaks_method,
        "detection_method": args.peaks_detector,
        "max_samples": args.peaks_max_samples,
        "context_samples": args.peaks_context_samples,
        "baseline_window_s": args.baseline_window_s,
        "detection_window_s": args.detection_window_s,
        "mad_threshold": args.mad_threshold,
        "zscore_threshold": args.zscore_threshold,
        "background_window_s": args.background_window_s,
        "guard_interval_ms": args.guard_interval_ms,
        "prediction_threshold": args.prediction_threshold,
        "slope_threshold": args.slope_threshold,
    }
    for key, value in peak_overrides.items():
        if value is not None:
            merged["peaks"][key] = value

    try:
        return normalize_signal_repair_params(merged)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def _row_max_abs_delta_uv(item: dict[str, Any]) -> float:
    orig = item.get("original_samples")
    interp = item.get("interpolated_samples")
    if orig is None or interp is None:
        return 0.0
    diff = np.abs(np.asarray(interp, dtype=float) - np.asarray(orig, dtype=float))
    if diff.size == 0 or not np.any(np.isfinite(diff)):
        return 0.0
    return float(np.nanmax(diff) * 1e6)


def _render_signal_repair_qc_plot(
    raw: Any,
    rows: list[dict[str, Any]],
    output_path: Path,
    *,
    max_plots: int,
) -> None:
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib.pyplot as plt

    sfreq = float(raw.info["sfreq"])
    data = raw.get_data() * 1e6
    ch_names = list(raw.ch_names)
    selected = rows[:max_plots]
    if not selected:
        fig, ax = plt.subplots(figsize=(8, 2.2), dpi=140)
        ax.text(
            0.5,
            0.5,
            "No reviewable Signal Repair intervals detected.",
            ha="center",
            va="center",
            fontsize=11,
        )
        ax.axis("off")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
        return

    ncols = min(4, len(selected))
    nrows = int(math.ceil(len(selected) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.0 * ncols, 2.3 * nrows), dpi=140, squeeze=False
    )
    pad = max(12, int(round(0.06 * sfreq)))
    for idx, item in enumerate(selected):
        ax = axes[idx // ncols][idx % ncols]
        start = int(item["start_sample"])
        stop = int(item["stop_sample"])
        lo = max(0, start - pad)
        hi = min(raw.n_times, stop + pad)
        ch = item.get("channel")
        if ch is None and item.get("channels"):
            ch = str(item["channels"][0])
            ch_idx = ch_names.index(ch)
            orig_seg = np.asarray(item["original_samples"][0], dtype=float) * 1e6
            interp_seg = np.asarray(item["interpolated_samples"][0], dtype=float) * 1e6
        else:
            ch = str(ch)
            ch_idx = ch_names.index(ch)
            orig_seg = np.asarray(item["original_samples"], dtype=float) * 1e6
            interp_seg = np.asarray(item["interpolated_samples"], dtype=float) * 1e6

        cur = data[ch_idx, lo:hi].copy()
        orig_trace = cur.copy()
        interp_trace = cur.copy()
        orig_trace[start - lo : stop - lo] = orig_seg
        interp_trace[start - lo : stop - lo] = interp_seg
        base = float(np.median(interp_trace))
        t_ms = (np.arange(lo, hi) - start) / sfreq * 1000.0

        ax.axvspan(
            0.0,
            max(1, stop - start - 1) / sfreq * 1000.0 if stop - start > 1 else 0.0,
            color="#f59e0b",
            alpha=0.18,
        )
        ax.plot(t_ms, orig_trace - base, color="#d95f02", lw=1.1, label="Original")
        ax.plot(t_ms, interp_trace - base, color="#1b9e77", lw=1.1, label="Repaired")
        state_tag = "ACC" if item["accepted"] else "REJ"
        ax.set_title(
            f"#{idx} [{state_tag}] {ch} {item['kind'][:-1]} "
            f"{start / sfreq:.2f}s ({stop - start}pt)",
            fontsize=8,
        )
        ax.tick_params(labelsize=7)
        if idx == 0:
            ax.legend(fontsize=7, frameon=False)
    for idx in range(len(selected), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    fig.suptitle(
        f"Signal Repair QC ({len(selected)}/{len(rows)} reviewable intervals shown)",
        fontsize=10,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _cmd_signal_repair_apply(args: argparse.Namespace) -> int:
    context = _resolve_context(args)
    settings = _build_signal_repair_settings(args)
    decisions = (
        _extract_signal_repair_decisions(_read_json_file(args.decisions))
        if args.decisions is not None
        else None
    )
    message = _checked_result(
        svc.apply_signal_repair_step(
            context,
            params=settings,
            decisions=decisions,
        )
    )
    sync_preproc_step_ui_state(context, "signal_repair")
    print(f"signal-repair apply completed: {context.subject}/{context.record}\n{message}")
    return 0


def _load_current_signal_repair(context):
    import mne

    resolver = PathResolver(context)
    if not preproc_step_lineage_is_current(resolver, "signal_repair"):
        raise RunFailed(
            "A current accepted Signal Repair result is required. Run 'lfptp signal-repair apply' first."
        )
    entry = step_entry(resolver, "signal_repair")
    params = entry.get("params")
    if not isinstance(params, dict):
        raise RunFailed("Signal Repair log is missing params.")
    raw_path = preproc_step_raw_path(resolver, "signal_repair", create=False)
    if not raw_path.is_file():
        raise RunFailed(f"Signal Repair FIF not found: {raw_path}")
    raw = mne.io.read_raw_fif(str(raw_path), preload=True, verbose="ERROR")
    return resolver, entry, params, raw


def _cmd_signal_repair_review_list(args: argparse.Namespace) -> int:
    from lfptensorpipe.preproc.repair_review import SignalRepairReview

    if args.max_plots < 1:
        raise ConfigError("--max-plots must be >= 1.")
    context = _resolve_context(args)
    _, _, params, raw = _load_current_signal_repair(context)
    try:
        sfreq = float(raw.info["sfreq"])
        review = SignalRepairReview(raw, params.get("intervals", []))
        rows_out = []
        for idx, item in enumerate(review.rows):
            start = int(item["start_sample"])
            stop = int(item["stop_sample"])
            rows_out.append(
                {
                    "index": idx,
                    "channel": item.get("channel"),
                    "kind": str(item["kind"]),
                    "start_sample": start,
                    "stop_sample": stop,
                    "start_s": round(start / sfreq, 6),
                    "end_s": round(stop / sfreq, 6),
                    "samples": stop - start,
                    "accepted": bool(item["accepted"]),
                    "max_abs_delta_uv": round(_row_max_abs_delta_uv(item), 3),
                }
            )
        payload = {
            "schema": "lfptensorpipe.signal-repair-review",
            "subject": context.subject,
            "record": context.record,
            "sfreq": sfreq,
            "settings": params.get("settings", {}),
            "summary": params.get("summary", {}),
            "decisions": rows_out,
        }
        if args.output is not None:
            write_json_atomically(args.output.expanduser().resolve(), payload)
        if args.qc_plot is not None:
            _render_signal_repair_qc_plot(
                raw,
                review.rows,
                args.qc_plot.expanduser().resolve(),
                max_plots=args.max_plots,
            )
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"{context.subject}/{context.record}: {len(rows_out)} reviewable interval(s) "
                f"(accepted={sum(r['accepted'] for r in rows_out)}, "
                f"rejected={sum(not r['accepted'] for r in rows_out)})"
            )
            if rows_out:
                print(
                    f"{'Idx':>4s} {'State':>6s} {'Channel':>8s} {'Kind':>6s} "
                    f"{'Start(s)':>9s} {'End(s)':>9s} {'Pts':>4s} {'MaxDelta(uV)':>12s}"
                )
                for row in rows_out:
                    ch_label = "-" if row["channel"] is None else str(row["channel"])
                    state = "ACCEPT" if row["accepted"] else "REJECT"
                    print(
                        f"{row['index']:4d} {state:>6s} {ch_label:>8s} {row['kind']:>6s} "
                        f"{row['start_s']:9.3f} {row['end_s']:9.3f} {row['samples']:4d} "
                        f"{row['max_abs_delta_uv']:12.2f}"
                    )
        return 0
    finally:
        raw.close()


def _cmd_signal_repair_review_apply(args: argparse.Namespace) -> int:
    from lfptensorpipe.preproc.repair_review import (
        SignalRepairReview,
        interval_id,
    )

    if args.accept_all and args.reject_all:
        raise ConfigError("Cannot specify both --accept-all and --reject-all.")
    context = _resolve_context(args)
    _, _, params, raw = _load_current_signal_repair(context)
    try:
        review = SignalRepairReview(raw, params.get("intervals", []))
        ch_set = set(raw.ch_names)
        decisions = [
            {
                key: item[key]
                for key in ("channel", "kind", "start_sample", "stop_sample", "accepted")
            }
            for item in review.rows
        ]
        before_flags = [row["accepted"] for row in decisions]
        if args.decisions is not None:
            loaded = _extract_signal_repair_decisions(_read_json_file(args.decisions))
            by_id = {}
            for row in loaded:
                if not isinstance(row, dict) or type(row.get("accepted")) is not bool:
                    raise ConfigError(
                        "Each decision row requires a Boolean 'accepted' field."
                    )
                try:
                    key = interval_id(row)
                except (KeyError, TypeError) as exc:
                    raise ConfigError("Invalid Signal Repair decision identity.") from exc
                by_id[key] = row["accepted"]
            current_ids = [interval_id(row) for row in decisions]
            if len(by_id) != len(loaded) or set(by_id) != set(current_ids):
                raise ConfigError(
                    "Provided decisions do not match the current Signal Repair candidates."
                )
            for row in decisions:
                row["accepted"] = by_id[interval_id(row)]

        kind_filter = args.kind
        if args.accept_all or args.reject_all:
            target_val = bool(args.accept_all)
            for row in decisions:
                if kind_filter is None or row["kind"] == kind_filter:
                    row["accepted"] = target_val

        for ch_list, target_val in (
            (args.accept_channel or [], True),
            (args.reject_channel or [], False),
        ):
            for ch in ch_list:
                if ch not in ch_set:
                    raise ConfigError(f"Unknown channel: {ch!r}")
                for row in decisions:
                    if row["channel"] == ch and (
                        kind_filter is None or row["kind"] == kind_filter
                    ):
                        row["accepted"] = target_val

        for idx_list, target_val in (
            (args.accept_index or [], True),
            (args.reject_index or [], False),
        ):
            for idx in idx_list:
                if idx < 0 or idx >= len(decisions):
                    raise ConfigError(
                        f"Decision index {idx} out of range [0, {max(0, len(decisions) - 1)}]."
                    )
                decisions[idx]["accepted"] = target_val

        after_flags = [row["accepted"] for row in decisions]
        saved_settings = params.get("settings")
        if not isinstance(saved_settings, dict):
            raise RunFailed("Saved Signal Repair log is missing settings.")
        saved_review_edits = params.get("review_edits")
    finally:
        raw.close()

    if after_flags == before_flags:
        sync_preproc_step_ui_state(context, "signal_repair")
        accepted_n = sum(1 for flag in after_flags if flag)
        print(
            f"signal-repair review-apply unchanged: {context.subject}/{context.record}\n"
            f"Decisions: accepted={accepted_n}, rejected={len(after_flags) - accepted_n}"
        )
        return 0

    message = _checked_result(
        svc.apply_signal_repair_step(
            context,
            params=saved_settings,
            decisions=decisions,
            review_edits=saved_review_edits,
        )
    )
    sync_preproc_step_ui_state(context, "signal_repair")
    accepted_n = sum(1 for row in decisions if row["accepted"])
    rejected_n = len(decisions) - accepted_n
    print(
        f"signal-repair review-apply completed: {context.subject}/{context.record}\n"
        f"Decisions: accepted={accepted_n}, rejected={rejected_n}\n{message}"
    )
    return 0


def _build_signal_repair_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lfptp signal-repair")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_apply = sub.add_parser(
        "apply", help="Configure and run Signal Repair on one imported record."
    )
    target_arguments(p_apply)
    p_apply.add_argument("--settings", type=Path, help="Signal Repair settings JSON.")
    p_apply.add_argument(
        "--decisions", type=Path, help="Optional interval decisions JSON."
    )
    p_apply.add_argument(
        "--gaps-enabled",
        dest="gaps_enabled",
        action="store_true",
        default=None,
        help="Enable gap interpolation.",
    )
    p_apply.add_argument(
        "--no-gaps",
        dest="gaps_enabled",
        action="store_false",
        help="Disable gap interpolation.",
    )
    p_apply.add_argument(
        "--gaps-method",
        choices=("linear", "pchip", "empirical_residual", "ar_conditional"),
    )
    p_apply.add_argument("--gaps-max-samples", type=int)
    p_apply.add_argument(
        "--gaps-per-channel",
        dest="gaps_per_channel",
        action="store_true",
        default=None,
    )
    p_apply.add_argument(
        "--no-gaps-per-channel", dest="gaps_per_channel", action="store_false"
    )
    p_apply.add_argument("--gaps-context-samples", type=int)

    p_apply.add_argument(
        "--peaks-enabled",
        dest="peaks_enabled",
        action="store_true",
        default=None,
        help="Enable peak interpolation.",
    )
    p_apply.add_argument(
        "--no-peaks",
        dest="peaks_enabled",
        action="store_false",
        help="Disable peak interpolation.",
    )
    p_apply.add_argument(
        "--peaks-detector",
        choices=("amplitude_mad", "local_discontinuity", "local_zscore"),
    )
    p_apply.add_argument(
        "--peaks-method",
        choices=("linear", "pchip", "empirical_residual", "ar_conditional"),
    )
    p_apply.add_argument("--peaks-max-samples", type=int)
    p_apply.add_argument("--peaks-context-samples", type=int)
    p_apply.add_argument("--baseline-window-s", type=float)
    p_apply.add_argument("--detection-window-s", type=float)
    p_apply.add_argument("--mad-threshold", type=float)
    p_apply.add_argument("--zscore-threshold", type=float)
    p_apply.add_argument("--background-window-s", type=float)
    p_apply.add_argument("--guard-interval-ms", type=float)
    p_apply.add_argument("--prediction-threshold", type=float)
    p_apply.add_argument("--slope-threshold", type=float)

    p_list = sub.add_parser(
        "review-list",
        help="List Signal Repair reviewable candidates and optionally export JSON/QC plot.",
    )
    target_arguments(p_list)
    p_list.add_argument("--output", type=Path, help="Output review JSON path.")
    p_list.add_argument("--qc-plot", type=Path, help="Output QC waveform PNG path.")
    p_list.add_argument("--max-plots", type=int, default=60)
    p_list.add_argument("--json", action="store_true")

    p_rev = sub.add_parser(
        "review-apply",
        help="Apply reversible accept/reject QC decisions to Signal Repair.",
    )
    target_arguments(p_rev)
    p_rev.add_argument("--decisions", type=Path, help="Base decisions JSON file.")
    p_rev.add_argument("--kind", choices=("gaps", "peaks"))
    p_rev.add_argument("--accept-all", action="store_true")
    p_rev.add_argument("--reject-all", action="store_true")
    p_rev.add_argument("--accept-index", type=int, nargs="+")
    p_rev.add_argument("--reject-index", type=int, nargs="+")
    p_rev.add_argument("--accept-channel", nargs="+")
    p_rev.add_argument("--reject-channel", nargs="+")
    return parser


def signal_repair_main(argv: list[str] | None = None) -> int:
    parser = _build_signal_repair_parser()
    args = parser.parse_args(argv)
    try:
        if args.subcommand == "apply":
            return _cmd_signal_repair_apply(args)
        if args.subcommand == "review-list":
            return _cmd_signal_repair_review_list(args)
        return _cmd_signal_repair_review_apply(args)
    except (ConfigError, ValueError) as exc:
        print(f"Invalid configuration: {exc}", file=sys.stderr)
        return 2
    except (OSError, RunFailed) as exc:
        print(f"signal-repair failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("signal-repair interrupted.", file=sys.stderr)
        return 130


# ---------------------------------------------------------------------------
# Filter CLI (apply, review-list, review-apply)
# ---------------------------------------------------------------------------


def _sync_filter_preview_ui_state(context, basic: dict[str, Any], advance: dict[str, Any]) -> None:
    from lfptensorpipe.preproc.notch import merge_notch_model_log

    resolver = PathResolver(context)
    existing = read_ui_state(resolver.record_ui_state_path()) or {}
    existing_preproc = (
        existing.get("preproc") if isinstance(existing.get("preproc"), dict) else {}
    )
    existing_filter = (
        existing_preproc.get("filter")
        if isinstance(existing_preproc.get("filter"), dict)
        else {}
    )
    existing_advance = (
        existing_filter.get("advance")
        if isinstance(existing_filter.get("advance"), dict)
        else {}
    )
    merged_advance = svc.default_filter_advance_params()
    merged_advance.update(deepcopy(existing_advance))
    for key, value in advance.items():
        if key == "notch_model":
            merged_advance[key] = merge_notch_model_log(merged_advance.get(key), value)
        else:
            merged_advance[key] = deepcopy(value)
    _patch_state(
        context,
        ("preproc",),
        {
            "filter": {
                "basic": {
                    "notches": [float(v) for v in basic["notches"]],
                    "l_freq": basic["l_freq"],
                    "h_freq": basic["h_freq"],
                },
                "advance": merged_advance,
            }
        },
    )


def _build_filter_params(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    from .preproc.steps.filter import normalize_filter_runtime_params
    from lfptensorpipe.preproc.notch import effective_notch_model

    advance_in = svc.default_filter_advance_params()
    if args.advance is not None:
        loaded = _read_json_file(args.advance)
        if not isinstance(loaded, dict):
            raise ConfigError("Filter advance JSON must be an object.")
        if "preprocess" in loaded and isinstance(loaded["preprocess"], dict):
            flt = loaded["preprocess"].get("filter")
            if isinstance(flt, dict) and isinstance(flt.get("advance"), dict):
                loaded = flt["advance"]
        elif "advance" in loaded and isinstance(loaded["advance"], dict):
            loaded = loaded["advance"]
        advance_in.update(loaded)

    if args.notch_widths is not None:
        advance_in["notch_widths"] = (
            args.notch_widths[0]
            if len(args.notch_widths) == 1
            else list(args.notch_widths)
        )
    if args.epoch_dur is not None:
        advance_in["epoch_dur"] = args.epoch_dur
    if args.no_p2p_thresh:
        advance_in["p2p_thresh"] = None
    elif args.p2p_thresh is not None:
        advance_in["p2p_thresh"] = list(args.p2p_thresh)
    if args.autoreject_factor is not None:
        advance_in["autoreject_correct_factor"] = args.autoreject_factor
    if args.isolate_bad_boundaries is not None:
        advance_in["isolate_bad_boundaries"] = args.isolate_bad_boundaries
    if args.mark_filter_edges is not None:
        advance_in["mark_filter_edges"] = args.mark_filter_edges

    ok_adv, advance, msg_adv = svc.normalize_filter_advance_params(advance_in)
    if not ok_adv:
        raise ConfigError(msg_adv)

    l_freq = None if args.no_low_freq else (1.0 if args.low_freq is None else args.low_freq)
    h_freq = None if args.no_high_freq else args.high_freq
    notches = [] if args.no_notches else (args.notches if args.notches is not None else [])

    ok_rt, basic, msg_rt = normalize_filter_runtime_params(
        notches=notches,
        l_freq=l_freq,
        h_freq=h_freq,
        notch_model=effective_notch_model(advance["notch_model"]),
    )
    if not ok_rt:
        raise ConfigError(msg_rt)
    return basic, advance


def _load_active_filter_raw(context):
    import mne

    resolver = PathResolver(context)
    pending = svc.preproc_filter_review_required(resolver)
    if pending:
        raw_path = preproc_filter_preview_raw_path(resolver)
        role = "preview"
    elif preproc_step_lineage_is_current(resolver, "filter"):
        raw_path = preproc_step_raw_path(resolver, "filter", create=False)
        role = "finalized"
    else:
        raise RunFailed(
            "A current Filter preview or finalized result is required. Run 'lfptp filter apply' first."
        )
    if not raw_path.is_file():
        raise RunFailed(f"Filter FIF not found: {raw_path}")
    raw = mne.io.read_raw_fif(str(raw_path), preload=True, verbose="ERROR")
    return resolver, role, raw_path, raw


def _parse_add_bad_spec(spec: str, valid_channels: set[str]) -> list[Any]:
    parts = [item.strip() for item in spec.split(",")]
    if len(parts) < 2 or len(parts) > 4:
        raise ConfigError(
            f"Invalid --add-bad spec {spec!r}; expected ONSET,DURATION[,CH1;CH2[,DESCRIPTION]]."
        )
    try:
        onset = float(parts[0])
        duration = float(parts[1])
    except ValueError as exc:
        raise ConfigError(f"Invalid numeric onset/duration in --add-bad {spec!r}.") from exc
    if not (math.isfinite(onset) and math.isfinite(duration)) or onset < 0.0 or duration <= 0.0:
        raise ConfigError(
            f"Onset must be >= 0 and duration must be > 0 in --add-bad {spec!r}."
        )
    channels: list[str] = []
    if len(parts) >= 3 and parts[2]:
        channels = [ch.strip() for ch in parts[2].split(";") if ch.strip()]
        unknown = [ch for ch in channels if ch not in valid_channels]
        if unknown:
            raise ConfigError(f"Unknown channel(s) in --add-bad {spec!r}: {unknown}")
    description = parts[3] if len(parts) == 4 and parts[3] else "BAD"
    return [onset, duration, description, channels, {}]


def _parse_scope_spec(spec: str, n_rows: int, valid_channels: set[str]) -> tuple[int, list[str]]:
    if ":" not in spec:
        raise ConfigError(
            f"Invalid --scope-index spec {spec!r}; expected INDEX:CH1[,CH2...] or INDEX:global."
        )
    idx_str, scope_str = spec.split(":", 1)
    try:
        idx = int(idx_str.strip())
    except ValueError as exc:
        raise ConfigError(f"Invalid row index in --scope-index {spec!r}.") from exc
    if idx < 0 or idx >= n_rows:
        raise ConfigError(
            f"Row index {idx} out of range [0, {max(0, n_rows - 1)}] in --scope-index."
        )
    token = scope_str.strip()
    if not token or token.lower() == "global":
        return idx, []
    channels = [ch.strip() for ch in token.replace(";", ",").split(",") if ch.strip()]
    unknown = [ch for ch in channels if ch not in valid_channels]
    if unknown:
        raise ConfigError(f"Unknown channel(s) in --scope-index {spec!r}: {unknown}")
    return idx, channels


def _render_filter_qc_plot(
    raw: Any,
    annotations_rows: list[dict[str, Any]],
    output_path: Path,
    *,
    max_plots: int,
) -> None:
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib.pyplot as plt
    from scipy.signal import welch

    sfreq = float(raw.info["sfreq"])
    data = raw.get_data() * 1e6
    n_ch, n_times = data.shape
    ch_names = list(raw.ch_names)
    times = np.arange(n_times) / sfreq

    bad_ch = np.zeros((n_ch, n_times), dtype=bool)
    bad_rows = [
        row
        for row in annotations_rows
        if "bad" in row["description"].lower() and row["duration_s"] > 0.0
    ]
    for row in bad_rows:
        i0, i1 = raw.time_as_index([row["onset_s"], row["end_s"]], use_rounding=True)
        i0, i1 = max(0, int(i0)), min(n_times, int(i1))
        targets = (
            range(n_ch)
            if not row["ch_names"]
            else [ch_names.index(ch) for ch in row["ch_names"] if ch in ch_names]
        )
        for ci in targets:
            bad_ch[ci, i0:i1] = True

    # Build top zoomed panels: up to max_plots//2 BAD rows + remaining top valid high-z excursions
    zoom_items: list[tuple[str, float, float, int | None]] = []
    n_bad_panels = min(len(bad_rows), max(1, max_plots // 2)) if bad_rows else 0
    for row in sorted(bad_rows, key=lambda r: -r["max_p2p_uv"])[:n_bad_panels]:
        zoom_items.append(
            (
                f"BAD #{row['index']} ({','.join(row['ch_names']) or 'ALL'}) "
                f"{row['onset_s']:.1f}+{row['duration_s']:.1f}s "
                f"p2p={row['max_p2p_uv']:.0f}uV",
                row["onset_s"],
                row["end_s"],
                None,
            )
        )
    rem = max_plots - len(zoom_items)
    if rem > 0:
        valid_peaks = []
        for ci, ch in enumerate(ch_names):
            v = ~bad_ch[ci]
            if v.sum() < int(sfreq * 2):
                continue
            xv = data[ci, v]
            med = float(np.median(xv))
            mad = float(np.median(np.abs(xv - med)) * 1.4826) + 1e-6
            z = np.abs(xv - med) / mad
            mx = int(np.argmax(z))
            if float(z[mx]) >= 5.0:
                idx = int(np.flatnonzero(v)[mx])
                t_pk = idx / sfreq
                valid_peaks.append((float(z[mx]), ch, ci, t_pk))
        for z_val, ch, ci, t_pk in sorted(valid_peaks, reverse=True)[:rem]:
            zoom_items.append(
                (f"Valid peak {ch} t={t_pk:.2f}s z={z_val:.1f}", t_pk - 0.1, t_pk + 0.1, ci)
            )

    ncols = 4
    n_zoom_rows = int(math.ceil(len(zoom_items) / ncols)) if zoom_items else 0
    fig = plt.figure(figsize=(15, 4.6 + 2.3 * n_zoom_rows), dpi=135)
    gs = fig.add_gridspec(2 + n_zoom_rows, ncols, height_ratios=[1.5, 1.3] + [1.0] * n_zoom_rows)

    # Row 0: Full-recording overview
    ax_ov = fig.add_subplot(gs[0, :])
    step = max(1, n_times // 2000)
    offset_step = max(120.0, float(np.percentile(np.abs(data), 99.5)) * 2.2)
    for ci, ch in enumerate(ch_names):
        y0 = (n_ch - 1 - ci) * offset_step
        ax_ov.plot(times[::step], data[ci, ::step] + y0, lw=0.5, color="#1f2937")
        ax_ov.text(times[0], y0 + 0.35 * offset_step, ch, fontsize=8, fontweight="bold")
    for row in bad_rows:
        color = "#ef4444" if not row["ch_names"] else "#f59e0b"
        ax_ov.axvspan(row["onset_s"], row["end_s"], color=color, alpha=0.22)
    ax_ov.set_title("Filter QC Overview (red=global BAD, orange=channel BAD)", fontsize=10)
    ax_ov.set_xlabel("Time (s)", fontsize=8)
    ax_ov.set_yticks([])

    # Row 1: Valid-segment PSD per channel
    ax_psd = fig.add_subplot(gs[1, :])
    for ci, ch in enumerate(ch_names):
        v = ~bad_ch[ci]
        edges = np.flatnonzero(np.diff(np.r_[0, v.astype(int), 0]))
        runs = list(zip(edges[0::2], edges[1::2]))
        if not runs:
            continue
        s0, s1 = max(runs, key=lambda pair: pair[1] - pair[0])
        if s1 - s0 < int(sfreq * 2):
            continue
        f_w, p_w = welch(data[ci, s0:s1], fs=sfreq, nperseg=min(s1 - s0, int(sfreq * 4)))
        ax_psd.plot(f_w, 10 * np.log10(p_w + 1e-30), lw=0.9, label=f"{ch} (BAD={bad_ch[ci].mean()*100:.1f}%)")
    ax_psd.set_xlim(0.5, min(210.0, sfreq / 2.0))
    ax_psd.set_xlabel("Frequency (Hz)", fontsize=8)
    ax_psd.set_ylabel("PSD (dB re uV^2/Hz)", fontsize=8)
    ax_psd.legend(fontsize=8, ncol=min(4, n_ch), frameon=False)
    ax_psd.grid(True, alpha=0.25)

    # Zoom rows
    for idx, (title, t0, t1, focus_ci) in enumerate(zoom_items):
        ax = fig.add_subplot(gs[2 + idx // ncols, idx % ncols])
        lo = max(0, int(round((t0 - 1.0) * sfreq)))
        hi = min(n_times, int(round((t1 + 1.0) * sfreq)))
        t_seg = times[lo:hi]
        if focus_ci is not None:
            ax.plot(t_seg, data[focus_ci, lo:hi], lw=0.8, color="#2563eb")
        else:
            step_z = max(80.0, float(np.percentile(np.abs(data[:, lo:hi]), 99)) * 1.6)
            for ci in range(n_ch):
                ax.plot(t_seg, data[ci, lo:hi] + (n_ch - 1 - ci) * step_z, lw=0.6)
            ax.set_yticks([])
        ax.axvspan(t0, t1, color="#ef4444", alpha=0.18)
        ax.set_title(title, fontsize=7.5)
        ax.tick_params(labelsize=6.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _cmd_filter_apply(args: argparse.Namespace) -> int:
    import mne

    if args.preview_only and args.edits is not None:
        raise ConfigError("--edits cannot be combined with --preview-only.")
    context = _resolve_context(args)
    basic, advance = _build_filter_params(args)

    if args.preview_only:
        message = _checked_result(
            svc.apply_filter_step(
                context,
                advance_params=advance,
                notches=basic["notches"],
                l_freq=basic["l_freq"],
                h_freq=basic["h_freq"],
            )
        )
        _sync_filter_preview_ui_state(context, basic, advance)
        print(f"filter preview ready: {context.subject}/{context.record}\n{message}")
        return 0

    edits_payload = (
        _extract_filter_edits(_read_json_file(args.edits))
        if args.edits is not None
        else []
    )
    resolver = PathResolver(context)
    with TemporaryDirectory() as folder:
        directory = Path(folder)
        _checked_result(
            svc.apply_filter_step(
                context,
                advance_params=advance,
                preview_dir=directory,
                notches=basic["notches"],
                l_freq=basic["l_freq"],
                h_freq=basic["h_freq"],
            )
        )
        preview_path = directory / preproc_filter_preview_raw_path(resolver).name
        with mne.io.read_raw_fif(str(preview_path), preload=False, verbose="ERROR") as preview:
            replayed = (
                []
                if not edits_payload
                else apply_edits(preview, edits_payload, step="filter")
            )
            message = _checked_result(
                svc.finalize_filter_review(
                    context,
                    preview_dir=directory,
                    replayed_edits=replayed,
                    reviewed_annotations=preview.annotations.copy(),
                    reviewed_bads=list(preview.info["bads"]),
                )
            )
    sync_preproc_step_ui_state(context, "filter")
    print(f"filter apply completed: {context.subject}/{context.record}\n{message}")
    return 0


def _cmd_filter_review_list(args: argparse.Namespace) -> int:
    if args.max_plots < 1:
        raise ConfigError("--max-plots must be >= 1.")
    context = _resolve_context(args)
    _, role, _, raw = _load_active_filter_raw(context)
    try:
        sfreq = float(raw.info["sfreq"])
        data = raw.get_data() * 1e6
        n_ch, n_times = data.shape
        ch_names = list(raw.ch_names)
        state = current_state(raw)
        bad_ch = np.zeros((n_ch, n_times), dtype=bool)
        all_rows = []
        for idx, row in enumerate(state["annotations"]):
            onset_s = float(row[0])
            dur_s = float(row[1])
            desc = str(row[2])
            chs = list(row[3])
            i0, i1 = raw.time_as_index([onset_s, onset_s + dur_s], use_rounding=True)
            i0, i1 = max(0, int(i0)), min(n_times, int(i1))
            targets = (
                list(range(n_ch))
                if not chs
                else [ch_names.index(ch) for ch in chs if ch in ch_names]
            )
            if "bad" in desc.lower() and dur_s > 0.0:
                for ci in targets:
                    bad_ch[ci, i0:i1] = True
            max_p2p = (
                float(np.max(np.ptp(data[targets, i0:i1], axis=1)))
                if i1 > i0 and targets
                else 0.0
            )
            all_rows.append(
                {
                    "index": idx,
                    "onset_s": round(onset_s, 6),
                    "duration_s": round(dur_s, 6),
                    "end_s": round(onset_s + dur_s, 6),
                    "description": desc,
                    "ch_names": chs,
                    "max_p2p_uv": round(max_p2p, 2),
                }
            )
        shown = (
            [
                row
                for row in all_rows
                if "bad" in row["description"].lower()
                or "edge" in row["description"].lower()
            ]
            if args.bad_only
            else all_rows
        )
        bad_pct = {
            ch: round(float(bad_ch[ci].mean() * 100.0), 2)
            for ci, ch in enumerate(ch_names)
        }
        payload = {
            "schema": "lfptensorpipe.filter-review",
            "subject": context.subject,
            "record": context.record,
            "source_role": role,
            "sfreq": sfreq,
            "channels": ch_names,
            "bads": list(state["bads"]),
            "bad_pct": bad_pct,
            "annotations": shown,
        }
        if args.output is not None:
            write_json_atomically(args.output.expanduser().resolve(), payload)
        if args.qc_plot is not None:
            _render_filter_qc_plot(
                raw,
                all_rows,
                args.qc_plot.expanduser().resolve(),
                max_plots=args.max_plots,
            )
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"{context.subject}/{context.record} [{role}]: "
                f"bads={state['bads']} | bad_pct={bad_pct} | annotations={len(shown)}"
            )
            if shown:
                print(
                    f"{'Idx':>4s} {'Onset(s)':>9s} {'Dur(s)':>8s} {'Scope':>14s} "
                    f"{'MaxP2P(uV)':>10s}  Description"
                )
                for row in shown:
                    scope = ",".join(row["ch_names"]) if row["ch_names"] else "ALL"
                    print(
                        f"{row['index']:4d} {row['onset_s']:9.3f} {row['duration_s']:8.3f} "
                        f"{scope:>14s} {row['max_p2p_uv']:10.1f}  {row['description']}"
                    )
        return 0
    finally:
        raw.close()


def _cmd_filter_review_apply(args: argparse.Namespace) -> int:
    context = _resolve_context(args)
    _, role, _, raw = _load_active_filter_raw(context)
    try:
        valid_channels = set(raw.ch_names)
        applied_any = False

        if args.edits is not None:
            loaded = _extract_filter_edits(_read_json_file(args.edits))
            if loaded:
                apply_edits(raw, loaded, step="filter")
                applied_any = True

        state = current_state(raw, precise=True)
        existing_rows = state["annotations"]
        direct_change: dict[str, list[Any]] = {}
        remove_rows: list[Any] = []
        add_rows: list[Any] = []

        seen_removed: set[int] = set()
        for idx in args.remove_index or []:
            if idx < 0 or idx >= len(existing_rows):
                raise ConfigError(
                    f"Annotation index {idx} out of range [0, {max(0, len(existing_rows) - 1)}]."
                )
            if idx not in seen_removed:
                remove_rows.append(existing_rows[idx])
                seen_removed.add(idx)

        for spec in args.scope_index or []:
            idx, new_channels = _parse_scope_spec(spec, len(existing_rows), valid_channels)
            if idx in seen_removed:
                raise ConfigError(
                    f"Annotation index {idx} cannot be both removed and re-scoped."
                )
            old_row = existing_rows[idx]
            new_row = [old_row[0], old_row[1], old_row[2], new_channels, deepcopy(old_row[4])]
            remove_rows.append(old_row)
            add_rows.append(new_row)
            seen_removed.add(idx)

        for spec in args.add_bad or []:
            add_rows.append(_parse_add_bad_spec(spec, valid_channels))

        add_bads = []
        for ch in args.add_bad_channel or []:
            if ch not in valid_channels:
                raise ConfigError(f"Unknown channel in --add-bad-channel: {ch!r}")
            if ch not in state["bads"]:
                add_bads.append(ch)
        remove_bads = []
        for ch in args.remove_bad_channel or []:
            if ch not in valid_channels:
                raise ConfigError(f"Unknown channel in --remove-bad-channel: {ch!r}")
            if ch in state["bads"]:
                remove_bads.append(ch)

        if remove_rows:
            direct_change["remove_annotations"] = remove_rows
        if add_rows:
            direct_change["add_annotations"] = add_rows
        if add_bads:
            direct_change["add_bads"] = add_bads
        if remove_bads:
            direct_change["remove_bads"] = remove_bads
        if direct_change:
            apply_edits(raw, [direct_change], step="filter")
            applied_any = True

        reviewed_annotations = raw.annotations.copy()
        reviewed_bads = list(raw.info["bads"])
    finally:
        raw.close()

    if role == "finalized" and not applied_any:
        sync_preproc_step_ui_state(context, "filter")
        print(f"filter review-apply unchanged: {context.subject}/{context.record}")
        return 0

    message = _checked_result(
        svc.finalize_filter_review(
            context,
            reviewed_annotations=reviewed_annotations,
            reviewed_bads=reviewed_bads,
        )
    )
    sync_preproc_step_ui_state(context, "filter")
    print(f"filter review-apply completed: {context.subject}/{context.record}\n{message}")
    return 0


def _build_filter_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lfptp filter")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_apply = sub.add_parser(
        "apply", help="Configure and run Preprocess Filter on one imported record."
    )
    target_arguments(p_apply)
    p_apply.add_argument("--low-freq", type=float, default=None)
    p_apply.add_argument("--no-low-freq", action="store_true")
    p_apply.add_argument("--high-freq", type=float, default=None)
    p_apply.add_argument("--no-high-freq", action="store_true")
    p_apply.add_argument("--notches", type=float, nargs="+", default=None)
    p_apply.add_argument("--no-notches", action="store_true")
    p_apply.add_argument("--advance", type=Path, help="Optional filter.advance JSON.")
    p_apply.add_argument("--notch-widths", type=float, nargs="+", default=None)
    p_apply.add_argument("--epoch-dur", type=float, default=None)
    p_apply.add_argument("--p2p-thresh", type=float, nargs=2, metavar=("MIN", "MAX"))
    p_apply.add_argument("--no-p2p-thresh", action="store_true")
    p_apply.add_argument("--autoreject-factor", type=float, default=None)
    p_apply.add_argument(
        "--isolate-bad-boundaries",
        dest="isolate_bad_boundaries",
        action="store_true",
        default=None,
    )
    p_apply.add_argument(
        "--no-isolate-bad-boundaries",
        dest="isolate_bad_boundaries",
        action="store_false",
    )
    p_apply.add_argument(
        "--mark-filter-edges",
        dest="mark_filter_edges",
        action="store_true",
        default=None,
    )
    p_apply.add_argument(
        "--no-mark-filter-edges", dest="mark_filter_edges", action="store_false"
    )
    p_apply.add_argument("--preview-only", action="store_true")
    p_apply.add_argument("--edits", type=Path, help="Optional review edits JSON.")

    p_list = sub.add_parser(
        "review-list",
        help="Inspect Filter preview/finalized BAD annotations and optionally render QC PNG.",
    )
    target_arguments(p_list)
    p_list.add_argument("--bad-only", action="store_true")
    p_list.add_argument("--output", type=Path)
    p_list.add_argument("--qc-plot", type=Path)
    p_list.add_argument("--max-plots", type=int, default=16)
    p_list.add_argument("--json", action="store_true")

    p_rev = sub.add_parser(
        "review-apply",
        help="Apply global or channel-specific BAD interval edits and finalize Filter.",
    )
    target_arguments(p_rev)
    p_rev.add_argument("--edits", type=Path)
    p_rev.add_argument(
        "--add-bad",
        action="append",
        help="ONSET,DURATION[,CH1;CH2[,DESCRIPTION]] (repeatable).",
    )
    p_rev.add_argument("--remove-index", type=int, nargs="+")
    p_rev.add_argument(
        "--scope-index",
        nargs="+",
        help="INDEX:CH1[,CH2...] or INDEX:global.",
    )
    p_rev.add_argument("--add-bad-channel", nargs="+")
    p_rev.add_argument("--remove-bad-channel", nargs="+")
    return parser


def filter_main(argv: list[str] | None = None) -> int:
    parser = _build_filter_parser()
    args = parser.parse_args(argv)
    try:
        if args.subcommand == "apply":
            return _cmd_filter_apply(args)
        if args.subcommand == "review-list":
            return _cmd_filter_review_list(args)
        return _cmd_filter_review_apply(args)
    except (ConfigError, ValueError) as exc:
        print(f"Invalid configuration: {exc}", file=sys.stderr)
        return 2
    except (OSError, RunFailed) as exc:
        print(f"filter failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("filter interrupted.", file=sys.stderr)
        return 130
