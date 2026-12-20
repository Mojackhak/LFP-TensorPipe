"""Run or export the desktop preprocessing decisions for one record."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from .cli import ConfigError, RunFailed, _checked_result, _patch_state
from .path_resolver import PathResolver
from .shared.runlog_store import read_run_log, read_ui_state
from .preproc import service as svc
from .preproc.lineage import (
    capture_preproc_input_generation,
    preproc_step_is_skipped,
    preproc_step_lineage_is_current,
)
from .preproc.paths import (
    preproc_step_raw_path,
    preproc_step_log_path,
    preproc_filter_preview_raw_path,
    write_preproc_step_routing,
)
from .preproc.review_edits import (
    apply_edits,
    current_state,
    has_unrecorded_plot_edits,
    user_review_changes,
    validate_review_changes,
)
from .shared.generation_lineage import accepted_result_generation_id

STEPS = ("signal_repair", "filter", "ecg_artifact_removal", "annotations")


def sync_preproc_step_ui_state(context, step: str) -> None:
    """Sync one accepted preprocess step's settings into lfptensorpipe_ui_state.json."""
    resolver = PathResolver(context)
    entry = step_entry(resolver, step)
    if entry.get("completed") is not True:
        return
    params = entry.get("params")
    if not isinstance(params, dict):
        return
    existing = read_ui_state(resolver.record_ui_state_path()) or {}
    existing_preproc = (
        existing.get("preproc") if isinstance(existing.get("preproc"), dict) else {}
    )
    if step == "signal_repair":
        settings = params.get("settings")
        if isinstance(settings, dict):
            _patch_state(context, ("preproc",), {"signal_repair": deepcopy(settings)})
        return
    if step == "filter":
        from lfptensorpipe.preproc.notch import merge_notch_model_log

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
        logged_model = params.get("notch_model") or {"enabled": False}
        model_enabled = bool(
            isinstance(logged_model, dict) and logged_model.get("enabled")
        )
        notches = params.get("notches", [])
        basic = {
            "notches": (
                [float(item) for item in notches]
                if isinstance(notches, list)
                else []
            ),
            "l_freq": (
                None if params.get("low_freq") is None else float(params["low_freq"])
            ),
            "h_freq": (
                None if params.get("high_freq") is None else float(params["high_freq"])
            ),
        }
        advance = svc.default_filter_advance_params()
        advance.update(deepcopy(existing_advance))
        for key in (
            "notch_widths",
            "notch_model",
            "epoch_dur",
            "p2p_thresh",
            "autoreject_correct_factor",
            "isolate_bad_boundaries",
            "mark_filter_edges",
        ):
            if key not in params:
                continue
            if key == "notch_model":
                advance[key] = merge_notch_model_log(advance.get(key), logged_model)
            elif key != "notch_widths" or not model_enabled:
                advance[key] = deepcopy(params[key])
        _patch_state(
            context,
            ("preproc",),
            {"filter": {"basic": basic, "advance": advance}},
        )
        return
    if step == "annotations":
        csv_path = resolver.preproc_root / "annotations" / "annotations.csv"
        rows = []
        if csv_path.is_file():
            ok_rows, loaded_rows, _ = svc.load_annotations_csv_rows(csv_path)
            if ok_rows:
                rows = loaded_rows
        _patch_state(
            context,
            ("preproc",),
            {
                "annotations": {
                    "rows": rows,
                    "mark_filter_edges": bool(params.get("mark_filter_edges", False)),
                }
            },
        )
        return
    if step == "ecg_artifact_removal":
        existing_ecg = (
            existing_preproc.get("ecg")
            if isinstance(existing_preproc.get("ecg"), dict)
            else {}
        )
        method = str(params.get("method", existing_ecg.get("method", "svd")))
        params_by_method = (
            deepcopy(existing_ecg["params_by_method"])
            if isinstance(existing_ecg.get("params_by_method"), dict)
            else {}
        )
        method_kwargs = params.get("method_kwargs")
        if isinstance(method_kwargs, dict):
            ok_p, normalized_p, _ = svc.normalize_ecg_method_params(
                method, method_kwargs
            )
            if ok_p:
                params_by_method[method] = normalized_p
        picks = params.get("picks")
        selected = (
            [str(ch) for ch in picks if str(ch).strip()]
            if isinstance(picks, list)
            else []
        )
        _patch_state(
            context,
            ("preproc",),
            {
                "ecg": {
                    "method": method,
                    "selected_channels": selected,
                    "params_by_method": params_by_method,
                    "review": {
                        "mark_filter_edges": bool(
                            params.get("mark_filter_edges", False)
                        )
                    },
                }
            },
        )


def step_entry(resolver, step):
    return read_run_log(preproc_step_log_path(resolver, step, create=False)) or {}


def annotation_rows(path):
    ok, rows, message = svc.load_annotations_csv_rows(Path(path))
    if not ok:
        raise ConfigError(message)
    return rows


def _normalized_annotation_rows(rows):
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ConfigError("Annotations rows must be a list of objects.")
    normalized, invalid = svc._normalize_annotation_rows(rows)
    if invalid:
        raise ConfigError(f"Invalid annotation rows: {invalid}")
    return normalized


def _recipe_filter_advance(value):
    from lfptensorpipe.preproc.notch import (
        effective_notch_model,
        model_uses_whole_segment,
    )

    # Older Model Notch exports have a null conventional width.
    if isinstance(value, dict) and value.get("notch_widths") is None:
        value = {k: v for k, v in value.items() if k != "notch_widths"}
    ok, advance, message = svc.normalize_filter_advance_params(value)
    if not ok:
        raise ConfigError(message)
    advance["notch_model"] = effective_notch_model(advance["notch_model"])
    if (
        isinstance(value, dict)
        and value.get("mark_filter_edges") is True
        and model_uses_whole_segment(advance["notch_model"])
    ):
        raise ConfigError(
            "mark_filter_edges is unavailable for whole-segment notch models."
        )
    if advance["notch_model"]["enabled"]:
        advance.pop("notch_widths")
    return advance


def recipe_steps(recipe):
    """Resolve paths, optional routing and numerical defaults at the recipe boundary."""
    from lfptensorpipe.preproc.signal_repair import normalize_signal_repair_params

    if not isinstance(recipe, dict) or set(recipe) != set(STEPS):
        raise ConfigError("Specify all four optional preprocessing steps.")
    result = {}
    allowed = {
        "signal_repair": {"settings", "decisions"},
        "filter": {"low_freq", "high_freq", "notches", "advance", "review"},
        "ecg_artifact_removal": {
            "method",
            "picks",
            "method_kwargs",
            "mark_filter_edges",
        },
        "annotations": {"rows", "csv", "mark_filter_edges"},
    }
    for step in STEPS:
        spec = recipe[step]
        if (
            not isinstance(spec, dict)
            or spec.get("action") not in ("apply", "skip")
            or set(spec)
            - allowed[step]
            - ({"action"} if step == "filter" else {"action", "review_edits"})
        ):
            raise ConfigError(f"Invalid fields or action for {step}.")
        if spec["action"] == "skip":
            result[step] = {"action": "skip"}
            continue
        spec = dict(spec)
        if step in ("ecg_artifact_removal", "annotations"):
            if type(spec.setdefault("mark_filter_edges", False)) is not bool:
                raise ConfigError(f"{step}.mark_filter_edges must be true or false.")
        if step == "signal_repair":
            spec["settings"] = normalize_signal_repair_params(spec.get("settings", {}))
        elif step == "filter":
            from .preproc.steps.filter import normalize_filter_runtime_params

            advance = _recipe_filter_advance(spec.get("advance"))
            ok, basic, message = normalize_filter_runtime_params(
                notches=spec.get("notches"),
                l_freq=spec.get("low_freq"),
                h_freq=spec.get("high_freq"),
                notch_model=advance["notch_model"],
            )
            if not ok:
                raise ConfigError(message)
            spec.update(
                advance=advance,
                low_freq=basic["l_freq"],
                high_freq=basic["h_freq"],
                notches=basic["notches"],
            )
            if "review" not in spec or not (
                spec["review"] == "detected" or isinstance(spec["review"], (list, dict))
            ):
                raise ConfigError(
                    "Filter requires detected or an exported review change list."
                )
        elif step == "ecg_artifact_removal":
            method = spec.get("method", "svd")
            ok, kwargs, message = svc.normalize_ecg_method_params(
                method, spec.get("method_kwargs")
            )
            if not ok:
                raise ConfigError(message)
            spec.update(
                method=method,
                method_kwargs=kwargs,
            )
            if (
                "picks" in spec
                and spec["picks"] is not None
                and (
                    not isinstance(spec["picks"], list)
                    or not all(isinstance(ch, str) for ch in spec["picks"])
                )
            ):
                raise ConfigError("ECG picks must contain channel names.")
        elif step == "annotations":
            if ("csv" in spec) == ("rows" in spec):
                raise ConfigError("Annotations requires either rows or a CSV.")
            if "csv" in spec:
                spec["rows"] = annotation_rows(spec.pop("csv"))
            spec["rows"] = _normalized_annotation_rows(spec["rows"])
        review = spec.get("review" if step == "filter" else "review_edits")
        if isinstance(review, dict):
            state = review.get("accepted_state")
            if not isinstance(state, dict) or set(state) != {"annotations", "bads"}:
                raise ConfigError(f"Invalid saved review for {step}.")
            validate_review_changes(
                [{"add_annotations": state["annotations"], "add_bads": state["bads"]}]
            )
        elif "review_edits" in spec or (step == "filter" and review != "detected"):
            spec["review" if step == "filter" else "review_edits"] = (
                user_review_changes(review, step)
            )
        result[step] = spec
    return result


def _review_inputs(steps, step):
    result = {}
    for key in STEPS:
        spec = dict(steps[key])
        if key == step:
            spec.pop("review", None)
            spec.pop("review_edits", None)
        result[key] = spec
        if key == step:
            break
    return result


def _historical_review(resolver, step, recipe):
    import mne

    with mne.io.read_raw_fif(
        preproc_step_raw_path(resolver, step, create=False),
        preload=False,
        verbose="ERROR",
    ) as raw:
        state = current_state(raw)
    complete = {k: recipe.get(k, {"action": "skip"}) for k in STEPS}
    return {
        "accepted_state": state,
        "raw_generation": accepted_result_generation_id(step_entry(resolver, "raw")),
        "steps": _review_inputs(recipe_steps(complete), step),
    }


def _validate_historical_review(review, steps, step, resolver):
    if isinstance(review, dict):
        if (
            set(review) != {"accepted_state", "raw_generation", "steps"}
            or not isinstance(review["accepted_state"], dict)
            or set(review["accepted_state"]) != {"annotations", "bads"}
        ):
            raise ConfigError(f"Invalid saved review for {step}.")
        prefix = review["steps"]
        if isinstance(prefix, dict) and isinstance(prefix.get("filter"), dict):
            filt = prefix["filter"]
            if "advance" in filt:
                recorded = filt["advance"]
                normalized = _recipe_filter_advance(recorded)
                effective = normalized["notch_model"]
                if effective["enabled"] and effective["method"] == "cleanline":
                    # A recording-bound historical review retains the numerical
                    # method actually used when its BAD decisions were accepted.
                    model = recorded["notch_model"]
                    past = model.get("params")
                    if past is None:
                        past = model.get("params_by_method", {}).get("cleanline", {})
                    for field in ("frequency_estimator", "window_support"):
                        if (
                            field == "window_support"
                            and not normalized["isolate_bad_boundaries"]
                        ):
                            continue
                        if (
                            field in effective["params"]
                            and past.get(field) != effective["params"][field]
                        ):
                            raise ConfigError(
                                "The historical Filter review used a different CleanLine estimator or window support."
                            )
                prefix = {
                    **prefix,
                    "filter": {
                        **filt,
                        "advance": normalized,
                    },
                }
        if isinstance(prefix, dict) and isinstance(prefix.get("annotations"), dict):
            annotations = prefix["annotations"]
            if "rows" in annotations:
                prefix = {
                    **prefix,
                    "annotations": {
                        **annotations,
                        "rows": _normalized_annotation_rows(annotations["rows"]),
                    },
                }
        if review["raw_generation"] != accepted_result_generation_id(
            step_entry(resolver, "raw")
        ) or prefix != _review_inputs(steps, step):
            raise ConfigError(
                f"The historical {step} review belongs to a different Raw or preprocessing prefix. Supply decisions for this input."
            )


def _applied_spec(resolver, step, prior):
    from lfptensorpipe.preproc.repair_review import repair_decisions
    from .preproc.steps.filter import default_filter_advance_params

    entry = step_entry(resolver, step)
    params = entry["params"]
    spec = {"action": "apply"}
    if step == "signal_repair":
        spec.update(
            settings=params["settings"],
            decisions=repair_decisions(params["intervals"]),
        )
    elif step == "filter":
        spec.update(
            low_freq=params.get("low_freq"),
            high_freq=params.get("high_freq"),
            notches=params["notches"],
            advance=_recipe_filter_advance(
                {k: params[k] for k in default_filter_advance_params() if k in params}
            ),
            review=params.get("review_edits", "detected"),
        )
    elif step == "ecg_artifact_removal":
        spec.update(
            {
                k: params[k]
                for k in ("method", "picks", "method_kwargs", "mark_filter_edges")
                if k in params
            }
        )
    else:
        spec.update(
            rows=annotation_rows(resolver.preproc_step_dir(step) / "annotations.csv"),
            mark_filter_edges=params.get("mark_filter_edges", False),
        )
    result = {**prior, step: spec}
    if step == "filter" and "review_edits" not in params:
        spec["review"] = _historical_review(resolver, step, result)
    if step != "filter":
        if has_unrecorded_plot_edits(entry):
            spec["review_edits"] = _historical_review(resolver, step, result)
        elif "review_edits" in params:
            spec["review_edits"] = params["review_edits"]
    return spec


def export_preprocess(context):
    resolver = PathResolver(context)
    if not preproc_step_lineage_is_current(resolver, "finish"):
        raise RunFailed("A current Preprocess Finish is required to export its recipe.")
    result = {}
    for step in STEPS:
        if preproc_step_is_skipped(
            resolver, step
        ) or not preproc_step_lineage_is_current(resolver, step):
            result[step] = {"action": "skip"}
        else:
            result[step] = _applied_spec(resolver, step, result)
    return result


def _matches_applied(resolver, step, steps):
    if not preproc_step_lineage_is_current(resolver, step) or (
        step == "filter" and svc.preproc_filter_review_required(resolver)
    ):
        return False
    saved = _applied_spec(resolver, step, steps)
    saved = recipe_steps(
        {s: saved if s == step else {"action": "skip"} for s in STEPS}
    )[step]
    desired = dict(steps[step])
    if step == "signal_repair" and "decisions" not in desired:
        if not all(r["accepted"] for r in saved["decisions"]):
            return False
        saved.pop("decisions")
    if step == "filter" and desired["review"] == "detected":
        desired["review"] = []
    if step == "ecg_artifact_removal" and desired.get("picks") is None:
        from .tensor.selectors import load_tensor_channel_inventory

        source, _ = capture_preproc_input_generation(resolver, step)
        desired["picks"] = list(
            load_tensor_channel_inventory(
                preproc_step_raw_path(resolver, source)
            ).all_channels
        )
    if step == "annotations" and desired["rows"] != saved["rows"]:
        import mne
        from .preproc.steps.annotations import _clip_annotation_rows_to_raw_support

        # The accepted CSV contains effective rows after clipping to this recording.
        with mne.io.read_raw_fif(
            preproc_step_raw_path(resolver, step), preload=False, verbose="ERROR"
        ) as raw:
            desired["rows"], _, _ = _clip_annotation_rows_to_raw_support(
                desired["rows"], raw
            )
    for value in (desired, saved):
        if not value.get("review_edits"):
            value.pop("review_edits", None)
    field = "review" if step == "filter" else "review_edits"
    if isinstance(desired.get(field), dict):
        # The recording and upstream recipe were checked before running any step.
        wanted = desired.pop(field)["accepted_state"]
        recorded = saved.pop(field, None)
        if desired != saved:
            return False
        if isinstance(recorded, dict):
            return recorded["accepted_state"] == wanted
        import mne

        with mne.io.read_raw_fif(
            preproc_step_raw_path(resolver, step), preload=False, verbose="ERROR"
        ) as raw:
            return current_state(raw) == wanted
    return desired == saved


def run_preprocess(context, recipe, *, reused=(), report=None, revision_sources=()):
    import mne

    steps = recipe_steps(recipe)
    from lfptensorpipe.preproc.notch import model_uses_whole_segment

    filter_spec = steps["filter"]
    for name in ("ecg_artifact_removal", "annotations"):
        if steps[name].get("mark_filter_edges") and (
            filter_spec["action"] == "skip"
            or model_uses_whole_segment(filter_spec["advance"]["notch_model"])
        ):
            raise ConfigError(
                f"{name}.mark_filter_edges requires an applied finite-support Filter."
            )
    resolver = PathResolver(context)
    if "annotations" not in reused:
        from .preproc.video_annotations import install_video_revisions

        install_video_revisions(
            steps["annotations"].get("rows", ()),
            resolver.lfp_root / "video" / "revisions",
            revision_sources,
        )
    if not preproc_step_lineage_is_current(resolver, "raw"):
        if preproc_step_raw_path(resolver, "raw", create=False).exists():
            raise RunFailed(
                "The existing Raw is unaccepted. Review or restore it before running preprocessing."
            )
        _checked_result(svc.bootstrap_raw_step_from_rawdata(context))
    for step, spec in steps.items():
        for field in ("review", "review_edits"):
            if isinstance(spec.get(field), dict):
                _validate_historical_review(spec[field], steps, step, resolver)
    for step, spec in steps.items():
        if step in reused:
            continue
        if report:
            report(step, "running")
        if spec["action"] == "skip":
            if not preproc_step_is_skipped(resolver, step):
                if step_entry(resolver, step).get("completed") is True or (
                    step == "filter" and svc.preproc_filter_review_required(resolver)
                ):
                    _checked_result(svc.skip_preproc_step(context, step))
                else:
                    write_preproc_step_routing(
                        resolver=resolver, step=step, skipped=True
                    )
            status = "skipped"
        elif _matches_applied(resolver, step, steps):
            if preproc_step_is_skipped(resolver, step):
                _checked_result(svc.skip_preproc_step(context, step))
            status = "reused"
        else:
            if step == "signal_repair":
                _checked_result(
                    svc.apply_signal_repair_step(
                        context,
                        params=spec["settings"],
                        decisions=spec.get("decisions"),
                        review_edits=spec.get("review_edits"),
                    )
                )
            elif step == "filter":
                with TemporaryDirectory() as folder:
                    directory = Path(folder)
                    _checked_result(
                        svc.apply_filter_step(
                            context,
                            advance_params=spec.get("advance"),
                            preview_dir=directory,
                            notches=spec.get("notches"),
                            l_freq=spec.get("low_freq"),
                            h_freq=spec.get("high_freq"),
                        )
                    )
                    with mne.io.read_raw_fif(
                        directory / preproc_filter_preview_raw_path(resolver).name,
                        preload=False,
                        verbose="ERROR",
                    ) as preview:
                        edits = (
                            []
                            if spec["review"] == "detected"
                            else apply_edits(preview, spec["review"], step="filter")
                        )
                        _checked_result(
                            svc.finalize_filter_review(
                                context,
                                preview_dir=directory,
                                replayed_edits=edits,
                                reviewed_annotations=preview.annotations.copy(),
                                reviewed_bads=list(preview.info["bads"]),
                            )
                        )
            elif step == "ecg_artifact_removal":
                _checked_result(
                    svc.apply_ecg_step(
                        context,
                        **{
                            k: spec[k]
                            for k in (
                                "method",
                                "picks",
                                "method_kwargs",
                                "mark_filter_edges",
                                "review_edits",
                            )
                            if k in spec
                        },
                    )
                )
            else:
                _checked_result(
                    svc.apply_annotations_step(
                        context,
                        rows=spec["rows"],
                        review_edits=spec.get("review_edits"),
                        mark_filter_edges=spec.get("mark_filter_edges", False),
                    )
                )
            status = "computed"
        if report:
            report(step, status)
    if report:
        report("finish", "running")
    current = preproc_step_lineage_is_current(resolver, "finish")
    message = (
        "Using the current Preprocess Finish."
        if current
        else _checked_result(svc.apply_finish_step(context))
    )
    if report:
        report("finish", "reused" if current else "computed")
    for step, spec in steps.items():
        if spec["action"] == "apply":
            sync_preproc_step_ui_state(context, step)
    return message
