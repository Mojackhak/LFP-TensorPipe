"""Execute named sensitivity variants in independent, ordinary record layouts."""

from copy import deepcopy
from pathlib import Path
import re
import shutil

from lfptensorpipe.cli import read_page, resolve_references
from lfptensorpipe.io.atomic_file import write_json_atomically
from .cli import ConfigError, RunFailed, run_page
from .cli_epochs import selection_reference
from .cli_export import export_page
from .cli_preprocess import STEPS, recipe_steps, run_preprocess, step_entry
from .path_resolver import PathResolver, RecordContext
from .preproc.lineage import preproc_step_lineage_is_current
from .preproc.paths import preproc_step_log_path, preproc_step_raw_path
from .preproc.video_annotations import install_video_revisions, recipe_revisions_dir
from .shared.generation_lineage import accepted_result_generation_id
from .shared.runlog_store import read_run_log, read_ui_state
from .shared.software_info import software_identity

PAGES = ("preprocess", "tensor", "alignment", "features")


def _notch_params_by_method(model, method):
    """Put compact receipt parameters under their owning method before merging."""
    if "params" not in model:
        return model
    draft = dict(model)
    methods = draft.get("params_by_method", {})
    if isinstance(methods, dict) and isinstance(method, str):
        draft["params_by_method"] = {**methods, method: draft.pop("params")}
    return draft


def merged(base, changes):
    result = deepcopy(base)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            if key in {
                "anchors_percent",
                "epoch_selection",
                "significance_thresholds_by_channel",
            }:
                result[key] = deepcopy(value)
                continue
            if key == "ecg_artifact_removal" and "method" in value:
                if str(value["method"]).strip().lower() != str(result[key].get("method", "svd")).strip().lower():
                    result[key].pop("method_kwargs", None)
            if key == "method_params":
                if "cue_response" in value:
                    result[key].pop("anchors_percent", None)
                    result[key].pop("event_groups", None)
                elif "anchors_percent" in value or "event_groups" in value:
                    result[key].pop("cue_response", None)
                    if "anchors_percent" in value:
                        result[key].pop("event_groups", None)
            if key == "notch_model" and ("params" in result[key] or "params" in value):
                from lfptensorpipe.preproc.notch import default_notch_model

                method = result[key].get("method", default_notch_model()["method"])
                result[key] = _notch_params_by_method(result[key], method)
                value = _notch_params_by_method(value, value.get("method", method))
            result[key] = merged(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def config_changes(base, variant, path=""):
    differences = {}
    for key in sorted(base.keys() | variant.keys()):
        label = f"{path}.{key}" if path else key
        a, b = base.get(key), variant.get(key)
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            differences.update(config_changes(a, b, label))
        else:
            differences[label] = {"baseline": a, "variant": b}
    return differences


def _pages(plan, parent, context, trial):
    base = plan.get("base")
    if (
        not isinstance(base, dict)
        or set(base) - set(PAGES) - {"epoch_selection"}
        or set(PAGES) - set(base)
    ):
        raise ConfigError(
            "The plan base needs preprocess, tensor, alignment and features configuration files."
        )
    pages, versions = {}, {}
    for key in PAGES:
        if not isinstance(base[key], str):
            raise ConfigError(f"base.{key} must be a page JSON path.")
        page, node, version = read_page((parent / Path(base[key]).expanduser()).resolve())
        if page != key:
            raise ConfigError(f"Expected a {key} configuration, got {page}.")
        pages[key] = node
        versions[key] = version
    if "epoch_selection" in base:
        pages["alignment"]["epoch_selection"] = base["epoch_selection"]
        resolve_references("alignment", pages["alignment"], parent)
    if "epoch_selection" in pages["alignment"]:
        pages["alignment"]["epoch_selection"] = selection_reference(
            pages["alignment"]["epoch_selection"], context, trial
        )
    return pages, versions


def variants(plan, parent, context, trial):
    pages, versions = _pages(plan, parent, context, trial)
    items = plan.get("variants")
    if (
        not isinstance(items, list)
        or not items
        or not isinstance(items[0], dict)
        or items[0].get("overrides")
    ):
        raise ConfigError(
            "The first variant must use the baseline settings without overrides."
        )
    seen = set()
    result = []
    for item in items:
        name = item.get("name") if isinstance(item, dict) else None
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name)
            or name.lower() in seen | {"inputs"}
        ):
            raise ConfigError(f"Invalid or duplicate variant name: {name!r}")
        seen.add(name.lower())
        repeats = item.get("repeats", 1)
        overrides = deepcopy(item.get("overrides", {}))
        if (
            type(repeats) is not int
            or repeats < 1
            or not isinstance(overrides, dict)
            or set(overrides) - set(PAGES)
        ):
            raise ConfigError(f"Invalid repeats or overrides for {name}.")
        for page, changes in overrides.items():
            if not isinstance(changes, dict):
                raise ConfigError(f"{name}.{page} overrides must be an object.")
            resolve_references(page, changes, parent)
        configs = merged(pages, overrides)
        annotation_change = overrides.get("preprocess", {}).get("annotations", {})
        if isinstance(annotation_change, dict):
            for selected, alternate in (("csv", "rows"), ("rows", "csv")):
                if selected in annotation_change and alternate not in annotation_change:
                    configs["preprocess"]["annotations"].pop(alternate, None)
        error = None
        try:
            configs["preprocess"] = recipe_steps(configs["preprocess"])
            if "epoch_selection" in configs["alignment"]:
                configs["alignment"]["epoch_selection"] = selection_reference(
                    configs["alignment"]["epoch_selection"], context, trial
                )
        except (ValueError, OSError, RunFailed) as exc:
            error = str(exc)
        result.append((name, repeats, configs, error))
    return result, versions


def _next_directory(parent, prefix):
    parent.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        path = parent / f"{prefix}-{index:02d}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            index += 1


def _copy_raw(source, target):
    from .preproc.steps.raw import _copy_raw_fif_set

    dst = preproc_step_raw_path(target, "raw")
    _copy_raw_fif_set(preproc_step_raw_path(source, "raw", create=False), dst)
    shutil.copy2(
        preproc_step_log_path(source, "raw", create=False),
        preproc_step_log_path(target, "raw"),
    )


def _copy_localize(source, target):
    from .localize.paths import (
        TABLE_STEMS,
        USER_LABELS,
        applied_source,
        localize_indicator_state,
        localize_log_path,
        source_directory,
        source_results,
    )

    ctx = source.context
    args = ctx.project_root, ctx.subject, ctx.record
    if localize_indicator_state(*args) != "green":
        return None
    log = localize_log_path(*args)
    payload = read_run_log(log)
    active = applied_source(payload)
    src = source_directory(log.parent, active)
    dest = source_directory(target.lfp_root / "localize", active)
    dest.mkdir(parents=True, exist_ok=True)
    for stem in TABLE_STEMS:
        for ext in (".pkl", ".csv"):
            shutil.copy2(src / (stem + ext), dest / (stem + ext))
    if active == USER_LABELS:
        from .localize.user_labels import UserLabels, write_labels_csv

        accepted = source_results(payload)[active]["label_signature"]
        labels = UserLabels(
            tuple(accepted["regions"]),
            {ch: set(names) for ch, names in accepted["membership"].items()},
            accepted["assignment_method"],
        )
        write_labels_csv(dest / "input.csv", labels, tuple(accepted["channels"]))
    shutil.copy2(log, target.lfp_root / "localize" / log.name)
    current = read_run_log(log)
    if (
        applied_source(current) != active
        or source_results(current).get(active) != source_results(payload)[active]
    ):
        raise RunFailed("The applied localization changed during the snapshot.")
    return {
        "source": active,
        "result_id": accepted_result_generation_id(
            {"completed": True, "params": source_results(payload)[active]}
        ),
    }


def _reuse_prefix(source, target, base, selected):
    reused = []
    for step in STEPS:
        if base[step] != selected[step]:
            break
        if base[step]["action"] == "apply" and not preproc_step_lineage_is_current(
            source, step
        ):
            break
        folder = source.preproc_step_dir(step)
        if step == "annotations" and selected[step]["action"] == "apply":
            install_video_revisions(
                selected[step]["rows"],
                target.lfp_root / "video" / "revisions",
                (source.lfp_root / "video" / "revisions",),
            )
        if folder.is_dir():
            shutil.copytree(folder, target.preproc_step_dir(step))
        reused.append(step)
    if len(reused) == len(STEPS) and preproc_step_lineage_is_current(source, "finish"):
        shutil.copytree(
            source.preproc_step_dir("finish"), target.preproc_step_dir("finish")
        )
    return reused


def _reuse_tensor_metrics(source, target, snapshot):
    from .tensor.indicator import tensor_metric_panel_state
    from lfptensorpipe.lfp.interp.registry import notch_method
    from .tensor.lineage import (
        capture_tensor_input_generation,
        tensor_metric_lineage_is_current,
    )
    from .tensor.paths import tensor_output_metric_keys

    finish = capture_tensor_input_generation(target)
    if finish is None or finish != capture_tensor_input_generation(source):
        return set()
    prior = read_ui_state(source.record_ui_state_path())["tensor"]
    if prior["mask_edge_effects"] != snapshot["mask_edge_effects"]:
        return set()
    keep = set()
    for metric in snapshot["selected_metrics"]:
        if metric not in prior["selected_metrics"]:
            continue
        old = dict(prior["metric_params"][metric])
        new = dict(snapshot["metric_params"][metric])
        previous_method, requested_method = notch_method(metric, old), notch_method(
            metric, new
        )
        old.pop("notch_interp_method", None)
        new.pop("notch_interp_method", None)
        if old != new:
            continue
        if not tensor_metric_lineage_is_current(source, metric) or (
            metric == "burst"
            and not tensor_metric_lineage_is_current(
                source, metric, finish_resolver=target
            )
        ):
            continue
        if (
            previous_method != requested_method
            and tensor_metric_panel_state(
                source.context,
                metric_key=metric,
                metric_params=snapshot["metric_params"][metric],
                mask_edge_effects=snapshot["mask_edge_effects"],
            )
            != "green"
        ):
            continue
        for key in tensor_output_metric_keys([metric]):
            shutil.copytree(
                source.tensor_metric_dir(key), target.tensor_metric_dir(key)
            )
        keep.add(metric)
    return keep


def _adopt_alignment(source, target, trial, align, baseline, metrics):
    """Reuse a checked warp and apply a new Include selection when it changed."""
    from .alignment import service as svc
    from .alignment.generation import (
        latest_alignment_step_entry,
        capture_alignment_run_input_generations,
    )
    from .cli import _checked_result, _select_trial_state, _trial_config
    from .cli_epochs import accepted_selection, epoch_match_mode, replay_picks
    from .shared.generation_lineage import input_generation_receipts_match
    from .tensor.paths import tensor_output_metric_keys

    if any(align[k] != baseline[k] for k in ("method", "method_params")):
        return ()
    prior = latest_alignment_step_entry(
        source, trial_slug=trial, step="run_align_epochs"
    )
    outputs = tensor_output_metric_keys(metrics)
    if not prior or set(prior[1]["params"]["metrics"]) != set(outputs):
        return ()
    expected = capture_alignment_run_input_generations(
        target,
        metrics=outputs,
        method=align["method"],
        method_params=align["method_params"],
    )
    if not expected or not input_generation_receipts_match(prior[1], expected=expected):
        return ()
    old = accepted_selection(source.context, trial)
    reference = align.get("epoch_selection")
    mode = epoch_match_mode(align, reference)
    from .alignment.paths import alignment_trial_raw_table_path
    from .shared.atomic_outputs import AtomicOutputSet

    src = source.alignment_paradigm_dir(trial)
    dst = target.alignment_paradigm_dir(trial, create=True)
    for relative in ["warp_fn.pkl", "warp_labels.pkl", *(f"{m}/tensor_warped.pkl" for m in outputs)]:
        path = dst / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / relative, path)
    log_name = "lfptensorpipe_log.json"
    saved = read_run_log(src / log_name)
    run_history = saved.get("history", [prior[1]])[:prior[0] + 1]
    write_json_atomically(dst / log_name, {**saved, **prior[1], "history": run_history})
    ctx = target.context
    config = _trial_config(ctx, trial, allow_missing=False)
    if reference is None:
        picks = list(range(len(old["decisions"])))
    else:
        picks = replay_picks(ctx, trial, reference, mode)
    _select_trial_state(ctx, config, picks, submitted=True)
    old_picks = [i for i, r in enumerate(old["decisions"]) if r["include"]]
    if picks == old_picks and (
        reference is None or reference["decisions"] == old["decisions"]
    ):
        tables = [alignment_trial_raw_table_path(target, trial_slug=trial, metric_key=m) for m in outputs]
        log = dst / log_name
        state = read_run_log(log).get("state", {})
        with AtomicOutputSet([*tables, log]) as artifacts:
            for table in tables:
                shutil.copy2(src / table.relative_to(dst), artifacts.staged_path(table))
            write_json_atomically(artifacts.staged_path(log), {**saved, "state": state})
            artifacts.commit()
        return ("run_align_epochs", "build_raw_table")
    if not svc.persist_alignment_epoch_picks(
        ctx, paradigm_slug=trial, picked_epoch_indices=picks
    ):
        raise RunFailed("Could not save the variant's epoch selection.")
    _checked_result(
        svc.finish_alignment_epochs(
            ctx, paradigm_slug=trial, picked_epoch_indices=picks
        )
    )
    return ("run_align_epochs",)


def _eligible_tensor(node, resolver):
    from .tensor.params import TENSOR_CHANNEL_SELECTOR_KEYS
    from .tensor.selectors import load_tensor_channel_inventory

    inventory = load_tensor_channel_inventory(
        preproc_step_raw_path(resolver, "finish", create=False)
    )
    bad = set(inventory.bad_channels)
    node = deepcopy(node)
    losses = {}
    if not isinstance(node.get("selected_metrics"), list) or not isinstance(
        node.get("metric_params"), dict
    ):
        raise ConfigError(
            "The Tensor page requires selected_metrics and metric_params."
        )
    for metric in list(node["selected_metrics"]):
        field = (
            "selected_channels"
            if metric in TENSOR_CHANNEL_SELECTOR_KEYS
            else "selected_pairs"
        )
        params = node["metric_params"].get(metric)
        choices = params.get(field) if isinstance(params, dict) else None
        if not isinstance(choices, list):
            continue

        def lost(choice):
            endpoints = [choice] if field == "selected_channels" else choice
            return (
                isinstance(endpoints, list)
                and all(
                    isinstance(ch, str) and ch in inventory.all_channels
                    for ch in endpoints
                )
                and any(ch in bad for ch in endpoints)
            )

        removed = [choice for choice in choices if lost(choice)]
        if removed:
            losses[metric] = {
                "reason": "Marked bad in the variant Preprocess Finish.",
                "excluded": removed,
            }
            params[field] = [choice for choice in choices if choice not in removed]
            if not params[field]:
                node["selected_metrics"].remove(metric)
    return node, losses


def _record_run(
    run_dir,
    frozen,
    trial,
    configs,
    versions,
    inputs,
    software,
    base,
    reference,
    *,
    reuse,
    sensitivity,
    differences,
    setup_failure,
    store,
):
    from .alignment.generation import latest_alignment_step_entry
    from .alignment.paths import alignment_paradigm_log_path
    from .features.indicator import features_derivatives_log_path
    from .tensor.paths import tensor_metric_log_path

    context = RecordContext(run_dir, frozen.context.subject, frozen.context.record)
    resolver = PathResolver(context)
    manifest = {
        "status": "running",
        "subject": context.subject,
        "record": context.record,
        "trial": trial,
        "input": inputs,
        "software": software,
        "settings": deepcopy(configs),
        "differences": differences,
        "page_versions": versions,
        "stages": {},
    }
    path = run_dir / "run.json"

    def save():
        write_json_atomically(path, manifest)

    def receipt(step, status, log=None, entry=None):
        info = {"status": status}
        if status == "reused" and reference is not None:
            info["source_run"] = str(reference.context.project_root)
        if log and log.is_file():
            info.update(
                log=str(log.relative_to(run_dir)),
                generation=accepted_result_generation_id(entry or read_run_log(log)),
            )
        manifest["stages"][step] = info
        save()

    def preproc_receipt(step, status):
        nonlocal stage
        if status == "running":
            stage = step
        receipt(
            step,
            status,
            (
                preproc_step_log_path(resolver, step, create=False)
                if status != "skipped"
                else None
            ),
        )

    save()
    stage = "configuration"
    try:
        if setup_failure:
            stage, message = setup_failure
            raise RunFailed(message)
        stage = "raw"
        _copy_raw(frozen, resolver)
        _copy_localize(frozen, resolver)
        preproc_receipt("raw", "frozen_input")
        reused = (
            _reuse_prefix(
                reference, resolver, base["preprocess"], configs["preprocess"]
            )
            if reuse
            else []
        )
        for step in reused:
            preproc_receipt(
                step,
                (
                    "skipped"
                    if configs["preprocess"][step]["action"] == "skip"
                    else "reused"
                ),
            )
        stage = "preprocess"
        run_preprocess(
            context,
            configs["preprocess"],
            reused=reused,
            report=preproc_receipt,
            revision_sources=(frozen.lfp_root / "video" / "revisions",),
        )
        # Export effective (including defaulted) decisions as actually executed.
        manifest["effective"] = {
            "preprocess": export_page(context, "preprocess")["preprocess"]
        }
        stage = "tensor"
        tensor_node = configs[stage]
        if sensitivity:
            tensor_node, losses = _eligible_tensor(tensor_node, resolver)
            manifest["excluded_selections"] = losses
            save()
            if not tensor_node["selected_metrics"]:
                raise RunFailed(
                    "No selected Tensor metrics retain an eligible channel or pair."
                )
        from .cli import prepare_tensor_config, execute_tensor_metrics

        actual = prepare_tensor_config(context, tensor_node, versions[stage])
        retained_metrics = (
            _reuse_tensor_metrics(reference, resolver, actual) if reuse else set()
        )
        execute_tensor_metrics(
            context,
            actual,
            [key for key in actual["selected_metrics"] if key not in retained_metrics],
        )
        metrics = actual["selected_metrics"]
        manifest["effective"][stage] = {
            k: actual[k]
            for k in ("selected_metrics", "cpu_percent", "mask_edge_effects")
        }
        manifest["effective"][stage]["metric_params"] = {
            m: actual["metric_params"][m] for m in metrics
        }
        for metric in metrics:
            receipt(
                "tensor/" + metric,
                "reused" if metric in retained_metrics else "computed",
                tensor_metric_log_path(resolver, metric),
            )
        stage = "alignment"
        align = dict(configs[stage])
        retained_alignment = (
            _adopt_alignment(
                reference, resolver, trial, align, base["alignment"], metrics
            )
            if reuse and len(retained_metrics) == len(metrics)
            else ()
        )
        if not retained_alignment:
            run_page(
                context,
                page=stage,
                node=align,
                version=versions[stage],
                trial=trial,
                config_store=store,
            )
        for step in ("run_align_epochs", "build_raw_table"):
            entry = latest_alignment_step_entry(resolver, trial_slug=trial, step=step)[
                1
            ]
            receipt(
                step,
                "reused" if step in retained_alignment else "computed",
                alignment_paradigm_log_path(resolver, trial),
                entry,
            )
        manifest["effective"][stage] = export_page(context, "alignment", trial)[stage]
        stage = "features"
        from .cli import _run_features
        from .tensor.paths import tensor_output_metric_keys

        features_node = configs[stage]
        execution = features_node.get("execution")
        base_metrics = base["tensor"].get("selected_metrics")
        if (
            isinstance(execution, dict)
            and isinstance(execution.get("metrics"), dict)
            and isinstance(base_metrics, list)
        ):
            remaining = tensor_output_metric_keys(metrics)
            removed = set(tensor_output_metric_keys(base_metrics)).difference(remaining)
            if removed:
                definitions = {
                    k: v for k, v in execution["metrics"].items() if k not in removed
                }
                features_node = {
                    **features_node,
                    "execution": {**execution, "metrics": definitions},
                }
                if features_node.get("active_metric") in removed:
                    features_node["active_metric"] = remaining[0]
        reuse_from = reference if "build_raw_table" in retained_alignment else None
        _run_features(context, features_node, trial, store, reuse_from=reuse_from)
        log = features_derivatives_log_path(resolver, trial_slug=trial)
        accepted = read_run_log(log)
        work = accepted["params"]["output_work"]
        prior_features = (
            accepted_result_generation_id(
                read_run_log(
                    features_derivatives_log_path(reuse_from, trial_slug=trial)
                )
            )
            if reuse_from
            else None
        )
        receipt(
            stage,
            "reused"
            if prior_features
            and prior_features == accepted_result_generation_id(accepted)
            else "computed",
            log,
            accepted,
        )
        manifest["stages"][stage]["output_work"] = work
        if reuse_from and (work["retained"] or work["relabeled"]):
            manifest["stages"][stage]["source_run"] = str(
                reuse_from.context.project_root
            )
        manifest["effective"][stage] = export_page(context, stage, trial)[stage]
        manifest["status"] = "completed"
    except (OSError, ValueError, RuntimeError) as exc:
        manifest["stages"][stage] = {"status": "failed", "error": str(exc)}
        manifest.update(status="failed", failed_stage=stage, error=str(exc))
    except KeyboardInterrupt:
        manifest.update(status="interrupted", failed_stage=stage)
        raise
    finally:
        save()
    return resolver, manifest


def run_plan(context, trial, plan, parent, root):
    """Freeze this invocation's inputs, then run each repetition and retain failures."""
    selections, versions = variants(plan, parent, context, trial)
    resolver = PathResolver(context)
    if root == context.project_root or any(
        root.is_relative_to(context.project_root / key)
        for key in ("rawdata", "derivatives")
    ):
        raise ConfigError(
            "Choose an output root outside the source data and derivatives."
        )
    for name in ["inputs", *(name for name, _, _, _ in selections)]:
        if (root / name).resolve().parent != root:
            raise ConfigError(f"Output directory leaves the experiment root: {name}")
    if not preproc_step_lineage_is_current(resolver, "raw"):
        raise RunFailed("The experiment requires a current accepted Raw.")
    location = _next_directory(root / "inputs", "snapshot")
    frozen = PathResolver(RecordContext(location, context.subject, context.record))
    companion = recipe_revisions_dir((parent / plan["base"]["preprocess"]).resolve())
    for index, (name, count, configs, error) in enumerate(selections):
        if error is None:
            try:
                install_video_revisions(
                    configs["preprocess"]["annotations"].get("rows", ()),
                    frozen.lfp_root / "video" / "revisions",
                    (resolver.lfp_root / "video" / "revisions", companion),
                )
            except (OSError, ValueError) as exc:
                selections[index] = (name, count, configs, str(exc))
    original = accepted_result_generation_id(step_entry(resolver, "raw"))
    _copy_raw(resolver, frozen)
    localization = _copy_localize(resolver, frozen)
    if original != accepted_result_generation_id(step_entry(resolver, "raw")):
        raise RunFailed("The source Raw changed during the snapshot.")
    inputs = {
        "project": str(context.project_root),
        "subject": context.subject,
        "record": context.record,
        "raw_generation": original,
        "localization": localization,
        "snapshot": str(location),
    }
    import mne
    from .preproc.review_edits import current_state
    from .config_store import AppConfigStore

    with mne.io.read_raw_fif(
        preproc_step_raw_path(frozen, "raw"), preload=False, verbose="ERROR"
    ) as raw:
        inputs["raw"] = {
            "sample_rate_hz": float(raw.info["sfreq"]),
            "samples": int(raw.n_times),
            "channels": raw.ch_names,
            **current_state(raw),
        }
    # Read the local numerical defaults once for legacy Features page files.
    store = AppConfigStore(location / "settings")
    if any("execution" not in nodes["features"] for _, _, nodes, _ in selections):
        store.write_yaml("features.yml", AppConfigStore().read_yaml("features.yml", {}))
    write_json_atomically(location / "input.json", inputs)
    software = software_identity()
    base = selections[0][2]
    reference = None
    reference_features = None
    decisions = None
    paths = []
    failures = []
    for index, (name, count, configs, error) in enumerate(selections):
        previous_selection = None
        for repetition in range(count):
            settings = deepcopy(configs)
            changed = configs["preprocess"] != base["preprocess"]
            align = settings["alignment"]
            same_alignment = all(align.get(k) == base["alignment"].get(k) for k in ("method", "method_params"))
            if previous_selection and "epoch_match" not in align:
                align["epoch_selection"] = previous_selection
            elif decisions and "epoch_selection" not in align and (same_alignment or "epoch_match" in align):
                align["epoch_selection"] = decisions
            if (
                reference_features
                and "execution" not in settings["features"]
                and settings["tensor"] == base["tensor"]
                and same_alignment
            ):
                settings["features"]["execution"] = reference_features
            if "epoch_selection" in align and "epoch_match" not in align:
                align["epoch_match"] = (
                    "common"
                    if index and changed and not previous_selection
                    else "exact"
                )
            setup_failure = ("configuration", error) if error else None
            if (
                not setup_failure
                and index
                and decisions is None
                and align.get("epoch_match") in ("common", "exact")
                and "epoch_selection" not in align
            ):
                setup_failure = (
                    "epoch_selection",
                    "The baseline did not produce the accepted epoch selection required by this variant.",
                )
            directory = _next_directory(root / name, "run")
            use_prefix = bool(
                index
                and not repetition
                and plan["variants"][index].get("overrides")
                and reference
            )
            child, manifest = _record_run(
                directory,
                frozen,
                trial,
                settings,
                versions,
                inputs,
                software,
                base,
                reference,
                reuse=use_prefix,
                sensitivity=bool(index and changed),
                differences=config_changes(base, configs),
                setup_failure=setup_failure,
                store=store,
            )
            paths.append(directory)
            if not index and decisions is None:
                decisions = (
                    manifest.get("effective", {})
                    .get("alignment", {})
                    .get("epoch_selection")
                )
            if manifest["status"] != "completed":
                failures.append(
                    f"{directory}: {manifest['failed_stage']}: {manifest['error']}"
                )
            else:
                previous_selection = manifest["effective"]["alignment"][
                    "epoch_selection"
                ]
                if not index and reference is None:
                    reference = child
                    decisions = previous_selection
                    reference_features = manifest["effective"]["features"]["execution"]
    if failures:
        raise RunFailed(
            "Some runs failed. Inspect their run.json files:\n" + "\n".join(failures)
        )
    return paths
