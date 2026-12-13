"""Filter ground-truth exports and matched MATLAB input/output manifests."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from lfptensorpipe.ground_truth.base_lfp import BaseLfpSpec
from lfptensorpipe.ground_truth.filter import F1_SIGNAL, F2_SIGNAL, F3_SIGNAL, F4_SIGNAL
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import io
import json
import subprocess
import tarfile
import numpy as np
import pandas as pd
from scipy.io import loadmat

from lfptensorpipe.ground_truth.common import derive_seed, export_gt_bundle
from lfptensorpipe.ground_truth.filter import (
    generate_filter_f1_case,
    generate_filter_f2_case,
    generate_filter_f3_case,
    generate_filter_f4_cases,
)
from .filter_config import CLEANLINE_REVISION, REMOVEPLI_REVISION, cases
from .sync_config import guard_planned_outputs


def raw_for(x, sfreq):
    import mne

    names = [f"ch{i+1:02d}" for i in range(len(x))]
    return mne.io.RawArray(np.atleast_2d(x), mne.create_info(names, sfreq, "seeg"), verbose=False)


def annotations_for(artifact, scope, settings=F3_SIGNAL):
    import mne

    name = "BAD_gap" if artifact == "gap" else "BAD"
    ch = [("ch01",)] if scope == "ch01" else [()]
    return mne.Annotations(
        [settings["bad_start_s"]], [settings["bad_duration_s"]], [name], ch_names=ch
    )


def _export_one(case, cfg, overwrite=False):
    stage, ident = case["stage"], case["case_id"]
    base = asdict(cfg.base)
    defaults = asdict(BaseLfpSpec())
    # Only effective deviations from the analytic defaults change the input identity.
    for field in ("peaks", "calibration_hz", "minimum_hz"):
        if base[field] == defaults[field]:
            del base[field]
    metadata = {"case": case, "base": base, "base_seed": cfg.seed}
    scenario = case["scenario"]
    if stage == "f1":
        active, baseline = cfg.f1, F1_SIGNAL
    elif stage == "f3":
        active = cfg.f3
        relevant = ["bad_start_s", "bad_duration_s"]
        relevant += {"spike": ["spike_s", "spike_mv"], "step": ["step_mv"], "gap": []}[scenario]
        baseline = {name: F3_SIGNAL[name] for name in relevant}
    elif stage == "f4":
        active, baseline = cfg.f4, {"fundamental_peak_uv": F4_SIGNAL["fundamental_peak_uv"]}
    else:
        active = cfg.f2
        relevant = []
        if scenario in ("am", "linear_drift", "random_walk", "intermittent") or scenario.endswith(
            "_with_line"
        ):
            relevant.append("line_db")
        if scenario.startswith("peak_"):
            relevant.append("adjacent_offset_hz")
        relevant += {
            "am": ["am_depth", "am_hz"],
            "linear_drift": ["linear_bound_hz"],
            "intermittent": ["block_s", "ramp_s"],
        }.get(scenario, [])
        baseline = {name: F2_SIGNAL[name] for name in relevant}
    overrides = {name: active[name] for name, value in baseline.items() if active[name] != value}
    if overrides:
        metadata["signal_parameters"] = overrides
    if stage == "f2":
        keys = ["targets_hz"]
        if case["scenario"].startswith("peak_"):
            keys += ["peak_db", "peak_fwhm_hz"]
        if case["scenario"] == "random_walk":
            keys += ["walk_bound_hz", "walk_diffusion_hz_sqrt_s", "walk_smooth_s"]
        metadata["settings"] = {k: cfg.f2[k] for k in keys}
    metadata = json.loads(json.dumps(metadata))
    key = f"{derive_seed(cfg.seed,json.dumps(metadata,sort_keys=True)) :016x}"
    metadata["input_key"] = key
    target = cfg.root / "inputs"
    saved = target / f"{ident}.json"
    if (
        saved.exists()
        and json.loads(saved.read_text()) == metadata
        and all((target / f"{ident}.{ext}").is_file() for ext in ("mat", "npz", "fif"))
    ):
        return {**case, "input_key": key, "input_file": f"inputs/{ident}.mat"}
    if stage == "f1":
        data = generate_filter_f1_case(
            cfg.base, case["duration"], cfg.seed, case["replicate"], cfg.f1
        )
    elif stage == "f2":
        data = generate_filter_f2_case(
            cfg.base, case["duration"], case["scenario"], cfg.seed, case["replicate"], cfg.f2
        )
    elif stage == "f3":
        data = generate_filter_f3_case(cfg.base, cfg.seed, case["scenario"], case["scope"], cfg.f3)
    else:
        data = generate_filter_f4_cases(cfg.base, cfg.seed, case["channels"], cfg.f4)
    raw = raw_for(data.pop("x"), cfg.base.sfreq)
    if stage == "f3":
        raw.set_annotations(annotations_for(case["scenario"], case["scope"], cfg.f3))
    extras = {k: v for k, v in data.items() if stage in ("f1", "f3")}
    extras["input_key"] = key
    with TemporaryDirectory(dir=target) as temp:
        files = export_gt_bundle(
            temp,
            ident,
            metadata=metadata,
            raw=raw,
            arrays=data,
            extra_mat_fields=extras,
            fif_format="double",
        )
        guard_planned_outputs([target / file.name for file in files.values()], overwrite=overwrite)
        for ext in ("mat", "npz", "fif", "json"):
            files[ext].replace(target / files[ext].name)
    return {**case, "input_key": key, "input_file": f"inputs/{ident}.mat"}


def _pin_source(root, repo, revision, members):
    commit = subprocess.check_output(["git", "-C", repo, "rev-parse", revision], text=True).strip()
    dest = root / commit
    if not dest.exists():
        payload = subprocess.check_output(["git", "-C", repo, "archive", commit, "--", *members])
        with TemporaryDirectory(dir=root) as scratch:
            pending = Path(scratch) / "source"
            with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
                archive.extractall(pending, filter="data")
            pending.rename(dest)
    return str(dest), commit


def export_inputs(cfg, *, fieldtrip_root, cleanline_root, removepli_root, workers=1, overwrite=False):
    for directory in ("inputs", "external", "manifest", "references"):
        (cfg.root / directory).mkdir(parents=True, exist_ok=True)
    refs = dict(
        fieldtrip=str(fieldtrip_root.resolve()),
        cleanline=str(cleanline_root.resolve()),
        removepli=str(removepli_root.resolve()),
        cleanline_revision=CLEANLINE_REVISION,
        removepli_revision=REMOVEPLI_REVISION,
    )
    for name, members in (
        ("cleanline", ["*.m", "private", "external/chronux_2_modified"]),
        ("removepli", ["removePLI.m"]),
    ):
        refs[name + "_source"], refs[name + "_commit"] = _pin_source(
            cfg.root / "references", refs[name], refs[name + "_revision"], members
        )
    refs["fieldtrip_commit"] = subprocess.check_output(
        ["git", "-C", refs["fieldtrip"], "rev-parse", "HEAD"], text=True
    ).strip()
    write_manifest(
        cfg.root / "manifest" / "external_config.json", json.dumps(refs, indent=2) + "\n", overwrite
    )
    items = list(cases(cfg))
    task = partial(_export_one, cfg=cfg, overwrite=overwrite)
    if workers == 1:
        rows = list(map(task, items))
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(task, items, chunksize=2))
    write_manifest(
        cfg.root / "manifest" / "external_inputs.csv",
        pd.DataFrame(rows).to_csv(index=False),
        overwrite,
    )
    print(f"Exported {len(rows)} matched cases to {cfg.root}", flush=True)


def write_manifest(path, text, overwrite):
    if path.is_file() and path.read_text() == text:
        return
    guard_planned_outputs([path], overwrite=overwrite)
    path.write_text(text)


def input_data(root, case):
    ident = case["case_id"]
    import mne

    raw = mne.io.read_raw_fif(root / "inputs" / f"{ident}.fif", verbose="ERROR")
    x = raw.get_data()
    with np.load(root / "inputs" / f"{ident}.npz") as arrays:
        return {"x": x, **{key: arrays[key] for key in arrays.files}}


def external_data(root, case):
    path = root / "external" / (case["case_id"] + ".mat")
    result = loadmat(path, simplify_cells=True)
    if str(result["input_key"]) != str(case["input_key"]):
        raise ValueError(f"External reference input differs for {case['case_id']}")
    return result


def input_manifest(cfg):
    return pd.read_csv(
        cfg.root / "manifest" / "external_inputs.csv",
        keep_default_na=False,
        dtype={"input_key": str},
    ).to_dict("records")
