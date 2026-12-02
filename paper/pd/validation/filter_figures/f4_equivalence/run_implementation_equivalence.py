"""Prepare and score the 20 independent 60 s F4 waveform-equivalence cases."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from shutil import copyfile
import sys

import numpy as np
import pandas as pd

N_SEEDS = 20
CHANNELS = 8
DURATION_S = 60
RMS_UV = 8
WAVEFORM_CHECKS = (
    "bp_notch_continuous",
    "isolated_no_annotations",
    "isolated_segments",
    "mne_spectrum_fit",
    "cleanline_oracle",
    "removepli_oracle",
)


def load_reference_config(archive: Path):
    from paper.pd.validation.filter_config import load_config

    config = load_config(archive / "manifest/replay/paper/pd/configs/validation/filter_benchmark.yaml")
    return replace(
        config,
        base=replace(config.base, channels=CHANNELS, rms_uv=RMS_UV),
        f4={**config.f4, "duration_s": DURATION_S},
    )


def prepare_inputs(archive: Path, stage: Path):
    from lfptensorpipe.ground_truth.common import derive_seed, export_gt_bundle
    from lfptensorpipe.ground_truth.filter import generate_filter_f4_cases
    from paper.pd.validation.filter_io import raw_for

    config = load_reference_config(archive)
    inputs = stage / "inputs"
    manifest = stage / "manifest"
    for folder in (inputs, manifest, stage / "external"):
        folder.mkdir(parents=True, exist_ok=True)
    if any(inputs.iterdir()) or (manifest / "external_inputs.csv").exists():
        raise FileExistsError("Choose a stage directory without prepared F4 inputs.")

    copyfile(archive / "manifest/external_config.json", manifest / "external_config.json")
    sfreq = config.base.sfreq
    n = round(DURATION_S * sfreq)
    frequency = np.fft.rfftfreq(n, d=1 / sfreq)
    band = (frequency >= 1) & (frequency <= 100)
    rows = []
    for replicate in range(N_SEEDS):
        case_id = f"f4_8ch_60s_{replicate:02d}"
        seed = derive_seed(config.seed, "filter", "f4", "60s", replicate)
        original = generate_filter_f4_cases(config.base, seed, CHANNELS, config.f4)
        background = np.fft.irfft(
            np.fft.rfft(original["s"], axis=-1) * band, n=n, axis=-1
        )
        rms = np.sqrt(np.mean(background**2, axis=-1))
        clean = original["s"] * (RMS_UV * 1e-6 / rms[:, None])
        x = clean + (original["x"] - original["s"])
        input_key = f"{seed:016x}"
        row = {
            "stage": "f4",
            "case_id": case_id,
            "duration": DURATION_S,
            "replicate": replicate,
            "scenario": "",
            "scope": "",
            "channels": CHANNELS,
            "input_key": input_key,
            "input_file": f"inputs/{case_id}.mat",
        }
        export_gt_bundle(
            inputs,
            case_id,
            metadata={
                **row,
                "seed": seed,
                "sfreq": sfreq,
                "clean_rms_uv": RMS_UV,
                "calibration_band_hz": [1, 100],
            },
            raw=raw_for(x, sfreq),
            arrays={"x": x, "s": clean},
            extra_mat_fields={"input_key": input_key},
            fif_format="double",
        )
        rows.append(row)
    pd.DataFrame(rows).to_csv(manifest / "external_inputs.csv", index=False)
    print(f"Prepared {len(rows)} matched {CHANNELS}-channel inputs of {DURATION_S} s.", flush=True)


def score_case(case, *, config, stage):
    from paper.pd.validation.filter_equivalence import score_f4

    case_root = stage / "checks" / case["case_id"]
    (case_root / "manifest").mkdir(parents=True)
    for folder in ("inputs", "external"):
        (case_root / folder).symlink_to(stage / folder, target_is_directory=True)
    pd.DataFrame([case]).to_csv(case_root / "manifest/external_inputs.csv", index=False)
    table = score_f4(replace(config, root=case_root))["F4 equivalence"]
    return table[table.check.isin(WAVEFORM_CHECKS)].assign(
        case_id=case["case_id"],
        replicate=case["replicate"],
        duration_s=case["duration"],
        clean_rms_uv=RMS_UV,
        input_key=case["input_key"],
    )


def score_outputs(archive: Path, stage: Path):
    from paper.pd.validation.filter_io import input_manifest

    config = load_reference_config(archive)
    cases = input_manifest(replace(config, root=stage))
    worker = partial(score_case, config=config, stage=stage)
    tables = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, table in enumerate(pool.map(worker, cases), 1):
            tables.append(table)
            if i % 5 == 0:
                print(f"Scored {i}/{len(cases)} F4 waveform cases.", flush=True)
    output = stage / "render"
    output.mkdir(exist_ok=True)
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(output / "implementation_error_checks.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "score"))
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    stage = args.stage.resolve()
    if args.command == "prepare":
        prepare_inputs(args.archive, stage)
    else:
        score_outputs(args.archive, stage)


if __name__ == "__main__":
    main()
