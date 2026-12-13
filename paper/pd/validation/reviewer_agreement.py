"""Replay the four numerical panels of Figure S30 from two authorized projects."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from lfptensorpipe.app.alignment.epoch_view import epoch_key
from lfptensorpipe.io.timeline import raw_relative_onsets
from paper.pd.validation.clinical_build_tensor_benchmark import lins_ccc


def bad_mask(path):
    with mne.io.read_raw_fif(path, preload=False, verbose=False) as raw:
        rate = raw.info["sfreq"]
        mask = np.zeros(raw.n_times, dtype=bool)
        for onset, length, label in zip(
            raw_relative_onsets(raw),
            raw.annotations.duration,
            raw.annotations.description,
            strict=True,
        ):
            if label.lower().startswith("bad"):
                mask[
                    max(0, round(onset * rate)) : min(
                        raw.n_times, round((onset + length) * rate)
                    )
                ] = True
    return mask, rate


def filter_input(filtered):
    """Resolve the input recorded by Filter inside the reviewer's project."""
    preproc = filtered.parents[1]
    receipt = filtered.with_name("lfptensorpipe_log.json")
    if receipt.is_file():
        log = json.loads(receipt.read_text())
        step = log.get("params", {}).get("source_step")
        if not step and log.get("input_path"):
            step = Path(log["input_path"].replace("\\", "/")).parent.name
        if step:
            if step not in ("raw", "signal_repair"):
                raise ValueError(f"Unknown Filter input stage {step!r} in {receipt}")
            return preproc / step / "raw.fif"

    # Older exports can omit the receipt. One existing input is unambiguous.
    inputs = [preproc / step / "raw.fif" for step in ("raw", "signal_repair")]
    existing = [p for p in inputs if p.is_file()]
    if len(existing) != 1:
        raise ValueError(f"Cannot identify a single inherited Filter input for {filtered}")
    return existing[0]


def decision_map(path):
    if not path.exists():
        return {}
    log = json.loads(path.read_text())
    rows = log["params"].get("epoch_review", {}).get("decisions", [])
    decisions = {}
    for row in rows:
        key = epoch_key(row)
        if key in decisions:
            raise ValueError(f"Duplicate epoch decision in {path}")
        decisions[key] = row["include"]
    return decisions


def replay(reference, candidate, *, observations=None):
    left = reference / "derivatives" / "lfptensorpipe"
    right = candidate / "derivatives" / "lfptensorpipe"
    spans = {"all": [], "excluding_inherited": []}
    epochs = {}
    if observations is not None:
        observations.update(bad_delta_s={}, stn_pairs={})
    for state in ("sit", "sit_medon", "gait", "standing"):
        if observations is not None:
            observations["bad_delta_s"][state] = []
        pattern = f"*/{state}/preproc/filter/raw.fif"
        left_records = {p.relative_to(left) for p in left.glob(pattern)}
        right_records = {p.relative_to(right) for p in right.glob(pattern)}
        if left_records != right_records:
            raise ValueError(f"The review projects have different Filter records for {state}.")
        for record in sorted(left_records):
            other, file = left / record, right / record
            a, rate = bad_mask(other)
            b, rate_b = bad_mask(file)
            if rate != rate_b or a.shape != b.shape:
                raise ValueError(
                    "The paired reviews must have the same recording clock."
                )
            inherited, rate_i = bad_mask(filter_input(other))
            candidate_inherited, candidate_rate = bad_mask(filter_input(file))
            if rate_i != rate or candidate_rate != rate or inherited.shape != a.shape:
                raise ValueError(
                    "Inherited and reviewed masks must share the recording clock."
                )
            if not np.array_equal(inherited, candidate_inherited):
                raise ValueError("The two reviews must share their inherited BAD mask.")
            for name, x, y in (
                ("all", a, b),
                ("excluding_inherited", a & ~inherited, b & ~inherited),
            ):
                spans[name].append(
                    (x.sum() / rate, y.sum() / rate, (x & y).sum() / rate)
                )
            if observations is not None:
                duration_a, duration_b, _ = spans["excluding_inherited"][-1]
                observations["bad_delta_s"][state].append(duration_b - duration_a)
            if state == "gait":
                for trial in ("cycle-l", "turn", "turn-stack"):
                    suffix = Path("alignment", trial, "lfptensorpipe_log.json")
                    da, db = (
                        decision_map(f.parents[2] / suffix) for f in (other, file)
                    )
                    keys = da.keys() | db.keys()
                    out = epochs.setdefault(trial, [0, 0])
                    out[0] += sum(da.get(k, False) == db.get(k, False) for k in keys)
                    out[1] += len(keys)

    if not spans["all"]:
        raise ValueError("No paired Filter records were found for the four study states.")
    masks = {}
    for name, rows in spans.items():
        a, b, both = np.asarray(rows).T
        total = a + b
        dice = np.divide(2 * both, total, out=np.ones_like(total), where=total > 0)
        total_duration = total.sum()
        masks[name] = dict(
            records=len(rows),
            pooled_dice=float(2 * both.sum() / total_duration) if total_duration else 1.0,
            median_dice=float(np.median(dice)),
            median_delta_seconds=float(np.median(b - a)),
            equal_duration=int(np.sum(a == b)),
        )

    paired_models = pd.read_csv(
        candidate / "summary/reviewer_a_vs_b/contrast_fidelity_rlmer.csv"
    )
    contrasts, features = [], []
    for state, band in (("med", "Beta_low"), ("motor", "Beta_high")):
        endpoints = [("periodic", "mean"), ("burst", "occupancy")]
        if state == "motor":
            endpoints.extend([("burst", "rate"), ("burst", "duration")])
        for metric, reducer in endpoints:
            folders = [
                p / "summary" / "table" / state / metric for p in (reference, candidate)
            ]
            stem = f"{reducer}-scalar_summary_trans"
            match = (
                (paired_models.Section == state)
                & (paired_models.Metric == metric)
                & (paired_models.Table == stem + ".xlsx")
                & (paired_models.Band == band)
                & (paired_models.Region == "STN")
            )
            (row,) = paired_models[match].to_dict("records")
            contrast = dict(
                state=state, metric=metric, reducer=reducer, contrast=row["contrast"]
            )
            for suffix in ("A", "B"):
                se = row["SE_" + suffix]
                contrast[suffix] = dict(
                    z=row["z.ratio_" + suffix],
                    ci_low=row["lower.CL_" + suffix] / se,
                    ci_high=row["upper.CL_" + suffix] / se,
                    p_tukey=row["p_tukey_" + suffix],
                )
            contrasts.append(contrast)
            if reducer not in ("mean", "occupancy"):
                continue
            frames = []
            for folder in folders:
                df = pd.read_excel(folder / (stem + ".xlsx"))
                frames.append(df.loc[(df.Region == "STN") & (df.Band == band)])
            pair = frames[0].merge(
                frames[1],
                on=["Subject", "Channel", "Phase", "Band", "Region", "Lat"],
                suffixes=("_a", "_b"),
                validate="one_to_one",
            )
            x, y = pair.Value_a.to_numpy(), pair.Value_b.to_numpy()
            valid = np.isfinite(x) & np.isfinite(y)
            x, y = x[valid], y[valid]
            if observations is not None:
                observations["stn_pairs"][f"{state}_{reducer}"] = {
                    "phase": pair.loc[valid, "Phase"].tolist(),
                    "A": x.tolist(),
                    "B": y.tolist(),
                }
            features.append(
                dict(
                    state=state,
                    metric=metric,
                    reducer=reducer,
                    pairs=int(x.size),
                    r=float(np.corrcoef(x, y)[0, 1]),
                    ccc=lins_ccc(x, y),
                    mae=float(np.mean(np.abs(x - y))),
                )
            )
    return dict(
        bad_masks=masks,
        epoch_agree_total=epochs,
        stn_contrasts=contrasts,
        stn_features=features,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--observations", type=Path, help="Write private plotting values for Figure S30A and D."
    )
    args = parser.parse_args()
    observations = {} if args.observations else None
    result = replay(args.reference, args.candidate, observations=observations)
    report = json.dumps(result, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(report + "\n")
    if args.observations:
        args.observations.parent.mkdir(parents=True, exist_ok=True)
        with args.observations.open("x") as stream:
            json.dump(observations, stream, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
