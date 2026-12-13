"""Compare trusted completed pipeline runs for Table S12, one table at a time."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from lfptensorpipe.app.alignment.paths import alignment_trial_raw_table_path
from lfptensorpipe.app.cli_compare import (
    _decision_set,
    _feature_values,
    _numerical_generations,
    _numerical_settings,
    _open_run,
    _same_definition,
    _text,
)
from lfptensorpipe.app.features.phase_time import (
    aligned_phase_support,
    convert_phase_rows,
    effective_phase_windows,
    same_phase_windows,
    trial_seconds_duration,
)
from lfptensorpipe.io.pkl_io import load_pkl


def _check_coverage_fast(
    left: dict[str, Any],
    right: dict[str, Any],
    left_resolver: Any,
    right_resolver: Any,
) -> tuple[bool, bool]:
    """Compare the aligned grids and finite masks before phase reduction."""
    metrics = (
        left["effective"]["features"]["axes_by_metric"].keys()
        | right["effective"]["features"]["axes_by_metric"].keys()
    )
    same = True
    same_axes = True
    for metric in sorted(metrics):
        sides = []
        for run, resolver in ((left, left_resolver), (right, right_resolver)):
            cfg = run["effective"]["features"]
            axes = cfg["axes_by_metric"].get(metric)
            raw_path = alignment_trial_raw_table_path(
                resolver, trial_slug=run["trial"], metric_key=metric
            )
            if axes is None or not raw_path.is_file():
                sides.append((None, None, None))
                continue
            frame = load_pkl(raw_path)
            method = run["effective"]["alignment"]["method"]
            support = aligned_phase_support(frame, method)
            unit = "s" if support is not None else "percent"
            duration = support[1] - support[0] if support else 100.0
            collapse = cfg["execution"]["collapse"]
            phases = effective_phase_windows(
                axes, metric, collapse["time_interval_mode"], support
            )
            rows = convert_phase_rows(
                phases["times"], phases["time_unit"], unit, duration
            )
            resolved_axes = {"bands": axes["bands"], "times": rows, "time_unit": unit}
            sides.append((frame, resolved_axes, (support, duration)))

        (lf, la, ls), (rf, ra, rs) = sides
        same_axes &= bool(
            la
            and ra
            and la["bands"] == ra["bands"]
            and same_phase_windows(la, ra, None)
        )
        if lf is None or rf is None:
            same = False
            continue
        if len(lf) != len(rf) or ls != rs:
            same = False
            continue
        if lf.empty:
            continue
        l_map, r_map = (
            {
                (row.SourceEpoch, _text(row.Channel)): row.Value
                for row in frame.itertuples()
            }
            for frame in (lf, rf)
        )
        if l_map.keys() != r_map.keys() or len(l_map) != len(lf):
            same = False
            continue
        for key, lv in l_map.items():
            rv = r_map[key]
            if not (
                isinstance(lv, pd.DataFrame)
                and isinstance(rv, pd.DataFrame)
                and lv.index.equals(rv.index)
                and lv.columns.equals(rv.columns)
                and np.array_equal(
                    np.isfinite(lv.to_numpy(dtype=float)),
                    np.isfinite(rv.to_numpy(dtype=float)),
                )
            ):
                same = False
                break
    return same, same_axes


def _cell_count(value):
    return int(value.size) if isinstance(value, (pd.Series, pd.DataFrame)) else 1


def _align_pair_arrays(left, right):
    """Align labels before flattening a spectrum, trace or time-frequency grid."""
    tabular = (pd.Series, pd.DataFrame)
    if not isinstance(left, tabular) and not isinstance(right, tabular):
        return np.array([left], float), np.array([right], float), 0
    if type(left) is not type(right):
        return np.empty(0), np.empty(0), _cell_count(left) + _cell_count(right)

    x, y = left.to_numpy(dtype=float), right.to_numpy(dtype=float)
    for axis, (a, b) in enumerate(zip(left.axes, right.axes, strict=True)):
        if a.equals(b) and a.is_unique:
            continue
        a, b = a.map(_text), b.map(_text)
        if not a.is_unique or not b.is_unique:
            raise ValueError("Ambiguous feature coordinates.")
        common = a.intersection(b, sort=False)
        x = np.take(x, a.get_indexer(common), axis=axis)
        y = np.take(y, b.get_indexer(common), axis=axis)
    return x.ravel(), y.ravel(), int(left.size + right.size - 2 * x.size)


def compare_runs_fast(
    reference: Path,
    candidate: Path,
    *,
    mode: str = "repeat",
    atol: float = 0.0,
    rtol: float = 0.0,
    cross_os: bool = False,
) -> dict[str, Any]:
    """Return the per-output difference statistics used to aggregate Table S12."""
    t0 = time.monotonic()
    reference = reference.expanduser().resolve()
    candidate = candidate.expanduser().resolve()
    if reference == candidate:
        raise ValueError("Select two independently published runs.")
    if not all(math.isfinite(v) and v >= 0 for v in (atol, rtol)):
        raise ValueError("Comparison tolerances must be finite and nonnegative.")

    left, lr, lp = _open_run(reference)
    right, rr, rp = _open_run(candidate)

    input_keys = (
        ("subject", "record", "raw_generation", "localization")
        if cross_os
        else ("project", "subject", "record", "raw_generation", "localization")
    )
    same_input = all(left["input"].get(k) == right["input"].get(k) for k in input_keys)
    if not same_input or left["trial"] != right["trial"]:
        raise ValueError(
            "Paired comparison requires the same accepted Raw, localization, and trial."
        )

    durations = [
        trial_seconds_duration(resolver, run["trial"])
        for resolver, run in ((lr, left), (rr, right))
    ]

    left_map = {(m, p.stem): p for m, p in lp}
    right_map = {(m, p.stem): p for m, p in rp}
    all_tables = sorted(left_map.keys() | right_map.keys())

    n_paired = n_valid = n_unmatched = n_changed_missing = n_outside = 0
    overall_max_abs = overall_max_rel = 0.0
    outside_by_tol = dict.fromkeys(("0", "1e-12", "1e-9", "1e-6"), 0)
    diffs_by_output: list[dict[str, Any]] = []

    for metric, stem in all_tables:
        reducer, kind = stem.rsplit("-", 1)
        l_path = left_map.get((metric, stem))
        r_path = right_map.get((metric, stem))
        l_rows, l_defs = _feature_values(
            left, [(metric, l_path)] if l_path else [], durations[0]
        )
        r_rows, r_defs = _feature_values(
            right, [(metric, r_path)] if r_path else [], durations[1]
        )
        matching = {
            key
            for key in l_defs.keys() & r_defs.keys()
            if _same_definition(l_defs[key], r_defs[key])
        }

        per_unit_deltas: dict[str, list[np.ndarray]] = defaultdict(list)
        per_unit_rel_max: dict[str, float] = defaultdict(float)
        per_unit_paired: dict[str, int] = defaultdict(int)
        per_unit_miss: dict[str, int] = defaultdict(int)
        per_unit_outside: dict[str, int] = defaultdict(int)

        for rkey in sorted(l_rows.keys() | r_rows.keys()):
            lav = l_rows.get(rkey, [])
            rav = r_rows.get(rkey, [])
            if len(lav) != 1 or len(rav) != 1:
                n_unmatched += sum(_cell_count(row[0]) for row in lav + rav)
                continue
            l_val, l_key, l_unit, _ = lav[0]
            r_val, r_key, _, _ = rav[0]
            if l_key != r_key or l_key not in matching:
                n_unmatched += _cell_count(l_val)
                continue

            x, y, row_unmatched = _align_pair_arrays(l_val, r_val)
            n_unmatched += row_unmatched
            if x.size == 0:
                continue

            both_fin = np.isfinite(x) & np.isfinite(y)
            same_miss = both_fin | (np.isnan(x) & np.isnan(y))
            miss_diff = int(np.count_nonzero(~same_miss))

            n_paired += int(x.size)
            n_changed_missing += miss_diff
            per_unit_paired[l_unit] += int(x.size)
            per_unit_miss[l_unit] += miss_diff

            n_bf = int(np.count_nonzero(both_fin))
            if n_bf > 0:
                xv = x[both_fin]
                yv = y[both_fin]
                delta = yv - xv
                abs_d = np.abs(delta)
                abs_x = np.abs(xv)
                within = abs_d <= (atol + rtol * abs_x)
                row_out = int(np.count_nonzero(~within))
                n_valid += n_bf
                n_outside += row_out
                per_unit_outside[l_unit] += row_out

                for key in outside_by_tol:
                    tolerance = float(key)
                    outside_by_tol[key] += int(
                        np.count_nonzero(abs_d > tolerance + tolerance * abs_x)
                    )
                overall_max_abs = max(overall_max_abs, float(abs_d.max()))
                nz = abs_x > 0
                if nz.any():
                    relative = float(np.max(abs_d[nz] / abs_x[nz]))
                    overall_max_rel = max(overall_max_rel, relative)
                    per_unit_rel_max[l_unit] = max(per_unit_rel_max[l_unit], relative)
                per_unit_deltas[l_unit].append(delta)

        for unit in sorted(per_unit_paired.keys()):
            if per_unit_deltas[unit]:
                all_d = np.concatenate(per_unit_deltas[unit])
                all_a = np.abs(all_d)
                fin_n = int(all_d.size)
                med_d = float(np.median(all_d))
                med_abs = float(np.median(all_a))
                p99_abs = float(np.percentile(all_a, 99.0))
                max_abs = float(np.max(all_a))
                max_rel = float(per_unit_rel_max[unit])
            else:
                fin_n = 0
                med_d = med_abs = p99_abs = max_abs = max_rel = None
            diffs_by_output.append(
                {
                    "metric": metric,
                    "output": kind,
                    "reducer": reducer,
                    "unit": unit,
                    "paired_values": per_unit_paired[unit],
                    "finite_pairs": fin_n,
                    "missingness_differences": per_unit_miss[unit],
                    "outside_tolerance": per_unit_outside[unit],
                    "median_difference": med_d,
                    "median_absolute_difference": med_abs,
                    "p99_absolute_difference": p99_abs,
                    "max_absolute_difference": max_abs,
                    "max_relative_difference": max_rel,
                }
            )

    same_coverage, same_axes = _check_coverage_fast(left, right, lr, rr)
    da, db = _decision_set(left), _decision_set(right)
    left_settings, right_settings = (_numerical_settings(run) for run in (left, right))
    execution = [s["features"]["execution"] for s in (left_settings, right_settings)]
    collapse = [
        {k: v for k, v in e["collapse"].items() if k != "time_interval_mode"}
        for e in execution
    ]
    same_settings = (
        all(
            left_settings[k] == right_settings[k]
            for k in ("preprocess", "tensor", "alignment")
        )
        and execution[0]["metrics"] == execution[1]["metrics"]
        and collapse[0] == collapse[1]
        and durations[0] == durations[1]
        and same_axes
    )
    left_ids, right_ids = _numerical_generations(left), _numerical_generations(right)
    independent = all(
        left_ids[s] and right_ids[s] and left_ids[s] != right_ids[s]
        for s in left_ids.keys() & right_ids.keys()
    )

    repeat_pass = bool(
        n_valid
        and not n_unmatched
        and not n_changed_missing
        and not n_outside
        and same_settings
        and da == db
        and same_coverage
        and independent
    )

    return {
        "mode": mode,
        "cross_os": cross_os,
        "subject": left["subject"],
        "record": left["record"],
        "trial": left["trial"],
        "reference": str(reference),
        "candidate": str(candidate),
        "software": {"reference": left["software"], "candidate": right["software"]},
        "paired_values": n_paired,
        "paired_finite": n_valid,
        "unmatched_keys": n_unmatched,
        "missingness_differences": n_changed_missing,
        "outside_tolerance": n_outside,
        "outside_by_tolerance": outside_by_tol,
        "max_absolute_difference": overall_max_abs,
        "max_relative_difference": overall_max_rel,
        "atol": atol,
        "rtol": rtol,
        "same_effective_settings": same_settings,
        "same_decisions": da == db,
        "same_valid_coverage": same_coverage,
        "independent_generations": independent,
        "repeat_pass": repeat_pass if mode == "repeat" else None,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "differences_by_output": diffs_by_output,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fast vectorized cell-by-cell reproducibility comparator."
    )
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--mode", choices=("repeat", "variant"), default="repeat")
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument(
        "--cross-os",
        action="store_true",
        help="Allow different project paths for the same input across operating systems.",
    )
    args = parser.parse_args()

    output = args.output_json.expanduser().resolve()
    if any(
        output.is_relative_to(path.expanduser().resolve())
        for path in (args.reference, args.candidate)
    ):
        parser.error("Choose a report path outside the input runs.")

    summary = compare_runs_fast(
        args.reference,
        args.candidate,
        mode=args.mode,
        atol=args.atol,
        rtol=args.rtol,
        cross_os=args.cross_os,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    compact = {
        k: v
        for k, v in summary.items()
        if k
        not in {
            "differences_by_output",
            "reference",
            "candidate",
            "software",
            "subject",
            "record",
            "trial",
        }
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
