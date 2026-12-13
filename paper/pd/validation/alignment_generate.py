"""Construct the independent inputs and references for Figure S19 and Tables S6–S10."""

from __future__ import annotations

import argparse
import csv
import json
from bisect import bisect_right
from fractions import Fraction
from pathlib import Path

import numpy as np

RAW_RATE = 500
DECIMATION = 12
STEP = DECIMATION / RAW_RATE
RATE = RAW_RATE / DECIMATION
LENGTH = 120 * RAW_RATE
SAMPLES = np.arange(0, LENGTH, DECIMATION)
DROP_BAD = {"drop_bad": True, "drop_fields": ["bad"]}
# Raw sample bounds around the 0.600 and 2.000 s duration limits.
DURATIONS = {
    "min_below": (4080, 4368),
    "min_equal": (120, 420),
    "min_above": (7680, 7992),
    "max_below": (11280, 12276),
    "max_equal": (15000, 16000),
    "max_above": (18480, 19488),
}


def _write(root, group, values, rows, manifest, validation, outputs):
    """Use the study replay's five file names and only its input fields."""
    folder = root / group / "data"
    folder.mkdir(parents=True)
    manifest["decimation"] = DECIMATION
    extra = {}
    if group == "cue_response":
        manifest.update(raw_rate_hz=RAW_RATE, raw_n_samples=LENGTH)
        extra["raw_rate_hz"] = float(RAW_RATE)
        header = ("start_raw_sample", "end_raw_sample", "label")
    else:
        count_key = (
            "source_sample_count"
            if group == "line_up_key_events"
            else "raw_sample_count"
        )
        manifest.update(source_rate_hz=float(RAW_RATE), **{count_key: LENGTH})
        header = ("start_sample", "duration_samples", "description")
    with (folder / "annotations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(sorted(rows))
    for filename, data in (
        ("fixture_manifest.json", manifest),
        ("validation.json", validation),
    ):
        (folder / filename).write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )
    np.savez_compressed(
        folder / "input_tensor.npz",
        tensor=values[None, None, None, :],
        raw_sample_indices=SAMPLES,
        time_s=SAMPLES / RAW_RATE,
        freq_hz=[2.0],
        channel=["Synthetic"],
        requested_hop_s=0.025,
        effective_hop_s=STEP,
        time_resolution_s=0.3,
        **extra,
    )
    np.savez_compressed(folder / "alignment_outputs.npz", **outputs)


def _line_up(root):
    """Place five anchors on the raw clock, including a shared heel strike."""
    phases = (0, 18, 50, 68, 100)
    heights = (1, 4, 2, 5, 1)
    labels = ("left_heel_strike", "A1", "A2", "A3", "left_heel_strike")
    ordinary = (0, 108, 300, 408, 600)
    # A0 sample -> offsets of all anchors. The two final cycles share one A4/A0 marker.
    cases = {
        120: (0, 48, 144, 204, 300),
        4080: (0, 48, 144, 192, 288),
        7680: (0, 60, 156, 216, 312),
        11280: (0, 180, 504, 672, 996),
        15000: (0, 180, 504, 684, 1000),
        18480: (0, 180, 504, 684, 1008),
        22080: (0, 168, 564, 648, 960),
        25680: (0, 168, 576, 648, 960),
        29280: (0, 168, 588, 648, 960),
        32880: (0, 168, 372, 648, 960),
        36480: ordinary,
        40080: ordinary,
        43680: ordinary,
        47280: ordinary,
        50880: ordinary,
        54480: (0, 108, 192, 276, 432),
        54912: (0, 108, 504, 660, 888),
    }
    rows = {
        (36468, 12, "BAD_control"),
        (37080, 12, "BAD_control"),
        (40068, 24, "BAD_control"),
        (44268, 24, "BAD_control"),
    }
    values = np.full(SAMPLES.size, 10.0)
    for start, offsets in cases.items():
        anchors = start + np.asarray(offsets)
        first = start // DECIMATION
        last = np.searchsorted(SAMPLES, anchors[-1])
        values[first : last + 1] = np.interp(
            SAMPLES[first : last + 1], anchors, heights
        )
        # Extend the last slope through the off-grid 2.000 s endpoint.
        if SAMPLES[last] > anchors[-1]:
            slope = (heights[-1] - heights[-2]) / (anchors[-1] - anchors[-2])
            values[last] += slope * (SAMPLES[last] - anchors[-1])
        rows.update(
            (int(pos), 0, label) for pos, label in zip(anchors, labels, strict=True)
        )
    rows.remove((47280 + 300, 0, "A2"))
    rows.remove((50880 + 300, 0, "A2"))
    rows.update([(50880 + 288, 0, "A2"), (50880 + 312, 0, "A2")])

    params = {
        **DROP_BAD,
        "anchors_percent": dict(zip(map(float, phases), labels, strict=True)),
        "epoch_duration_range": (0.6, 2.0),
        "linear_warp": True,
        "percent_tolerance": 10.0,
        "sample_rate": 1.01,
    }
    baseline = [120, 7680, 11280, 15000, 22080, 25680, 36480, 54480, 54912]

    def check(name, starts, **changes):
        return {
            "name": name,
            "effective_method_parameters": params | changes,
            "accepted_pairs_samples": [(s, s + cases[s][-1]) for s in sorted(starts)],
            "shape": (len(starts), 1, 1, 101),
        }

    keep = set(baseline)
    validation = {
        "baseline": check("Aligned timing", baseline),
        "original_timing": check("Original timing", baseline, linear_warp=False),
        "parameter_checks": [
            check("duration_minimum", keep - {120}, epoch_duration_range=(0.601, 2.0)),
            check(
                "duration_maximum", keep - {15000}, epoch_duration_range=(0.6, 1.999)
            ),
            check("anchor_tolerance", keep - {25680}, percent_tolerance=9.99),
            check("bad_exclusion", keep | {40080, 43680}, drop_bad=False),
        ],
    }
    phase = np.arange(101, dtype=float)
    original = [
        np.interp(phase * cases[s][-1] / 100, cases[s], heights) for s in baseline
    ]
    outputs = {
        "phase_percent": phase,
        "aligned_timing_truth": np.interp(phase, phases, heights),
        "original_timing_truth": np.array(original)[:, None, None, :],
    }
    _write(root, "line_up_key_events", values, rows, {}, validation, outputs)


def _sample(values, point):
    """At an exact column, an adjacent NaN has zero weight."""
    left, rem = divmod(point.numerator, point.denominator)
    if not rem or left == len(values) - 1:
        return values[left]
    weight = rem / point.denominator
    return (1 - weight) * values[left] + weight * values[left + 1]


def _piecewise(pieces, count):
    """Interpolate at rational column positions without crossing a join."""
    ends = np.cumsum([len(p) for p in pieces]).tolist()
    reference = np.empty(count)
    for j in range(count):
        # Treat the join as the first sample of the next piece.
        pos = Fraction(j * ends[-1], count)
        segment = bisect_right(ends, pos)
        offset = ends[segment - 1] if segment else 0
        reference[j] = _sample(pieces[segment], pos - offset)
    return reference


def _duration_runs(extra):
    """Expected selections are independent of the production eligibility checks."""
    kept = {"min_equal", "min_above", "max_below", "max_equal", extra}
    return {
        "baseline": ({}, kept),
        "duration_minimum": ({"duration_range": (0.601, 2.0)}, kept - {"min_equal"}),
        "duration_maximum": ({"duration_range": (0.6, 1.999)}, kept - {"max_equal"}),
        "bad_exclusion_disabled": (
            {"drop_bad": False},
            kept | {"bad_left", "bad_right"},
        ),
    }


def _trial_rows(bounds, bad):
    rows = [(a, n, "BAD_control") for a, n in bad]
    for key, (a, b) in bounds.items():
        label = "point" if key.startswith("point_") else "event"
        rows.append((a, b - a, "other" if key == "other" else label))
    return rows


def _stack(root):
    bounds = DURATIONS | {
        "bad_touch": (25200, 25680),
        "bad_left": (28200, 28680),
        "bad_right": (31200, 31680),
        "point": (34200, 34200),
        "other": (37200, 37680),
    }
    bad = [(25188, 12), (25680, 12), (28188, 24), (31668, 24)]
    values = np.full(SAMPLES.size, 10.0)
    for a, b in bounds.values():
        lo, hi = round(a / DECIMATION), round(b / DECIMATION)
        values[lo:hi] = np.linspace(1.0, 5.0, hi - lo)

    params = {
        **DROP_BAD,
        "annotations": ["event"],
        "duration_range": (0.6, 2.0),
        "sample_rate": 1.01,
    }
    runs = _duration_runs("bad_touch")
    kept = runs["baseline"][1]
    runs["zero_duration"] = ({"duration_range": (None, 2.0)}, kept | {"min_below"})
    runs["additional_label"] = ({"annotations": ["event", "other"]}, kept | {"other"})
    runs["fixed_window"] = (
        {"duration_range": (0.6, 0.6), "sample_rate": 0.25},
        {"min_equal"},
    )
    settings, validation, outputs = {}, {}, {}
    for name, (changes, selected) in runs.items():
        settings[name] = params | changes
        pairs = sorted(bounds[key] for key in selected)
        validation[name] = {"pairs_raw_samples": pairs}
        phase = np.linspace(0.0, 100.0, 25 if name == "fixed_window" else 101)
        ramp = 1.0 + 4.0 * phase / 100.0
        if name == "fixed_window":
            ramp = np.linspace(1.0, 5.0, 25)
        outputs[name + "_percent"] = phase
        outputs[name + "_truth"] = np.broadcast_to(ramp, (len(pairs), 1, 1, phase.size))
    _write(
        root,
        "stack_trials",
        values,
        _trial_rows(bounds, bad),
        {"run_parameters": settings},
        validation,
        outputs,
    )


def _clip(root):
    bounds = DURATIONS | {
        "bad_left": (25200, 25680),
        "bad_right": (28200, 28680),
        "bad_middle": (31200, 31680),
        "point_start": (60, 60),
        "point_middle": (34200, 34200),
        "point_end": (59976, 59976),
    }
    bad = [(25068, 24), (28764, 24), (31380, 12)]
    values = np.arange(SAMPLES.size) / 8192.0
    widths = {"pad_left": 10, "anno_left": 5, "anno_right": 4, "pad_right": 8}
    params = {
        **DROP_BAD,
        "annotations": ["event"],
        "duration_range": (0.6, 2.0),
        "sample_rate": RATE,
        **{k: v * STEP for k, v in widths.items()},
    }
    runs = _duration_runs("bad_middle")
    kept = runs["baseline"][1]
    runs["sample_rate_20_hz"] = ({"sample_rate": 20.0}, kept)
    runs["point_windows"] = (
        {
            "annotations": ["point"],
            "duration_range": (None, None),
            "anno_right": 0.0,
            "pad_right": 0.0,
        },
        {"point_start", "point_middle", "point_end"},
    )
    for field, width in widths.items():
        runs[field + "_plus_one_column"] = ({field: (width + 1) * STEP}, kept)

    settings, validation, outputs = {}, {}, {}
    for name, (changes, selected) in runs.items():
        settings[name] = params | changes
        pairs = sorted(bounds[key] for key in selected)
        validation[name] = {"pairs_raw_samples": pairs}
        pre, post, left, right = (round(settings[name][key] / STEP) for key in widths)
        total = pre + post + left + right
        count = 13 if name == "sample_rate_20_hz" else total
        truth = []
        for a, b in pairs:
            start, stop = round(a / DECIMATION), round(b / DECIMATION)
            pieces = []
            for lo, hi in ((start - pre, start + post), (stop - left, stop + right)):
                if hi > lo:
                    indices = np.arange(lo, hi)
                    part = np.full(indices.size, np.nan)
                    inside = (indices >= 0) & (indices < values.size)
                    part[inside] = values[indices[inside]]
                    pieces.append(part)
            truth.append(_piecewise(pieces, count))
        outputs[name + "_time_s"] = np.arange(count) * (total * STEP / count)
        outputs[name + "_truth"] = np.asarray(truth)[:, None, None, :]
    _write(
        root,
        "clip_around_event",
        values,
        _trial_rows(bounds, bad),
        {"run_parameters": settings},
        validation,
        outputs,
    )


def _stitch(root):
    """The first three intervals merge. The later interval has one missing sample."""
    intervals = [
        (3600, 3620),
        (3615, 3626),
        (3626, 3630),
        (3680, 3700),
        (3740, 3760),
        (3820, 3820),
    ]
    rows = [(a * DECIMATION, (b - a) * DECIMATION, "stitch") for a, b in intervals]
    rows.extend(
        [(43560, 12, "BAD_control"), (44940, 12, "BAD_control"), (43560, 600, "rest")]
    )
    values = np.full(SAMPLES.size, 10.0)
    values[3600:3630], values[3680:3700], values[3740:3760] = 2.0, 8.0, 5.0
    values[3695] = np.nan
    kept = [(3600, 3630), (3680, 3700)]
    params = {**DROP_BAD, "annotations": ["stitch"], "sample_rate": RATE}
    settings, validation, outputs = {}, {}, {}
    for name, changes, pairs, n in (
        ("native_copy", {}, kept, 50),
        ("baseline", {}, kept, 50),
        ("sample_rate_20_hz", {"sample_rate": 20.0}, kept, 24),
        ("bad_exclusion_disabled", {"drop_bad": False}, kept + [(3740, 3760)], 70),
    ):
        settings[name] = params | changes
        validation[name] = {
            "merged_segments_raw_samples": [
                (a * DECIMATION, b * DECIMATION) for a, b in pairs
            ]
        }
        pieces = [values[a:b] for a, b in pairs]
        outputs[name + "_truth"] = _piecewise(pieces, n)[None, None, None, :]
        outputs[name + "_time_s"] = np.arange(n) * (sum(map(len, pieces)) * STEP / n)
    _write(
        root,
        "stitch_trials",
        values,
        rows,
        {"run_parameters": settings},
        validation,
        outputs,
    )


def _cue_reference(values, cue, response, lengths, n):
    """Map cue and response using exact fractions of a source column."""
    pre, target, post = lengths
    result = np.full(n, np.nan)
    for j in range(n):
        aligned = Fraction(j * (pre + target + post), n)
        if aligned < pre:
            point = cue - pre + aligned
        elif aligned < pre + target:
            point = cue + (aligned - pre) * Fraction(response - cue, target)
        else:
            point = response + aligned - pre - target
        if 0 <= point <= len(values) - 1:
            result[j] = _sample(values, point)
    return result


def _cue_response(root):
    # Cue and response positions in 24 ms columns, in the prescribed pair order.
    cases = {
        "short": (250, 262),
        "long_upper_edge": (750, 780),
        "bad_touch_exact_rt": (1250, 1270),
        "bad_pre_exact_rt": (1750, 1770),
        "bad_post_exact_rt": (2250, 2270),
        "record_start": (5, 25),
        "record_end": (4975, 4995),
        "native_nan": (2750, 2770),
        "rt_below": (3200, 3209),
        "rt_lower_edge": (84, 94),
        "rt_above_lower": (3600, 3611),
        "rt_below_upper": (3900, 3929),
        "rt_above": (4200, 4231),
    }
    rows = [
        (758, 758, "unused_response"),
        (1239, 1240, "BAD_touch_left"),
        (1282, 1283, "BAD_touch_right"),
        (1739, 1741, "BAD_overlap_pre"),
        (2281, 2283, "BAD_overlap_post"),
        (3000, 3000, "cue_dup"),
        (3001, 3001, "cue_dup"),
        (3020, 3020, "response_dup"),
    ]
    values = np.full(SAMPLES.size, 10.0)
    pairs = []
    for i, (key, (cue, response)) in enumerate(cases.items()):
        labels = {"cue_label": f"cue_{i:02d}", "response_label": f"response_{i:02d}"}
        pairs.append({"name": key, "pair_labels": labels})
        rows.extend(
            [
                (cue, cue, labels["cue_label"]),
                (response, response, labels["response_label"]),
            ]
        )
        first, last = cue - 10, response + 12
        cols = np.arange(max(first, 0), min(last + 1, values.size))
        values[cols] = np.interp(cols, (first, cue, response, last), (1, 4, 2, 5))
    values[2775] = np.nan
    annotations = [(a * DECIMATION, b * DECIMATION, label) for a, b, label in rows]

    base = list(cases)[:8]
    clean = base[:2]
    rt = [
        "rt_below",
        "rt_lower_edge",
        "rt_above_lower",
        "rt_below_upper",
        "long_upper_edge",
        "rt_above",
    ]
    inside = rt[1:-1]
    bad = ["bad_pre_exact_rt", "bad_post_exact_rt"]
    zero = ["rt_above_lower", "bad_touch_exact_rt", "rt_below_upper"]
    defaults = {
        "pre_cue_s": 0.240,
        "response_target_s": 0.480,
        "post_response_s": 0.288,
    }
    tolerance = {"response_tolerance_s": 0.240}
    runs = []
    rates = {}
    outputs = {}
    for name, selected, changes, drop, keep in (
        ("baseline", base, {}, True, [key for key in base if key not in bad]),
        ("baseline_bad_disabled", base, {}, False, base),
        ("rt_unset", rt, {}, True, rt),
        ("rt_null", rt, {"response_tolerance_s": None}, True, rt),
        ("rt_240ms", rt, tolerance, True, inside),
        ("rt_zero", zero, {"response_tolerance_s": 0.0}, True, ["bad_touch_exact_rt"]),
        ("rt_and_bad", rt + bad, tolerance, True, inside),
        ("rt_only", rt + bad, tolerance, False, inside + bad),
        ("pre_plus_24ms", clean, {"pre_cue_s": 0.264}, True, clean),
        ("target_rt_plus_24ms", clean, {"response_target_s": 0.504}, True, clean),
        ("post_plus_24ms", clean, {"post_response_s": 0.312}, True, clean),
        ("sample_rate_double", clean, {}, True, clean),
    ):
        runs.append(
            dict(
                name=name,
                pairs=selected,
                settings=changes,
                drop_bad=drop,
                expected=keep,
            )
        )
        lengths = [round(changes.get(k, t) / STEP) for k, t in defaults.items()]
        factor = 2 if name == "sample_rate_double" else 1
        n = sum(lengths) * factor
        rates[name] = {"requested_output_rate_hz": RATE * factor}
        references = [_cue_reference(values, *cases[key], lengths, n) for key in keep]
        outputs[name + "_reference"] = np.asarray(references)[:, None, None, :]
        outputs[name + "_time_s"] = np.arange(n) * (STEP / factor)
    malformed = {
        "missing_label": (
            "cue_00",
            "unavailable_response",
            "configuration",
            "annotation is unavailable",
        ),
        "duplicate_source_label": (
            "cue_dup",
            "response_dup",
            "warper",
            "Expected one cue and one response annotation",
        ),
        "reversed_pair": (
            "response_00",
            "cue_00",
            "warper",
            "Response must follow its paired cue",
        ),
    }
    checks = {
        name: {
            "labels": {"cue_label": cue, "response_label": response},
            "stage": stage,
            "message": message,
        }
        for name, (cue, response, stage, message) in malformed.items()
    }
    manifest = dict(
        cue_cases=pairs,
        target_defaults=defaults,
        runs=runs,
        malformed_pair_checks=checks,
    )
    _write(
        root,
        "cue_response",
        values,
        annotations,
        manifest,
        {"alignment_runs": rates},
        outputs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_dir", type=Path, help="Fresh directory for the five replay fixtures."
    )
    root = parser.parse_args().output_dir
    root.mkdir(parents=True)
    _line_up(root)
    _stack(root)
    _clip(root)
    _stitch(root)
    _cue_response(root)
    print(f"Generated five alignment fixtures in {root}.")


if __name__ == "__main__":
    main()
