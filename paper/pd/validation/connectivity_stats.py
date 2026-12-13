"""Paired seed-level scoring for the C1 Coherence figures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


TOOLS = ("LFP-TensorPipe", "FieldTrip")
STATES = ("Before", "After")
COMPARISONS = (
    "LFP-TensorPipe − truth",
    "FieldTrip − truth",
    "LFP-TensorPipe − FieldTrip",
)


def _crossings(times, normalized, level):
    left = np.flatnonzero((normalized[:-1] < level) & (normalized[1:] >= level))
    fraction = (level - normalized[left]) / (normalized[left + 1] - normalized[left])
    return times[left] + fraction * (times[left + 1] - times[left])


def _timing(times, curve, before, after, truth_delta, center, truth_width):
    if (after - before) * truth_delta <= 0:
        return {"status": "inverted_or_flat"}
    normalized = (curve - before) / (after - before)
    midpoint = _crossings(times, normalized, 0.50)
    if not midpoint.size:
        return {"status": "no_midpoint"}
    t50 = midpoint[np.argmin(np.abs(midpoint - center))]
    t10 = _crossings(times, normalized, 0.10)
    t90 = _crossings(times, normalized, 0.90)
    t10, t90 = t10[t10 <= t50], t90[t90 >= t50]
    row = {"t50_s": t50, "t50_error_s": t50 - center}
    if not t10.size or not t90.size:
        return row | {"status": "incomplete_width"}
    width = t90[0] - t10[-1]
    return row | {"status": "measured", "width_s": width, "width_error_s": width - truth_width}


def _band_agreement(bands, tools=TOOLS):
    matched = bands.pivot(
        index=["setting", "state", "region", "seed"], columns="tool", values="coherence"
    ).reset_index()
    rows = []
    for (setting, state, region), group in matched.groupby(["setting", "state", "region"]):
        x, y = (group[tool].to_numpy() for tool in tools)
        difference = x - y
        numerator = 2 * np.mean((x - x.mean()) * (y - y.mean()))
        denominator = x.var() + y.var() + difference.mean() ** 2
        half_width = 1.96 * difference.std(ddof=1)
        rows.append({
            "setting": setting, "state": state, "region": region, "n_seed": len(group),
            "mae": np.abs(difference).mean(), "bias": difference.mean(),
            "ccc": numerator / denominator if denominator > 0 else np.nan,
            "loa_low": difference.mean() - half_width, "loa_high": difference.mean() + half_width,
        })
    return pd.DataFrame(rows)


def _band_changes(bands):
    paired = bands.pivot(
        index=["tool", "setting", "region", "seed"], columns="state",
        values=["coherence", "truth"],
    )
    delta = paired["coherence"]["After"] - paired["coherence"]["Before"]
    truth_delta = paired["truth"]["After"] - paired["truth"]["Before"]
    rng = np.random.default_rng(20261130)
    rows = []
    for (tool, setting, region), values in delta.groupby(level=["tool", "setting", "region"]):
        estimate = values.to_numpy()
        reference = truth_delta.loc[(tool, setting, region)].mean()
        boot = estimate[rng.integers(0, estimate.size, size=(10000, estimate.size))]
        lower, upper = np.quantile(boot.mean(axis=1), [0.025, 0.975])
        rows.append({
            "tool": tool, "setting": setting, "region": region, "n_seed": estimate.size,
            "after_minus_before": estimate.mean(), "truth_change": reference,
            "ci_low": lower, "ci_high": upper,
            "n_expected_sign": np.count_nonzero(estimate * reference > 0),
        })
    return pd.DataFrame(rows)


def score(output: Path) -> None:
    data = output / "data"
    with np.load(data / "coherence_design.npz") as archive:
        design = dict(archive)
    with np.load(data / "coherence_lfp_tensorpipe.npz") as archive:
        lfp = dict(archive)
    fieldtrip = loadmat(data / "coherence_fieldtrip.mat", simplify_cells=True)
    estimates = (lfp["coherence"], fieldtrip["coherence"])
    frequencies = design["frequencies_hz"]
    centers = design["centers"]
    sfreq = float(design["sfreq"])
    transition = design["transition_s"]
    expected_shape = (design["methods"].size, design["record_names"].size, frequencies.size, centers.size)
    if any(est.shape != expected_shape for est in estimates):
        raise ValueError("Coherence archives disagree with the paired setting, record, frequency, or time axes.")
    support = design["support_radii"][:, :, None]
    planned = (centers - support >= 0) & (centers + support < int(design["samples"]))
    active = design["active_mask"][:, None, :]
    common = np.all(planned, axis=0)[None] & active
    planned &= active
    coverage = {}
    for tool, estimate in zip(TOOLS, estimates, strict=True):
        ratios = []
        for index, row in enumerate(estimate):
            finite = np.isfinite(row)
            if np.any((row < -1e-12) | (row > 1.0 + 1e-12)):
                raise ValueError(f"{tool} produced a Coherence value outside [0, 1].")
            valid = np.count_nonzero(finite & planned[index])
            ratios.append(valid / (expected_shape[1] * planned[index].sum()))
            common[index] &= np.all(finite, axis=0)
        coverage[tool] = ratios

    main_mask = design["main_mask"]
    available = common & main_mask[:, None, :]
    main = np.flatnonzero(np.any(available, axis=(0, 1)))
    if not main.size:
        raise ValueError("No common retained time-frequency cells were available.")
    max_support = support.max()
    centers_main = centers[main]
    states = (
        (centers_main + max_support < round(transition[0] * sfreq)),
        (centers_main - max_support >= round(transition[1] * sfreq)),
    )
    if any(not state.any() for state in states):
        raise ValueError("No common centers fit one of the two plateaus.")
    regions = {
        str(name): (frequencies >= lo) & (frequencies <= hi)
        for name, (lo, hi) in zip(design["band_names"], design["bands_hz"], strict=True)
    }
    regions.update({f"{f:g} Hz": frequencies == f for f in design["peak_centers_hz"]})
    dense = design["dense_indices"]
    dense_times = centers[dense] / sfreq
    # For the S1 raised-cosine power ramp, the 90% crossing mirrors the 10% crossing.
    fraction_10 = np.arccos(1.0 - 4.0 * np.arcsin(np.sqrt(0.1)) / np.pi) / np.pi
    truth_width = np.diff(transition)[0] * (1.0 - 2.0 * fraction_10)
    truth = design["truth"][:, main]
    plateau = design["plateau_truth"]
    seed_numbers = np.arange(1, int(design["seed_count"]) + 1)
    setting_ids = [
        f"{method}_{seconds:g}s" + (f"_p{product:g}" if method == "multitaper" else "")
        for method, seconds, product in zip(
            design["methods"], design["resolutions_s"], design["bandwidth_products"], strict=True
        )
    ]
    seed_rows, frequency_rows, band_rows, timing_rows = [], [], [], []
    surfaces, steady_spectra = [], []
    plateau_center_counts = {}
    for index, setting in enumerate(setting_ids):
        sampled = main_mask[index, main]
        native = main[sampled]
        retained = common[index][:, native]
        native_states = tuple(state[sampled] for state in states)
        plateau_center_counts[setting] = [int(state.sum()) for state in native_states]
        pair = np.stack([est[index, ::2][:, :, native] for est in estimates])
        pair = np.where(retained, pair, np.nan)
        surface = np.full((len(TOOLS), frequencies.size, main.size), np.nan)
        surface[..., sampled] = pair.mean(axis=1)
        surfaces.append(surface)
        if any(not np.all(np.any(retained[:, state], axis=1)) for state in native_states):
            raise ValueError("A plateau has missing frequency support across all common centers.")
        steady_spectra.append(np.stack([
            np.nanmean(pair[..., state], axis=(1, 3)) for state in native_states
        ]))
        native_truth = truth[:, sampled]
        errors = (pair[0] - native_truth, pair[1] - native_truth, pair[0] - pair[1])
        for comparison, residual in zip(COMPARISONS, errors, strict=True):
            full_mae = np.nanmean(np.abs(residual), axis=(1, 2))
            for seed, error in zip(seed_numbers, full_mae, strict=True):
                seed_rows.append((setting, comparison, seed, error))
            for state, columns in zip(STATES, native_states, strict=True):
                error = residual[..., columns]
                mae = np.nanmean(np.abs(error), axis=-1)
                bias = np.nanmean(error, axis=-1)
                for a, seed in enumerate(seed_numbers):
                    frequency_rows.extend(
                        (setting, comparison, seed, state, f, m, b)
                        for f, m, b in zip(frequencies, mae[a], bias[a], strict=True)
                    )
        for tool_index, (tool, estimate) in enumerate(zip(TOOLS, estimates, strict=True)):
            control = np.where(retained, estimate[index, 1::2][:, :, native], np.nan)
            for name, region in regions.items():
                state_scores = []
                for state_index, (state, columns) in enumerate(zip(STATES, native_states, strict=True)):
                    values = pair[tool_index][:, region, :][:, :, columns]
                    null = control[:, region, :][:, :, columns]
                    reference = plateau[state_index, region]
                    scores = np.nanmean(values, axis=(1, 2))
                    state_scores.append(scores)
                    mae = np.nanmean(np.abs(values - reference[:, None]), axis=(1, 2))
                    null_floor = np.nanmean(null, axis=(1, 2))
                    band_rows.extend(
                        (setting, tool, state, name, seed, value, reference.mean(), m, floor)
                        for seed, value, m, floor in zip(
                            seed_numbers, scores, mae, null_floor, strict=True
                        )
                    )
                if name in design["band_names"]:
                    dense_values = estimate[index, ::2][:, region, :][:, :, dense]
                    dense_mask = common[index][region][:, dense]
                    curve = np.nanmean(np.where(dense_mask, dense_values, np.nan), axis=1)
                    reference_change = np.mean(plateau[1, region] - plateau[0, region])
                    for seed, trace, before, after in zip(seed_numbers, curve, *state_scores, strict=True):
                        timing_rows.append(
                            {"setting": setting, "tool": tool, "region": name, "seed": seed}
                            | _timing(
                                dense_times, trace, before, after, reference_change,
                                transition.mean(), truth_width,
                            )
                        )

    seed_errors = pd.DataFrame(seed_rows, columns=["setting", "comparison", "seed", "mae"])
    frequency_errors = pd.DataFrame(
        frequency_rows, columns=["setting", "comparison", "seed", "state", "frequency_hz", "mae", "bias"]
    )
    bands = pd.DataFrame(
        band_rows, columns=["setting", "tool", "state", "region", "seed", "coherence", "truth", "mae", "null_floor"]
    )
    for name, table in (
        ("seed_mae", seed_errors), ("seed_frequency_mae", frequency_errors),
        ("seed_bands", bands), ("band_changes", _band_changes(bands)),
        ("agreement", _band_agreement(bands)), ("timing", pd.DataFrame(timing_rows)),
    ):
        table.to_csv(data / f"coherence_{name}.csv", index=False)
    np.savez_compressed(
        data / "coherence_surfaces.npz",
        truth=np.where(np.any(available[:, :, main], axis=0), truth, np.nan), plateau_truth=plateau,
        estimates=np.stack(surfaces), steady=np.stack(steady_spectra),
        frequencies_hz=frequencies, times_s=centers_main / sfreq, transition_s=transition,
        methods=design["methods"], resolutions_s=design["resolutions_s"],
        bandwidth_products=design["bandwidth_products"], setting_ids=np.asarray(setting_ids),
        kernel_reference=np.stack([lfp["kernel_reference"], fieldtrip["kernel_reference"]], axis=1),
    )
    run_summary = {
        "records": int(expected_shape[1]), "seeds": seed_numbers.size, "settings": setting_ids,
        "mne_release": str(lfp["mne_release"]), "mne_connectivity_release": str(lfp["mne_connectivity_release"]),
        "fieldtrip_commit": fieldtrip["fieldtrip_commit"], "matlab_release": fieldtrip["matlab_release"],
        "production_max_difference": float(lfp["production_max_difference"].max()),
        "time_frequency_window_s": (centers_main[[0, -1]] / sfreq).tolist(),
        "plateau_windows_s": [(centers_main[state][[0, -1]] / sfreq).tolist() for state in states],
        "plateau_center_counts": plateau_center_counts,
        "nominal_hops_s": design["hop_s"].tolist(),
        "effective_hops_s": (design["decimations"] / sfreq).tolist(),
        "coverage": coverage, "truth_10_90_width_s": float(truth_width),
    }
    (data / "coherence_run.json").write_text(json.dumps(run_summary, indent=2) + "\n")
