"""Score and plot the remaining C1 undirected metrics by metric and kernel."""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.special import hyp2f1
import yaml

from lfptensorpipe.ground_truth.connectivity import coherency_truth, coupling_schedule

from .connectivity_stats import COMPARISONS, STATES, TOOLS, _band_agreement
from .connectivity_undirected import BRAINSTORM_METRICS, FIELDTRIP_METRICS, LABELS, load_design
from .connectivity_viz import render_truth_figures


CONDITIONS = ("Coupled", "Independent")
BRAINSTORM_TOOLS = {
    "morlet": ("LFP-TensorPipe", "Brainstorm"),
    "multitaper": ("LFP-TensorPipe", "FieldTrip DPSS + Brainstorm"),
}


def _phase_comparisons(tools):
    baseline, comparator = tools
    right = f"({comparator})" if " + " in comparator else comparator
    return f"{baseline} − truth", f"{comparator} − truth", f"{baseline} − {right}"


def _analytic_truth(metric, archive, design):
    config = yaml.safe_load((archive / "coherence" / "data" / "coherence_protocol.yaml").read_text())["coherence"]
    plateau = np.asarray([config["before_coupling"], config["after_coupling"]])
    coupling = coupling_schedule(design["plot_times"], design["transition_s"], plateau)
    inputs = design["frequencies_hz"], design["component_psd"]
    delay = config["delay_samples"] / float(design["sfreq"])
    truth = coherency_truth(*inputs, coupling, delay)
    steady = coherency_truth(*inputs, plateau.T, delay).T
    if metric == "imcoh_abs":
        return np.abs(truth.imag), np.abs(steady.imag)
    return _population_phase(metric, truth), _population_phase(metric, steady)


def _population_phase(metric, coherency):
    """Nominal phase statistic for one proper complex Gaussian coefficient pair."""
    if metric in {"plv", "ciplv"}:
        # Nolte et al. (2020), supplementary equations 41–43, after Euler's transformation.
        complex_plv = (np.pi / 4) * coherency * hyp2f1(0.5, 0.5, 2, np.abs(coherency) ** 2)
        if metric == "plv":
            return np.abs(complex_plv)
        return np.abs(complex_plv.imag) / np.sqrt(1 - complex_plv.real**2)
    lagged = np.abs(coherency.imag) / np.sqrt(1 - coherency.real**2)
    if metric == "wpli":
        return 2 * lagged / (1 + lagged**2)
    return lagged


def _delta_summary(band):
    frame = band.pivot(
        index=["tool", "setting", "region", "seed"], columns="state",
        values=["coupled", "independent"],
    )
    changes = frame.xs("After", axis=1, level="state") - frame.xs(
        "Before", axis=1, level="state"
    )
    rng = np.random.default_rng(20261130)
    rows = []
    for (tool, setting, region), group in changes.groupby(level=[0, 1, 2]):
        indices = rng.integers(len(group), size=(10000, len(group)))
        values = group["coupled"].to_numpy()
        low, high = np.quantile(values[indices].mean(axis=1), [.025, .975])
        rows.append({
            "tool": tool, "setting": setting, "region": region, "seeds": len(group),
            "coupled_after_minus_before": values.mean(),
            "ci_low": low, "ci_high": high,
            "independent_after_minus_before": group["independent"].mean(),
        })
    return pd.DataFrame(rows)


def _score(metric, archive, output, design, *, use_brainstorm=False):
    data = output / metric / "data"
    frequencies = design["frequencies_hz"]
    times = design["plot_times"]
    columns = design["native_columns"]
    labels = design["setting_ids"]
    sfreq = float(design["sfreq"])
    count = int(design["seed_count"])
    tools = BRAINSTORM_TOOLS["morlet"] if use_brainstorm else TOOLS
    truth, plateau_truth = _analytic_truth(metric, archive, design)
    comparisons = _phase_comparisons(tools) if use_brainstorm else COMPARISONS
    estimates = np.full((len(labels), len(tools), 2, len(frequencies), len(times)), np.nan)
    steady = np.empty((len(labels), 2, len(tools), 2, len(frequencies)))
    radius = design["support_radii"].max()
    transition = np.rint(design["transition_s"] * sfreq).astype(int)
    regions = {
        name: (frequencies >= lo) & (frequencies <= hi)
        for name, (lo, hi) in zip(design["band_names"], design["bands_hz"], strict=True)
    }
    regions.update({f"{f:g} Hz": frequencies == f for f in design["peak_centers_hz"]})
    seed_rows, frequency_rows, band_rows = [], [], []
    time_fields, coverage = {}, {}
    for i, label in enumerate(labels):
        method = str(design["methods"][i])
        setting_tools = BRAINSTORM_TOOLS[method] if use_brainstorm else tools
        samples = design["centers"][columns[i]]
        native = samples / sfreq
        positions = np.searchsorted(times, native)
        time_fields[f"times_{label}"] = native
        np.testing.assert_array_equal(times[positions], native)
        phase = (samples + radius < transition[0], samples - radius >= transition[1])
        arrays = [np.load(data / f"lfp_tensorpipe_{label}.npy", mmap_mode="r")]
        if use_brainstorm:
            source = loadmat(data / f"brainstorm_{label}.mat", simplify_cells=True)
            np.testing.assert_array_equal(source["centers"], samples)
            np.testing.assert_array_equal(source["frequencies"], frequencies)
            np.testing.assert_array_equal(source["record_names"], design["record_names"])
            arrays.append(source["values"])
        else:
            arrays.append(loadmat(
                data / f"fieldtrip_{label}.mat", variable_names=["values"],
            )["values"])
        for tool, array in zip(setting_tools, arrays, strict=True):
            if array.shape != (2 * count, frequencies.size, samples.size):
                raise ValueError(f"{label} {tool} has an unexpected metric array shape.")
            if (np.any(np.isinf(array)) or (not use_brainstorm and np.any(np.isnan(array)))
                    or np.any((array < -1e-12) | (array > 1 + 1e-12))):
                raise ValueError(f"{label} {tool} has invalid metric values.")
        if use_brainstorm:
            common = np.isfinite(arrays[0]) & np.isfinite(arrays[1])
            coverage[str(label)] = {
                condition.lower(): {
                    "shared_valid": int(common[state::2].sum()),
                    "cells": int(common[state::2].size),
                }
                for state, condition in enumerate(CONDITIONS)
            }
            if not np.all(common):
                arrays = [np.where(common, array, np.nan) for array in arrays]
        mean = np.nanmean if use_brainstorm else np.mean
        for j, (tool, array) in enumerate(zip(setting_tools, arrays, strict=True)):
            estimate = estimates[i, j]
            for k in range(2):
                estimate[k][:, positions] = mean(array[k::2], axis=0)
            for k, (state, mask) in enumerate(zip(STATES, phase, strict=True)):
                before_after = mean(array[..., mask], axis=-1)
                steady[i, k, j] = np.stack([mean(before_after[c::2], axis=0) for c in range(2)])
                for region, use in regions.items():
                    scores = mean(before_after[:, use], axis=-1)
                    band_rows.extend(
                        (label, tool, state, region, seed + 1, coupled, independent)
                        for seed, (coupled, independent) in enumerate(
                            zip(scores[::2], scores[1::2], strict=True)
                        )
                    )
        target = truth[:, positions]
        residuals = (arrays[0][::2] - target, arrays[1][::2] - target, arrays[0][::2] - arrays[1][::2])
        setting_comparisons = _phase_comparisons(setting_tools) if use_brainstorm else comparisons
        for comparison, residual in zip(setting_comparisons, residuals, strict=True):
            error = np.abs(residual)
            seed_rows.extend(
                (label, comparison, seed + 1, value)
                for seed, value in enumerate(mean(error, axis=(1, 2)))
            )
            for state, mask in zip(STATES, phase, strict=True):
                for seed, curve in enumerate(mean(error[..., mask], axis=-1)):
                    frequency_rows.extend(
                        (label, comparison, seed + 1, state, f, value)
                        for f, value in zip(frequencies, curve, strict=True)
                    )
    bands = pd.DataFrame(
        band_rows, columns=["setting", "tool", "state", "region", "seed", "coupled", "independent"]
    )
    bands.to_csv(data / "seed_bands.csv", index=False)
    _delta_summary(bands).to_csv(data / "band_changes.csv", index=False)
    seed_errors = pd.DataFrame(seed_rows, columns=["setting", "comparison", "seed", "mae"])
    frequency_errors = pd.DataFrame(
        frequency_rows, columns=["setting", "comparison", "seed", "state", "frequency_hz", "mae"]
    )
    seed_errors.to_csv(data / "seed_mae.csv", index=False)
    frequency_errors.to_csv(data / "frequency_mae.csv", index=False)
    agreement_input = bands.rename(columns={"coupled": "coherence"})
    if use_brainstorm:
        agreement = pd.concat([
            _band_agreement(
                agreement_input[agreement_input.setting.isin(labels[design["methods"] == method])],
                tools=method_tools,
            )
            for method, method_tools in BRAINSTORM_TOOLS.items()
        ], ignore_index=True)
    else:
        agreement = _band_agreement(agreement_input)
    agreement.to_csv(data / "agreement.csv", index=False)
    values = {
        key: design[key] for key in (
            "frequencies_hz", "transition_s", "methods", "resolutions_s", "bandwidth_products",
            "setting_ids", "hop_s", "decimations", "record_names", "sfreq",
        )
    }
    values.update(times_s=times, estimates=estimates, steady=steady, tools=np.asarray(tools))
    values.update(truth=truth, plateau_truth=plateau_truth)
    if use_brainstorm:
        values["tools_by_setting"] = np.asarray([BRAINSTORM_TOOLS[str(method)] for method in design["methods"]])
    if metric == "imcoh_abs":
        values["kernel_reference"] = np.stack([
            np.load(data / "lfp_kernel_reference.npy"),
            loadmat(data / "fieldtrip_kernel_reference.mat")["kernel_reference"],
        ], axis=1)
    with (data / "surfaces.npz").open("xb") as dest:
        np.savez_compressed(dest, **values, **time_fields)
    protocol = {
        "metric": LABELS[metric], "archive": str(archive), "record_count": 2 * count,
        "frequency_step_hz": 1.0, "setting_ids": labels.tolist(),
        "hop_s": design["hop_s"].tolist(),
        "effective_hop_s": (design["decimations"] / sfreq).tolist(),
        "tools": tools, "comparison_labels": comparisons,
        "reference": (
            "analytic imaginary coherency" if metric == "imcoh_abs"
            else "nominal population phase metric of the generating proper complex Gaussian pair"
        ),
    }
    if use_brainstorm:
        protocol.update(
            tools=list(dict.fromkeys(tool for names in BRAINSTORM_TOOLS.values() for tool in names)),
            comparison_labels=list(dict.fromkeys(
                label for names in BRAINSTORM_TOOLS.values() for label in _phase_comparisons(names)
            )),
            tools_by_setting=dict(zip(labels.tolist(), values["tools_by_setting"].tolist(), strict=True)),
            coverage=coverage,
        )
    (data / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    return values, frequency_errors, seed_errors, comparisons


def _render_comparison_metric(metric, archive, output, design, *, use_brainstorm=False):
    values, frequency_errors, seed_errors, comparisons = _score(
        metric, archive, output, design, use_brainstorm=use_brainstorm,
    )
    if use_brainstorm:
        display = {
            source: target
            for names in BRAINSTORM_TOOLS.values()
            for source, target in zip(_phase_comparisons(names), comparisons, strict=True)
        }
        frequency_errors = frequency_errors.assign(comparison=frequency_errors.comparison.map(display))
        seed_errors = seed_errors.assign(comparison=seed_errors.comparison.map(display))
    views = values | {"estimates": values["estimates"][:, :, 0], "steady": values["steady"][:, :, :, 0]}
    paths = render_truth_figures(
        output / metric / "figures", metric, views, frequency_errors, seed_errors,
        metric_label=LABELS[metric], tools=tuple(values["tools"]), comparisons=comparisons,
    )
    print(f"Scored and rendered {LABELS[metric]}.", flush=True)
    return paths


def render(archive: Path, output: Path) -> list[Path]:
    design = load_design(archive)
    existing = sorted((archive / "coherence" / "figures").glob("coherence_*.pdf"))
    if len(existing) != 12:
        raise ValueError("Expected the 12 verified Coherence figures in the source archive.")
    coherence = output / "coherence" / "figures"
    coherence.mkdir(parents=True)
    paths = [Path(copy2(path, coherence / path.name)) for path in existing]
    for metric in FIELDTRIP_METRICS:
        paths.extend(_render_comparison_metric(metric, archive, output, design))
    return paths


def render_brainstorm(archive: Path, output: Path) -> list[Path]:
    """Score both phase metrics and render the shared Coherence figure set."""
    design = load_design(archive)
    paths = []
    for metric in BRAINSTORM_METRICS:
        paths.extend(_render_comparison_metric(metric, archive, output, design, use_brainstorm=True))
    return paths
