"""Evaluate the five additional C1 undirected metrics on the Coherence inputs."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
import subprocess

import mne
import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat
from scipy.special import hyp2f1

from lfptensorpipe.ground_truth.connectivity import coherency_truth, coupling_schedule

from lfptensorpipe.lfp.connectivity.grid import grid

from .connectivity_benchmark import (
    DEFAULT_FIELDTRIP,
    FREQUENCY_BATCH,
    _averaged_spectra,
    _kernel_reference,
    _production_options,
    _spectral_coefficients,
    read_protocol,
)
from .connectivity_stats import COMPARISONS, STATES, TOOLS, _band_agreement


DEFAULT_ARCHIVE = Path("build/benchmarks/build_tensor/connectivity")
METRICS = ("imcoh_abs", "plv", "ciplv", "pli", "wpli")
FIELDTRIP_METRICS = ("imcoh_abs", "plv", "wpli")
BRAINSTORM_METRICS = ("ciplv", "pli")
LABELS = {
    "imcoh_abs": "|ImCoh|",
    "plv": "PLV",
    "ciplv": "ciPLV",
    "pli": "PLI",
    "wpli": "wPLI",
}


def load_design(archive):
    """Read the valid native centers from the scored coherence results."""
    data = archive / "coherence" / "data"
    with np.load(data / "coherence_design.npz") as source:
        design = dict(source)
    with np.load(data / "coherence_surfaces.npz") as source:
        times = source["times_s"]
        settings = source["setting_ids"]
        plot_frequencies = source["frequencies_hz"]
    np.testing.assert_array_equal(design["frequencies_hz"], np.arange(2, 96))
    np.testing.assert_array_equal(plot_frequencies, design["frequencies_hz"])
    np.testing.assert_array_equal(design["hop_s"], [.025, .25, .025, .25, .025, .25])
    np.testing.assert_array_equal(design["decimations"], [12, 125, 12, 125, 12, 125])
    samples = np.rint(times * design["sfreq"]).astype(int)
    columns = np.searchsorted(design["centers"], samples)
    np.testing.assert_array_equal(design["centers"][columns], samples)
    native = tuple(columns[row] for row in design["main_mask"][:, columns])
    design.update(setting_ids=settings, plot_times=times, native_columns=native)
    return design


def _bound_wpli(values):
    """Snap prefix-sum roundoff to the mathematical upper bound."""
    roundoff = (values > 1.0) & (values <= 1.0 + 1e-10)
    values[roundoff] = 1.0
    return values


def _windowed_metrics(channels, design, setting, centers):
    """Reduce the same analytic coefficients for the six undirected metrics."""
    frequencies = design["frequencies_hz"]
    radii = design["averaging_radii"][setting]
    methods = ("coh", *METRICS)
    estimates = {key: np.empty((frequencies.size, centers.size)) for key in methods}
    for first in range(0, frequencies.size, FREQUENCY_BATCH):
        block = slice(first, first + FREQUENCY_BATCH)
        a, b = _spectral_coefficients(channels, design, setting, block)
        cross = (a * b.conj()).sum(axis=0)
        auto_a = (a.real**2 + a.imag**2).sum(axis=0)
        auto_b = (b.real**2 + b.imag**2).sum(axis=0)
        radius = radii[block]
        cross_sum = _averaged_spectra(cross, centers, radius)
        power_a = _averaged_spectra(auto_a, centers, radius)
        power_b = _averaged_spectra(auto_b, centers, radius)
        denom = np.sqrt(power_a * power_b)
        estimates["coh"][block] = np.abs(cross_sum) / denom
        estimates["imcoh_abs"][block] = np.abs(cross_sum.imag) / denom
        count = 2 * radius[:, None] + 1
        phase = _averaged_spectra(cross / np.abs(cross), centers, radius) / count
        estimates["plv"][block] = np.abs(phase)
        estimates["ciplv"][block] = np.abs(phase.imag) / np.sqrt(1.0 - phase.real**2)
        estimates["pli"][block] = (
            np.abs(_averaged_spectra(np.sign(cross.imag), centers, radius)) / count
        )
        estimates["wpli"][block] = _bound_wpli(
            np.abs(cross_sum.imag) / _averaged_spectra(np.abs(cross.imag), centers, radius)
        )
    valid = design["support_radii"][setting, :, None]
    inside = (centers - valid >= 0) & (centers + valid < channels.shape[-1])
    for values in estimates.values():
        values[~inside] = np.nan
    return estimates


def _verify_production(raw, design, setting, centers, estimates):
    options = _production_options(
        design["frequencies_hz"], design["methods"][setting],
        design["resolutions_s"][setting], design["bandwidth_products"][setting],
        float(design["min_cycles"]), float(design["hop_s"][setting]),
    )
    options["method"] = list(estimates)
    decim = design["decimations"][setting]
    samples = np.rint(np.asarray([30, 60, 90]) * design["sfreq"]).astype(int)
    indices = samples // decim
    positions = np.searchsorted(centers, indices * decim)
    np.testing.assert_array_equal(centers[positions], indices * decim)
    direct, _ = grid(raw, **options, task_time_indices=indices)
    result = {}
    for key, estimate in estimates.items():
        prior = direct[key][0, 0][:, indices]
        np.testing.assert_allclose(estimate[:, positions], prior, rtol=0, atol=1e-10)
        result[key] = float(np.max(np.abs(estimate[:, positions] - prior)))
    return result


def compute_lfp(archive: Path, output: Path) -> None:
    design = load_design(archive)
    waves = archive / "coherence" / "data" / "waveforms"
    names = design["record_names"]
    frequencies = design["frequencies_hz"]
    for key in METRICS:
        (output / key / "data").mkdir(parents=True, exist_ok=True)
    checks = {}
    kernel = []
    for setting, (label, indices) in enumerate(
        zip(design["setting_ids"], design["native_columns"], strict=True)
    ):
        centers = design["centers"][indices]
        shape = (names.size, frequencies.size, centers.size)
        results = {metric: np.empty(shape) for metric in METRICS}
        maxima = dict.fromkeys(("coh", *METRICS), 0.0)
        for i, name in enumerate(names):
            raw = mne.io.read_raw_fif(
                waves / f"{name}.fif", preload=True, verbose="ERROR",
            )
            computed = _windowed_metrics(raw.get_data(), design, setting, centers)
            if i < 2:
                errors = _verify_production(raw, design, setting, centers, computed)
                maxima = {key: max(maxima[key], err) for key, err in errors.items()}
            for metric in METRICS:
                results[metric][i] = computed[metric]
        checks[str(label)] = maxima
        for metric, result in results.items():
            with (output / metric / "data" / f"lfp_tensorpipe_{label}.npy").open("xb") as dest:
                np.save(dest, result)
        # The kernel weights are real, so filtering Im(CSD) gives Im of the filtered CSD.
        imaginary = {**design, "reference_csd": design["reference_csd"].imag}
        kernel.append(_kernel_reference(imaginary, setting))
        print(f"LFP-TensorPipe {label}: completed {names.size} records. "
              f"Production maximum difference {max(maxima.values()):.3g}.", flush=True)
    with (output / "imcoh_abs/data/lfp_kernel_reference.npy").open("xb") as dst:
        np.save(dst, np.stack(kernel))
    reports = output / "coherence" / "data"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "undirected_lfp_checks.json").write_text(json.dumps({
        "mne": version("mne"),
        "mne_connectivity": version("mne-connectivity"),
        "production_max_abs_difference": checks,
    }, indent=2) + "\n")


def _native_center_cells(design):
    shapes = np.empty((1, len(design["native_columns"])), dtype=object)
    for setting, columns in enumerate(design["native_columns"]):
        shapes[0, setting] = design["centers"][columns]
    return shapes


def prepare_brainstorm(archive: Path, output: Path) -> None:
    """Write the sample geometry for the Brainstorm phase comparison."""
    design = load_design(archive)
    data = output / "coherence" / "data"
    data.mkdir(parents=True, exist_ok=True)
    with (data / "undirected_brainstorm_inputs.mat").open("xb") as dest:
        savemat(dest, {
            key: design[key] for key in (
                "sfreq", "frequencies_hz", "cycles", "windows_s", "bandwidth_products",
                "averaging_radii", "support_radii",
            )
        } | {
            "native_centers": _native_center_cells(design),
            "setting_ids": np.asarray(design["setting_ids"], dtype=object),
            "record_names": np.asarray(design["record_names"], dtype=object),
        }, do_compression=True)


def compute_fieldtrip(archive: Path, output: Path, fieldtrip_root: Path) -> None:
    design = load_design(archive)
    data = output / "coherence" / "data"
    data.mkdir(parents=True, exist_ok=True)
    inputs = data / "undirected_fieldtrip_inputs.mat"
    with inputs.open("xb") as dest:
        savemat(dest, {
            key: design[key] for key in (
                "sfreq", "frequencies_hz", "cycles", "windows_s", "bandwidth_products",
                "averaging_radii", "support_radii", "reference_psd", "reference_csd",
            )
        } | {
            "native_centers": _native_center_cells(design),
            "setting_ids": np.asarray(design["setting_ids"], dtype=object),
            "record_names": np.asarray(design["record_names"], dtype=object),
            "output": str(output),
        }, do_compression=True)
    commit = subprocess.check_output(
        ["git", "-C", str(fieldtrip_root), "rev-parse", "HEAD"], text=True
    ).strip()
    folder = Path(__file__).resolve().parent
    paths = [str(path).replace("'", "''") for path in (folder, fieldtrip_root, archive / "coherence", inputs)]
    command = (
        f"restoredefaultpath; addpath('{paths[0]}'); "
        f"run_fieldtrip_coherence('{paths[1]}','{paths[2]}','{commit}','{paths[3]}')"
    )
    subprocess.run(["matlab", "-singleCompThread", "-batch", command], check=True)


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
    config = read_protocol(archive / "coherence" / "data")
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


def score(archive: Path, output: Path, *, use_brainstorm: bool) -> None:
    """Write seed and frequency errors plus the surfaces consumed by the paper panels."""
    design = load_design(archive)
    metrics = BRAINSTORM_METRICS if use_brainstorm else FIELDTRIP_METRICS
    for metric in metrics:
        if not (output / metric / "data" / "surfaces.npz").exists():
            _score(metric, archive, output, design, use_brainstorm=use_brainstorm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("compute-lfp", "compute-fieldtrip", "prepare-brainstorm", "score", "score-brainstorm"),
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fieldtrip-root", type=Path, default=DEFAULT_FIELDTRIP)
    args = parser.parse_args()
    archive, output = args.archive.resolve(), args.output.resolve()
    if args.action == "compute-lfp":
        compute_lfp(archive, output)
    elif args.action == "compute-fieldtrip":
        compute_fieldtrip(archive, output, args.fieldtrip_root.resolve())
    elif args.action == "prepare-brainstorm":
        prepare_brainstorm(archive, output)
    else:
        score(archive, output, use_brainstorm=args.action == "score-brainstorm")


if __name__ == "__main__":
    main()
