"""Evaluate the five additional C1 undirected metrics on the Coherence inputs."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
import subprocess

import mne
import numpy as np
from scipy.io import savemat

from lfptensorpipe.lfp.connectivity.grid import grid

from .connectivity_benchmark import (
    DEFAULT_FIELDTRIP,
    FREQUENCY_BATCH,
    _averaged_spectra,
    _kernel_reference,
    _production_options,
    _spectral_coefficients,
)


DEFAULT_ARCHIVE = Path("/Volumes/VAL/pd/summary/benchmarks/build_tensor/connectivity")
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
    """Read the exact set of valid native centers used in the Coherence figures."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("compute-lfp", "compute-fieldtrip", "prepare-brainstorm", "render", "render-brainstorm"),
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
        from .connectivity_undirected_viz import render, render_brainstorm

        render_output = render_brainstorm if args.action == "render-brainstorm" else render
        for path in render_output(archive, output):
            print(path, flush=True)


if __name__ == "__main__":
    main()
