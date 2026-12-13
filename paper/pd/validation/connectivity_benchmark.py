"""Run the matched C1 Coherence waveform, estimator, and figure protocol."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

import mne
from mne.time_frequency import tfr_array_morlet, tfr_array_multitaper
from mne.time_frequency.tfr import _make_dpss, morlet
import numpy as np
from scipy.io import loadmat, savemat

from lfptensorpipe.ground_truth.base_lfp import BaseLfpSpec
from lfptensorpipe.ground_truth.common import export_gt_bundle
from lfptensorpipe.ground_truth.connectivity import (
    coherency_truth,
    component_spectra,
    coupling_schedule,
    paired_waveforms,
)
from lfptensorpipe.lfp.common.timefreq import (
    compute_decimation,
    morlet_n_cycles_from_time_fwhm,
    multitaper_fixed_p_parameters,
)
from lfptensorpipe.lfp.connectivity.grid import grid


C1_PROTOCOL = {
    "sfreq_hz": 500.0,
    "duration_s": 120.0,
    "seed_root": 20261130,
    "seed_count": 20,
    "rms_uv": 8.0,
    "background_exponent": 1.5,
    "peaks": [[16.0, 2.0, 0.8], [25.0, 2.5, 0.6]],
    "transition_s": [59.5, 60.5],
    "before_coupling": [0.6, 0.3],
    "after_coupling": [0.3, 0.6],
    "delay_samples": 5,
    "frequency_grid_hz": [2.0, 95.0, 1.0],
    "beta_bands_hz": {"beta_low": [13.0, 20.0], "beta_high": [20.0, 35.0]},
    "transition_hop_s": 0.05,
    "transition_centers_s": [38.0, 82.0],
    "min_cycles": 3.0,
    "settings": [
        {"method": "morlet", "resolution_s": 0.3, "hop_s": 0.025},
        {"method": "morlet", "resolution_s": 5.0, "hop_s": 0.25},
        {
            "method": "multitaper",
            "resolution_s": 0.3,
            "hop_s": 0.025,
            "bandwidth_product": 4.0,
        },
        {"method": "multitaper", "resolution_s": 5.0, "hop_s": 0.25, "bandwidth_product": 4.0},
        {
            "method": "multitaper",
            "resolution_s": 0.3,
            "hop_s": 0.025,
            "bandwidth_product": 6.0,
        },
        {"method": "multitaper", "resolution_s": 5.0, "hop_s": 0.25, "bandwidth_product": 6.0},
    ],
}
DEFAULT_FIELDTRIP = Path.home() / "Github/fieldtrip"
CONDITIONS = ("coupled", "independent")
FREQUENCY_BATCH = 12
REFERENCE_FFT = 32768


def _production_options(frequencies, method, resolution, product, min_cycles, hop):
    return dict(
        freqs=frequencies,
        method="coh",
        pairs=[("A", "B")],
        spectral_mode=method,
        time_resolution_s=resolution,
        mt_time_bandwidth_product=product if method == "multitaper" else 4.0,
        min_cycles=min_cycles,
        mt_min_cycles=min_cycles,
        hop_s=hop,
        outer_n_jobs=1,
    )


def _design(config, raw):
    sfreq = raw.info["sfreq"]
    first, last, step = config["frequency_grid_hz"]
    frequencies = np.arange(first, last + step / 2, step)
    hops = np.array([setting["hop_s"] for setting in config["settings"]])
    decimations = np.array([compute_decimation(sfreq, hop_s=hop)[0] for hop in hops])
    dense_hop = config["transition_hop_s"]
    transition = np.asarray(config["transition_s"])
    dense_start, dense_stop = np.rint(
        np.asarray(config["transition_centers_s"]) * sfreq
    ).astype(int)
    main = np.unique(np.concatenate([
        np.arange(0, raw.n_times, decimation) for decimation in np.unique(decimations)
    ]))
    dense = np.arange(
        dense_start, dense_stop + 1, compute_decimation(sfreq, hop_s=dense_hop)[0]
    )
    centers = np.union1d(main, dense)
    dense_indices = np.searchsorted(centers, dense)
    main_mask = centers[None, :] % decimations[:, None] == 0
    active_mask = main_mask.copy()
    active_mask[:, dense_indices] = True
    methods, resolutions, products, cycles, windows, averaging, support = (
        [] for _ in range(7)
    )
    for setting, hop in zip(config["settings"], hops, strict=True):
        method, resolution = setting["method"], setting["resolution_s"]
        product = setting.get("bandwidth_product", np.nan)
        min_cycles = config["min_cycles"]
        options = _production_options(
            frequencies, method, resolution, product, min_cycles, hop
        )
        description, _ = grid(raw, **options, return_task_description=True)
        central = np.empty(frequencies.size, dtype=int)
        consumed = np.empty_like(central)
        for group in description["groups"]:
            indices = group["output_frequency_indices"]
            geometry = group["support_geometry"]
            central[indices] = geometry["analysis_radius_samples"]
            consumed[indices] = geometry["input_epoch_radius_samples"]
        if method == "morlet":
            n_cycles = morlet_n_cycles_from_time_fwhm(
                frequencies, time_fwhm_s=resolution, min_cycles=min_cycles
            )
            duration = n_cycles / frequencies
        else:
            n_cycles, duration, _, _ = multitaper_fixed_p_parameters(
                frequencies, time_resolution_s=resolution,
                mt_time_bandwidth_product=product, mt_min_cycles=min_cycles,
            )
        methods.append(method)
        resolutions.append(resolution)
        products.append(product)
        cycles.append(n_cycles)
        windows.append(duration)
        averaging.append(central)
        support.append(consumed)
    return dict(
        sfreq=sfreq, samples=raw.n_times, frequencies_hz=frequencies,
        centers=centers, main_indices=np.searchsorted(centers, main),
        dense_indices=dense_indices, main_mask=main_mask, active_mask=active_mask,
        transition_s=transition,
        methods=np.asarray(methods), resolutions_s=np.asarray(resolutions),
        bandwidth_products=np.asarray(products), cycles=np.stack(cycles),
        windows_s=np.stack(windows), averaging_radii=np.stack(averaging),
        support_radii=np.stack(support), min_cycles=config["min_cycles"],
        hop_s=hops, decimations=decimations, seed_count=config["seed_count"],
        band_names=np.asarray(list(config["beta_bands_hz"])),
        bands_hz=np.asarray(list(config["beta_bands_hz"].values())),
        peak_centers_hz=np.asarray(config["peaks"])[:, 0],
    )


def read_protocol(data: Path) -> dict:
    """Read the generation settings paired with the saved C1 spectra."""
    return json.loads((data / "coherence_protocol.json").read_text(encoding="utf-8"))


def prepare(output: Path) -> None:
    config = C1_PROTOCOL
    results = output / "data"
    results.mkdir(parents=True)
    waveforms = results / "waveforms"
    waveforms.mkdir()
    spec = BaseLfpSpec(
        sfreq=config["sfreq_hz"], channels=2, rms_uv=config["rms_uv"],
        exponent=config["background_exponent"],
        peaks=tuple(tuple(peak) for peak in config["peaks"]),
    )
    samples = round(config["duration_s"] * spec.sfreq)
    info = mne.create_info(["A", "B"], spec.sfreq, "dbs")
    plateau = np.asarray([config["before_coupling"], config["after_coupling"]])
    transition = np.asarray(config["transition_s"])
    delay = config["delay_samples"]
    times = np.arange(samples) / spec.sfreq
    coupling = coupling_schedule(times, transition, plateau)
    names = []
    for seed in range(1, config["seed_count"] + 1):
        paired, gains = paired_waveforms(
            spec, seed_root=config["seed_root"], seed=seed,
            delay_samples=delay, coupling=coupling,
        )
        for condition, channels, gain in zip(CONDITIONS, paired, gains, strict=True):
            stem = f"seed-{seed:03d}_{condition}"
            raw = mne.io.RawArray(channels, info, verbose="ERROR")
            files = export_gt_bundle(
                waveforms, stem, raw=raw, fif_format="double",
                metadata={
                    "seed": seed, "seed_root": config["seed_root"], "condition": condition,
                    "sfreq_hz": spec.sfreq, "duration_s": config["duration_s"],
                    "channels": raw.ch_names, "gain": gain.tolist(),
                    "transition_s": transition.tolist(), "delay_samples": delay,
                    "plateau_coupling": (plateau if condition == "coupled" else np.zeros_like(plateau)).tolist(),
                },
            )
            fif_data = mne.io.read_raw_fif(files["fif"], preload=True, verbose="ERROR").get_data()
            mat_data = loadmat(files["mat"], simplify_cells=True)["data"]["trial"]
            np.testing.assert_array_equal(fif_data, channels)
            np.testing.assert_array_equal(mat_data, channels)
            names.append(stem)
    design = _design(config, raw)
    delay_s = delay / spec.sfreq
    frequencies = design["frequencies_hz"]
    spectra = component_spectra(spec, frequencies)
    design["truth"] = np.abs(coherency_truth(frequencies, spectra, coupling[:, design["centers"]], delay_s))
    design["plateau_truth"] = np.abs(coherency_truth(frequencies, spectra, plateau.T, delay_s)).T
    design["component_psd"] = spectra
    kernel_frequencies = np.fft.fftfreq(REFERENCE_FFT, 1.0 / spec.sfreq)
    kernel_components = component_spectra(spec, kernel_frequencies)
    reference_psd = kernel_components.sum(axis=0)
    reference_csd = (
        coherency_truth(kernel_frequencies, kernel_components, plateau.T, delay_s)
        * reference_psd[:, None]
    ).T
    design.update(
        reference_psd=reference_psd, reference_csd=reference_csd,
        record_names=np.asarray(names),
    )
    _write_design(results, design, config)
    print(f"Prepared and verified {len(names)} sample-identical FIF/MAT pairs.", flush=True)


def _write_design(results: Path, design, config) -> None:
    np.savez_compressed(results / "coherence_design.npz", **design)
    savemat(
        results / "coherence_fieldtrip_inputs.mat",
        {
            key: design[key] for key in (
                "sfreq", "frequencies_hz", "centers", "active_mask", "cycles", "windows_s",
                "bandwidth_products", "averaging_radii", "support_radii",
                "reference_psd", "reference_csd",
            )
        }
        | {"record_names": np.asarray(design["record_names"], dtype=object)},
        do_compression=True,
    )
    (results / "coherence_protocol.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )


def _averaged_spectra(spectra, centers, radii):
    start = np.maximum(centers[None, :] - radii[:, None], 0)
    stop = np.minimum(centers[None, :] + radii[:, None] + 1, spectra.shape[-1])
    prefix = np.pad(np.cumsum(spectra, axis=-1), ((0, 0), (1, 0)))
    return np.take_along_axis(prefix, stop, axis=1) - np.take_along_axis(prefix, start, axis=1)


def _spectral_coefficients(channels, design, setting, block):
    sfreq = float(design["sfreq"])
    frequencies = design["frequencies_hz"][block]
    cycles = design["cycles"][setting, block]
    options = dict(n_cycles=cycles, output="complex", n_jobs=1, verbose="ERROR")
    if design["methods"][setting] == "morlet":
        return tfr_array_morlet(
            channels[None], sfreq, frequencies, zero_mean=False, **options
        )[0, :, None]
    coeff, weights = tfr_array_multitaper(
        channels[None], sfreq, frequencies, zero_mean=True,
        time_bandwidth=design["bandwidth_products"][setting],
        return_weights=True, **options,
    )
    return coeff[0] * weights[None, :, :, None]


def _lfp_estimate(channels, design, setting):
    frequencies = design["frequencies_hz"]
    centers = design["centers"]
    averaging = design["averaging_radii"][setting]
    support = design["support_radii"][setting, :, None]
    estimates = np.empty((frequencies.size, centers.size))
    for first in range(0, frequencies.size, FREQUENCY_BATCH):
        block = slice(first, first + FREQUENCY_BATCH)
        a, b = _spectral_coefficients(channels, design, setting, block)
        cross = _averaged_spectra((a * b.conj()).sum(axis=0), centers, averaging[block])
        auto_a = _averaged_spectra((a.real**2 + a.imag**2).sum(axis=0), centers, averaging[block])
        auto_b = _averaged_spectra((b.real**2 + b.imag**2).sum(axis=0), centers, averaging[block])
        estimates[block] = np.abs(cross) / np.sqrt(auto_a * auto_b)
    valid = (centers - support >= 0) & (centers + support < channels.shape[-1])
    estimates[~valid] = np.nan
    return estimates


def _kernel_reference(design, setting):
    sfreq = float(design["sfreq"])
    frequencies = design["frequencies_hz"]
    cycles = design["cycles"][setting]
    if design["methods"][setting] == "morlet":
        kernels = [morlet(sfreq, frequencies, n_cycles=cycles, zero_mean=False)]
        weights = np.ones((1, frequencies.size))
    else:
        kernels, weights = _make_dpss(
            sfreq, frequencies, n_cycles=cycles, zero_mean=True,
            time_bandwidth=design["bandwidth_products"][setting], return_weights=True,
        )
    responses = np.stack([
        np.stack([np.abs(np.fft.fft(kernel, REFERENCE_FFT)) ** 2 for kernel in taper])
        for taper in kernels
    ])
    response = (responses * np.square(weights)[..., None]).sum(axis=0)
    return np.abs(design["reference_csd"] @ response.T) / (response @ design["reference_psd"])


def _verify_production(raw, design, setting, estimate):
    frequencies = design["frequencies_hz"]
    options = _production_options(
        frequencies, design["methods"][setting], design["resolutions_s"][setting],
        design["bandwidth_products"][setting], float(design["min_cycles"]),
        float(design["hop_s"][setting]),
    )
    decimation = design["decimations"][setting]
    indices = np.rint(np.asarray([30.0, 60.0, 90.0]) * design["sfreq"] / decimation).astype(int)
    tensor, _ = grid(raw, **options, task_time_indices=indices)
    expected = tensor[0, 0][:, indices]
    pick = np.searchsorted(design["centers"], indices * decimation)
    actual = estimate[:, pick]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
    return float(np.max(np.abs(actual - expected)))


def compute_lfp(output: Path) -> None:
    data = output / "data"
    destination = data / "coherence_lfp_tensorpipe.npz"
    if destination.exists():
        raise FileExistsError(destination)
    with np.load(data / "coherence_design.npz") as source:
        design = dict(source)
    names = design["record_names"]
    settings = design["methods"].size
    estimates = np.full(
        (settings, names.size, design["frequencies_hz"].size, design["centers"].size),
        np.nan,
    )
    references, checks = [], []
    for setting in range(settings):
        errors = []
        active = design["active_mask"][setting]
        native_design = {**design, "centers": design["centers"][active]}
        for index, name in enumerate(names):
            raw = mne.io.read_raw_fif(
                data / "waveforms" / f"{name}.fif", preload=True, verbose="ERROR"
            )
            estimate = _lfp_estimate(raw.get_data(), native_design, setting)
            if index < len(CONDITIONS):
                errors.append(_verify_production(raw, native_design, setting, estimate))
            estimates[setting, index][:, active] = estimate
        references.append(_kernel_reference(design, setting))
        checks.append(errors)
        print(
            f"LFP-TensorPipe condition {setting + 1}/{settings}, "
            f"{names.size} records, production max error {max(errors):.3g}",
            flush=True,
        )
    np.savez_compressed(
        destination, coherence=estimates, kernel_reference=np.stack(references),
        production_max_difference=np.asarray(checks),
        mne_release=version("mne"), mne_connectivity_release=version("mne-connectivity"),
    )


def compute_fieldtrip(output: Path, fieldtrip_root: Path) -> None:
    destination = output / "data" / "coherence_fieldtrip.mat"
    if destination.exists():
        raise FileExistsError(destination)
    folder = Path(__file__).resolve().parent
    commit = subprocess.check_output(
        ["git", "-C", str(fieldtrip_root), "rev-parse", "HEAD"], text=True
    ).strip()
    paths = [str(path).replace("'", "''") for path in (folder, fieldtrip_root, output)]
    statement = (
        f"restoredefaultpath; addpath('{paths[0]}'); "
        f"run_fieldtrip_coherence('{paths[1]}','{paths[2]}','{commit}')"
    )
    subprocess.run(["matlab", "-singleCompThread", "-batch", statement], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "compute-lfp", "compute-fieldtrip", "score"))
    parser.add_argument("--output", type=Path, required=True, help="Connectivity archive root")
    parser.add_argument("--fieldtrip-root", type=Path, default=DEFAULT_FIELDTRIP)
    args = parser.parse_args()
    output = args.output.resolve() / "coherence"
    if args.action == "prepare":
        prepare(output)
    elif args.action == "compute-lfp":
        compute_lfp(output)
    elif args.action == "compute-fieldtrip":
        compute_fieldtrip(output, args.fieldtrip_root.resolve())
    else:
        from .connectivity_stats import score

        score(output)


if __name__ == "__main__":
    main()
