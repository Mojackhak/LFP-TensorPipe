"""Compute and score the C1 dual-beta PSI benchmark."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

import mne
import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat
import yaml

from lfptensorpipe.ground_truth.base_lfp import BaseLfpSpec
from lfptensorpipe.ground_truth.connectivity import coherency_truth, component_spectra, coupling_schedule
from lfptensorpipe.lfp.psi.grid import _prepare_grid, _run_coherency_block

from .connectivity_benchmark import DEFAULT_FIELDTRIP, _averaged_spectra, _spectral_coefficients
from .connectivity_stats import COMPARISONS, STATES, TOOLS
from .connectivity_trgc import _mean
from .spectral_paths import RAW_POWER_ARCHIVE


DEFAULT_ARCHIVE = RAW_POWER_ARCHIVE.parent / "connectivity"
PAIRS = [("A", "B"), ("B", "A")]
PROBE_TIMES = np.array([30.0, 60.0, 90.0])


def _read_raw(waveforms, record):
    return mne.io.read_raw_fif(waveforms / f"{record}.fif", verbose="ERROR")


def _plan(raw, config, setting, full_frequencies):
    return _prepare_grid(
        raw, bands=config["beta_bands_hz"], method=setting["method"], pairs=PAIRS,
        time_resolution_s=setting["resolution_s"], hop_s=setting["hop_s"], freqs=full_frequencies,
        min_cycles=config["min_cycles"], mt_min_cycles=config["min_cycles"],
        mt_time_bandwidth_product=setting.get("bandwidth_product", 4.0),
    )


def _load_design(output):
    data = output / "data"
    protocol = json.loads((data / "psi_protocol.json").read_text())
    with np.load(data / "psi_design.npz") as source:
        return protocol, dict(source)


def prepare(archive: Path, output: Path, *, probe: bool):
    source = archive / "coherence" / "data"
    config = yaml.safe_load((source / "coherence_protocol.yaml").read_text())["coherence"]
    waveforms = source / "waveforms"
    with np.load(source / "coherence_design.npz") as design:
        names = design["record_names"]
        full_frequencies = design["frequencies_hz"]
        cycles = design["cycles"]
        windows_s = design["windows_s"]

    if probe:
        names = names[:2]
    raw = _read_raw(waveforms, names[0])
    sfreq = raw.info["sfreq"]
    band_names = list(config["beta_bands_hz"])
    settings = config["settings"]
    plans = [_plan(raw, config, setting, full_frequencies)["metadata"] for setting in settings]
    frequencies_by_band = plans[0]["params"]["frequencies_by_band"]
    retained = np.isin(full_frequencies, [f for band in band_names for f in frequencies_by_band[band]])
    frequencies = full_frequencies[retained]
    band_index = np.concatenate([np.full(len(frequencies_by_band[band]), i) for i, band in enumerate(band_names)])
    cycles = cycles[:, retained]
    windows_s = windows_s[:, retained]

    averaging, lfp_support, ft_support, native = [], [], [], []
    for i, plan in enumerate(plans):
        params = plan["params"]
        geometries = [params["coherency_params_by_band"][band]["window_group_counts"][0] for band in band_names]
        radii = np.array([row["analysis_radius_samples"] for row in geometries])
        averaging.append(radii)
        lfp_support.append([row["input_epoch_radius_samples"] for row in geometries])
        if settings[i]["method"] == "morlet":
            # FieldTrip uses +/- five Gaussian standard deviations and a 1-based edge rule.
            tap_length = np.floor(10 * sfreq * cycles[i] / (2 * np.pi * frequencies)).astype(int) + 1
        else:
            tap_length = np.rint(sfreq * windows_s[i]).astype(int)
        ft_half_support = tap_length // 2 + 1
        ft_support.append(radii + np.array([ft_half_support[band_index == b].max() for b in range(len(band_names))]))
        centers = np.rint(plan["axes"]["time"] * sfreq).astype(int)
        if probe:
            centers = centers[np.isin(centers, np.rint(PROBE_TIMES * sfreq).astype(int))]
        native.append(centers)

    common_radius = max(np.max(lfp_support), np.max(ft_support))
    centers = np.unique(np.concatenate(native))
    centers = centers[(centers >= common_radius) & (centers + common_radius < raw.n_times)]
    methods = [setting["method"] for setting in settings]
    resolutions = [setting["resolution_s"] for setting in settings]
    products = [setting.get("bandwidth_product", np.nan) for setting in settings]
    setting_ids = [
        f"{method}_{seconds:g}s" + (f"_p{product:g}" if np.isfinite(product) else "")
        for method, seconds, product in zip(methods, resolutions, products, strict=True)
    ]
    design = dict(
        sfreq=sfreq, full_frequencies=full_frequencies, frequencies_hz=frequencies,
        band_names=band_names, band_index=band_index, record_names=names,
        setting_ids=setting_ids, methods=methods, resolutions_s=resolutions, bandwidth_products=products,
        cycles=cycles, windows_s=windows_s, centers=centers,
        active_mask=np.stack([np.isin(centers, row) for row in native]), averaging_radii=averaging,
        lfp_support_radii=lfp_support, fieldtrip_support_radii=ft_support, common_radius_samples=int(common_radius),
    )
    data = output / "data"
    data.mkdir(parents=True)
    (data / "psi_protocol.json").write_text(json.dumps({"waveforms": str(waveforms), "coherence": config}, indent=2) + "\n")
    np.savez_compressed(data / "psi_design.npz", **design)
    savemat(data / "psi_fieldtrip_inputs.mat", {
        key: design[key] for key in (
            "sfreq", "frequencies_hz", "band_index", "centers", "active_mask", "cycles", "windows_s",
            "bandwidth_products", "averaging_radii",
        )
    } | {"record_names": names.astype(object)}, do_compression=True)
    print(f"Prepared {len(names)} waveforms, {len(settings)} spectral settings, {len(centers)} common-grid centers.", flush=True)


def _psi(coherency):
    return np.imag(np.sum(coherency[..., :-1].conj() * coherency[..., 1:], axis=-1))


def _estimate_record(waveforms, record, design, config, check):
    raw = _read_raw(waveforms, record)
    signal = raw.get_data(picks=["A", "B"])
    estimate = np.full((len(design["setting_ids"]), 2, len(design["band_names"]), len(design["centers"])), np.nan)
    max_difference = 0.0
    for setting_index, setting in enumerate(config["settings"]):
        active = design["active_mask"][setting_index]
        centers = design["centers"][active]
        a, b = _spectral_coefficients(signal, design, setting_index, slice(None))
        cross = (a * b.conj()).sum(axis=0)
        auto_a, auto_b = (np.square(np.abs(coefficients)).sum(axis=0) for coefficients in (a, b))
        for band in range(len(design["band_names"])):
            selected = design["band_index"] == band
            radii = np.full(selected.sum(), design["averaging_radii"][setting_index, band], dtype=int)
            cross_sum, power_a, power_b = (
                _averaged_spectra(array[selected], centers, radii) for array in (cross, auto_a, auto_b)
            )
            coherency = cross_sum / np.sqrt(power_a * power_b)
            forward = _psi(coherency.T)
            estimate[setting_index, 0, band, active] = forward
            estimate[setting_index, 1, band, active] = -forward
        if check:
            prepared = _plan(raw, config, setting, design["full_frequencies"])
            times = prepared["metadata"]["axes"]["time"]
            native = np.searchsorted(times, PROBE_TIMES)
            selected = np.searchsorted(design["centers"], np.rint(PROBE_TIMES * design["sfreq"]).astype(int))
            for band in range(len(design["band_names"])):
                task = next(task for task in prepared["tasks"] if task["band_index"] == band)
                _, indices, expected = _run_coherency_block(raw, **(task | {"time_indices": native}))
                np.testing.assert_array_equal(indices, native)
                actual = np.take(estimate[setting_index, :, band], selected, axis=-1)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
                max_difference = max(max_difference, float(np.max(np.abs(actual - expected))))
    return estimate, max_difference


def compute_lfp(output: Path, *, jobs: int):
    protocol, design = _load_design(output)
    waveforms = Path(protocol["waveforms"])
    config = protocol["coherence"]
    names = design["record_names"]
    values, checks = [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(_estimate_record, waveforms, name, design, config, i < 2) for i, name in enumerate(names)]
        for i, future in enumerate(futures, 1):
            estimate, check = future.result()
            values.append(estimate)
            checks.append(check)
            if i % 5 == 0 or i == len(names):
                print(f"LFP-TensorPipe PSI {i}/{len(names)} waveforms.", flush=True)
    np.savez_compressed(
        output / "data/psi_lfp_tensorpipe.npz", psi=np.stack(values, axis=1),
        production_max_abs_difference=max(checks), mne_release=version("mne"),
        mne_connectivity_release=version("mne-connectivity"),
    )


def compute_fieldtrip(output: Path, fieldtrip_root: Path):
    protocol, _ = _load_design(output)
    commit = subprocess.check_output(["git", "-C", str(fieldtrip_root), "rev-parse", "HEAD"], text=True).strip()
    matlab_dir = Path(__file__).resolve().parent
    arguments = [matlab_dir, fieldtrip_root, protocol["waveforms"], output, commit]
    quoted = ["'" + str(arg).replace("'", "''") + "'" for arg in arguments]
    command = f"restoredefaultpath; addpath({quoted[0]}); run_fieldtrip_psi({', '.join(quoted[1:])})"
    subprocess.run(["matlab", "-singleCompThread", "-batch", command], check=True)


def _truth(config, design):
    spec = BaseLfpSpec(
        sfreq=float(design["sfreq"]), channels=2, rms_uv=config["rms_uv"], exponent=config["background_exponent"],
        peaks=tuple(tuple(peak) for peak in config["peaks"]),
    )
    transition = np.asarray(config["transition_s"])
    plateaus = np.asarray([config["before_coupling"], config["after_coupling"]])
    times = design["centers"] / spec.sfreq
    schedule = coupling_schedule(times, transition, plateaus)
    absolute = []
    steady = []
    for band in range(len(design["band_names"])):
        f = design["frequencies_hz"][design["band_index"] == band]
        spectra = component_spectra(spec, f)
        delay = config["delay_samples"] / spec.sfreq
        absolute.append(_psi(coherency_truth(f, spectra, schedule, delay).T))
        steady.append(_psi(coherency_truth(f, spectra, plateaus.T, delay).T))
    return np.stack(absolute), np.stack(steady, axis=1)


def score(output: Path):
    protocol, design = _load_design(output)
    config = protocol["coherence"]
    data = output / "data"
    with np.load(data / "psi_lfp_tensorpipe.npz") as lfp:
        values_lfp = lfp["psi"]
        run = {key: lfp[key].item() for key in ("production_max_abs_difference", "mne_release", "mne_connectivity_release")}
    fieldtrip = loadmat(data / "psi_fieldtrip.mat")
    estimates = np.stack((values_lfp, fieldtrip["psi"]))
    run.update({key: fieldtrip[key].item() for key in (
        "fieldtrip_commit", "matlab_release", "fieldtrip_reduction_max_abs_difference",
    )})
    names = design["record_names"]
    seeds = [int(name.split("_")[0].split("-")[1]) for name in names[::2]]
    bands = design["band_names"]
    centers = design["centers"]
    left, right = np.rint(np.asarray(config["transition_s"]) * design["sfreq"]).astype(int)
    radius = int(design["common_radius_samples"])
    truth, plateau_truth = _truth(config, design)
    surfaces, steady, band_mae_rows, seed_rows, band_rows = [], [], [], [], []
    coverage = {}
    for i, setting in enumerate(design["setting_ids"]):
        native = design["active_mask"][i]
        samples = centers[native]
        states = (samples + radius < left, samples - radius >= right)
        values = np.take(estimates[:, i, :, 0], np.flatnonzero(native), axis=-1)
        valid = np.isfinite(values).all(axis=0)
        paired = np.where(valid[None], values, np.nan)
        coupled = paired[:, ::2]
        reference = truth[:, native]
        residuals = (coupled[0] - reference, coupled[1] - reference, coupled[0] - coupled[1])
        for comparison, residual in zip(COMPARISONS, residuals, strict=True):
            absolute = np.abs(residual)
            seed_rows.extend((setting, comparison, seed, mae)
                             for seed, mae in zip(seeds, _mean(absolute, axis=(1, 2)), strict=True))
            for state, mask in zip(STATES, states, strict=True):
                errors = _mean(absolute[..., mask], axis=-1)
                for seed, values_by_band in zip(seeds, errors, strict=True):
                    band_mae_rows.extend((setting, comparison, seed, state, band, mae)
                                         for band, mae in zip(bands, values_by_band, strict=True))
        for state, mask in zip(STATES, states, strict=True):
            matched_conditions = valid[::2, :, mask] & valid[1::2, :, mask]
            for tool, values_tool in zip(TOOLS, paired, strict=True):
                on = _mean(np.where(matched_conditions, values_tool[::2, :, mask], np.nan), axis=-1)
                off = _mean(np.where(matched_conditions, values_tool[1::2, :, mask], np.nan), axis=-1)
                for seed, c, n in zip(seeds, on, off, strict=True):
                    band_rows.extend((setting, state, tool, seed, band, coupled_value, independent)
                                     for band, coupled_value, independent in zip(bands, c, n, strict=True))

        surface = np.full((len(TOOLS), len(bands), len(centers)), np.nan)
        surface[..., native] = _mean(coupled, axis=1)
        surfaces.append(surface)
        steady.append(np.stack([_mean(_mean(coupled[..., mask], axis=-1), axis=1) for mask in states]))
        coverage[setting] = dict(
            coupled_paired_fraction=float(valid[::2].mean()), independent_paired_fraction=float(valid[1::2].mean()),
            center_count=int(native.sum()), steady_center_counts=[int(mask.sum()) for mask in states],
        )

    for stem, rows, columns in (
        ("seed_mae", seed_rows, ["setting", "comparison", "seed", "mae"]),
        ("seed_band_mae", band_mae_rows, ["setting", "comparison", "seed", "state", "band", "mae"]),
        ("seed_bands", band_rows, ["setting", "state", "tool", "seed", "band", "psi", "independent_psi"]),
    ):
        pd.DataFrame(rows, columns=columns).to_csv(data / f"psi_{stem}.csv", index=False)
    np.savez_compressed(
        data / "psi_surfaces.npz", times_s=centers / design["sfreq"], truth=truth, plateau_truth=plateau_truth,
        estimates=np.stack(surfaces), steady=np.stack(steady), transition_s=config["transition_s"],
        band_names=bands, setting_ids=design["setting_ids"], methods=design["methods"],
        resolutions_s=design["resolutions_s"], bandwidth_products=design["bandwidth_products"],
    )
    run.update(record_count=len(names), seed_count=len(seeds), coverage=coverage)
    (data / "psi_run.json").write_text(json.dumps(run, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "compute-lfp", "compute-fieldtrip", "score", "render"))
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fieldtrip-root", type=Path, default=DEFAULT_FIELDTRIP)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--probe", action="store_true", help="Prepare the first paired seed and three native centers.")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.action == "prepare":
        prepare(args.archive.resolve(), output, probe=args.probe)
    elif args.action == "compute-lfp":
        compute_lfp(output, jobs=args.jobs)
    elif args.action == "compute-fieldtrip":
        compute_fieldtrip(output, args.fieldtrip_root.resolve())
    elif args.action == "score":
        score(output)
    else:
        from .connectivity_psi_viz import render

        for file in render(output):
            print(file)


if __name__ == "__main__":
    main()
