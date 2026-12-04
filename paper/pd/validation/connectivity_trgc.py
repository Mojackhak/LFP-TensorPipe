"""Compute and score the paired C1 TRGC benchmark on the archived waveforms."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

import mne
from mne.time_frequency import tfr_array_morlet, tfr_array_multitaper
import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat
import yaml

from lfptensorpipe.ground_truth.base_lfp import BaseLfpSpec
from lfptensorpipe.ground_truth.connectivity import component_spectra, coupling_schedule
from lfptensorpipe.lfp.connectivity.gc_csd import state_space_gc_from_csd
from lfptensorpipe.lfp.connectivity.grid import grid
from lfptensorpipe.lfp.connectivity.lag import gc_lag_step_ms, gc_order_for_lag

from .connectivity_benchmark import DEFAULT_FIELDTRIP, FREQUENCY_BATCH, _production_options
from .connectivity_stats import STATES, TOOLS


DEFAULT_ARCHIVE = Path("/Volumes/VAL/pd/summary/benchmarks/build_tensor/connectivity")
PAIRS = [("A", "B"), ("B", "A")]
TARGET_LAG_MS = 100.0
ROUND_MS = 50.0
REFERENCE_ORDER = 19
REFERENCE_LABEL = "TRGC reference"
COMPARISONS = ("LFP-TensorPipe − reference", "FieldTrip − reference", "LFP-TensorPipe − FieldTrip")


@dataclass(frozen=True)
class FrequencyGroup:
    output: np.ndarray
    fit: np.ndarray
    order: int
    analysis_radius: int
    input_radius: int


@dataclass(frozen=True)
class Setting:
    name: str
    options: dict
    cycles: np.ndarray
    centers: np.ndarray
    center_indices: np.ndarray
    groups: tuple[FrequencyGroup, ...]


def _read_raw(archive: Path, name: str):
    return mne.io.read_raw_fif(archive / "coherence" / "data" / "waveforms" / f"{name}.fif", verbose="ERROR")


def _design(archive: Path, *, probe: bool = False):
    data = archive / "coherence" / "data"
    config = yaml.safe_load((data / "coherence_protocol.yaml").read_text())["coherence"]
    with np.load(data / "coherence_design.npz") as source:
        freqs = source["frequencies_hz"]
        names = source["record_names"].tolist()
        cycles = source["cycles"]
    raw = _read_raw(archive, names[0])
    sfreq = raw.info["sfreq"]
    plans = []
    for spec in config["settings"]:
        mode = spec["method"]
        duration = spec["resolution_s"]
        product = spec.get("bandwidth_product", 4.0)
        options = _production_options(freqs, mode, duration, product, config["min_cycles"], spec["hop_s"])
        options.update(
            method="gc", pairs=PAIRS, ordered_pairs=True, multivariate=True,
            gc_lag_ms=TARGET_LAG_MS, group_by_samples=False, round_ms=ROUND_MS,
        )
        description, _ = grid(raw, **options, return_task_description=True)
        groups = []
        for group in description["groups"]:
            fit = group["call_frequency_indices"]
            support = group["support_geometry"]
            groups.append(FrequencyGroup(
                group["output_frequency_indices"], fit, gc_order_for_lag(TARGET_LAG_MS, freqs[fit]),
                support["analysis_radius_samples"], support["input_epoch_radius_samples"],
            ))
        name = f"{mode}_{duration:g}s"
        if mode == "multitaper":
            name += f"_p{product:g}"
        plans.append((name, options, np.rint(description["times"] * sfreq).astype(int), tuple(groups)))

    support = max(group.input_radius for _, _, _, groups in plans for group in groups)
    settings = []
    for index, (name, options, centers, groups) in enumerate(plans):
        keep = (centers >= support) & (centers + support < raw.n_times)
        if probe:
            keep &= np.isin(centers, np.rint(sfreq * np.array([30, 60, 90])).astype(int))
        settings.append(Setting(name, options, cycles[index], centers[keep], np.flatnonzero(keep), groups))
    return config, freqs, (names[:2] if probe else names), settings, support


def _window_csds(channels, sfreq, setting):
    """Use the same fully supported coefficients for overlapping native epochs."""
    freqs = setting.options["freqs"]
    mode = setting.options["spectral_mode"]
    csds = [np.empty((2, setting.centers.size, group.fit.size, 2, 2), complex) for group in setting.groups]
    for orientation, signal in enumerate((channels, channels[:, ::-1])):
        centers = setting.centers if orientation == 0 else channels.shape[-1] - 1 - setting.centers
        for first in range(0, freqs.size, FREQUENCY_BATCH):
            stop = first + FREQUENCY_BATCH
            block = slice(first, stop)
            tf_options = dict(n_cycles=setting.cycles[block], output="complex", n_jobs=1, verbose="ERROR")
            if mode == "morlet":
                a, b = tfr_array_morlet(signal[None], sfreq, freqs[block], zero_mean=False, **tf_options)[0]
                moments = np.stack((np.abs(a) ** 2, np.abs(b) ** 2, a * b.conj()))
            else:
                coeff, weights = tfr_array_multitaper(
                    signal[None], sfreq, freqs[block], zero_mean=True, return_weights=True,
                    time_bandwidth=setting.options["mt_time_bandwidth_product"], **tf_options,
                )
                a, b = coeff[0] * weights[None, :, :, None]
                moments = np.stack((
                    (np.abs(a) ** 2).sum(axis=0), (np.abs(b) ** 2).sum(axis=0), (a * b.conj()).sum(axis=0),
                )) * (2.0 / np.square(weights).sum(axis=0))[None, :, None]
            prefix = np.pad(np.cumsum(moments, axis=-1), ((0, 0), (0, 0), (1, 0)))
            for group, csd in zip(setting.groups, csds, strict=True):
                target = np.flatnonzero((group.fit >= first) & (group.fit < stop))
                local = group.fit[target] - first
                radius = group.analysis_radius
                samples = prefix[:, local]
                auto_a, auto_b, cross = (
                    (samples[..., centers + radius + 1] - samples[..., centers - radius]).transpose(0, 2, 1)
                    * (1e12 / (2 * radius + 1))
                )
                csd[orientation, :, target, 0, 0] = auto_a.real.T
                csd[orientation, :, target, 1, 1] = auto_b.real.T
                csd[orientation, :, target, 0, 1] = cross.T
                csd[orientation, :, target, 1, 0] = cross.conj().T
    return csds


def _contrast(gc):
    return (gc[0, 0] - gc[0, 1]) - (gc[1, 0] - gc[1, 1])


def _state_space(csd, order):
    n_times, n_freqs = csd.shape[1:3]
    a_to_b, b_to_a = state_space_gc_from_csd(csd.reshape(-1, n_freqs, 2, 2), n_lags=order)
    return np.stack((a_to_b.reshape(2, n_times, n_freqs), b_to_a.reshape(2, n_times, n_freqs)), axis=1)


def _verify(raw, setting, gc):
    errors = []
    sample_indices = np.flatnonzero(np.isin(raw.times[setting.centers], (30, 60, 90)))
    native = setting.center_indices[sample_indices]
    for orientation, method in enumerate(("gc", "gc_tr")):
        expected, _ = grid(raw, **(setting.options | {"method": method}), task_time_indices=native)
        expected = np.take(expected[0], native, axis=-1)
        actual = np.take(gc[orientation], sample_indices, axis=-1)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
        errors.append(float(np.nanmax(np.abs(actual - expected))))
    return max(errors)


def _compute_item(archive, work, setting, name, check):
    raw = _read_raw(archive, name)
    freqs = setting.options["freqs"]
    csds = _window_csds(raw.get_data(), raw.info["sfreq"], setting)
    gc = np.empty((2, 2, freqs.size, setting.centers.size))
    fieldtrip = []
    for group, csd in zip(setting.groups, csds, strict=True):
        output = np.searchsorted(group.fit, group.output)
        fit_gc = _state_space(csd, group.order)
        gc[:, :, group.output, :] = np.take(fit_gc, output, axis=-1).swapaxes(-1, -2)
        fieldtrip.append(dict(
            fit_hz=freqs[group.fit], output_index=group.output + 1, keep_index=output + 1,
            auto_a=csd[..., 0, 0].real.transpose(2, 1, 0),
            auto_b=csd[..., 1, 1].real.transpose(2, 1, 0),
            cross_ab=csd[..., 0, 1].transpose(2, 1, 0),
        ))
    if not np.isfinite(gc).all():
        raise ValueError(f"Non-finite LFP-TensorPipe GC in {setting.name}, {name}.")
    error = _verify(raw, setting, gc) if check else 0.0
    stem = work / f"{setting.name}_{name}"
    np.save(f"{stem}.npy", gc)
    savemat(f"{stem}.mat", dict(groups=np.asarray(fieldtrip, dtype=object), nfreq=freqs.size))
    return setting.name, name, error


def _settings_metadata(settings, freqs, sfreq):
    return [dict(
        name=setting.name, method=setting.options["spectral_mode"],
        resolution_s=setting.options["time_resolution_s"],
        bandwidth_product=setting.options["mt_time_bandwidth_product"],
        hop_s=setting.options["hop_s"], native_hop_s=round(sfreq * setting.options["hop_s"]) / sfreq,
        centers=setting.centers.tolist(),
        groups=[dict(
            output_hz=freqs[group.output].tolist(), fit_hz=freqs[group.fit].tolist(), order=group.order,
            gc_lag_effective_ms=group.order * gc_lag_step_ms(freqs[group.fit]),
            analysis_radius_samples=group.analysis_radius, input_radius_samples=group.input_radius,
        ) for group in setting.groups],
    ) for setting in settings]


def compute_lfp(archive: Path, output: Path, *, jobs: int, probe: bool = False):
    config, freqs, names, settings, support = _design(archive, probe=probe)
    work = output / "work"
    work.mkdir(parents=True)
    data = output / "data"
    data.mkdir()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pending = [pool.submit(_compute_item, archive, work, setting, name, index < 2)
                   for setting in settings for index, name in enumerate(names)]
        max_error = 0.0
        for index, job in enumerate(pending, 1):
            setting, name, error = job.result()
            max_error = max(max_error, error)
            if index == len(pending) or index % len(names) == 0:
                print(f"LFP-TensorPipe {index}/{len(pending)} {setting} through {name}; max check {max_error:.3g}", flush=True)
    manifest = dict(
        protocol=config, frequencies_hz=freqs.tolist(), record_names=names,
        settings=_settings_metadata(settings, freqs, config["sfreq_hz"]),
        gc_lag_ms=TARGET_LAG_MS, group_by_samples=False, round_ms=ROUND_MS,
        reference_order=REFERENCE_ORDER, common_radius_samples=support,
        mne_release=version("mne"), mne_connectivity_release=version("mne-connectivity"),
        production_max_difference=max_error,
    )
    (data / "trgc_run.json").write_text(json.dumps(manifest, indent=2) + "\n")


def compute_fieldtrip(output: Path, fieldtrip_root: Path):
    commit = subprocess.check_output(["git", "-C", str(fieldtrip_root), "rev-parse", "HEAD"], text=True).strip()
    matlab_runner = Path(__file__).with_name("run_fieldtrip_trgc.m")
    args = [matlab_runner.parent, fieldtrip_root, output, commit]
    quoted = ["'" + str(arg).replace("'", "''") + "'" for arg in args]
    command = f"restoredefaultpath; addpath({quoted[0]}); run_fieldtrip_trgc({', '.join(quoted[1:])})"
    subprocess.run(["matlab", "-singleCompThread", "-batch", command], check=True)


def _reference(config, freqs, times):
    spec = BaseLfpSpec(
        sfreq=config["sfreq_hz"], channels=2, rms_uv=config["rms_uv"],
        exponent=config["background_exponent"], peaks=tuple(tuple(peak) for peak in config["peaks"]),
    )
    plateau = np.asarray([config["before_coupling"], config["after_coupling"]])
    coefficients = coupling_schedule(times, np.asarray(config["transition_s"]), plateau)
    unique, inverse = np.unique(coefficients.T, axis=0, return_inverse=True)
    spectra = component_spectra(spec, freqs) * 1e12
    psd = spectra.sum(axis=0)
    cross = (unique @ spectra[1:]) * np.exp(2j * np.pi * freqs * config["delay_samples"] / spec.sfreq)
    csd = np.empty((len(unique), freqs.size, 2, 2), complex)
    csd[..., 0, 0] = psd
    csd[..., 1, 1] = psd
    csd[..., 0, 1] = cross
    csd[..., 1, 0] = cross.conj()
    nominal = _contrast(_state_space(np.stack((csd, csd.conj())), REFERENCE_ORDER))
    return nominal[inverse].T


def _setting_scores(output, setting, names, freqs, truth, states, bands):
    work = output / "work"
    collected = []
    residuals = []
    for name in names:
        stem = work / f"{setting['name']}_{name}"
        lfp_gc = np.load(f"{stem}.npy")
        fieldtrip = loadmat(f"{stem}.ft.mat")
        fieldtrip_gc = fieldtrip["gc"]
        collected.append(np.stack((_contrast(lfp_gc), _contrast(fieldtrip_gc))))
        residuals.append(fieldtrip["residual"])
    all_estimates = np.stack(collected, axis=1)
    common = np.all(np.isfinite(all_estimates), axis=0)
    paired = np.where(common, all_estimates, np.nan)
    coupled = paired[:, ::2]
    seed_ids = [int(name.split("_")[0].split("-")[1]) for name in names[::2]]
    errors = (coupled[0] - truth, coupled[1] - truth, coupled[0] - coupled[1])
    frequency_rows, seed_rows, band_rows = [], [], []
    for comparison, error in zip(COMPARISONS, errors, strict=True):
        for seed, value in zip(seed_ids, _mean(np.abs(error), axis=(1, 2)), strict=True):
            seed_rows.append((setting["name"], comparison, seed, value))
        for state, keep in zip(STATES, states, strict=True):
            mae = _mean(np.abs(error[..., keep]), axis=-1)
            for seed, values in zip(seed_ids, mae, strict=True):
                frequency_rows.extend((setting["name"], comparison, seed, state, f, value)
                                      for f, value in zip(freqs, values, strict=True))
    for tool, estimate in zip(TOOLS, paired, strict=True):
        for state, keep in zip(STATES, states, strict=True):
            for region, bounds in bands.items():
                bins = (freqs >= bounds[0]) & (freqs <= bounds[1])
                for seed, on, off in zip(seed_ids, estimate[::2], estimate[1::2], strict=True):
                    support = np.isfinite(on[bins][:, keep]) & np.isfinite(off[bins][:, keep])
                    on_score = _mean(np.where(support, on[bins][:, keep], np.nan))
                    off_score = _mean(np.where(support, off[bins][:, keep], np.nan))
                    band_rows.append((setting["name"], tool, seed, state, region, on_score, off_score))
    coverage = dict(
        valid_fieldtrip=float(np.isfinite(all_estimates[1]).mean()),
        valid_coupled=float(common[::2].mean()),
        max_finite_wilson_residual=float(np.max(np.stack(residuals), initial=0, where=np.isfinite(residuals))),
    )
    steady = np.stack([_mean(coupled[..., keep], axis=(1, 3)) for keep in states])
    return _mean(coupled, axis=1), steady, seed_rows, frequency_rows, band_rows, coverage


def _mean(values, axis=None):
    count = np.isfinite(values).sum(axis=axis)
    total = np.nansum(values, axis=axis)
    return np.divide(total, count, out=np.full_like(total, np.nan, dtype=float), where=count > 0)


def score(output: Path):
    data = output / "data"
    with (data / "trgc_run.json").open() as file:
        plan = json.load(file)
    config = plan["protocol"]
    sfreq = config["sfreq_hz"]
    freqs = np.asarray(plan["frequencies_hz"])
    settings = plan["settings"]
    names = plan["record_names"]
    centers = np.unique(np.concatenate([setting["centers"] for setting in settings]))
    radius = plan["common_radius_samples"]
    before, after = np.rint(np.asarray(config["transition_s"]) * sfreq).astype(int)
    times = centers / sfreq
    truth = _reference(config, freqs, times)
    plateau_truth = _reference(config, freqs, np.asarray([0, config["duration_s"]])).T
    surfaces, steady, frequency_rows, seed_rows, band_rows = [], [], [], [], []
    coverage = {}
    bands = config["beta_bands_hz"] | {"16 Hz": [16, 16], "25 Hz": [25, 25]}
    for setting in settings:
        native = np.asarray(setting["centers"])
        sampled = np.searchsorted(centers, native)
        states = (native + radius < before, native - radius >= after)
        estimate, spectra, seeds, frequency, band, valid = _setting_scores(
            output, setting, names, freqs, truth[:, sampled], states, bands,
        )
        displayed = np.full((len(TOOLS), freqs.size, times.size), np.nan)
        displayed[:, :, sampled] = estimate
        surfaces.append(displayed)
        steady.append(spectra)
        seed_rows.extend(seeds)
        frequency_rows.extend(frequency)
        band_rows.extend(band)
        coverage[setting["name"]] = valid

    for stem, rows, columns in (
        ("seed_mae", seed_rows, ["setting", "comparison", "seed", "mae"]),
        ("seed_frequency_mae", frequency_rows, ["setting", "comparison", "seed", "state", "frequency_hz", "mae"]),
        ("seed_bands", band_rows, ["setting", "tool", "seed", "state", "region", "trgc", "independent_trgc"]),
    ):
        pd.DataFrame(rows, columns=columns).to_csv(data / f"trgc_{stem}.csv", index=False)
    np.savez_compressed(
        data / "trgc_surfaces.npz", times_s=times, frequencies_hz=freqs, truth=truth, plateau_truth=plateau_truth,
        estimates=np.stack(surfaces), steady=np.stack(steady), transition_s=config["transition_s"],
        methods=[setting["method"] for setting in settings], setting_ids=[setting["name"] for setting in settings],
        resolutions_s=[setting["resolution_s"] for setting in settings],
        bandwidth_products=[setting["bandwidth_product"] for setting in settings],
    )
    (data / "trgc_coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("compute-lfp", "compute-fieldtrip", "score", "render"))
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fieldtrip-root", type=Path, default=DEFAULT_FIELDTRIP)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--probe", action="store_true", help="Check the first paired record at 30, 60, and 90 seconds.")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.action == "compute-lfp":
        compute_lfp(args.archive.resolve(), output, jobs=args.jobs, probe=args.probe)
    elif args.action == "compute-fieldtrip":
        compute_fieldtrip(output, args.fieldtrip_root.resolve())
    elif args.action == "score":
        score(output)
    else:
        from .connectivity_trgc_viz import render

        for figure in render(output):
            print(figure)


if __name__ == "__main__":
    main()
