"""Compute the matched Raw Power time-frequency power surfaces for the PD figures."""

from __future__ import annotations

import argparse
import csv
import subprocess
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import mne
import numpy as np
from scipy.io import loadmat, savemat

from lfptensorpipe.ground_truth.base_lfp import BaseLfpSpec, generate_base_lfp
from lfptensorpipe.ground_truth.common import build_fieldtrip_raw_struct, derive_rng
from lfptensorpipe.lfp.common.timefreq import compute_decimation
from lfptensorpipe.lfp.tfr.grid import grid

from .spectral_paths import RAW_POWER_ARCHIVE, RAW_POWER_TFR_FILENAME


SEED_ROOT = 20261130
SEED_COUNT = 20
WHITE_COUNT = 8
DURATION_S = 120.0
RMS_TARGET_UV = 8.0
CALIBRATION_BAND_HZ = (1.0, 100.0)
RAMP_S = (59.5, 60.5)
PLOT_TIME_S = (11.0, 109.0)
STEADY_GUARD_S = 10.7
MORLET_HOPS_S = {0.3: 0.025, 5.0: 0.25}
MULTITAPER_HOP_S = 0.05
FREQUENCIES_HZ = np.arange(2.0, 96.0)
CONDITIONS = (
    ("morlet", 0.3, None),
    ("morlet", 5.0, None),
    ("multitaper", 0.3, 4.0),
    ("multitaper", 0.3, 6.0),
    ("multitaper", 5.0, 4.0),
    ("multitaper", 5.0, 6.0),
)
TARGET_HOPS_S = tuple(
    MORLET_HOPS_S[duration] if method == "morlet" else MULTITAPER_HOP_S
    for method, duration, _ in CONDITIONS
)


def steady_windows_s(plot_window, transition):
    return (
        ("A", plot_window[0], round(transition[0] - STEADY_GUARD_S, 1)),
        ("B", round(transition[1] + STEADY_GUARD_S, 1), plot_window[1]),
    )


def _inputs():
    state_a = BaseLfpSpec(
        channels=1, rms_uv=RMS_TARGET_UV, exponent=1.5, calibration_hz=CALIBRATION_BAND_HZ
    )
    state_b = replace(
        state_a,
        exponent=2.0,
        peaks=((19.0, 2.0, 0.8), (30.0, 2.5, 0.6)),
    )
    fs = state_a.sfreq
    sample_times = np.arange(round(DURATION_S * fs)) / fs
    ramp = np.clip((sample_times - RAMP_S[0]) / (RAMP_S[1] - RAMP_S[0]), 0, 1)
    angle = np.pi * (1 - np.cos(np.pi * ramp)) / 4
    weight_a, weight_b = np.cos(angle), np.sin(angle)
    voltages = []
    for index in range(SEED_COUNT):
        signal_a = generate_base_lfp(
            state_a, DURATION_S, derive_rng(SEED_ROOT, "spectral_s1", index, "A")
        )[0]
        signal_b = generate_base_lfp(
            state_b, DURATION_S, derive_rng(SEED_ROOT, "spectral_s1", index, "B")
        )[0]
        voltages.append(weight_a * signal_a + weight_b * signal_b)
    voltages = np.asarray(voltages)
    freq_bins = np.fft.rfftfreq(sample_times.size, 1 / fs)
    low_hz, high_hz = CALIBRATION_BAND_HZ
    calibration_bins = (freq_bins >= low_hz) & (freq_bins <= high_hz)
    in_band = np.fft.irfft(
        np.fft.rfft(voltages, axis=-1) * calibration_bins, n=sample_times.size, axis=-1
    )
    voltage_gains = (RMS_TARGET_UV * 1e-6) / np.sqrt(np.mean(in_band**2, axis=-1))
    voltages *= voltage_gains[:, None]
    white = derive_rng(SEED_ROOT, "spectral_s1", "white").normal(
        size=(WHITE_COUNT, sample_times.size)
    )
    labels = [f"seed{index + 1:02d}" for index in range(SEED_COUNT)]
    labels += [f"white{index + 1:02d}" for index in range(WHITE_COUNT)]
    raw = mne.io.RawArray(
        np.vstack((voltages, white)),
        mne.create_info(labels, fs, ch_types="dbs"),
        verbose="ERROR",
    )
    impulse = np.zeros((1, sample_times.size))
    impulse[0, sample_times.size // 2] = 1.0
    impulse_raw = mne.io.RawArray(
        impulse, mne.create_info(["impulse"], fs, ch_types="dbs"), verbose="ERROR"
    )
    decimations = np.array([compute_decimation(fs, hop_s=hop)[0] for hop in TARGET_HOPS_S])
    probe_valid = (sample_times >= PLOT_TIME_S[0]) & (sample_times <= PLOT_TIME_S[1])
    probe_indices = np.flatnonzero(probe_valid)
    sampled = probe_indices[None, :] % decimations[:, None] == 0
    plotted = sampled.any(axis=0)
    time_indices = probe_indices[plotted]
    sampled = sampled[:, plotted]
    nominal_truth = (
        state_a.psd(FREQUENCIES_HZ)[:, None] * weight_a[time_indices] ** 2
        + state_b.psd(FREQUENCIES_HZ)[:, None] * weight_b[time_indices] ** 2
    )
    truth = voltage_gains[:, None, None] ** 2 * nominal_truth
    return raw, impulse_raw, time_indices, sampled, decimations, probe_valid, truth, voltage_gains


def _ltp_surfaces(raw, impulse_raw, case_indices, decimations, probe_valid):
    fs = raw.info["sfreq"]
    seed_powers, scales, white_ratios, cycles, windows = [], [], [], [], []
    for (method, duration, bandwidth), indices, decim in zip(
        CONDITIONS, case_indices, decimations, strict=True
    ):
        plot_columns = indices // decim
        kwargs = {
            "method": method,
            "freqs": FREQUENCIES_HZ,
            "time_resolution_s": duration,
            "mt_time_bandwidth_product": 4.0 if bandwidth is None else bandwidth,
            "n_jobs": 1,
        }
        raw_power, metadata = grid(raw, hop_s=None, decim=int(decim), **kwargs)
        impulse_power, _ = grid(impulse_raw, hop_s=None, decim=1, **kwargs)
        kernel_energy = impulse_power[0, 0][:, probe_valid].sum(axis=-1)
        scale = (2 / fs) / kernel_energy
        np.testing.assert_allclose(
            metadata["axes"]["time"][plot_columns], raw.times[indices],
            rtol=0, atol=1e-10,
        )
        np.testing.assert_array_equal(metadata["axes"]["freq"], FREQUENCIES_HZ)
        selected = raw_power[0][..., plot_columns]
        seed_powers.append(selected[:SEED_COUNT] * scale[:, None])
        white_ratios.append(
            selected[SEED_COUNT:].mean(axis=(0, 2)) * scale / (2 / fs)
        )
        params = metadata["params"]
        cycles.append(params["n_cycles"])
        windows.append(
            np.full(FREQUENCIES_HZ.shape, np.nan)
            if bandwidth is None
            else params["mt_effective_window_s"]
        )
        scales.append(scale)
        print(f"LFP-TensorPipe {method}, {duration:g} s, P={bandwidth}", flush=True)
    return (
        seed_powers, np.stack(scales), np.stack(white_ratios), np.stack(cycles), np.stack(windows)
    )


def _fieldtrip_surfaces(root, raw, impulse_raw, case_indices, probe_valid, cycles, windows):
    plot_times = np.empty(len(case_indices), dtype=object)
    for index, indices in enumerate(case_indices):
        plot_times[index] = raw.times[indices]
    with TemporaryDirectory(prefix="spectral-s1-") as temporary:
        input_path = Path(temporary) / "input.mat"
        output_path = Path(temporary) / "output.mat"
        savemat(
            input_path,
            {
                "records": build_fieldtrip_raw_struct(raw),
                "impulse": build_fieldtrip_raw_struct(impulse_raw),
                "frequencies": FREQUENCIES_HZ,
                "plot_times": plot_times,
                "probe_times": raw.times[probe_valid],
                "cycles": cycles,
                "windows": windows,
                "bandwidth_products": [
                    np.nan if bandwidth is None else bandwidth
                    for _, _, bandwidth in CONDITIONS
                ],
                "seed_count": SEED_COUNT,
            },
        )
        runner_directory = Path(__file__).resolve().parent
        quoted = [
            "'" + str(path).replace("'", "''") + "'"
            for path in (runner_directory, root, input_path, output_path)
        ]
        command = (
            f"restoredefaultpath; addpath({quoted[0]}); "
            f"run_fieldtrip_raw_power({', '.join(quoted[1:])})"
        )
        subprocess.run(["matlab", "-batch", command], cwd=temporary, check=True)
        return loadmat(output_path, squeeze_me=True)


def _write_seed_mae(output, times_s, sampled, truth, lfp_tensorpipe, fieldtrip):
    steady_windows = steady_windows_s(PLOT_TIME_S, RAMP_S)
    full_path = output / "spectral_s1_seed_mae.csv"
    frequency_path = output / "spectral_s1_seed_frequency_mae.csv"
    with (
        full_path.open("w", encoding="utf-8", newline="") as stream,
        frequency_path.open("w", encoding="utf-8", newline="") as frequency_stream,
    ):
        writer = csv.writer(stream)
        frequency_writer = csv.writer(frequency_stream)
        keys = ("method", "resolution_s", "bandwidth_product", "comparison", "seed")
        writer.writerow((*keys, "mae_db"))
        frequency_writer.writerow((*keys, "state", "frequency_hz", "mae_db"))
        for index, (method, resolution, product) in enumerate(CONDITIONS):
            native = sampled[index]
            times = times_s[native]
            powers = (truth[..., native], lfp_tensorpipe[index], fieldtrip[index])
            if any(power.shape != powers[0].shape for power in powers[1:]):
                raise ValueError("Seed-level estimates must match the Raw Power frequency and time grid.")
            if not all(np.all(np.isfinite(power) & (power > 0)) for power in powers):
                raise ValueError("Seed-level PSD must be finite and positive on the Raw Power grid.")
            truth_db, lfp_db, fieldtrip_db = (10 * np.log10(power) for power in powers)
            steady_masks = [
                (state, (times >= start) & (times <= end))
                for state, start, end in steady_windows
            ]
            for label, difference in (
                ("LFP-TensorPipe − truth", lfp_db - truth_db),
                ("FieldTrip − truth", fieldtrip_db - truth_db),
                ("LFP-TensorPipe − FieldTrip", lfp_db - fieldtrip_db),
            ):
                absolute = np.abs(difference)
                prefix = (method, resolution, product, label)
                for seed, mae in enumerate(absolute.mean(axis=(1, 2)), 1):
                    writer.writerow((*prefix, seed, mae))
                for state, mask in steady_masks:
                    by_frequency = absolute[..., mask].mean(axis=-1)
                    for seed, values in enumerate(by_frequency, 1):
                        frequency_writer.writerows(
                            (*prefix, seed, state, frequency_hz, mae)
                            for frequency_hz, mae in zip(FREQUENCIES_HZ, values, strict=True)
                        )


def compute(fieldtrip_root: Path, output: Path) -> Path:
    raw, impulse, indices, sampled, decimations, probe_valid, truth, voltage_gains = _inputs()
    case_indices = [indices[mask] for mask in sampled]
    ltp_seeds, ltp_scale, ltp_white, cycles, windows = _ltp_surfaces(
        raw, impulse, case_indices, decimations, probe_valid
    )
    fieldtrip = _fieldtrip_surfaces(
        fieldtrip_root.resolve(), raw, impulse, case_indices, probe_valid, cycles, windows
    )
    output.mkdir(parents=True, exist_ok=True)
    times_s = raw.times[indices]
    ft_seeds = fieldtrip["seed_psd"]
    _write_seed_mae(output, times_s, sampled, truth, ltp_seeds, ft_seeds)

    shape = (len(CONDITIONS), *truth.shape[1:])
    ltp_mean = np.full(shape, np.nan)
    ft_mean = np.full(shape, np.nan)
    for index, native in enumerate(sampled):
        ltp_mean[index][:, native] = ltp_seeds[index].mean(axis=0)
        ft_mean[index][:, native] = ft_seeds[index].mean(axis=0)

    destination = output / RAW_POWER_TFR_FILENAME
    np.savez_compressed(
        destination,
        frequencies_hz=FREQUENCIES_HZ,
        times_s=times_s,
        truth_psd=truth.mean(axis=0),
        lfp_tensorpipe_psd=ltp_mean,
        fieldtrip_psd=ft_mean,
        duration_s=DURATION_S,
        target_hops_s=TARGET_HOPS_S,
        effective_hops_s=decimations / raw.info["sfreq"],
        lfp_tensorpipe_scale=ltp_scale,
        fieldtrip_scale=fieldtrip["scales"],
        lfp_tensorpipe_white_ratio=ltp_white,
        fieldtrip_white_ratio=fieldtrip["white_ratios"],
        methods=[method for method, _, _ in CONDITIONS],
        resolutions_s=[duration for _, duration, _ in CONDITIONS],
        bandwidth_products=[
            np.nan if bandwidth is None else bandwidth
            for _, _, bandwidth in CONDITIONS
        ],
        cycles=cycles,
        windows_s=windows,
        seed_root=SEED_ROOT,
        seed_count=SEED_COUNT,
        white_count=WHITE_COUNT,
        sample_rate_hz=raw.info["sfreq"],
        rms_target_uv=RMS_TARGET_UV,
        calibration_band_hz=CALIBRATION_BAND_HZ,
        seed_voltage_gains=voltage_gains,
        transition_s=RAMP_S,
        mne_version=mne.__version__,
        fieldtrip_version=fieldtrip["fieldtrip_version"],
        matlab_release=fieldtrip["matlab_release"],
    )
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fieldtrip", required=True, type=Path)
    parser.add_argument(
        "--output", type=Path, default=RAW_POWER_ARCHIVE / "data",
        help="Calibrated score directory (default: %(default)s)",
    )
    args = parser.parse_args()
    print(compute(args.fieldtrip, args.output))


if __name__ == "__main__":
    main()
