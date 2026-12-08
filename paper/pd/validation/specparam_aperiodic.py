"""Score the SpecParam aperiodic fits against the calibrated stationary references."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat

from .spectral_paths import SPECPARAM_ARCHIVE
from .specparam_benchmark import (
    ABLATION_CASES, APERIODIC_PARAMETERS, COMPARISONS, CONDITIONS, INPUT_ARCHIVE, MODES,
    PLOT_TIME_S, RAMP_S, SCORE_FREQUENCY_SLICE, SEED_COUNT, SMOOTHING, STEADY_WINDOWS_S,
    fit_path, time_mask,
)
from .specparam_score import _divide


APERIODIC_ARCHIVE = "spectral_s3_aperiodic.npz"
STEADY_TABLE = "spectral_s3_aperiodic_steady.csv"
PARAMETERS = ("offset", "exponent", "knee", "knee_frequency", "floor")
DISPLAY_PARAMETERS = {
    "fixed": ("offset", "exponent"),
    "knee": ("offset", "exponent", "knee", "knee_frequency"),
    "fixed_floor": ("offset", "exponent", "floor"),
}
UNITS = ("dB", "unitless", "native", "Hz", "µV²/Hz")
ERROR_SCALE = np.array([10., 1., 1., 1., 1e12])
STEADY_COLUMNS = (
    "experiment", "mode", "method", "resolution_s", "bandwidth_product", "smoothing",
    "comparison", "state", "parameter", "units", "bias_mean", "bias_q25", "bias_median",
    "bias_q75", "mae_mean", "mae_q25", "mae_median", "mae_q75", "valid_seeds",
    "valid_columns", "shared_qc_columns", "source_qc_columns", "eligible_columns",
    "valid_fraction", "shared_qc_fraction", "source_qc_fraction",
)


def _true_parameters(inputs):
    times = inputs["times_s"]
    columns = [np.flatnonzero(time_mask(times, (begin, end)))[0]
               for _, begin, end in STEADY_WINDOWS_S]
    frequencies = inputs["frequencies_hz"]
    nominal_psd = inputs["nominal_aperiodic_psd"][..., columns]
    gains_squared = inputs["seed_voltage_gains"] ** 2
    exponent = inputs["state_exponents"]
    knee_frequency = inputs["knee_hz"].item()
    floor_crossover = inputs["floor_crossover_hz"].item()
    truth = np.full((len(MODES), SEED_COUNT, len(PARAMETERS), len(columns)), np.nan)
    for index, mode in enumerate(MODES):
        at_one_hz = nominal_psd[index, np.flatnonzero(frequencies == 1.).item()]
        if mode == "knee":
            knee = knee_frequency ** exponent
            amplitude = at_one_hz * (1 + knee)
            truth[index, :, PARAMETERS.index("knee")] = knee
            truth[index, :, PARAMETERS.index("knee_frequency")] = knee_frequency
            shape = 1 / (knee + frequencies[:, None] ** exponent)
        elif mode == "fixed_floor":
            floor_fraction = floor_crossover ** -exponent
            amplitude = at_one_hz / (1 + floor_fraction)
            truth[index, :, PARAMETERS.index("floor")] = gains_squared[index, :, None] * amplitude * floor_fraction
            shape = frequencies[:, None] ** -exponent + floor_fraction
        else:
            amplitude = at_one_hz
            shape = frequencies[:, None] ** -exponent
        np.testing.assert_allclose(amplitude * shape, nominal_psd[index], rtol=1e-12, atol=0)
        truth[index, :, PARAMETERS.index("offset")] = np.log10(gains_squared[index, :, None] * amplitude)
        truth[index, :, PARAMETERS.index("exponent")] = exponent
    return truth


def _read_fields(path, fields):
    if path.suffix == ".mat":
        return loadmat(path, squeeze_me=True, variable_names=fields)
    with np.load(path) as saved:
        return {field: saved[field] for field in fields}


def _load_fit(work, backend, case, mode, smoothing, times, archive, periodic_sources, backfill):
    periodic_path = fit_path(work, backend, case, mode, smoothing)
    path = fit_path(work, backend, case, mode, smoothing, aperiodic=backfill)
    records = _read_fields(path, ("parameters", "r_squared", "qc_pass", "times_s"))
    names = APERIODIC_PARAMETERS[mode]
    expected = (SEED_COUNT, len(times))
    if records["parameters"].shape != (SEED_COUNT, len(names), len(times)) or any(
        records[field].shape != expected for field in ("r_squared", "qc_pass")
    ):
        raise ValueError(f"Unexpected aperiodic fit dimensions in {path.name}.")
    np.testing.assert_allclose(records["times_s"], times, atol=1e-10, rtol=0)
    qc = records["qc_pass"].astype(bool, copy=False)
    stem = periodic_path.stem
    archive[f"{stem}_parameters"] = records["parameters"]
    archive[f"{stem}_r_squared"] = records["r_squared"]
    archive[f"{stem}_qc_pass"] = qc
    periodic_sources[stem] = (periodic_path, times)
    return _parameter_values(records["parameters"], mode), qc


def _parameter_values(native, mode):
    values = np.full((native.shape[0], len(PARAMETERS), native.shape[-1]), np.nan)
    values[:, [PARAMETERS.index(name) for name in APERIODIC_PARAMETERS[mode]]] = native
    if mode == "knee":
        knee = values[:, PARAMETERS.index("knee")]
        exponent = values[:, PARAMETERS.index("exponent")]
        defined = (knee >= 0) & (exponent > 0) & np.isfinite(knee) & np.isfinite(exponent)
        frequency = values[:, PARAMETERS.index("knee_frequency")]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            frequency[defined] = knee[defined] ** (1 / exponent[defined])
        frequency[~np.isfinite(frequency)] = np.nan
    return values


def _append_periodic(path, periodic_sources, archive, frequencies):
    # Read/write one fit at a time to avoid holding all seed TFRs in memory.
    with ZipFile(path, mode="a", compression=ZIP_DEFLATED, compresslevel=1) as bundle:
        for stem, (source, times) in periodic_sources.items():
            records = _read_fields(source, ("periodic_db", "times_s"))
            periodic = records["periodic_db"]
            if periodic.shape != (SEED_COUNT, len(frequencies), len(times)):
                raise ValueError(f"Unexpected periodic fit dimensions in {source.name}.")
            np.testing.assert_allclose(records["times_s"], times, atol=1e-10, rtol=0)
            np.testing.assert_array_equal(
                np.isfinite(periodic).all(axis=1), archive[f"{stem}_qc_pass"], err_msg=source.name,
            )
            with bundle.open(f"{stem}_periodic_db.npy", mode="w", force_zip64=True) as member:
                np.lib.format.write_array(member, periodic, allow_pickle=False)


def _seed_summary(values):
    finite = values[np.isfinite(values)]
    if not finite.size:
        return (np.nan,) * 4
    return (finite.mean(), *np.quantile(finite, [0.25, 0.5, 0.75]))


def paired_steady_mae(archive_path, cases):
    """Summarize paired Before/After MAE across seeds from the archived baseline fits."""
    rows = []
    with np.load(archive_path) as saved:
        for case in cases:
            times = saved["times_s"][saved["sampled"][case].astype(bool)]
            method, resolution, bandwidth = CONDITIONS[case]
            for mode_index, mode in enumerate(saved["modes"].tolist()):
                backends = ["lfp_tensorpipe"] if mode == "fixed_floor" else ["lfp_tensorpipe", "fieldtrip"]
                fits, masks = [], []
                for backend in backends:
                    stem = fit_path(Path("."), backend, case, mode, 0).stem
                    fits.append(_parameter_values(saved[f"{stem}_parameters"], mode))
                    masks.append(saved[f"{stem}_qc_pass"].astype(bool))
                shared = np.logical_and.reduce(masks)[:, None, :] & np.logical_and.reduce(np.isfinite(fits))
                targets = saved["truth_parameters"][mode_index]
                for comparison in ([0, 2] if len(fits) == 2 else [0]):
                    per_state = []
                    for state, (_, begin, end) in enumerate(STEADY_WINDOWS_S):
                        sel = time_mask(times, (begin, end))
                        reference = targets[:, :, state, None] if comparison == 0 else fits[1][:, :, sel]
                        delta = np.abs(fits[0][:, :, sel] - reference) * ERROR_SCALE[:, None]
                        valid = shared[:, :, sel]
                        per_state.append(_divide(np.where(valid, delta, 0.).sum(axis=-1), valid.sum(axis=-1)))
                    paired = (per_state[0] + per_state[1]) / 2
                    for name in DISPLAY_PARAMETERS[mode]:
                        _, q25, median, q75 = _seed_summary(paired[:, PARAMETERS.index(name)])
                        rows.append((mode, method, resolution, bandwidth, COMPARISONS[comparison],
                                     name, q25, median, q75))
    return pd.DataFrame(rows, columns=("mode", "method", "resolution_s", "bandwidth_product",
                                       "comparison", "parameter", "mae_q25", "mae_median", "mae_q75"))


def _score_group(deltas, fits, sources, comparison_names, times, mode, group, table):
    fitted = [fit[0] for fit in fits]
    quality = [fit[1] for fit in fits]
    outside_transition = ~time_mask(times, RAMP_S)
    common_qc = np.logical_and.reduce(quality) & outside_transition
    paired = common_qc[:, None] & np.logical_and.reduce([np.isfinite(values) for values in fitted])
    counts = paired.sum(axis=0)
    means, sems = [], []
    for delta, source_qc, label in zip(deltas, sources, comparison_names, strict=True):
        error = delta * ERROR_SCALE[:, None]
        errors = np.where(paired, error, 0.)
        mean = _divide(errors.sum(axis=0), counts)
        centered = np.where(paired, errors - mean, 0.)
        sem = np.sqrt(_divide((centered ** 2).sum(axis=0), counts * (counts - 1)))
        means.append(mean)
        sems.append(sem)
        for state, begin, end in STEADY_WINDOWS_S:
            selected = time_mask(times, (begin, end)) & outside_transition
            eligible = SEED_COUNT * int(selected.sum())
            joint_columns = int(common_qc[:, selected].sum())
            raw_columns = int(source_qc[:, selected].sum())
            phase_counts = paired[..., selected].sum(axis=-1)
            bias = _divide(errors[..., selected].sum(axis=-1), phase_counts)
            mae = _divide(np.abs(errors[..., selected]).sum(axis=-1), phase_counts)
            for name in DISPLAY_PARAMETERS[mode]:
                parameter = PARAMETERS.index(name)
                valid_columns = int(phase_counts[:, parameter].sum())
                table.writerow((
                    *group, label, state, name, UNITS[parameter],
                    *_seed_summary(bias[:, parameter]), *_seed_summary(mae[:, parameter]),
                    int(np.count_nonzero(phase_counts[:, parameter])),
                    valid_columns, joint_columns, raw_columns, eligible,
                    valid_columns / eligible, joint_columns / eligible, raw_columns / eligible,
                ))
    return np.array(means), np.array(sems), counts


def score(work: Path, output: Path, *, backfill=False):
    with np.load(work / INPUT_ARCHIVE) as inputs:
        selected = time_mask(inputs["times_s"], PLOT_TIME_S)
        times = inputs["times_s"][selected]
        sampled = inputs["sampled"][:, selected]
        frequencies = inputs["frequencies_hz"][SCORE_FREQUENCY_SLICE]
        truth = _true_parameters(inputs)
        np.testing.assert_array_equal(inputs["transition_s"], RAMP_S)
    phase = (times > RAMP_S[1]).astype(int)
    target = truth[..., phase]
    n_parameters = len(PARAMETERS)
    baseline_shape = (len(MODES), len(CONDITIONS), len(COMPARISONS), n_parameters, len(times))
    smoothing_shape = (len(ABLATION_CASES), len(SMOOTHING), n_parameters, len(times))
    baseline_mean = np.full(baseline_shape, np.nan)
    baseline_sem = np.full_like(baseline_mean, np.nan)
    baseline_counts = np.zeros((len(MODES), len(CONDITIONS), n_parameters, len(times)), dtype=np.uint8)
    smoothing_mean = np.full(smoothing_shape, np.nan)
    smoothing_sem = np.full_like(smoothing_mean, np.nan)
    smoothing_counts = np.zeros((len(ABLATION_CASES), n_parameters, len(times)), dtype=np.uint8)
    archive = {}
    periodic_sources = {}

    output.mkdir(parents=True, exist_ok=True)
    with (output / STEADY_TABLE).open("w", encoding="utf-8", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(STEADY_COLUMNS)
        for index, mode in enumerate(MODES):
            backends = ("lfp_tensorpipe",) if mode == "fixed_floor" else ("lfp_tensorpipe", "fieldtrip")
            for case, condition in enumerate(CONDITIONS):
                native = sampled[case]
                native_times = times[native]
                reference = target[index][..., native]
                fits = [_load_fit(work, backend, case, mode, 0, native_times, archive, periodic_sources, backfill)
                        for backend in backends]
                lfp, lfp_qc = fits[0]
                deltas = [lfp - reference]
                sources = [lfp_qc]
                if len(fits) == 2:
                    fieldtrip, ft_qc = fits[1]
                    deltas.extend((fieldtrip - reference, lfp - fieldtrip))
                    sources.extend((ft_qc, lfp_qc & ft_qc))
                group = ("baseline", mode, *condition, SMOOTHING[0])
                means, sems, counts = _score_group(
                    deltas, fits, sources, COMPARISONS[:len(deltas)], native_times, mode, group, table,
                )
                baseline_mean[index, case, :len(deltas)][..., native] = means
                baseline_sem[index, case, :len(deltas)][..., native] = sems
                baseline_counts[index, case][:, native] = counts

        for index, case in enumerate(ABLATION_CASES):
            native = sampled[case]
            native_times = times[native]
            reference = target[0][..., native]
            fits = [_load_fit(work, "lfp_tensorpipe", case, "fixed", setting, native_times,
                              archive, periodic_sources, backfill)
                    for setting in range(len(SMOOTHING))]
            for setting, (values, qc) in enumerate(fits):
                group = ("smoothing", "fixed", *CONDITIONS[case], SMOOTHING[setting])
                means, sems, counts = _score_group(
                    [values - reference], fits, [qc], COMPARISONS[:1], native_times, "fixed", group, table,
                )
                smoothing_mean[index, setting][:, native] = means[0]
                smoothing_sem[index, setting][:, native] = sems[0]
            smoothing_counts[index][:, native] = counts

    calibration_file = "lfp_tensorpipe_aperiodic_calibration.npz" if backfill else "lfp_tensorpipe_calibration.npz"
    with np.load(work / calibration_file) as calibration:
        versions = {name: calibration[name] for name in ("mne_version", "specparam_version")}
    archive_path = output / APERIODIC_ARCHIVE
    np.savez_compressed(
        archive_path, **archive, **versions, modes=MODES, parameters=PARAMETERS,
        units=UNITS, times_s=times, frequencies_hz=frequencies, sampled=sampled,
        transition_s=RAMP_S, truth_parameters=truth,
        methods=[method for method, _, _ in CONDITIONS], comparisons=COMPARISONS, smoothing=SMOOTHING,
        baseline_mean=baseline_mean, baseline_sem=baseline_sem, baseline_counts=baseline_counts,
        smoothing_mean=smoothing_mean, smoothing_sem=smoothing_sem, smoothing_counts=smoothing_counts,
    )
    _append_periodic(archive_path, periodic_sources, archive, frequencies)
    print(f"Scored aperiodic parameter recovery for all four SpecParam groups in {output}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score",))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=SPECPARAM_ARCHIVE / "data",
        help="Aperiodic score directory (default: %(default)s)",
    )
    parser.add_argument("--backfill", action="store_true", help="Join existing periodic fits with aperiodic-only fits")
    args = parser.parse_args()
    score(args.work, args.output, backfill=args.backfill)


if __name__ == "__main__":
    main()
