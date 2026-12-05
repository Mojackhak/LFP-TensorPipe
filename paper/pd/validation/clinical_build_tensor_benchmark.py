"""Clinical cross-vendor Build Tensor benchmark against FieldTrip and Brainstorm."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Sequence

from joblib import Parallel, delayed
import mne
from mne.time_frequency import tfr_array_morlet, tfr_array_multitaper
import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat

from lfptensorpipe.ground_truth.common import build_fieldtrip_raw_struct
from lfptensorpipe.lfp.common.timefreq import (
    compute_decimation,
    morlet_n_cycles_from_time_fwhm,
    multitaper_fixed_p_parameters,
)
from lfptensorpipe.lfp.connectivity.gc_csd import state_space_gc_from_csd
from lfptensorpipe.lfp.connectivity.grid import grid as conn_grid
from lfptensorpipe.lfp.connectivity.lag import gc_lag_step_ms, gc_order_for_lag
from lfptensorpipe.lfp.psi.grid import (
    _prepare_grid as psi_prepare_grid,
    _run_coherency_block as psi_run_coherency_block,
)
from lfptensorpipe.lfp.runtime.tensor_helpers import (
    apply_dynamic_edge_mask_strict,
    compute_mask_radii_seconds,
)
from lfptensorpipe.lfp.tfr.decompose import decompose, make_gof_rsquared_masker
from lfptensorpipe.lfp.tfr.grid import grid as tfr_grid


DEFAULT_DERIVATIVES = Path("/Volumes/VAL/pd/derivatives/lfptensorpipe/sub-benchmark")
DEFAULT_OUTPUT = Path("/Volumes/VAL/pd/summary/benchmarks/build_tensor/clinical")
DEFAULT_FIELDTRIP = Path.home() / "Github/fieldtrip"
DEFAULT_BRAINSTORM = Path.home() / "Github/brainstorm3"

FREQUENCY_BATCH = 12
MIN_CYCLES = 3.0
FREQS_MAIN = np.arange(2.0, 76.0, 1.0)
FREQS_SPECPARAM_FIT = np.arange(1.0, 80.5, 0.5)
SPECPARAM_SCORE_SLICE = slice(2, 149)  # 2.0..75.0 Hz (147 bins)
FREQS_SPECPARAM_SCORE = FREQS_SPECPARAM_FIT[SPECPARAM_SCORE_SLICE]
SPECPARAM_FIT_SETTINGS = {
    "peak_width_limits": (2.0, 8.0),
    "max_n_peaks": 8,
    "min_peak_height": 0.15,
    "peak_threshold": 2.0,
}
SPECPARAM_QC_THRESHOLD = 0.6
PSI_BANDS = {"beta_low": [13.0, 20.0], "beta_high": [20.0, 35.0]}
PSI_BAND_NAMES = ("beta_low", "beta_high")
BETA_BAND_HZ = (13.0, 35.0)
TRGC_LAG_MS = 100.0
TRGC_ROUND_MS = 50.0
UNDIRECTED_FIELDTRIP_METRICS = ("coh", "imcoh_abs", "plv", "wpli")
UNDIRECTED_BRAINSTORM_METRICS = ("ciplv", "pli")
ALL_UNDIRECTED_METRICS = ("coh", "imcoh_abs", "plv", "ciplv", "pli", "wpli")
VENDOR_ORDER = ("Medtronic", "PINS", "SceneRay")

assert FREQS_SPECPARAM_SCORE[0] == 2.0 and FREQS_SPECPARAM_SCORE[-1] == 75.0


@dataclass(frozen=True)
class RecordSpec:
    record_id: str
    vendor: str
    condition_label: str


@dataclass(frozen=True)
class SettingSpec:
    setting_id: str
    label: str
    method: str
    resolution_s: float
    bandwidth_product: float | None
    hop_s: float


RECORD_SPECS: tuple[RecordSpec, ...] = (
    RecordSpec("Medtronic1", "Medtronic", "Stim OFF (250 Hz)"),
    RecordSpec("Medtronic2", "Medtronic", "Stim ON (250 Hz)"),
    RecordSpec("PINS1", "PINS", "Sync ON (260 Hz)"),
    RecordSpec("PINS2", "PINS", "Fixed OFF (500 Hz)"),
    RecordSpec("Sceneray1", "SceneRay", "Rest (418.4 Hz)"),
    RecordSpec("Sceneray2", "SceneRay", "Gait (418.4 Hz)"),
)

SETTINGS: tuple[SettingSpec, ...] = (
    SettingSpec("morlet_0p3s", "Morlet 0.3 s", "morlet", 0.3, None, 0.025),
    SettingSpec("multitaper_5s_p6", "Multitaper 5 s, P = 6", "multitaper", 5.0, 6.0, 0.250),
)

METRIC_METADATA: dict[str, dict[str, str]] = {
    "raw_power": {"label": "Raw Power", "family": "Raw Power", "units": "dB", "comparator": "FieldTrip"},
    "specparam_periodic": {"label": "SpecParam Periodic", "family": "SpecParam (fixed)", "units": "dB", "comparator": "FieldTrip"},
    "specparam_offset": {"label": "Aperiodic Offset", "family": "SpecParam (fixed)", "units": "dB", "comparator": "FieldTrip"},
    "specparam_exponent": {"label": "Aperiodic Exponent", "family": "SpecParam (fixed)", "units": "unitless", "comparator": "FieldTrip"},
    "coh": {"label": "Coherence", "family": "Connectivity", "units": "unitless", "comparator": "FieldTrip"},
    "imcoh_abs": {"label": "|ImCoh|", "family": "Connectivity", "units": "unitless", "comparator": "FieldTrip"},
    "plv": {"label": "PLV", "family": "Connectivity", "units": "unitless", "comparator": "FieldTrip"},
    "ciplv": {"label": "ciPLV", "family": "Connectivity", "units": "unitless", "comparator": "Brainstorm"},
    "pli": {"label": "PLI", "family": "Connectivity", "units": "unitless", "comparator": "Brainstorm"},
    "wpli": {"label": "wPLI", "family": "Connectivity", "units": "unitless", "comparator": "FieldTrip"},
    "psi_beta_low": {"label": "PSI (Low β)", "family": "Connectivity", "units": "unitless", "comparator": "FieldTrip"},
    "psi_beta_high": {"label": "PSI (High β)", "family": "Connectivity", "units": "unitless", "comparator": "FieldTrip"},
    "trgc": {"label": "TRGC", "family": "Connectivity", "units": "unitless", "comparator": "FieldTrip"},
}


def _parse_channel_hemisphere_and_order(vendor: str, channel: str) -> tuple[str, tuple[float, int, int, str]]:
    """Return hemisphere ('L' or 'R') and physical contact sort key for a clinical channel."""
    token = channel.strip()
    nums = [int(item) for item in re.findall(r"\d+", token)]
    if vendor == "Medtronic":
        upper = token.upper()
        if upper.endswith("_L") or upper.endswith("L"):
            hemi = "L"
        elif upper.endswith("_R") or upper.endswith("R"):
            hemi = "R"
        else:
            raise ValueError(f"Cannot infer Medtronic hemisphere for channel {channel!r}.")
        lo = min(nums) if nums else 0
        hi = max(nums) if nums else 0
        return hemi, (0.5 * (lo + hi), lo, hi, token)

    if len(nums) < 2:
        raise ValueError(f"Expected bipolar numeric contact channel for {vendor}, got {channel!r}.")
    lo, hi = min(nums), max(nums)
    if vendor == "PINS":
        if 1 <= lo and hi <= 4:
            hemi = "L"
        elif 5 <= lo and hi <= 8:
            hemi = "R"
        else:
            raise ValueError(f"PINS contacts out of expected 1-4 / 5-8 hemispheres: {channel!r}.")
    elif vendor == "SceneRay":
        if 0 <= lo and hi <= 7:
            hemi = "L"
        elif 8 <= lo and hi <= 15:
            hemi = "R"
        else:
            raise ValueError(f"SceneRay contacts out of expected 0-7 / 8-15 hemispheres: {channel!r}.")
    else:
        raise ValueError(f"Unsupported vendor: {vendor!r}.")
    return hemi, (0.5 * (lo + hi), lo, hi, token)


def select_clinical_pairs(vendor: str, channels: Sequence[str]) -> list[tuple[str, str]]:
    """Select ordered connectivity pairs: ipsilateral small->large, or L->R when single-channel/side."""
    left: list[tuple[tuple[float, int, int, str], str]] = []
    right: list[tuple[tuple[float, int, int, str], str]] = []
    for ch in channels:
        hemi, key = _parse_channel_hemisphere_and_order(vendor, ch)
        (left if hemi == "L" else right).append((key, ch))
    left.sort(key=lambda item: item[0])
    right.sort(key=lambda item: item[0])
    left_names = [ch for _, ch in left]
    right_names = [ch for _, ch in right]
    if len(left_names) >= 2 or len(right_names) >= 2:
        pairs: list[tuple[str, str]] = []
        for group in (left_names, right_names):
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    pairs.append((group[i], group[j]))
        return pairs
    if len(left_names) == 1 and len(right_names) == 1:
        return [(left_names[0], right_names[0])]
    raise ValueError(f"Insufficient channels for connectivity in {vendor}: {list(channels)}")


def pair_label(pair: tuple[str, str]) -> str:
    return f"{pair[0]}->{pair[1]}"


def _kernel_parameters(freqs: np.ndarray, setting: SettingSpec) -> tuple[np.ndarray, np.ndarray]:
    if setting.method == "morlet":
        cycles = morlet_n_cycles_from_time_fwhm(
            freqs, time_fwhm_s=setting.resolution_s, min_cycles=MIN_CYCLES
        )
        windows = np.full(freqs.shape, np.nan, dtype=float)
    else:
        cycles, windows, _, _ = multitaper_fixed_p_parameters(
            freqs,
            time_resolution_s=setting.resolution_s,
            mt_time_bandwidth_product=float(setting.bandwidth_product),
            mt_min_cycles=MIN_CYCLES,
        )
    return np.asarray(cycles, dtype=float), np.asarray(windows, dtype=float)


def _strict_mask(
    raw: mne.io.BaseRaw,
    times_s: np.ndarray,
    freqs: np.ndarray,
    names: Sequence[str | tuple[str, str]],
    radii_s: np.ndarray,
) -> np.ndarray:
    tensor = np.ones((1, len(names), len(freqs), len(times_s)), dtype=float)
    meta = {
        "axes": {
            "channel": list(names),
            "freq": np.asarray(freqs, dtype=float).tolist(),
            "time": np.asarray(times_s, dtype=float).tolist(),
        }
    }
    masked, _ = apply_dynamic_edge_mask_strict(
        raw=raw,
        tensor=tensor,
        metadata=meta,
        metric_label="clinical_benchmark",
        freqs_lookup=np.asarray(freqs, dtype=float).tolist(),
        radii_s=np.asarray(radii_s, dtype=float).tolist(),
        warn_fully_masked=False,
    )
    return np.isfinite(masked[0])


def _conn_options(freqs: np.ndarray, setting: SettingSpec, pairs: list[tuple[str, str]], method: Any) -> dict[str, Any]:
    return dict(
        freqs=freqs,
        method=method,
        pairs=pairs,
        spectral_mode=setting.method,
        time_resolution_s=setting.resolution_s,
        mt_time_bandwidth_product=float(setting.bandwidth_product or 4.0),
        min_cycles=MIN_CYCLES,
        mt_min_cycles=MIN_CYCLES,
        hop_s=setting.hop_s,
        outer_n_jobs=1,
    )


def _build_impulse_raw(sfreq: float, max_support_s: float) -> tuple[mne.io.RawArray, np.ndarray]:
    # Leave > max_support_s margin outside probe_valid on both ends so FieldTrip
    # wavelet/mtmconvol kernels remain strictly finite across every probe sample.
    probe_radius_s = float(np.ceil(max_support_s + 1.0))
    half_s = float(np.ceil(probe_radius_s + max_support_s + 2.0))
    n_samples = int(round(2.0 * half_s * sfreq)) + 1
    center = n_samples // 2
    impulse = np.zeros((1, n_samples), dtype=float)
    impulse[0, center] = 1.0
    raw = mne.io.RawArray(impulse, mne.create_info(["impulse"], sfreq, ch_types="dbs"), verbose="ERROR")
    probe_half = int(np.ceil(probe_radius_s * sfreq))
    valid = np.zeros(n_samples, dtype=bool)
    valid[max(0, center - probe_half) : min(n_samples, center + probe_half + 1)] = True
    return raw, valid


def _read_preprocessed_record(derivatives: Path, spec: RecordSpec) -> mne.io.BaseRaw:
    rec_dir = derivatives / spec.record_id / "preproc" / "finish"
    log_path = rec_dir / "lfptensorpipe_log.json"
    if not log_path.is_file() or not json.loads(log_path.read_text()).get("completed", False):
        raise RuntimeError(f"Record {spec.record_id} does not have a completed preproc finish log: {log_path}")
    raw = mne.io.read_raw_fif(rec_dir / "raw.fif", preload=True, verbose="ERROR")
    good_channels = [ch for ch in raw.ch_names if ch not in raw.info["bads"]]
    if len(good_channels) < 2:
        raise RuntimeError(f"Record {spec.record_id} has fewer than 2 usable channels.")
    return raw.pick(good_channels)


def prepare(derivatives: Path, output: Path) -> None:
    """Export matched double-precision clinical inputs, geometries, and strict masks."""
    data_dir = output / "data"
    wave_dir = data_dir / "waveforms"
    design_dir = data_dir / "designs"
    table_dir = output / "tables"
    for directory in (data_dir, wave_dir, design_dir, table_dir):
        directory.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    records_meta: list[dict[str, Any]] = []

    for spec in RECORD_SPECS:
        raw = _read_preprocessed_record(derivatives, spec)
        sfreq = float(raw.info["sfreq"])
        channels = list(raw.ch_names)
        pairs = select_clinical_pairs(spec.vendor, channels)
        pair_indices = np.array([[channels.index(a), channels.index(b)] for a, b in pairs], dtype=int)
        pair_labels = [pair_label(p) for p in pairs]

        # Export matched double-precision FIF and FieldTrip struct
        raw.save(wave_dir / f"{spec.record_id}.fif", fmt="double", overwrite=True, verbose="ERROR")
        max_support_s = max(
            float(np.max(compute_mask_radii_seconds(
                FREQS_SPECPARAM_FIT, method=s.method, time_resolution_s=s.resolution_s,
                min_cycles=MIN_CYCLES, max_cycles=None,
                mt_time_bandwidth_product=float(s.bandwidth_product or 4.0), mt_min_cycles=MIN_CYCLES,
            )))
            for s in SETTINGS
        )
        impulse_raw, probe_valid = _build_impulse_raw(sfreq, max_support_s)
        savemat(
            wave_dir / f"{spec.record_id}.mat",
            {
                "data": build_fieldtrip_raw_struct(raw),
                "impulse": build_fieldtrip_raw_struct(impulse_raw),
                "probe_times": impulse_raw.times[probe_valid],
                "sfreq": sfreq,
                "channels": np.asarray(channels, dtype=object),
                "pairs": np.asarray(pairs, dtype=object),
                "pair_indices_1based": pair_indices + 1,
            },
            do_compression=True,
        )

        rec_settings: dict[str, Any] = {}
        for setting in SETTINGS:
            decim, actual_hop_s = compute_decimation(sfreq, hop_s=setting.hop_s)
            centers = np.arange(0, raw.n_times, decim, dtype=int)
            times_s = centers / sfreq

            cycles_main, windows_main = _kernel_parameters(FREQS_MAIN, setting)
            cycles_sp, windows_sp = _kernel_parameters(FREQS_SPECPARAM_FIT, setting)

            # 1) Raw power strict mask
            radii_rp = compute_mask_radii_seconds(
                FREQS_MAIN, method=setting.method, time_resolution_s=setting.resolution_s,
                min_cycles=MIN_CYCLES, max_cycles=None,
                mt_time_bandwidth_product=float(setting.bandwidth_product or 4.0),
                mt_min_cycles=MIN_CYCLES,
            )
            mask_rp = _strict_mask(raw, times_s, FREQS_MAIN, channels, radii_rp)

            # 2) SpecParam 1-80 Hz strict mask (whole spectrum must be valid at a column)
            radii_sp = compute_mask_radii_seconds(
                FREQS_SPECPARAM_FIT, method=setting.method, time_resolution_s=setting.resolution_s,
                min_cycles=MIN_CYCLES, max_cycles=None,
                mt_time_bandwidth_product=float(setting.bandwidth_product or 4.0),
                mt_min_cycles=MIN_CYCLES,
            )
            mask_sp = _strict_mask(
                raw, times_s, FREQS_SPECPARAM_FIT[:1], channels, np.array([float(np.max(radii_sp))])
            )[:, 0, :]

            # 3) Undirected connectivity geometry & strict mask
            desc_c, _ = conn_grid(
                raw, **_conn_options(FREQS_MAIN, setting, pairs, "coh"), return_task_description=True
            )
            conn_avg = np.empty(FREQS_MAIN.size, dtype=int)
            conn_sup = np.empty(FREQS_MAIN.size, dtype=int)
            for grp in desc_c["groups"]:
                idx = grp["output_frequency_indices"]
                geom = grp["support_geometry"]
                conn_avg[idx] = geom["analysis_radius_samples"]
                conn_sup[idx] = geom["input_epoch_radius_samples"]
            mask_conn = _strict_mask(raw, times_s, FREQS_MAIN, pairs, conn_sup / sfreq)

            # 4) PSI geometry & strict mask
            psi_plan = psi_prepare_grid(
                raw,
                bands=PSI_BANDS,
                method=setting.method,
                pairs=pairs,
                time_resolution_s=setting.resolution_s,
                hop_s=setting.hop_s,
                freqs=FREQS_MAIN,
                min_cycles=MIN_CYCLES,
                mt_min_cycles=MIN_CYCLES,
                mt_time_bandwidth_product=float(setting.bandwidth_product or 4.0),
            )["metadata"]
            psi_freqs_by_band = psi_plan["params"]["frequencies_by_band"]
            psi_avg = np.array(
                [
                    psi_plan["params"]["coherency_params_by_band"][b]["window_group_counts"][0][
                        "analysis_radius_samples"
                    ]
                    for b in PSI_BAND_NAMES
                ],
                dtype=int,
            )
            psi_sup = np.array(
                [
                    psi_plan["params"]["coherency_params_by_band"][b]["window_group_counts"][0][
                        "input_epoch_radius_samples"
                    ]
                    for b in PSI_BAND_NAMES
                ],
                dtype=int,
            )
            psi_band_freq_indices = [
                np.flatnonzero(np.isin(FREQS_MAIN, psi_freqs_by_band[b])).astype(int)
                for b in PSI_BAND_NAMES
            ]
            mask_psi = _strict_mask(raw, times_s, np.array([16.0, 27.0]), pairs, psi_sup / sfreq)

            # 5) TRGC geometry & strict mask
            ordered_pairs_both = [p for pair in pairs for p in (pair, (pair[1], pair[0]))]
            desc_g, _ = conn_grid(
                raw,
                **(
                    _conn_options(FREQS_MAIN, setting, ordered_pairs_both, "gc")
                    | {
                        "ordered_pairs": True,
                        "multivariate": True,
                        "gc_lag_ms": TRGC_LAG_MS,
                        "group_by_samples": False,
                        "round_ms": TRGC_ROUND_MS,
                    }
                ),
                return_task_description=True,
            )
            trgc_sup = np.empty(FREQS_MAIN.size, dtype=int)
            trgc_groups_meta = []
            trgc_groups_mat = []
            for grp in desc_g["groups"]:
                out_idx = np.asarray(grp["output_frequency_indices"], dtype=int)
                fit_idx = np.asarray(grp["call_frequency_indices"], dtype=int)
                geom = grp["support_geometry"]
                order = int(gc_order_for_lag(TRGC_LAG_MS, FREQS_MAIN[fit_idx]))
                keep_pos = np.searchsorted(fit_idx, out_idx)
                trgc_sup[out_idx] = geom["input_epoch_radius_samples"]
                trgc_groups_meta.append(
                    {
                        "output_indices": out_idx.tolist(),
                        "fit_indices": fit_idx.tolist(),
                        "keep_positions": keep_pos.tolist(),
                        "order": order,
                        "gc_lag_effective_ms": float(order * gc_lag_step_ms(FREQS_MAIN[fit_idx])),
                        "analysis_radius_samples": int(geom["analysis_radius_samples"]),
                        "input_radius_samples": int(geom["input_epoch_radius_samples"]),
                    }
                )
                trgc_groups_mat.append(
                    {
                        "output_index": out_idx + 1,
                        "fit_index": fit_idx + 1,
                        "keep_index": keep_pos + 1,
                        "fit_hz": FREQS_MAIN[fit_idx],
                        "analysis_radius": int(geom["analysis_radius_samples"]),
                        "input_radius": int(geom["input_epoch_radius_samples"]),
                    }
                )
            mask_trgc = _strict_mask(raw, times_s, FREQS_MAIN, pairs, trgc_sup / sfreq)

            # Save setting x record design for Python and MATLAB
            np.savez_compressed(
                design_dir / f"{setting.setting_id}_{spec.record_id}.npz",
                sfreq=sfreq,
                n_times=raw.n_times,
                decim=decim,
                actual_hop_s=actual_hop_s,
                centers=centers,
                times_s=times_s,
                frequencies_main=FREQS_MAIN,
                frequencies_specparam_fit=FREQS_SPECPARAM_FIT,
                frequencies_specparam_score=FREQS_SPECPARAM_SCORE,
                cycles_main=cycles_main,
                windows_main=windows_main,
                cycles_sp=cycles_sp,
                windows_sp=windows_sp,
                channels=np.asarray(channels, dtype=object),
                pairs=np.asarray(pairs, dtype=object),
                pair_indices=pair_indices,
                pair_labels=np.asarray(pair_labels, dtype=object),
                mask_raw_power=mask_rp,
                mask_specparam=mask_sp,
                mask_conn=mask_conn,
                mask_psi=mask_psi,
                mask_trgc=mask_trgc,
                conn_averaging_radii=conn_avg,
                conn_support_radii=conn_sup,
                psi_averaging_radii=psi_avg,
                psi_support_radii=psi_sup,
                psi_band_low_indices=psi_band_freq_indices[0],
                psi_band_high_indices=psi_band_freq_indices[1],
                trgc_support_radii=trgc_sup,
                probe_valid=probe_valid,
            )
            savemat(
                design_dir / f"{setting.setting_id}_{spec.record_id}.mat",
                {
                    "record_id": spec.record_id,
                    "setting_id": setting.setting_id,
                    "method": setting.method,
                    "resolution_s": setting.resolution_s,
                    "bandwidth_product": np.nan if setting.bandwidth_product is None else float(setting.bandwidth_product),
                    "sfreq": sfreq,
                    "n_times": int(raw.n_times),
                    "centers": centers.astype(np.int64),
                    "times_s": times_s,
                    "frequencies_main": FREQS_MAIN,
                    "frequencies_sp": FREQS_SPECPARAM_FIT,
                    "cycles_main": cycles_main,
                    "windows_main": windows_main,
                    "cycles_sp": cycles_sp,
                    "windows_sp": windows_sp,
                    "pair_indices_1based": pair_indices + 1,
                    "mask_specparam": mask_sp.astype(np.uint8),
                    "mask_conn": mask_conn.astype(np.uint8),
                    "mask_psi": mask_psi.astype(np.uint8),
                    "mask_trgc": mask_trgc.astype(np.uint8),
                    "conn_averaging_radii": conn_avg.astype(np.int64),
                    "conn_support_radii": conn_sup.astype(np.int64),
                    "psi_averaging_radii": psi_avg.astype(np.int64),
                    "psi_support_radii": psi_sup.astype(np.int64),
                    "psi_band_low_1based": (psi_band_freq_indices[0] + 1).astype(np.int64),
                    "psi_band_high_1based": (psi_band_freq_indices[1] + 1).astype(np.int64),
                    "trgc_groups": np.asarray(trgc_groups_mat, dtype=object),
                    "specparam_qc_threshold": SPECPARAM_QC_THRESHOLD,
                    "specparam_peak_width_limits": np.asarray(SPECPARAM_FIT_SETTINGS["peak_width_limits"], dtype=float),
                    "specparam_max_n_peaks": float(SPECPARAM_FIT_SETTINGS["max_n_peaks"]),
                    "specparam_min_peak_height": float(SPECPARAM_FIT_SETTINGS["min_peak_height"]),
                    "specparam_peak_threshold": float(SPECPARAM_FIT_SETTINGS["peak_threshold"]),
                },
                do_compression=True,
            )
            rec_settings[setting.setting_id] = {
                "decim": int(decim),
                "actual_hop_s": float(actual_hop_s),
                "n_time_cols": int(centers.size),
                "trgc_groups": trgc_groups_meta,
                "raw_power_valid_pct": float(mask_rp.mean() * 100.0),
                "specparam_valid_pct": float(mask_sp.mean() * 100.0),
                "conn_valid_pct": float(mask_conn.mean() * 100.0),
                "psi_valid_pct": float(mask_psi.mean() * 100.0),
                "trgc_valid_pct": float(mask_trgc.mean() * 100.0),
            }

            manifest_rows.append(
                {
                    "record_id": spec.record_id,
                    "vendor": spec.vendor,
                    "condition": spec.condition_label,
                    "setting_id": setting.setting_id,
                    "sfreq_hz": sfreq,
                    "duration_s": round(raw.n_times / sfreq, 3),
                    "n_channels": len(channels),
                    "channels": ";".join(channels),
                    "n_pairs": len(pairs),
                    "pairs": ";".join(pair_labels),
                    "decim": decim,
                    "effective_hop_ms": round(actual_hop_s * 1000.0, 3),
                    "n_time_cols": int(centers.size),
                    "raw_power_valid_pct": round(float(mask_rp.mean() * 100.0), 2),
                    "specparam_valid_pct": round(float(mask_sp.mean() * 100.0), 2),
                    "conn_valid_pct": round(float(mask_conn.mean() * 100.0), 2),
                    "psi_valid_pct": round(float(mask_psi.mean() * 100.0), 2),
                    "trgc_valid_pct": round(float(mask_trgc.mean() * 100.0), 2),
                }
            )

        records_meta.append(
            {
                "record_id": spec.record_id,
                "vendor": spec.vendor,
                "condition_label": spec.condition_label,
                "sfreq": sfreq,
                "n_times": int(raw.n_times),
                "duration_s": float(raw.n_times / sfreq),
                "channels": channels,
                "pairs": [list(p) for p in pairs],
                "pair_labels": pair_labels,
                "settings": rec_settings,
            }
        )
        print(
            f"Prepared {spec.record_id} ({spec.vendor}, {sfreq:.1f} Hz, {len(channels)} ch, {len(pairs)} pairs).",
            flush=True,
        )

    protocol = {
        "derivatives_root": str(derivatives),
        "records": records_meta,
        "settings": [
            {
                "setting_id": s.setting_id,
                "label": s.label,
                "method": s.method,
                "resolution_s": s.resolution_s,
                "bandwidth_product": s.bandwidth_product,
                "hop_s": s.hop_s,
            }
            for s in SETTINGS
        ],
        "frequencies_main_hz": FREQS_MAIN.tolist(),
        "frequencies_specparam_fit_hz": FREQS_SPECPARAM_FIT.tolist(),
        "frequencies_specparam_score_hz": FREQS_SPECPARAM_SCORE.tolist(),
        "specparam_fit_settings": SPECPARAM_FIT_SETTINGS,
        "specparam_qc_threshold": SPECPARAM_QC_THRESHOLD,
        "psi_bands_hz": PSI_BANDS,
        "trgc_lag_ms": TRGC_LAG_MS,
        "trgc_round_ms": TRGC_ROUND_MS,
    }
    (data_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    pd.DataFrame(manifest_rows).to_csv(table_dir / "clinical_inputs_manifest.csv", index=False)


def _averaged_prefix(
    array: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute centered boxcar sums across the last axis without out-of-window spike cancellation."""
    n_rows, n_samples = array.shape
    out = np.full((n_rows, centers.size), np.nan, dtype=array.dtype)
    for row in range(n_rows):
        r = int(radii[row])
        sel = (centers - r >= 0) & (centers + r < n_samples)
        if valid_mask is not None:
            sel &= valid_mask[row]
        if not np.any(sel):
            continue
        c_sel = centers[sel]
        # Zero samples outside the union of requested windows so distant BAD spikes
        # cannot introduce floating-point cancellation into the prefix sum.
        diff_ev = np.zeros(n_samples + 1, dtype=np.int32)
        np.add.at(diff_ev, c_sel - r, 1)
        np.add.at(diff_ev, c_sel + r + 1, -1)
        used = np.cumsum(diff_ev[:-1]) > 0
        row_clean = np.where(used, array[row], 0)
        prefix = np.empty(n_samples + 1, dtype=array.dtype)
        prefix[0] = 0
        np.cumsum(row_clean, out=prefix[1:])
        out[row, sel] = prefix[c_sel + r + 1] - prefix[c_sel - r]
    return out


def _spectral_coeffs_all_channels(
    signals: np.ndarray,
    sfreq: float,
    freqs: np.ndarray,
    cycles: np.ndarray,
    setting: SettingSpec,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return complex spectral coefficients shaped (n_tapers, n_ch, n_freq, n_time) and weights."""
    if setting.method == "morlet":
        coeff = tfr_array_morlet(
            signals[None], sfreq, freqs, n_cycles=cycles, output="complex", zero_mean=False, n_jobs=1, verbose="ERROR"
        )[0]
        return coeff[None], None
    coeff, weights = tfr_array_multitaper(
        signals[None],
        sfreq,
        freqs,
        n_cycles=cycles,
        time_bandwidth=float(setting.bandwidth_product),
        output="complex",
        zero_mean=True,
        return_weights=True,
        n_jobs=1,
        verbose="ERROR",
    )
    # coeff shape: (1, n_ch, n_tapers, n_freq, n_time); weights shape: (n_tapers, n_freq)
    weighted = np.transpose(coeff[0], (1, 0, 2, 3)) * weights[:, None, :, None]
    return weighted, weights


def _bound_wpli(values: np.ndarray) -> np.ndarray:
    roundoff = (values > 1.0) & (values <= 1.0 + 1e-10)
    values[roundoff] = 1.0
    return values


def _fit_specparam_channel(
    psd_ch: np.ndarray,
    valid_cols: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit SpecParam fixed mode on unmasked columns of a single channel."""
    n_t = psd_ch.shape[1]
    periodic_db = np.full((FREQS_SPECPARAM_SCORE.size, n_t), np.nan, dtype=float)
    params_out = np.full((2, n_t), np.nan, dtype=float)
    r_squared = np.full(n_t, np.nan, dtype=float)
    qc_pass = np.zeros(n_t, dtype=bool)
    cols = np.flatnonzero(valid_cols & np.all(np.isfinite(psd_ch) & (psd_ch > 0), axis=0))
    if cols.size == 0:
        return periodic_db, params_out, r_squared, qc_pass
    sub_psd = psd_ch[:, cols]
    aperiodic, periodic, _, params, metadata = decompose(
        sub_psd[None, None],
        FREQS_SPECPARAM_FIT,
        freq_range=(float(FREQS_SPECPARAM_FIT[0]), float(FREQS_SPECPARAM_FIT[-1])),
        aperiodic_mode="fixed",
        **SPECPARAM_FIT_SETTINGS,
    )
    names = metadata["axes"]["freq"]
    r2 = params[0, 0, names.index("gof_rsquared")]
    native = params[0, 0, [names.index("offset"), names.index("exponent")]]
    scored_per = periodic[0, 0, SPECPARAM_SCORE_SLICE]
    passed = (
        np.isfinite(r2)
        & (r2 >= SPECPARAM_QC_THRESHOLD)
        & np.all(np.isfinite(native), axis=0)
        & np.all(np.isfinite(scored_per) & (scored_per > 0), axis=0)
    )
    if np.any(passed):
        offset, exponent = native[:, passed]
        recon = offset - exponent * np.log10(FREQS_SPECPARAM_FIT[:, None])
        np.testing.assert_allclose(recon, np.log10(aperiodic[0, 0][:, passed]), atol=1e-9, rtol=0)
    masked_per = make_gof_rsquared_masker(params, metadata, SPECPARAM_QC_THRESHOLD)(periodic)
    per_db = np.full((FREQS_SPECPARAM_SCORE.size, cols.size), np.nan, dtype=float)
    if np.any(passed):
        per_db[:, passed] = 10.0 * np.log10(masked_per[0, 0, SPECPARAM_SCORE_SLICE][:, passed])
    periodic_db[:, cols] = per_db
    params_out[:, cols] = native
    r_squared[cols] = r2
    qc_pass[cols] = passed
    return periodic_db, params_out, r_squared, qc_pass


def _compute_trgc_pair_lfp(
    pair_idx: int,
    a_idx: int,
    b_idx: int,
    signals: np.ndarray,
    sfreq: float,
    setting: SettingSpec,
    cycles_main: np.ndarray,
    centers: np.ndarray,
    trgc_groups: list[dict[str, Any]],
    valid_cols: np.ndarray,
) -> tuple[int, np.ndarray]:
    """Compute LFP-TensorPipe state-space TRGC (A->B) on unmasked columns for one pair."""
    n_t = centers.size
    out_trgc = np.full((FREQS_MAIN.size, n_t), np.nan, dtype=float)
    pair_sig = signals[[a_idx, b_idx]]
    n_samples = pair_sig.shape[-1]
    group_cols = [
        np.flatnonzero(
            np.any(valid_cols[grp["output_indices"]], axis=0)
            & (centers >= grp["input_radius_samples"])
            & (centers < n_samples - grp["input_radius_samples"])
        )
        for grp in trgc_groups
    ]
    if not any(cols.size for cols in group_cols):
        return pair_idx, out_trgc
    csds = [
        np.empty((2, cols.size, len(grp["fit_indices"]), 2, 2), dtype=complex)
        for grp, cols in zip(trgc_groups, group_cols, strict=True)
    ]
    for orientation, sig in enumerate((pair_sig, pair_sig[:, ::-1])):
        oriented_centers = centers if orientation == 0 else (n_samples - 1 - centers)
        for first in range(0, FREQS_MAIN.size, FREQUENCY_BATCH):
            stop = min(first + FREQUENCY_BATCH, FREQS_MAIN.size)
            block = slice(first, stop)
            coeff, weights = _spectral_coeffs_all_channels(
                sig, sfreq, FREQS_MAIN[block], cycles_main[block], setting
            )
            a_c, b_c = coeff[:, 0], coeff[:, 1]
            moments = np.stack(
                (
                    (np.abs(a_c) ** 2).sum(axis=0),
                    (np.abs(b_c) ** 2).sum(axis=0),
                    (a_c * b_c.conj()).sum(axis=0),
                )
            )
            if weights is not None:
                moments *= (2.0 / np.square(weights).sum(axis=0))[None, :, None]
            for grp, cols, csd in zip(trgc_groups, group_cols, csds, strict=True):
                if not cols.size:
                    continue
                c_use = oriented_centers[cols]
                fit_arr = np.asarray(grp["fit_indices"], dtype=int)
                target = np.flatnonzero((fit_arr >= first) & (fit_arr < stop))
                if target.size == 0:
                    continue
                local = fit_arr[target] - first
                radius = int(grp["analysis_radius_samples"])
                # Zero out samples outside active TRGC windows so distant BAD spikes do not corrupt cumsum
                diff_ev = np.zeros(n_samples + 1, dtype=np.int32)
                np.add.at(diff_ev, c_use - radius, 1)
                np.add.at(diff_ev, c_use + radius + 1, -1)
                used = np.cumsum(diff_ev[:-1]) > 0
                clean_mom = np.where(used[None, None, :], moments[:, local, :], 0)
                prefix = np.pad(np.cumsum(clean_mom, axis=-1), ((0, 0), (0, 0), (1, 0)))
                auto_a, auto_b, cross = (
                    (prefix[..., c_use + radius + 1] - prefix[..., c_use - radius]).transpose(0, 2, 1)
                    * (1e12 / (2 * radius + 1))
                )
                csd[orientation, :, target, 0, 0] = auto_a.real.T
                csd[orientation, :, target, 1, 1] = auto_b.real.T
                csd[orientation, :, target, 0, 1] = cross.T
                csd[orientation, :, target, 1, 0] = cross.conj().T

    for grp, cols, csd in zip(trgc_groups, group_cols, csds, strict=True):
        if not cols.size:
            continue
        out_idx = np.asarray(grp["output_indices"], dtype=int)
        keep = np.asarray(grp["keep_positions"], dtype=int)
        n_times_act, n_fit = csd.shape[1:3]
        a_to_b, b_to_a = state_space_gc_from_csd(
            csd.reshape(-1, n_fit, 2, 2), n_lags=int(grp["order"])
        )
        fit_gc = np.stack(
            (a_to_b.reshape(2, n_times_act, n_fit), b_to_a.reshape(2, n_times_act, n_fit)),
            axis=1,
        )
        gc = np.take(fit_gc, keep, axis=-1).swapaxes(-1, -2)
        contrast = (gc[0, 0] - gc[0, 1]) - (gc[1, 0] - gc[1, 1])
        cells = np.ix_(out_idx, cols)
        out_trgc[cells] = np.where(valid_cols[cells], contrast, np.nan)
    return pair_idx, out_trgc


def compute_lfp(output: Path, *, workers: int) -> None:
    """Compute all LFP-TensorPipe clinical estimates with production spot-checks."""
    data_dir = output / "data"
    lfp_dir = data_dir / "lfp"
    lfp_dir.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((data_dir / "protocol.json").read_text())
    checks: dict[str, Any] = {
        "mne": version("mne"),
        "mne_connectivity": version("mne-connectivity"),
        "specparam": version("specparam"),
        "production_checks": {},
    }

    for setting in SETTINGS:
        for rec_meta in protocol["records"]:
            rec_id = rec_meta["record_id"]
            raw = mne.io.read_raw_fif(data_dir / "waveforms" / f"{rec_id}.fif", preload=True, verbose="ERROR")
            design = dict(np.load(data_dir / "designs" / f"{setting.setting_id}_{rec_id}.npz", allow_pickle=True))
            sfreq = float(design["sfreq"])
            decim = int(design["decim"])
            centers = design["centers"]
            times_s = design["times_s"]
            cycles_main = design["cycles_main"]
            pair_indices = design["pair_indices"]
            pairs = [tuple(p) for p in rec_meta["pairs"]]
            signals = raw.get_data()
            max_sup_s = float(np.max(compute_mask_radii_seconds(
                FREQS_SPECPARAM_FIT, method=setting.method, time_resolution_s=setting.resolution_s,
                min_cycles=MIN_CYCLES, max_cycles=None,
                mt_time_bandwidth_product=float(setting.bandwidth_product or 4.0), mt_min_cycles=MIN_CYCLES,
            )))
            impulse_raw, probe_valid = _build_impulse_raw(sfreq, max_sup_s)

            # 1) Raw Power (2-75 Hz)
            tfr_kwargs = dict(
                method=setting.method,
                time_resolution_s=setting.resolution_s,
                mt_time_bandwidth_product=float(setting.bandwidth_product or 4.0),
                min_cycles=MIN_CYCLES,
                mt_min_cycles=MIN_CYCLES,
                n_jobs=1,
            )
            rp_raw, rp_meta = tfr_grid(raw, freqs=FREQS_MAIN, hop_s=None, decim=decim, **tfr_kwargs)
            imp_rp, _ = tfr_grid(impulse_raw, freqs=FREQS_MAIN, hop_s=None, decim=1, **tfr_kwargs)
            scale_rp = (2.0 / sfreq) / imp_rp[0, 0][:, probe_valid].sum(axis=-1)
            np.testing.assert_allclose(rp_meta["axes"]["time"], times_s, rtol=0, atol=1e-10)
            raw_power_psd = rp_raw[0] * scale_rp[:, None]

            # 2) SpecParam fixed (1-80 Hz fit -> 2-75 Hz output)
            sp_raw, sp_meta = tfr_grid(raw, freqs=FREQS_SPECPARAM_FIT, hop_s=None, decim=decim, **tfr_kwargs)
            imp_sp, _ = tfr_grid(impulse_raw, freqs=FREQS_SPECPARAM_FIT, hop_s=None, decim=1, **tfr_kwargs)
            scale_sp = (2.0 / sfreq) / imp_sp[0, 0][:, probe_valid].sum(axis=-1)
            np.testing.assert_allclose(sp_meta["axes"]["time"], times_s, rtol=0, atol=1e-10)
            sp_psd = sp_raw[0] * scale_sp[:, None]
            mask_sp = design["mask_specparam"]
            sp_results = Parallel(n_jobs=min(workers, len(rec_meta["channels"])))(
                delayed(_fit_specparam_channel)(sp_psd[ch_i], mask_sp[ch_i])
                for ch_i in range(len(rec_meta["channels"]))
            )
            sp_periodic_db = np.stack([r[0] for r in sp_results], axis=0)
            sp_params = np.stack([r[1] for r in sp_results], axis=0)
            sp_r2 = np.stack([r[2] for r in sp_results], axis=0)
            sp_qc = np.stack([r[3] for r in sp_results], axis=0)

            # 3) Undirected connectivity (6 metrics) + PSI (2 beta bands)
            n_pairs = len(pairs)
            undirected = {
                m: np.full((n_pairs, FREQS_MAIN.size, centers.size), np.nan, dtype=float)
                for m in ALL_UNDIRECTED_METRICS
            }
            conn_avg = design["conn_averaging_radii"]
            conn_sup = design["conn_support_radii"]
            psi_avg = design["psi_averaging_radii"]
            psi_band_indices = (design["psi_band_low_indices"], design["psi_band_high_indices"])
            psi_out = np.full((n_pairs, 2, centers.size), np.nan, dtype=float)

            # Accumulate cross/auto for PSI band frequencies as we sweep main frequencies
            psi_needed = np.unique(np.concatenate(psi_band_indices))
            psi_pos = {int(f_i): idx for idx, f_i in enumerate(psi_needed)}
            psi_cross = np.empty((n_pairs, psi_needed.size, signals.shape[-1]), dtype=complex)
            psi_auto_a = np.empty((n_pairs, psi_needed.size, signals.shape[-1]), dtype=float)
            psi_auto_b = np.empty((n_pairs, psi_needed.size, signals.shape[-1]), dtype=float)

            for first in range(0, FREQS_MAIN.size, FREQUENCY_BATCH):
                stop = min(first + FREQUENCY_BATCH, FREQS_MAIN.size)
                block = slice(first, stop)
                coeff, _ = _spectral_coeffs_all_channels(
                    signals, sfreq, FREQS_MAIN[block], cycles_main[block], setting
                )
                auto_all = (coeff.real**2 + coeff.imag**2).sum(axis=0)  # (n_ch, n_blk, n_samp)
                radii_blk = conn_avg[block]
                sup_blk = conn_sup[block]
                inside = (centers[None, :] - sup_blk[:, None] >= 0) & (
                    centers[None, :] + sup_blk[:, None] < signals.shape[-1]
                )
                count = (2 * radii_blk + 1)[:, None]
                mask_conn_blk = design["mask_conn"][:, block, :]
                for p_i, (a_i, b_i) in enumerate(pair_indices):
                    vm = inside & mask_conn_blk[p_i]
                    cross = (coeff[:, a_i] * coeff[:, b_i].conj()).sum(axis=0)
                    auto_a = auto_all[a_i]
                    auto_b = auto_all[b_i]
                    cross_sum = _averaged_prefix(cross, centers, radii_blk, vm)
                    pow_a = _averaged_prefix(auto_a, centers, radii_blk, vm)
                    pow_b = _averaged_prefix(auto_b, centers, radii_blk, vm)
                    denom = np.sqrt(pow_a * pow_b)
                    undirected["coh"][p_i, block] = np.where(vm, np.abs(cross_sum) / denom, np.nan)
                    undirected["imcoh_abs"][p_i, block] = np.where(vm, np.abs(cross_sum.imag) / denom, np.nan)
                    unit = np.where(np.abs(cross) > 0, cross / np.abs(cross), 0.0 + 0.0j)
                    phase = _averaged_prefix(unit, centers, radii_blk, vm) / count
                    undirected["plv"][p_i, block] = np.where(vm, np.abs(phase), np.nan)
                    undirected["ciplv"][p_i, block] = np.where(
                        vm, np.abs(phase.imag) / np.sqrt(np.maximum(1.0 - phase.real**2, 0.0)), np.nan
                    )
                    undirected["pli"][p_i, block] = np.where(
                        vm, np.abs(_averaged_prefix(np.sign(cross.imag), centers, radii_blk, vm)) / count, np.nan
                    )
                    wpli_vals = _bound_wpli(
                        np.abs(cross_sum.imag) / _averaged_prefix(np.abs(cross.imag), centers, radii_blk, vm)
                    )
                    undirected["wpli"][p_i, block] = np.where(vm, wpli_vals, np.nan)
                    for local_k, global_f in enumerate(range(first, stop)):
                        if global_f in psi_pos:
                            k_psi = psi_pos[global_f]
                            psi_cross[p_i, k_psi] = cross[local_k]
                            psi_auto_a[p_i, k_psi] = auto_a[local_k]
                            psi_auto_b[p_i, k_psi] = auto_b[local_k]

            for b_idx, f_indices in enumerate(psi_band_indices):
                local_sel = [psi_pos[int(fi)] for fi in f_indices]
                r_band = int(psi_avg[b_idx])
                sup_band = int(design["psi_support_radii"][b_idx])
                inside_psi = (centers - sup_band >= 0) & (centers + sup_band < signals.shape[-1])
                radii_vec = np.full(len(local_sel), r_band, dtype=int)
                for p_i in range(n_pairs):
                    vm_psi = np.broadcast_to(inside_psi & design["mask_psi"][p_i, b_idx], (len(local_sel), centers.size))
                    cs = _averaged_prefix(psi_cross[p_i, local_sel], centers, radii_vec, vm_psi)
                    pa = _averaged_prefix(psi_auto_a[p_i, local_sel], centers, radii_vec, vm_psi)
                    pb = _averaged_prefix(psi_auto_b[p_i, local_sel], centers, radii_vec, vm_psi)
                    coherency = cs / np.sqrt(pa * pb)
                    val = np.imag(np.sum(coherency[:-1].conj() * coherency[1:], axis=0))
                    psi_out[p_i, b_idx] = np.where(inside_psi & design["mask_psi"][p_i, b_idx], val, np.nan)

            # Spot-check undirected + PSI against production grid on 3 valid interior centers
            valid_interior = np.flatnonzero(np.all(design["mask_conn"][0], axis=0))
            probe_cols = valid_interior[np.linspace(0, valid_interior.size - 1, min(3, valid_interior.size), dtype=int)]
            direct_u, _ = conn_grid(
                raw, **_conn_options(FREQS_MAIN, setting, pairs, list(ALL_UNDIRECTED_METRICS)),
                task_time_indices=probe_cols,
            )
            u_max_err = {}
            for m in ALL_UNDIRECTED_METRICS:
                actual_u = np.take(undirected[m], probe_cols, axis=-1)
                expected_u = np.take(direct_u[m][0], probe_cols, axis=-1)
                expected_u = np.where(np.take(design["mask_conn"], probe_cols, axis=-1), expected_u, np.nan)
                err = float(np.nanmax(np.abs(actual_u - expected_u)))
                np.testing.assert_allclose(actual_u, expected_u, rtol=0, atol=1e-10)
                u_max_err[m] = err

            psi_prep = psi_prepare_grid(
                raw, bands=PSI_BANDS, method=setting.method, pairs=pairs,
                time_resolution_s=setting.resolution_s, hop_s=setting.hop_s,
                freqs=FREQS_MAIN, min_cycles=MIN_CYCLES, mt_min_cycles=MIN_CYCLES,
                mt_time_bandwidth_product=float(setting.bandwidth_product or 4.0),
            )
            psi_max_err = 0.0
            for b_idx in range(2):
                task = next(t for t in psi_prep["tasks"] if t["band_index"] == b_idx)
                _, idx_out, expected_psi = psi_run_coherency_block(raw, **(task | {"time_indices": probe_cols}))
                np.testing.assert_array_equal(idx_out, probe_cols)
                actual_psi = np.take(psi_out[:, b_idx], probe_cols, axis=-1)
                expected_psi = np.where(np.take(design["mask_psi"][:, b_idx], probe_cols, axis=-1), expected_psi, np.nan)
                err = float(np.nanmax(np.abs(actual_psi - expected_psi)))
                np.testing.assert_allclose(actual_psi, expected_psi, rtol=0, atol=1e-10)
                psi_max_err = max(psi_max_err, err)

            # 4) TRGC (2-75 Hz) across all pairs
            trgc_groups = rec_meta["settings"][setting.setting_id]["trgc_groups"]
            mask_trgc = design["mask_trgc"]
            trgc_out = np.full((n_pairs, FREQS_MAIN.size, centers.size), np.nan, dtype=float)
            with ProcessPoolExecutor(max_workers=min(workers, n_pairs)) as pool:
                futures = [
                    pool.submit(
                        _compute_trgc_pair_lfp,
                        p_i,
                        int(a_i),
                        int(b_i),
                        signals,
                        sfreq,
                        setting,
                        cycles_main,
                        centers,
                        trgc_groups,
                        mask_trgc[p_i],
                    )
                    for p_i, (a_i, b_i) in enumerate(pair_indices)
                ]
                for fut in futures:
                    p_i, vals = fut.result()
                    trgc_out[p_i] = vals

            # Spot-check TRGC pair 0 against production gc & gc_tr
            valid_g0 = np.flatnonzero(np.all(mask_trgc[0], axis=0))
            probe_g = valid_g0[np.linspace(0, valid_g0.size - 1, min(3, valid_g0.size), dtype=int)]
            p0 = pairs[0]
            gc_opts = _conn_options(FREQS_MAIN, setting, [p0, (p0[1], p0[0])], "gc") | {
                "ordered_pairs": True,
                "multivariate": True,
                "gc_lag_ms": TRGC_LAG_MS,
                "group_by_samples": False,
                "round_ms": TRGC_ROUND_MS,
            }
            exp_fwd, _ = conn_grid(raw, **gc_opts, task_time_indices=probe_g)
            exp_rev, _ = conn_grid(raw, **(gc_opts | {"method": "gc_tr"}), task_time_indices=probe_g)
            exp_trgc0 = (
                np.take(exp_fwd[0, 0], probe_g, axis=-1) - np.take(exp_fwd[0, 1], probe_g, axis=-1)
            ) - (
                np.take(exp_rev[0, 0], probe_g, axis=-1) - np.take(exp_rev[0, 1], probe_g, axis=-1)
            )
            actual_trgc0 = np.take(trgc_out[0], probe_g, axis=-1)
            trgc_max_err = float(np.nanmax(np.abs(actual_trgc0 - exp_trgc0)))
            np.testing.assert_allclose(actual_trgc0, exp_trgc0, rtol=0, atol=1e-8)

            checks["production_checks"][f"{setting.setting_id}_{rec_id}"] = {
                "undirected_max_abs_diff": u_max_err,
                "psi_max_abs_diff": psi_max_err,
                "trgc_pair0_max_abs_diff": trgc_max_err,
            }
            np.savez_compressed(
                lfp_dir / f"{setting.setting_id}_{rec_id}.npz",
                raw_power_psd=raw_power_psd,
                raw_power_scale=scale_rp,
                specparam_periodic_db=sp_periodic_db,
                specparam_params=sp_params,
                specparam_r_squared=sp_r2,
                specparam_qc_pass=sp_qc,
                coh=undirected["coh"],
                imcoh_abs=undirected["imcoh_abs"],
                plv=undirected["plv"],
                ciplv=undirected["ciplv"],
                pli=undirected["pli"],
                wpli=undirected["wpli"],
                psi=psi_out,
                trgc=trgc_out,
            )
            print(
                f"LFP-TensorPipe {setting.setting_id} {rec_id}: done "
                f"(max check undir={max(u_max_err.values()):.2e}, psi={psi_max_err:.2e}, trgc={trgc_max_err:.2e}).",
                flush=True,
            )

    (data_dir / "lfp_checks.json").write_text(json.dumps(checks, indent=2) + "\n")


def compute_fieldtrip(
    output: Path, fieldtrip_root: Path, *, workers: int, spectral_only: bool = False
) -> None:
    """Invoke MATLAB FieldTrip runner for Raw Power, SpecParam fixed, and Connectivity."""
    commit = subprocess.check_output(
        ["git", "-C", str(fieldtrip_root), "rev-parse", "HEAD"], text=True
    ).strip()
    matlab_dir = Path(__file__).resolve().parent
    args = [matlab_dir, fieldtrip_root, output, commit]
    quoted = ["'" + str(arg).replace("'", "''") + "'" for arg in args]
    mode = "fieldtrip_spectral" if spectral_only else "fieldtrip"
    command = (
        f"restoredefaultpath; addpath({quoted[0]}); "
        f"run_fieldtrip_clinical({quoted[1]}, {quoted[2]}, {quoted[3]}, '{mode}', {int(workers)})"
    )
    subprocess.run(["matlab", "-batch", command], check=True)


def compute_brainstorm(
    output: Path, fieldtrip_root: Path, brainstorm_root: Path, *, workers: int
) -> None:
    """Invoke MATLAB Brainstorm runner for ciPLV and PLI."""
    ft_commit = subprocess.check_output(
        ["git", "-C", str(fieldtrip_root), "rev-parse", "HEAD"], text=True
    ).strip()
    bs_commit = subprocess.check_output(
        ["git", "-C", str(brainstorm_root), "rev-parse", "HEAD"], text=True
    ).strip()
    matlab_dir = Path(__file__).resolve().parent
    args = [matlab_dir, fieldtrip_root, output, ft_commit, brainstorm_root, bs_commit]
    quoted = ["'" + str(arg).replace("'", "''") + "'" for arg in args]
    command = (
        f"restoredefaultpath; addpath({quoted[0]}); "
        f"run_fieldtrip_clinical({quoted[1]}, {quoted[2]}, {quoted[3]}, 'brainstorm', "
        f"{int(workers)}, {quoted[4]}, {quoted[5]})"
    )
    subprocess.run(["matlab", "-batch", command], check=True)


def lins_ccc(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Lin's concordance correlation coefficient between finite paired arrays."""
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 2:
        return float("nan")
    xv, yv = x[valid], y[valid]
    mx, my = float(np.mean(xv)), float(np.mean(yv))
    vx, vy = float(np.var(xv, ddof=0)), float(np.var(yv, ddof=0))
    cov = float(np.mean((xv - mx) * (yv - my)))
    denom = vx + vy + (mx - my) ** 2
    return float(2.0 * cov / denom) if denom > 0 else float("nan")


def cohens_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Cohen's kappa for two boolean arrays."""
    a_b = np.asarray(a, dtype=bool)
    b_b = np.asarray(b, dtype=bool)
    n = a_b.size
    if n == 0:
        return float("nan")
    po = float(np.mean(a_b == b_b))
    pa = float(np.mean(a_b))
    pb = float(np.mean(b_b))
    pe = pa * pb + (1.0 - pa) * (1.0 - pb)
    if np.isclose(1.0 - pe, 0.0):
        return 1.0 if np.isclose(po, 1.0) else float("nan")
    return float((po - pe) / (1.0 - pe))


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 2:
        return float("nan")
    xv, yv = x[valid], y[valid]
    if np.std(xv) == 0.0 or np.std(yv) == 0.0:
        return float("nan")
    return float(np.corrcoef(xv, yv)[0, 1])


def _ensure_3d(arr: np.ndarray, n_units: int, n_freqs: int, n_times: int) -> np.ndarray:
    out = np.asarray(arr, dtype=float)
    if out.shape == (n_units, n_freqs, n_times):
        return out
    if n_units == 1 and out.shape == (n_freqs, n_times):
        return out[None, :, :]
    raise ValueError(f"Unexpected array shape {out.shape}, expected {(n_units, n_freqs, n_times)}.")


def _ensure_2d(arr: np.ndarray, n_units: int, n_times: int) -> np.ndarray:
    out = np.asarray(arr, dtype=float)
    if out.shape == (n_units, n_times):
        return out
    if n_units == 1 and out.shape == (n_times,):
        return out[None, :]
    raise ValueError(f"Unexpected array shape {out.shape}, expected {(n_units, n_times)}.")


def score(output: Path) -> None:
    """Pair LFP-TensorPipe against FieldTrip/Brainstorm, compute scores, and archive plot surfaces."""
    data_dir = output / "data"
    table_dir = output / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((data_dir / "protocol.json").read_text())

    unit_rows: list[dict[str, Any]] = []
    freq_rows: list[dict[str, Any]] = []
    archive_payload: dict[str, Any] = {
        "frequencies_main_hz": FREQS_MAIN,
        "frequencies_specparam_hz": FREQS_SPECPARAM_SCORE,
        "setting_ids": np.asarray([s.setting_id for s in SETTINGS], dtype=object),
        "setting_labels": np.asarray([s.label for s in SETTINGS], dtype=object),
        "record_ids": np.asarray([r["record_id"] for r in protocol["records"]], dtype=object),
        "record_vendors": np.asarray([r["vendor"] for r in protocol["records"]], dtype=object),
        "record_conditions": np.asarray([r["condition_label"] for r in protocol["records"]], dtype=object),
    }

    beta_main = (FREQS_MAIN >= BETA_BAND_HZ[0]) & (FREQS_MAIN <= BETA_BAND_HZ[1])
    beta_sp = (FREQS_SPECPARAM_SCORE >= BETA_BAND_HZ[0]) & (FREQS_SPECPARAM_SCORE <= BETA_BAND_HZ[1])

    for setting in SETTINGS:
        sid = setting.setting_id
        for rec_meta in protocol["records"]:
            rec_id = rec_meta["record_id"]
            vendor = rec_meta["vendor"]
            channels = rec_meta["channels"]
            pair_labels = rec_meta["pair_labels"]
            n_ch = len(channels)
            n_pairs = len(pair_labels)

            design = dict(np.load(data_dir / "designs" / f"{sid}_{rec_id}.npz", allow_pickle=True))
            lfp = dict(np.load(data_dir / "lfp" / f"{sid}_{rec_id}.npz", allow_pickle=True))
            ft = loadmat(data_dir / "fieldtrip" / f"{sid}_{rec_id}.mat", squeeze_me=False)
            bs = loadmat(data_dir / "brainstorm" / f"{sid}_{rec_id}.mat", squeeze_me=False)

            times_s = design["times_s"]
            n_t = times_s.size
            archive_payload[f"{sid}__{rec_id}__times_s"] = times_s
            archive_payload[f"{sid}__{rec_id}__rep_channel"] = channels[0]
            archive_payload[f"{sid}__{rec_id}__rep_pair"] = pair_labels[0]

            # --- 1) Raw Power (dB re 1 uV^2/Hz) ---
            rp_ltp_lin = _ensure_3d(lfp["raw_power_psd"], n_ch, FREQS_MAIN.size, n_t)
            rp_ft_lin = _ensure_3d(ft["raw_power_psd"], n_ch, FREQS_MAIN.size, n_t)
            mask_rp = design["mask_raw_power"] & (rp_ltp_lin > 0) & np.isfinite(rp_ltp_lin) & (rp_ft_lin > 0) & np.isfinite(rp_ft_lin)
            rp_ltp_db = np.where(mask_rp, 10.0 * np.log10(np.where(mask_rp, rp_ltp_lin * 1e12, 1.0)), np.nan)
            rp_ft_db = np.where(mask_rp, 10.0 * np.log10(np.where(mask_rp, rp_ft_lin * 1e12, 1.0)), np.nan)
            archive_payload[f"{sid}__{rec_id}__raw_power__rep_ltp"] = rp_ltp_db[0]
            archive_payload[f"{sid}__{rec_id}__raw_power__rep_comp"] = rp_ft_db[0]
            archive_payload[f"{sid}__{rec_id}__raw_power__mean_ltp"] = np.nanmean(rp_ltp_db, axis=2)
            archive_payload[f"{sid}__{rec_id}__raw_power__mean_comp"] = np.nanmean(rp_ft_db, axis=2)
            archive_payload[f"{sid}__{rec_id}__raw_power__sd_ltp"] = np.nanstd(rp_ltp_db, axis=2)
            archive_payload[f"{sid}__{rec_id}__raw_power__sd_comp"] = np.nanstd(rp_ft_db, axis=2)

            for c_i, ch in enumerate(channels):
                m_c = mask_rp[c_i]
                diff = rp_ltp_db[c_i] - rp_ft_db[c_i]
                beta_l = float(np.nanmean(rp_ltp_db[c_i, beta_main]))
                beta_f = float(np.nanmean(rp_ft_db[c_i, beta_main]))
                unit_rows.append(
                    {
                        "setting_id": sid,
                        "setting_label": setting.label,
                        "metric": "raw_power",
                        "metric_label": METRIC_METADATA["raw_power"]["label"],
                        "family": METRIC_METADATA["raw_power"]["family"],
                        "comparator": "FieldTrip",
                        "units": "dB",
                        "vendor": vendor,
                        "record_id": rec_id,
                        "unit_id": ch,
                        "valid_coverage_pct": float(m_c.mean() * 100.0),
                        "n_valid_cells": int(m_c.sum()),
                        "tfr_mae": float(np.nanmean(np.abs(diff))),
                        "tfr_rmse": float(np.sqrt(np.nanmean(diff**2))),
                        "tfr_bias": float(np.nanmean(diff)),
                        "tfr_pearson_r": _pearson_r(rp_ltp_db[c_i], rp_ft_db[c_i]),
                        "beta_ltp_mean": beta_l,
                        "beta_comp_mean": beta_f,
                        "beta_diff": beta_l - beta_f,
                        "specparam_qc_agree_pct": np.nan,
                        "specparam_qc_kappa": np.nan,
                        "specparam_r2_mae": np.nan,
                        "dir_sign_agree_pct": np.nan,
                    }
                )
                for f_i, f_hz in enumerate(FREQS_MAIN):
                    valid_f = m_c[f_i]
                    if np.any(valid_f):
                        d_f = diff[f_i, valid_f]
                        freq_rows.append(
                            {
                                "setting_id": sid,
                                "metric": "raw_power",
                                "vendor": vendor,
                                "record_id": rec_id,
                                "unit_id": ch,
                                "frequency_hz": float(f_hz),
                                "mae": float(np.mean(np.abs(d_f))),
                                "bias": float(np.mean(d_f)),
                                "n_valid_times": int(valid_f.sum()),
                            }
                        )

            # --- 2) SpecParam fixed (Periodic 2-75 Hz + Aperiodic Offset/Exponent + QC) ---
            sp_per_ltp = _ensure_3d(lfp["specparam_periodic_db"], n_ch, FREQS_SPECPARAM_SCORE.size, n_t)
            sp_per_ft = _ensure_3d(ft["specparam_periodic_db"], n_ch, FREQS_SPECPARAM_SCORE.size, n_t)
            sp_par_ltp = _ensure_3d(lfp["specparam_params"], n_ch, 2, n_t)
            sp_par_ft = _ensure_3d(ft["specparam_params"], n_ch, 2, n_t)
            sp_r2_ltp = _ensure_2d(lfp["specparam_r_squared"], n_ch, n_t)
            sp_r2_ft = _ensure_2d(ft["specparam_r_squared"], n_ch, n_t)
            sp_qc_ltp = _ensure_2d(lfp["specparam_qc_pass"], n_ch, n_t).astype(bool)
            sp_qc_ft = _ensure_2d(ft["specparam_qc_pass"], n_ch, n_t).astype(bool)
            mask_sp = design["mask_specparam"].astype(bool)
            shared_qc = mask_sp & sp_qc_ltp & sp_qc_ft & np.all(np.isfinite(sp_per_ltp) & np.isfinite(sp_per_ft), axis=1)

            sp_per_ltp_m = np.where(shared_qc[:, None, :], sp_per_ltp, np.nan)
            sp_per_ft_m = np.where(shared_qc[:, None, :], sp_per_ft, np.nan)
            # Offset in dB re 1 uV^2/Hz = 10 * (log10(V^2/Hz) + 12)
            off_ltp_db = np.where(shared_qc, 10.0 * (sp_par_ltp[:, 0, :] + 12.0), np.nan)
            off_ft_db = np.where(shared_qc, 10.0 * (sp_par_ft[:, 0, :] + 12.0), np.nan)
            exp_ltp = np.where(shared_qc, sp_par_ltp[:, 1, :], np.nan)
            exp_ft = np.where(shared_qc, sp_par_ft[:, 1, :], np.nan)

            archive_payload[f"{sid}__{rec_id}__specparam_periodic__rep_ltp"] = sp_per_ltp_m[0]
            archive_payload[f"{sid}__{rec_id}__specparam_periodic__rep_comp"] = sp_per_ft_m[0]
            archive_payload[f"{sid}__{rec_id}__specparam_periodic__rep_mask_sp"] = mask_sp[0]
            archive_payload[f"{sid}__{rec_id}__specparam_periodic__rep_shared_qc"] = shared_qc[0]
            archive_payload[f"{sid}__{rec_id}__specparam_periodic__mean_ltp"] = np.nanmean(sp_per_ltp_m, axis=2)
            archive_payload[f"{sid}__{rec_id}__specparam_periodic__mean_comp"] = np.nanmean(sp_per_ft_m, axis=2)
            archive_payload[f"{sid}__{rec_id}__specparam_periodic__sd_ltp"] = np.nanstd(sp_per_ltp_m, axis=2)
            archive_payload[f"{sid}__{rec_id}__specparam_periodic__sd_comp"] = np.nanstd(sp_per_ft_m, axis=2)

            for c_i, ch in enumerate(channels):
                elig = mask_sp[c_i]
                qc_agree = float(np.mean(sp_qc_ltp[c_i, elig] == sp_qc_ft[c_i, elig]) * 100.0) if np.any(elig) else np.nan
                qc_kappa = cohens_kappa(sp_qc_ltp[c_i, elig], sp_qc_ft[c_i, elig]) if np.any(elig) else np.nan
                r2_valid = elig & np.isfinite(sp_r2_ltp[c_i]) & np.isfinite(sp_r2_ft[c_i])
                r2_mae = float(np.mean(np.abs(sp_r2_ltp[c_i, r2_valid] - sp_r2_ft[c_i, r2_valid]))) if np.any(r2_valid) else np.nan

                diff_p = sp_per_ltp_m[c_i] - sp_per_ft_m[c_i]
                beta_pl = float(np.nanmean(sp_per_ltp_m[c_i, beta_sp]))
                beta_pf = float(np.nanmean(sp_per_ft_m[c_i, beta_sp]))
                unit_rows.append(
                    {
                        "setting_id": sid,
                        "setting_label": setting.label,
                        "metric": "specparam_periodic",
                        "metric_label": METRIC_METADATA["specparam_periodic"]["label"],
                        "family": METRIC_METADATA["specparam_periodic"]["family"],
                        "comparator": "FieldTrip",
                        "units": "dB",
                        "vendor": vendor,
                        "record_id": rec_id,
                        "unit_id": ch,
                        "valid_coverage_pct": float(shared_qc[c_i].mean() * 100.0),
                        "n_valid_cells": int(shared_qc[c_i].sum() * FREQS_SPECPARAM_SCORE.size),
                        "tfr_mae": float(np.nanmean(np.abs(diff_p))),
                        "tfr_rmse": float(np.sqrt(np.nanmean(diff_p**2))),
                        "tfr_bias": float(np.nanmean(diff_p)),
                        "tfr_pearson_r": _pearson_r(sp_per_ltp_m[c_i], sp_per_ft_m[c_i]),
                        "beta_ltp_mean": beta_pl,
                        "beta_comp_mean": beta_pf,
                        "beta_diff": beta_pl - beta_pf,
                        "specparam_qc_agree_pct": qc_agree,
                        "specparam_qc_kappa": qc_kappa,
                        "specparam_r2_mae": r2_mae,
                        "dir_sign_agree_pct": np.nan,
                    }
                )
                for f_i, f_hz in enumerate(FREQS_SPECPARAM_SCORE):
                    valid_f = shared_qc[c_i]
                    if np.any(valid_f):
                        d_f = diff_p[f_i, valid_f]
                        freq_rows.append(
                            {
                                "setting_id": sid,
                                "metric": "specparam_periodic",
                                "vendor": vendor,
                                "record_id": rec_id,
                                "unit_id": ch,
                                "frequency_hz": float(f_hz),
                                "mae": float(np.mean(np.abs(d_f))),
                                "bias": float(np.mean(d_f)),
                                "n_valid_times": int(valid_f.sum()),
                            }
                        )

                for key_m, arr_l, arr_f in (
                    ("specparam_offset", off_ltp_db[c_i], off_ft_db[c_i]),
                    ("specparam_exponent", exp_ltp[c_i], exp_ft[c_i]),
                ):
                    d_ap = arr_l - arr_f
                    ml, mf = float(np.nanmean(arr_l)), float(np.nanmean(arr_f))
                    unit_rows.append(
                        {
                            "setting_id": sid,
                            "setting_label": setting.label,
                            "metric": key_m,
                            "metric_label": METRIC_METADATA[key_m]["label"],
                            "family": METRIC_METADATA[key_m]["family"],
                            "comparator": "FieldTrip",
                            "units": METRIC_METADATA[key_m]["units"],
                            "vendor": vendor,
                            "record_id": rec_id,
                            "unit_id": ch,
                            "valid_coverage_pct": float(shared_qc[c_i].mean() * 100.0),
                            "n_valid_cells": int(shared_qc[c_i].sum()),
                            "tfr_mae": float(np.nanmean(np.abs(d_ap))),
                            "tfr_rmse": float(np.sqrt(np.nanmean(d_ap**2))),
                            "tfr_bias": float(np.nanmean(d_ap)),
                            "tfr_pearson_r": _pearson_r(arr_l, arr_f),
                            "beta_ltp_mean": ml,
                            "beta_comp_mean": mf,
                            "beta_diff": ml - mf,
                            "specparam_qc_agree_pct": qc_agree,
                            "specparam_qc_kappa": qc_kappa,
                            "specparam_r2_mae": r2_mae,
                            "dir_sign_agree_pct": np.nan,
                        }
                    )

            # --- 3) Frequency-resolved Connectivity (6 undirected + TRGC) ---
            mask_conn = design["mask_conn"].astype(bool)
            mask_trgc = design["mask_trgc"].astype(bool)
            conn_sources = [
                ("coh", ft["coh"], mask_conn, "FieldTrip", False),
                ("imcoh_abs", ft["imcoh_abs"], mask_conn, "FieldTrip", False),
                ("plv", ft["plv"], mask_conn, "FieldTrip", False),
                ("ciplv", bs["ciplv"], mask_conn, "Brainstorm" if setting.method == "morlet" else "FieldTrip DPSS + Brainstorm", False),
                ("pli", bs["pli"], mask_conn, "Brainstorm" if setting.method == "morlet" else "FieldTrip DPSS + Brainstorm", False),
                ("wpli", ft["wpli"], mask_conn, "FieldTrip", False),
                ("trgc", ft["trgc"], mask_trgc, "FieldTrip", True),
            ]
            for metric, comp_raw, base_mask, comp_label, is_directed in conn_sources:
                arr_l = _ensure_3d(lfp[metric], n_pairs, FREQS_MAIN.size, n_t)
                arr_c = _ensure_3d(comp_raw, n_pairs, FREQS_MAIN.size, n_t)
                common = base_mask & np.isfinite(arr_l) & np.isfinite(arr_c)
                arr_lm = np.where(common, arr_l, np.nan)
                arr_cm = np.where(common, arr_c, np.nan)
                archive_payload[f"{sid}__{rec_id}__{metric}__rep_ltp"] = arr_lm[0]
                archive_payload[f"{sid}__{rec_id}__{metric}__rep_comp"] = arr_cm[0]
                archive_payload[f"{sid}__{rec_id}__{metric}__mean_ltp"] = np.nanmean(arr_lm, axis=2)
                archive_payload[f"{sid}__{rec_id}__{metric}__mean_comp"] = np.nanmean(arr_cm, axis=2)
                archive_payload[f"{sid}__{rec_id}__{metric}__sd_ltp"] = np.nanstd(arr_lm, axis=2)
                archive_payload[f"{sid}__{rec_id}__{metric}__sd_comp"] = np.nanstd(arr_cm, axis=2)

                for p_i, p_lbl in enumerate(pair_labels):
                    m_p = common[p_i]
                    diff = arr_lm[p_i] - arr_cm[p_i]
                    beta_l = float(np.nanmean(arr_lm[p_i, beta_main]))
                    beta_c = float(np.nanmean(arr_cm[p_i, beta_main]))
                    sign_agree = np.nan
                    if is_directed and np.any(m_p):
                        nz = m_p & (arr_lm[p_i] != 0) & (arr_cm[p_i] != 0)
                        if np.any(nz):
                            sign_agree = float(np.mean(np.sign(arr_lm[p_i, nz]) == np.sign(arr_cm[p_i, nz])) * 100.0)
                    unit_rows.append(
                        {
                            "setting_id": sid,
                            "setting_label": setting.label,
                            "metric": metric,
                            "metric_label": METRIC_METADATA[metric]["label"],
                            "family": METRIC_METADATA[metric]["family"],
                            "comparator": comp_label,
                            "units": "unitless",
                            "vendor": vendor,
                            "record_id": rec_id,
                            "unit_id": p_lbl,
                            "valid_coverage_pct": float(m_p.mean() * 100.0),
                            "n_valid_cells": int(m_p.sum()),
                            "tfr_mae": float(np.nanmean(np.abs(diff))),
                            "tfr_rmse": float(np.sqrt(np.nanmean(diff**2))),
                            "tfr_bias": float(np.nanmean(diff)),
                            "tfr_pearson_r": _pearson_r(arr_lm[p_i], arr_cm[p_i]),
                            "beta_ltp_mean": beta_l,
                            "beta_comp_mean": beta_c,
                            "beta_diff": beta_l - beta_c,
                            "specparam_qc_agree_pct": np.nan,
                            "specparam_qc_kappa": np.nan,
                            "specparam_r2_mae": np.nan,
                            "dir_sign_agree_pct": sign_agree,
                        }
                    )
                    for f_i, f_hz in enumerate(FREQS_MAIN):
                        valid_f = m_p[f_i]
                        if np.any(valid_f):
                            d_f = diff[f_i, valid_f]
                            freq_rows.append(
                                {
                                    "setting_id": sid,
                                    "metric": metric,
                                    "vendor": vendor,
                                    "record_id": rec_id,
                                    "unit_id": p_lbl,
                                    "frequency_hz": float(f_hz),
                                    "mae": float(np.mean(np.abs(d_f))),
                                    "bias": float(np.mean(d_f)),
                                    "n_valid_times": int(valid_f.sum()),
                                }
                            )

            # --- 4) PSI (Low beta, High beta) ---
            psi_l = _ensure_3d(lfp["psi"], n_pairs, 2, n_t)
            psi_f = _ensure_3d(ft["psi"], n_pairs, 2, n_t)
            mask_psi = design["mask_psi"].astype(bool) & np.isfinite(psi_l) & np.isfinite(psi_f)
            psi_lm = np.where(mask_psi, psi_l, np.nan)
            psi_fm = np.where(mask_psi, psi_f, np.nan)
            archive_payload[f"{sid}__{rec_id}__psi__rep_ltp"] = psi_lm[0]
            archive_payload[f"{sid}__{rec_id}__psi__rep_comp"] = psi_fm[0]
            archive_payload[f"{sid}__{rec_id}__psi__rep_mask"] = mask_psi[0]

            for b_i, key_m in enumerate(("psi_beta_low", "psi_beta_high")):
                for p_i, p_lbl in enumerate(pair_labels):
                    m_b = mask_psi[p_i, b_i]
                    diff = psi_lm[p_i, b_i] - psi_fm[p_i, b_i]
                    ml, mf = float(np.nanmean(psi_lm[p_i, b_i])), float(np.nanmean(psi_fm[p_i, b_i]))
                    nz = m_b & (psi_lm[p_i, b_i] != 0) & (psi_fm[p_i, b_i] != 0)
                    sign_agree = float(np.mean(np.sign(psi_lm[p_i, b_i, nz]) == np.sign(psi_fm[p_i, b_i, nz])) * 100.0) if np.any(nz) else np.nan
                    unit_rows.append(
                        {
                            "setting_id": sid,
                            "setting_label": setting.label,
                            "metric": key_m,
                            "metric_label": METRIC_METADATA[key_m]["label"],
                            "family": METRIC_METADATA[key_m]["family"],
                            "comparator": "FieldTrip",
                            "units": "unitless",
                            "vendor": vendor,
                            "record_id": rec_id,
                            "unit_id": p_lbl,
                            "valid_coverage_pct": float(m_b.mean() * 100.0),
                            "n_valid_cells": int(m_b.sum()),
                            "tfr_mae": float(np.nanmean(np.abs(diff))),
                            "tfr_rmse": float(np.sqrt(np.nanmean(diff**2))),
                            "tfr_bias": float(np.nanmean(diff)),
                            "tfr_pearson_r": _pearson_r(psi_lm[p_i, b_i], psi_fm[p_i, b_i]),
                            "beta_ltp_mean": ml,
                            "beta_comp_mean": mf,
                            "beta_diff": ml - mf,
                            "specparam_qc_agree_pct": np.nan,
                            "specparam_qc_kappa": np.nan,
                            "specparam_r2_mae": np.nan,
                            "dir_sign_agree_pct": sign_agree,
                        }
                    )

    np.savez_compressed(data_dir / "clinical_paired_surfaces.npz", **archive_payload)
    df_units = pd.DataFrame(unit_rows)
    df_freq = pd.DataFrame(freq_rows)
    df_units.to_csv(table_dir / "clinical_channel_pair_scores.csv", index=False)
    df_freq.to_csv(table_dir / "clinical_frequency_mae.csv", index=False)

    # Build vendor-grouped and pooled summary tables
    def _summarize(group: pd.DataFrame) -> dict[str, Any]:
        xl = group["beta_ltp_mean"].to_numpy(dtype=float)
        xc = group["beta_comp_mean"].to_numpy(dtype=float)
        diffs = xl - xc
        valid_d = diffs[np.isfinite(diffs)]
        bias = float(np.mean(valid_d)) if valid_d.size else np.nan
        sd = float(np.std(valid_d, ddof=1)) if valid_d.size >= 2 else np.nan
        return {
            "n_units": int(len(group)),
            "valid_coverage_median_pct": float(np.nanmedian(group["valid_coverage_pct"])),
            "tfr_mae_median": float(np.nanmedian(group["tfr_mae"])),
            "tfr_mae_q25": float(np.nanpercentile(group["tfr_mae"].dropna(), 25)) if group["tfr_mae"].notna().any() else np.nan,
            "tfr_mae_q75": float(np.nanpercentile(group["tfr_mae"].dropna(), 75)) if group["tfr_mae"].notna().any() else np.nan,
            "tfr_mae_max": float(np.nanmax(group["tfr_mae"])),
            "tfr_pearson_r_median": float(np.nanmedian(group["tfr_pearson_r"])),
            "beta_pearson_r": _pearson_r(xl, xc),
            "beta_lins_ccc": lins_ccc(xl, xc),
            "beta_mae": float(np.nanmean(np.abs(diffs))) if valid_d.size else np.nan,
            "ba_bias": bias,
            "ba_loa_low": float(bias - 1.96 * sd) if np.isfinite(sd) else np.nan,
            "ba_loa_high": float(bias + 1.96 * sd) if np.isfinite(sd) else np.nan,
            "specparam_qc_agree_median_pct": float(np.nanmedian(group["specparam_qc_agree_pct"])) if group["specparam_qc_agree_pct"].notna().any() else np.nan,
            "specparam_qc_kappa_median": float(np.nanmedian(group["specparam_qc_kappa"])) if group["specparam_qc_kappa"].notna().any() else np.nan,
            "dir_sign_agree_median_pct": float(np.nanmedian(group["dir_sign_agree_pct"])) if group["dir_sign_agree_pct"].notna().any() else np.nan,
        }

    metric_order = list(METRIC_METADATA.keys())
    summary_vendor_rows = []
    summary_pooled_rows = []
    for setting in SETTINGS:
        sub_s = df_units[df_units["setting_id"] == setting.setting_id]
        for m in metric_order:
            sub_m = sub_s[sub_s["metric"] == m]
            if sub_m.empty:
                continue
            meta = METRIC_METADATA[m]
            comp = str(sub_m["comparator"].iloc[0])
            summary_pooled_rows.append(
                {
                    "setting_id": setting.setting_id,
                    "setting_label": setting.label,
                    "metric": m,
                    "metric_label": meta["label"],
                    "family": meta["family"],
                    "comparator": comp,
                    "units": meta["units"],
                    "vendor": "Pooled",
                    **_summarize(sub_m),
                }
            )
            for vendor in VENDOR_ORDER:
                sub_v = sub_m[sub_m["vendor"] == vendor]
                if sub_v.empty:
                    continue
                summary_vendor_rows.append(
                    {
                        "setting_id": setting.setting_id,
                        "setting_label": setting.label,
                        "metric": m,
                        "metric_label": meta["label"],
                        "family": meta["family"],
                        "comparator": comp,
                        "units": meta["units"],
                        "vendor": vendor,
                        **_summarize(sub_v),
                    }
                )

    df_pooled = pd.DataFrame(summary_pooled_rows)
    df_vendor = pd.DataFrame(summary_vendor_rows)
    df_all_summary = pd.concat([df_pooled, df_vendor], ignore_index=True)
    df_all_summary.to_csv(table_dir / "clinical_agreement_summary.csv", index=False)

    manifest_df = pd.read_csv(table_dir / "clinical_inputs_manifest.csv")
    with pd.ExcelWriter(table_dir / "clinical_agreement_summary.xlsx", engine="openpyxl") as writer:
        df_pooled.to_excel(writer, sheet_name="Summary_Pooled", index=False)
        df_vendor.to_excel(writer, sheet_name="Summary_By_Vendor", index=False)
        df_units.to_excel(writer, sheet_name="Channel_Pair_Scores", index=False)
        manifest_df.to_excel(writer, sheet_name="Inputs_Manifest", index=False)

    print(
        f"Scored {len(df_units)} channel/pair evaluations and archived summary workbook to "
        f"{table_dir / 'clinical_agreement_summary.xlsx'}.",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("prepare", "compute-lfp", "compute-fieldtrip", "compute-fieldtrip-spectral", "compute-brainstorm", "score"),
    )
    parser.add_argument("--derivatives", type=Path, default=DEFAULT_DERIVATIVES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fieldtrip-root", type=Path, default=DEFAULT_FIELDTRIP)
    parser.add_argument("--brainstorm-root", type=Path, default=DEFAULT_BRAINSTORM)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    out = args.output.resolve()
    if args.action == "prepare":
        prepare(args.derivatives.resolve(), out)
    elif args.action == "compute-lfp":
        compute_lfp(out, workers=args.workers)
    elif args.action == "compute-fieldtrip":
        compute_fieldtrip(out, args.fieldtrip_root.resolve(), workers=args.workers, spectral_only=False)
    elif args.action == "compute-fieldtrip-spectral":
        compute_fieldtrip(out, args.fieldtrip_root.resolve(), workers=args.workers, spectral_only=True)
    elif args.action == "compute-brainstorm":
        compute_brainstorm(out, args.fieldtrip_root.resolve(), args.brainstorm_root.resolve(), workers=args.workers)
    elif args.action == "score":
        score(out)


if __name__ == "__main__":
    main()
