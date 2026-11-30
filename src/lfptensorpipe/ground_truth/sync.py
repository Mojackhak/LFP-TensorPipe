"""Pure ground-truth generators for GT-6 import-time synchronization benchmarks.

Strictly decoupled from ``lfptensorpipe.io.sync`` and all other estimation modules.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any

import mne
import numpy as np
from scipy.io import wavfile

from .common import derive_rng, export_gt_bundle

DEFAULT_MEDTRONIC_STIM_SOURCE: str = "Medtronic.BrainSenseLfp"


@dataclass(frozen=True, slots=True)
class SyncAnalyticSpec:
    """Continuous-time ground-truth LFP + marker model on the external reference clock."""

    duration_s: float
    beta_freq_hz: float
    bg_freqs_hz: np.ndarray
    bg_amps_v: np.ndarray
    bg_phases: np.ndarray
    transient_times_s: tuple[float, float, float]
    transient_sigma_s: float
    transient_amp_v: float
    marker_times_s: np.ndarray
    sync_pulse_sigma_s: float
    sync_pulse_amp_v: float
    event_times_s: np.ndarray
    interval_specs: tuple[tuple[float, float, str], ...]

    def eval_lfp0(self, t_ext: np.ndarray) -> np.ndarray:
        """Evaluate primary LFP channel (1/f background + beta + transients) in Volts."""
        t = np.asarray(t_ext, dtype=float)
        bg = np.zeros_like(t)
        for freq, amp, phase in zip(self.bg_freqs_hz, self.bg_amps_v, self.bg_phases):
            bg += amp * np.sin(2.0 * np.pi * freq * t + phase)
        beta = 20e-6 * np.sin(2.0 * np.pi * self.beta_freq_hz * t)
        transients = np.zeros_like(t)
        for center in self.transient_times_s:
            transients += self.transient_amp_v * np.exp(
                -0.5 * ((t - center) / self.transient_sigma_s) ** 2
            )
        return bg + beta + transients

    def eval_sync_channel(self, t_ext: np.ndarray) -> np.ndarray:
        """Evaluate dedicated LFP sync channel carrying sharp sync pulses in Volts."""
        t = np.asarray(t_ext, dtype=float)
        signal = 2e-6 * np.sin(2.0 * np.pi * 3.1 * t + 0.4)
        for center in self.marker_times_s:
            signal += self.sync_pulse_amp_v * np.exp(
                -0.5 * ((t - center) / self.sync_pulse_sigma_s) ** 2
            )
        return signal


@dataclass(frozen=True, slots=True)
class SyncE2ECase:
    """One materialized end-to-end unsynced LFP + external marker ground-truth case."""

    spec: SyncAnalyticSpec
    unsynced_raw: mne.io.RawArray
    nominal_sfreq_hz: float
    true_sfreq_hz: float
    true_lag_s: float
    drift_ppm: float
    true_lfp_marker_nominal_s: np.ndarray
    audio_path: Path
    csv_path: Path


@dataclass(frozen=True, slots=True)
class SyncHeatmapScenario:
    """One (jitter, marker-span) facet scenario for the S2 smooth 100x100 heatmap."""

    label: str
    jitter_ms: float
    span_coverage: float


@dataclass(frozen=True, slots=True)
class SyncHeatmapGridGT:
    """CRN ground-truth archive for the S2 smooth 100x100 Drift x Duration heatmap."""

    seed: int
    nominal_sfreq_hz: float
    base_lag_s: float
    marker_count: int
    edge_margin_frac: float
    replicates: int
    drift_ppm_grid: np.ndarray
    duration_s_grid: np.ndarray
    scenarios: tuple[SyncHeatmapScenario, ...]
    subsample_phase_u: np.ndarray  # shape (replicates,)
    unit_jitter_z: np.ndarray  # shape (replicates, marker_count)


@dataclass(frozen=True, slots=True)
class SyncEstimatorComparisonGT:
    """CRN ground-truth archive for the tutorial-only 3x2 estimator comparison heatmap."""

    seed: int
    nominal_sfreq_hz: float
    base_lag_s: float
    marker_count: int
    edge_margin_frac: float
    span_coverage: float
    jitter_ms: float
    outlier_range_ms: tuple[float, float]
    replicates: int
    duration_s_grid: np.ndarray  # x-axis (100 linear steps, 30-600 s)
    drift_ppm_grid: np.ndarray  # y-axis (100 linear steps, 0-5000 ppm)
    subsample_phase_u: np.ndarray  # shape (replicates,)
    unit_jitter_z: np.ndarray  # shape (replicates, marker_count)
    outlier_pair_idx: np.ndarray  # shape (replicates,), int in [0, marker_count)
    outlier_offset_ms: np.ndarray  # shape (replicates,), float in outlier_range_ms


def build_sync_analytic_spec(
    *,
    duration_s: float,
    beta_freq_hz: float,
    marker_count: int,
    true_lag_s: float,
    seed: int,
) -> SyncAnalyticSpec:
    """Build a deterministic continuous-time LFP + marker specification."""
    rng = derive_rng(seed, "gt6_sync", "analytic_spec", duration_s, true_lag_s)
    bg_freqs = np.geomspace(0.8, 95.0, 48)
    raw_amps = bg_freqs ** (-0.75)
    bg_amps = raw_amps * (5e-6 / np.sqrt(0.5 * np.sum(raw_amps**2)))
    bg_phases = rng.uniform(0.0, 2.0 * np.pi, size=bg_freqs.size)

    margin_start = max(0.05 * duration_s, -true_lag_s + 2.0)
    margin_end = duration_s - max(0.05 * duration_s, 2.0)
    if margin_end <= margin_start + 1.0:
        raise ValueError(
            f"Duration {duration_s} s is too short for lag {true_lag_s} s and {marker_count} markers."
        )
    marker_times = np.linspace(margin_start, margin_end, int(marker_count))
    t_early = max(margin_start + 1.0, 0.0833 * duration_s)
    t_mid = 0.5 * duration_s
    t_late = min(margin_end - 1.0, 0.9167 * duration_s)
    event_times = np.linspace(margin_start + 0.5, margin_end - 0.5, 12)
    intervals = (
        (margin_start + 0.2, margin_start + 0.2 + 0.15 * duration_s, "state_A"),
        (0.55 * duration_s, 0.75 * duration_s, "state_B"),
        (0.32 * duration_s, 0.35 * duration_s, "BAD_artifact"),
    )
    return SyncAnalyticSpec(
        duration_s=float(duration_s),
        beta_freq_hz=float(beta_freq_hz),
        bg_freqs_hz=bg_freqs,
        bg_amps_v=bg_amps,
        bg_phases=bg_phases,
        transient_times_s=(float(t_early), float(t_mid), float(t_late)),
        transient_sigma_s=0.025,
        transient_amp_v=80e-6,
        marker_times_s=marker_times,
        sync_pulse_sigma_s=0.008,
        sync_pulse_amp_v=500e-6,
        event_times_s=event_times,
        interval_specs=intervals,
    )


def write_external_sync_files(
    spec: SyncAnalyticSpec,
    *,
    audio_sfreq_hz: int,
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Write external 48 kHz mono WAV pulses and exact single-column seconds CSV."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    n_audio = int(math.ceil(spec.duration_s * audio_sfreq_hz))
    t_audio = np.arange(n_audio, dtype=float) / float(audio_sfreq_hz)
    audio = np.zeros(n_audio, dtype=np.float32)
    sigma_s = 0.004
    half_win = int(math.ceil(6.0 * sigma_s * audio_sfreq_hz))
    for center in spec.marker_times_s:
        center_idx = int(round(float(center) * audio_sfreq_hz))
        lo = max(0, center_idx - half_win)
        hi = min(n_audio, center_idx + half_win + 1)
        audio[lo:hi] += np.exp(
            -0.5 * ((t_audio[lo:hi] - float(center)) / sigma_s) ** 2
        ).astype(np.float32)
    audio_path = target_dir / "external_sync.wav"
    wavfile.write(str(audio_path), int(audio_sfreq_hz), audio)

    csv_path = target_dir / "external_markers.csv"
    csv_path.write_text(
        "\n".join(f"{float(t):.9f}" for t in spec.marker_times_s) + "\n",
        encoding="utf-8",
    )
    return audio_path, csv_path


def generate_sync_e2e_case(
    spec: SyncAnalyticSpec,
    *,
    nominal_sfreq_hz: float,
    true_lag_s: float,
    drift_ppm: float,
    audio_path: Path,
    csv_path: Path,
) -> SyncE2ECase:
    """Sample ``spec`` analytically on the drifted/shifted LFP clock into an MNE RawArray."""
    f0 = float(nominal_sfreq_hz)
    f_true = f0 * (1.0 + float(drift_ppm) * 1e-6)
    n_samples = int(math.ceil((spec.duration_s + float(true_lag_s) + 1.0) * f_true))
    sample_idx = np.arange(n_samples, dtype=float)
    t_ext = sample_idx / f_true - float(true_lag_s)

    ch0 = spec.eval_lfp0(t_ext)
    ch1 = 0.8 * ch0
    ch2 = 5e-6 * np.cos(2.0 * np.pi * 11.5 * t_ext)
    ch_sync = spec.eval_sync_channel(t_ext)
    data = np.vstack([ch0, ch1, ch2, ch_sync])

    info = mne.create_info(
        ch_names=["LFP_0", "LFP_1", "LFP_2", "LFP_sync"],
        sfreq=f0,
        ch_types=["dbs", "dbs", "dbs", "dbs"],
    )
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_meas_date(datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc))

    scale_to_lfp = f_true / f0
    onsets: list[float] = []
    durations: list[float] = []
    descriptions: list[str] = []

    for idx, t_mark in enumerate(spec.marker_times_s):
        onsets.append((float(t_mark) + float(true_lag_s)) * scale_to_lfp)
        durations.append(0.0)
        descriptions.append(f"sync_tag_{idx:02d}")
    for idx, t_ev in enumerate(spec.event_times_s):
        onsets.append((float(t_ev) + float(true_lag_s)) * scale_to_lfp)
        durations.append(0.0)
        descriptions.append(f"event_{idx:02d}")
    for start_ext, stop_ext, label in spec.interval_specs:
        onsets.append((start_ext + float(true_lag_s)) * scale_to_lfp)
        durations.append((stop_ext - start_ext) * scale_to_lfp)
        descriptions.append(label)

    raw.set_annotations(
        mne.Annotations(onset=onsets, duration=durations, description=descriptions)
    )
    true_lfp_marker_nom = (spec.marker_times_s + float(true_lag_s)) * scale_to_lfp
    return SyncE2ECase(
        spec=spec,
        unsynced_raw=raw,
        nominal_sfreq_hz=f0,
        true_sfreq_hz=f_true,
        true_lag_s=float(true_lag_s),
        drift_ppm=float(drift_ppm),
        true_lfp_marker_nominal_s=true_lfp_marker_nom,
        audio_path=audio_path,
        csv_path=csv_path,
    )


def generate_sync_heatmap_gt(
    *,
    seed: int,
    nominal_sfreq_hz: float = 418.4,
    base_lag_s: float = 3.0,
    marker_count: int = 8,
    edge_margin_frac: float = 0.05,
    replicates: int = 200,
    drift_min_ppm: float = 0.0,
    drift_max_ppm: float = 5000.0,
    drift_steps: int = 100,
    duration_min_s: float = 30.0,
    duration_max_s: float = 600.0,
    duration_steps: int = 100,
    scenarios: Sequence[tuple[str, float, float]] = (
        ("σ = 0 ms | Span 20%", 0.0, 0.20),
        ("σ = 0 ms | Span 90%", 0.0, 0.90),
        ("σ = 10 ms | Span 20%", 10.0, 0.20),
        ("σ = 10 ms | Span 90%", 10.0, 0.90),
    ),
) -> SyncHeatmapGridGT:
    """Generate CRN ground truth for the paper S2 4x2 100x100 heatmap."""
    rng = derive_rng(seed, "gt6_sync", "s2_heatmap_crn")
    subsample_phase_u = rng.uniform(0.0, 1.0, size=int(replicates))
    unit_jitter_z = rng.standard_normal(size=(int(replicates), int(marker_count)))
    return SyncHeatmapGridGT(
        seed=int(seed),
        nominal_sfreq_hz=float(nominal_sfreq_hz),
        base_lag_s=float(base_lag_s),
        marker_count=int(marker_count),
        edge_margin_frac=float(edge_margin_frac),
        replicates=int(replicates),
        drift_ppm_grid=np.linspace(
            float(drift_min_ppm), float(drift_max_ppm), int(drift_steps)
        ),
        duration_s_grid=np.linspace(
            float(duration_min_s), float(duration_max_s), int(duration_steps)
        ),
        scenarios=tuple(
            SyncHeatmapScenario(label=str(lbl), jitter_ms=float(j), span_coverage=float(sp))
            for lbl, j, sp in scenarios
        ),
        subsample_phase_u=subsample_phase_u,
        unit_jitter_z=unit_jitter_z,
    )


def generate_sync_estimator_comparison_gt(
    *,
    seed: int,
    nominal_sfreq_hz: float = 500.0,
    base_lag_s: float = 3.0,
    marker_count: int = 8,
    edge_margin_frac: float = 0.05,
    span_coverage: float = 0.90,
    jitter_ms: float = 2.0,
    outlier_range_ms: tuple[float, float] = (100.0, 250.0),
    replicates: int = 200,
    duration_min_s: float = 30.0,
    duration_max_s: float = 600.0,
    duration_steps: int = 100,
    drift_min_ppm: float = 0.0,
    drift_max_ppm: float = 5000.0,
    drift_steps: int = 100,
) -> SyncEstimatorComparisonGT:
    """Generate CRN ground truth for the tutorial-only 3x2 estimator comparison heatmap."""
    lo_ms, hi_ms = float(outlier_range_ms[0]), float(outlier_range_ms[1])
    if hi_ms < lo_ms or lo_ms < 0.0:
        raise ValueError(f"Invalid outlier_range_ms: {outlier_range_ms!r}")
    rng = derive_rng(seed, "gt6_sync", "t1_estimator_comparison_crn")
    subsample_phase_u = rng.uniform(0.0, 1.0, size=int(replicates))
    unit_jitter_z = rng.standard_normal(size=(int(replicates), int(marker_count)))
    outlier_pair_idx = rng.integers(0, int(marker_count), size=int(replicates))
    outlier_offset_ms = rng.uniform(lo_ms, hi_ms, size=int(replicates))
    return SyncEstimatorComparisonGT(
        seed=int(seed),
        nominal_sfreq_hz=float(nominal_sfreq_hz),
        base_lag_s=float(base_lag_s),
        marker_count=int(marker_count),
        edge_margin_frac=float(edge_margin_frac),
        span_coverage=float(span_coverage),
        jitter_ms=float(jitter_ms),
        outlier_range_ms=(lo_ms, hi_ms),
        replicates=int(replicates),
        duration_s_grid=np.linspace(
            float(duration_min_s), float(duration_max_s), int(duration_steps)
        ),
        drift_ppm_grid=np.linspace(
            float(drift_min_ppm), float(drift_max_ppm), int(drift_steps)
        ),
        subsample_phase_u=subsample_phase_u,
        unit_jitter_z=unit_jitter_z,
        outlier_pair_idx=outlier_pair_idx,
        outlier_offset_ms=outlier_offset_ms,
    )


def build_cell_marker_arrays(
    *,
    nominal_sfreq_hz: float,
    duration_s: float,
    drift_ppm: float,
    span_coverage: float,
    jitter_ms: float,
    base_lag_s: float,
    edge_margin_frac: float,
    subsample_phase_u: np.ndarray,
    unit_jitter_z: np.ndarray,
    outlier_pair_idx: np.ndarray | None = None,
    outlier_offset_ms: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build exact ``(ext_times [N], obs_lfp_times [M, N], true_lags [M], f_true)`` for one cell."""
    f0 = float(nominal_sfreq_hz)
    f_true = f0 * (1.0 + float(drift_ppm) * 1e-6)
    ratio = f_true / f0
    n_markers = int(unit_jitter_z.shape[1])

    t_start = float(edge_margin_frac) * float(duration_s)
    t_end = min(
        (1.0 - float(edge_margin_frac)) * float(duration_s),
        t_start + float(span_coverage) * float(duration_s),
    )
    ext_times = np.linspace(t_start, t_end, n_markers, dtype=float)
    true_lags = float(base_lag_s) + np.asarray(subsample_phase_u, dtype=float) / f_true

    # Observed LFP nominal time: (t_ext + true_lag) * (f_true / f0) + jitter + optional outlier.
    obs_lfp = (
        (ext_times[None, :] + true_lags[:, None]) * ratio
        + np.asarray(unit_jitter_z, dtype=float) * (float(jitter_ms) * 1e-3)
    )
    if outlier_pair_idx is not None and outlier_offset_ms is not None:
        idx_arr = np.asarray(outlier_pair_idx, dtype=int)
        off_s = np.asarray(outlier_offset_ms, dtype=float) * 1e-3
        obs_lfp = obs_lfp.copy()
        obs_lfp[np.arange(obs_lfp.shape[0]), idx_arr] += off_s

    return ext_times, obs_lfp, true_lags, f_true


def save_sync_heatmap_gt_archive(
    gt: SyncHeatmapGridGT,
    out_dir: str | Path,
    stem: str = "sync_s2_ground_truth",
) -> dict[str, Path]:
    """Persist compact S2 CRN ground-truth archive (.npz + .json)."""
    return export_gt_bundle(
        out_dir,
        stem,
        metadata={
            "family": "GT-6",
            "module": "s2_heatmap",
            "seed": gt.seed,
            "nominal_sfreq_hz": gt.nominal_sfreq_hz,
            "base_lag_s": gt.base_lag_s,
            "marker_count": gt.marker_count,
            "edge_margin_frac": gt.edge_margin_frac,
            "replicates": gt.replicates,
            "drift_ppm_range": [float(gt.drift_ppm_grid[0]), float(gt.drift_ppm_grid[-1])],
            "drift_steps": int(gt.drift_ppm_grid.size),
            "duration_s_range": [float(gt.duration_s_grid[0]), float(gt.duration_s_grid[-1])],
            "duration_steps": int(gt.duration_s_grid.size),
            "scenarios": [
                {
                    "label": sc.label,
                    "jitter_ms": sc.jitter_ms,
                    "span_coverage": sc.span_coverage,
                }
                for sc in gt.scenarios
            ],
        },
        arrays={
            "drift_ppm_grid": gt.drift_ppm_grid,
            "duration_s_grid": gt.duration_s_grid,
            "subsample_phase_u": gt.subsample_phase_u,
            "unit_jitter_z": gt.unit_jitter_z,
        },
    )


def save_sync_estimator_comparison_gt_archive(
    gt: SyncEstimatorComparisonGT,
    out_dir: str | Path,
    stem: str = "sync_t1_ground_truth",
) -> dict[str, Path]:
    """Persist compact T1 tutorial estimator-comparison CRN archive (.npz + .json)."""
    return export_gt_bundle(
        out_dir,
        stem,
        metadata={
            "family": "GT-6",
            "module": "t1_estimator_comparison",
            "scope": "tutorial_only",
            "seed": gt.seed,
            "nominal_sfreq_hz": gt.nominal_sfreq_hz,
            "base_lag_s": gt.base_lag_s,
            "marker_count": gt.marker_count,
            "edge_margin_frac": gt.edge_margin_frac,
            "span_coverage": gt.span_coverage,
            "jitter_ms": gt.jitter_ms,
            "outlier_range_ms": list(gt.outlier_range_ms),
            "replicates": gt.replicates,
            "duration_s_range": [float(gt.duration_s_grid[0]), float(gt.duration_s_grid[-1])],
            "duration_steps": int(gt.duration_s_grid.size),
            "drift_ppm_range": [float(gt.drift_ppm_grid[0]), float(gt.drift_ppm_grid[-1])],
            "drift_steps": int(gt.drift_ppm_grid.size),
        },
        arrays={
            "duration_s_grid": gt.duration_s_grid,
            "drift_ppm_grid": gt.drift_ppm_grid,
            "subsample_phase_u": gt.subsample_phase_u,
            "unit_jitter_z": gt.unit_jitter_z,
            "outlier_pair_idx": gt.outlier_pair_idx,
            "outlier_offset_ms": gt.outlier_offset_ms,
        },
    )


def generate_sync_contract_fixtures(
    *,
    nominal_sfreq_hz: float,
    seed: int,
    medtronic_stim_source: str = DEFAULT_MEDTRONIC_STIM_SOURCE,
) -> dict[str, Any]:
    """Build deterministic MNE Raw fixtures for S3 engineering contract checks."""
    f0 = float(nominal_sfreq_hz)
    n_times = int(round(20.0 * f0))
    rng = derive_rng(seed, "gt6_sync", "s3_contracts", f0)
    base_data = rng.normal(0.0, 1e-5, size=(2, n_times))

    def _make_raw(first_samp: int = 0) -> mne.io.RawArray:
        info = mne.create_info(["CH0", "CH1"], sfreq=f0, ch_types="dbs")
        return mne.io.RawArray(
            base_data.copy(), info, first_samp=first_samp, verbose="ERROR"
        )

    raw_pos = _make_raw()
    raw_pos.set_annotations(
        mne.Annotations(
            onset=[0.5, 1.5, 5.0],
            duration=[0.0, 2.0, 1.0],
            description=["pre_drop", "straddle", "keep_span"],
        )
    )

    raw_neg = _make_raw()
    raw_neg.set_annotations(
        mne.Annotations(
            onset=[3.0],
            duration=[1.0],
            description=["task_event"],
            extras=[{"source": "unit_contract"}],
        )
    )

    first_samp = int(round(2.5 * f0))
    base_dt = datetime(2026, 6, 1, 8, 0, 0, tzinfo=timezone.utc)
    raw_fs = _make_raw(first_samp=first_samp)
    raw_fs.set_meas_date(base_dt)
    raw_fs.set_annotations(
        mne.Annotations(onset=[6.0], duration=[0.0], description=["marker_rel6"])
    )

    raw_imm = _make_raw()

    raw_seed = _make_raw()
    raw_seed.set_annotations(
        mne.Annotations(
            onset=[1.0, 2.0, 3.0, 4.0, 5.0],
            duration=[0.5, 0.0, 0.2, 0.0, 0.0],
            description=["BAD_gap", "valid_a", "bad_motion", "stim_evt", "valid_b"],
            extras=[{}, {}, {}, {"source": medtronic_stim_source}, {}],
        )
    )

    return {
        "sfreq_hz": f0,
        "n_times": n_times,
        "base_data": base_data,
        "raw_pos": raw_pos,
        "raw_neg": raw_neg,
        "raw_fs": raw_fs,
        "first_samp": first_samp,
        "base_dt": base_dt,
        "raw_imm": raw_imm,
        "raw_seed": raw_seed,
    }
