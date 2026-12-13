"""Ground-truth benchmark engine and CLI for LFP-TensorPipe import-time Sync.

Consumes pure synthetic ground truth from ``lfptensorpipe.ground_truth.sync``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
from pathlib import Path
import tempfile
from typing import Any

import mne
import numpy as np
import pandas as pd
from scipy.signal import correlate

from lfptensorpipe.ground_truth.common import derive_rng
from lfptensorpipe.ground_truth.sync import (
    SyncAnalyticSpec,
    SyncEstimatorComparisonGT,
    SyncHeatmapGridGT,
    build_cell_marker_arrays,
    build_sync_analytic_spec,
    generate_sync_contract_fixtures,
    generate_sync_e2e_case,
    generate_sync_estimator_comparison_gt,
    generate_sync_heatmap_gt,
    save_sync_estimator_comparison_gt_archive,
    save_sync_heatmap_gt_archive,
    write_external_sync_files,
)
from lfptensorpipe.io.source_metadata import MEDTRONIC_STIM_SOURCE
from lfptensorpipe.io.sync.core import (
    build_synced_raw,
    detect_raw_channel_markers,
    estimate_sync_from_pairs,
    load_external_markers_from_audio,
    load_external_markers_from_csv,
    resolve_sync_estimator,
    resolve_sync_shift,
    seed_lfp_markers_from_raw,
)
from lfptensorpipe.io.sync.models import (
    MarkerPair,
    MarkerPoint,
    PeakDetectConfig,
    SyncEstimator,
)
from paper.pd.validation.sync_config import (
    SyncBenchmarkConfig,
    VALID_STAGES,
    atomic_write_csv,
    atomic_write_pickle,
    guard_planned_outputs,
    DEFAULT_ROOT,
    sync_benchmark_config,
)

CONTRACT_CHECK_ORDER: tuple[str, ...] = (
    "pos_lag_trim",
    "neg_lag_pad_bad",
    "first_samp_meas_date",
    "subsample_quantization",
    "immutability_lowpass",
    "marker_seed_filter",
)

_REWEIGHTED_LTS_MAD_SCALE: float = 1.4826
_REWEIGHTED_LTS_INLIER_Z: float = 3.5
_REWEIGHTED_LTS_MIN_SPAN_RATIO: float = 0.25
EQUIVALENCE_AUDIT_TOL_MS: float = 1e-8


def _match_peaks_f1(
    detected: np.ndarray, truth: np.ndarray, *, tol_s: float = 0.05
) -> tuple[float, float, float, float, float]:
    if detected.size == 0 or truth.size == 0:
        return 0.0, 0.0, 0.0, float("nan"), float("nan")
    used = np.zeros(truth.size, dtype=bool)
    errors_ms: list[float] = []
    for det in detected:
        diffs = np.abs(truth - det)
        diffs[used] = np.inf
        idx = int(np.argmin(diffs))
        if diffs[idx] <= tol_s:
            used[idx] = True
            errors_ms.append(float(diffs[idx] * 1000.0))
    tp = len(errors_ms)
    precision = tp / float(detected.size)
    recall = tp / float(truth.size)
    f1 = (
        0.0
        if (precision + recall) == 0.0
        else (2.0 * precision * recall) / (precision + recall)
    )
    med_err = float(np.median(errors_ms)) if errors_ms else float("nan")
    max_err = float(np.max(errors_ms)) if errors_ms else float("nan")
    return precision, recall, f1, med_err, max_err


def _compute_psd_db_window(
    signal: np.ndarray,
    sfreq_hz: float,
    *,
    fmin_hz: float,
    fmax_hz: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    x = np.asarray(signal, dtype=float) - float(np.mean(signal))
    win = np.hanning(x.size)
    n_fft = 1 << int(math.ceil(math.log2(max(256, x.size * 4))))
    spec = np.fft.rfft(x * win, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sfreq_hz))
    power = (np.abs(spec) ** 2) / max(float(np.sum(win**2)), 1e-12)
    mask = (freqs >= fmin_hz) & (freqs <= fmax_hz)
    f_win = freqs[mask]
    p_win = power[mask]
    peak_freq = float(f_win[int(np.argmax(p_win))])
    p_db = 10.0 * np.log10(np.maximum(p_win, 1e-30) / max(float(np.max(p_win)), 1e-30))
    return f_win, p_db, peak_freq


def _measure_transient_alignment(
    synced_sig: np.ndarray,
    sfreq_after_hz: float,
    spec: SyncAnalyticSpec,
    *,
    valid_start_s: float,
) -> tuple[float, float]:
    lags_ms: list[float] = []
    corrs: list[float] = []
    half_win_s = 1.5
    n_sig = synced_sig.size
    for center in spec.transient_times_s:
        if center - half_win_s < valid_start_s:
            continue
        start = max(0, int(round((center - half_win_s) * sfreq_after_hz)))
        stop = min(n_sig, int(round((center + half_win_s) * sfreq_after_hz)))
        if stop - start < 20:
            continue
        seg_sync = synced_sig[start:stop]
        t_seg = np.arange(start, stop, dtype=float) / float(sfreq_after_hz)
        seg_true = spec.eval_lfp0(t_seg)
        a = seg_sync - float(np.mean(seg_sync))
        b = seg_true - float(np.mean(seg_true))
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        corrs.append(float(np.dot(a, b) / denom) if denom > 0 else float("nan"))
        xcorr = correlate(a, b, mode="full")
        lag_samp = int(np.argmax(xcorr)) - (a.size - 1)
        lags_ms.append(abs(lag_samp / float(sfreq_after_hz) * 1000.0))
    max_lag_ms = float(np.max(lags_ms)) if lags_ms else float("nan")
    mean_r = float(np.mean(corrs)) if corrs else float("nan")
    return max_lag_ms, mean_r


def _extract_representative_trace_rows(
    *,
    spec: SyncAnalyticSpec,
    unsynced_raw: mne.io.BaseRaw,
    synced_by_mode: dict[str, tuple[mne.io.BaseRaw, int, float]],
    true_lag_s: float,
    beta_freq_hz: float,
) -> list[dict[str, Any]]:
    lag_case = (
        f"Positive lag (+{true_lag_s:.3f} s)"
        if true_lag_s >= 0
        else f"Negative lag ({true_lag_s:.3f} s)"
    )
    f0 = float(unsynced_raw.info["sfreq"])
    unsynced_sig = unsynced_raw.get_data(picks=["LFP_0"])[0] * 1e6
    t_unsync = np.arange(unsynced_sig.size, dtype=float) / f0

    pad_spans: list[tuple[float, float]] = []
    if "lag_and_sfreq" in synced_by_mode:
        synced_full, shift_full, _ = synced_by_mode["lag_and_sfreq"]
        if shift_full < 0:
            pad_spans.append((0.0, abs(shift_full) / float(synced_full.info["sfreq"])))

    records: list[dict[str, Any]] = []

    t_head_gt = np.linspace(0.0, 5.0, 1200)
    records.append(
        {
            "LagCase": lag_case,
            "SignalView": "Head boundary (0–5 s)",
            "Series": "Ground truth",
            "Value": pd.Series(spec.eval_lfp0(t_head_gt) * 1e6, index=t_head_gt),
            "BadPaddingSpans": pad_spans,
        }
    )
    if "lag_and_sfreq" in synced_by_mode:
        raw_ls, _, _ = synced_by_mode["lag_and_sfreq"]
        sig_ls = raw_ls.get_data(picks=["LFP_0"])[0] * 1e6
        t_ls = np.arange(sig_ls.size, dtype=float) / float(raw_ls.info["sfreq"])
        mask = (t_ls >= 0.0) & (t_ls <= 5.0)
        records.append(
            {
                "LagCase": lag_case,
                "SignalView": "Head boundary (0–5 s)",
                "Series": "Offset + Drift",
                "Value": pd.Series(sig_ls[mask], index=t_ls[mask]),
                "BadPaddingSpans": pad_spans,
            }
        )

    t_late = spec.transient_times_s[2]
    win_lo, win_hi = t_late - 1.2, t_late + 1.2
    t_late_gt = np.linspace(win_lo, win_hi, 1000)
    records.append(
        {
            "LagCase": lag_case,
            "SignalView": f"Late transient ({t_late:.0f} s)",
            "Series": "Ground truth",
            "Value": pd.Series(spec.eval_lfp0(t_late_gt) * 1e6, index=t_late_gt),
            "BadPaddingSpans": [],
        }
    )
    m_un = (t_unsync >= win_lo) & (t_unsync <= win_hi)
    records.append(
        {
            "LagCase": lag_case,
            "SignalView": f"Late transient ({t_late:.0f} s)",
            "Series": "Unsynced",
            "Value": pd.Series(unsynced_sig[m_un], index=t_unsync[m_un]),
            "BadPaddingSpans": [],
        }
    )
    for mode_key, label in (("lag_only", "Offset only"), ("lag_and_sfreq", "Offset + Drift")):
        if mode_key not in synced_by_mode:
            continue
        raw_m, _, _ = synced_by_mode[mode_key]
        sig_m = raw_m.get_data(picks=["LFP_0"])[0] * 1e6
        t_m = np.arange(sig_m.size, dtype=float) / float(raw_m.info["sfreq"])
        m_w = (t_m >= win_lo) & (t_m <= win_hi)
        records.append(
            {
                "LagCase": lag_case,
                "SignalView": f"Late transient ({t_late:.0f} s)",
                "Series": label,
                "Value": pd.Series(sig_m[m_w], index=t_m[m_w]),
                "BadPaddingSpans": [],
            }
        )

    f_lo, f_hi = beta_freq_hz - 0.4, beta_freq_hz + 0.4
    t_gt_full = np.arange(int(round(spec.duration_s * f0)), dtype=float) / f0
    f_gt, p_gt, _ = _compute_psd_db_window(
        spec.eval_lfp0(t_gt_full), f0, fmin_hz=f_lo, fmax_hz=f_hi
    )
    records.append(
        {
            "LagCase": lag_case,
            "SignalView": f"Beta PSD ({f_lo:.1f}–{f_hi:.1f} Hz)",
            "Series": "Ground truth",
            "Value": pd.Series(p_gt, index=f_gt),
            "BadPaddingSpans": [],
        }
    )
    f_un, p_un, _ = _compute_psd_db_window(
        unsynced_raw.get_data(picks=["LFP_0"])[0], f0, fmin_hz=f_lo, fmax_hz=f_hi
    )
    records.append(
        {
            "LagCase": lag_case,
            "SignalView": f"Beta PSD ({f_lo:.1f}–{f_hi:.1f} Hz)",
            "Series": "Unsynced",
            "Value": pd.Series(p_un, index=f_un),
            "BadPaddingSpans": [],
        }
    )
    for mode_key, label in (("lag_only", "Offset only"), ("lag_and_sfreq", "Offset + Drift")):
        if mode_key not in synced_by_mode:
            continue
        raw_m, shift_m, _ = synced_by_mode[mode_key]
        valid_start = abs(shift_m) if shift_m < 0 else 0
        f_m, p_m, _ = _compute_psd_db_window(
            raw_m.get_data(picks=["LFP_0"])[0][valid_start:],
            float(raw_m.info["sfreq"]),
            fmin_hz=f_lo,
            fmax_hz=f_hi,
        )
        records.append(
            {
                "LagCase": lag_case,
                "SignalView": f"Beta PSD ({f_lo:.1f}–{f_hi:.1f} Hz)",
                "Series": label,
                "Value": pd.Series(p_m, index=f_m),
                "BadPaddingSpans": [],
            }
        )

    return records


def run_s1_e2e(
    config: SyncBenchmarkConfig,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run S1 end-to-end waveform recovery using ``lfptensorpipe.ground_truth.sync``."""
    cfg = config.s1_e2e
    duration_s = float(cfg["duration_s"])
    beta_freq_hz = float(cfg["beta_freq_hz"])
    audio_sfreq_hz = int(cfg["audio_sfreq_hz"])
    marker_count = int(cfg["marker_count"])
    pathways = list(cfg["pathways"])
    modes = list(cfg["modes"])
    rep_sfreq = float(cfg["representative_sfreq_hz"])
    rep_drift = float(cfg["representative_drift_ppm"])

    rows: list[dict[str, Any]] = []
    trace_records: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="lfptp_sync_s1_") as tmp_name:
        tmp_dir = Path(tmp_name)
        for true_lag_s in cfg["true_lags_s"]:
            spec = build_sync_analytic_spec(
                duration_s=duration_s,
                beta_freq_hz=beta_freq_hz,
                marker_count=marker_count,
                true_lag_s=float(true_lag_s),
                seed=config.seed,
            )
            audio_path, csv_path = write_external_sync_files(
                spec, audio_sfreq_hz=audio_sfreq_hz, out_dir=tmp_dir
            )
            min_dist_s = max(0.5, 0.4 * float(np.min(np.diff(spec.marker_times_s))))
            ext_audio_markers, _ = load_external_markers_from_audio(
                str(audio_path),
                PeakDetectConfig(
                    min_distance_s=min_dist_s,
                    height=0.5,
                    prominence=0.4,
                    max_peaks=marker_count,
                    use_abs=True,
                ),
            )
            ext_csv_markers = load_external_markers_from_csv(str(csv_path))
            ext_audio_times = np.array([m.time_s for m in ext_audio_markers], dtype=float)
            _, _, ext_audio_f1, ext_audio_med_ms, _ = _match_peaks_f1(
                ext_audio_times, spec.marker_times_s
            )

            for nominal_sfreq in cfg["nominal_sfreq_hz"]:
                for drift_ppm in cfg["drift_ppm"]:
                    case = generate_sync_e2e_case(
                        spec,
                        nominal_sfreq_hz=float(nominal_sfreq),
                        true_lag_s=float(true_lag_s),
                        drift_ppm=float(drift_ppm),
                        audio_path=audio_path,
                        csv_path=csv_path,
                    )
                    unsynced_raw = case.unsynced_raw
                    f_true = case.true_sfreq_hz
                    unsynced_lfp0 = unsynced_raw.get_data(picks=["LFP_0"])[0]

                    lfp_wave_markers, _ = detect_raw_channel_markers(
                        unsynced_raw,
                        "LFP_sync",
                        PeakDetectConfig(
                            min_distance_s=min_dist_s,
                            height=250e-6,
                            prominence=200e-6,
                            max_peaks=marker_count,
                            use_abs=True,
                        ),
                    )
                    lfp_ann_all = seed_lfp_markers_from_raw(unsynced_raw)
                    lfp_ann_markers = [
                        m for m in lfp_ann_all if m.label.startswith("sync_tag_")
                    ]

                    wave_times = np.array([m.time_s for m in lfp_wave_markers], dtype=float)
                    _, _, lfp_wave_f1, lfp_wave_med_ms, _ = _match_peaks_f1(
                        wave_times, case.true_lfp_marker_nominal_s
                    )

                    is_rep_case = math.isclose(
                        float(nominal_sfreq), rep_sfreq
                    ) and math.isclose(float(drift_ppm), rep_drift)
                    rep_synced_by_mode: dict[str, tuple[mne.io.BaseRaw, int, float]] = {}

                    for pathway in pathways:
                        if pathway == "waveform_audio":
                            lfp_markers = lfp_wave_markers
                            ext_markers = ext_audio_markers
                            peak_f1 = min(lfp_wave_f1, ext_audio_f1)
                            peak_err_ms = max(lfp_wave_med_ms, ext_audio_med_ms)
                        else:
                            lfp_markers = lfp_ann_markers
                            ext_markers = ext_csv_markers
                            peak_f1 = 1.0
                            peak_err_ms = 0.0

                        pairs = [
                            MarkerPair(
                                pair_id=i,
                                lfp_marker_index=lfp_markers[i].marker_index,
                                external_marker_index=ext_markers[i].marker_index,
                            )
                            for i in range(min(len(lfp_markers), len(ext_markers)))
                        ]

                        for mode in modes:
                            correct_sfreq = mode == "lag_and_sfreq"
                            estimate = estimate_sync_from_pairs(
                                lfp_markers=lfp_markers,
                                external_markers=ext_markers,
                                pairs=pairs,
                                sfreq_before_hz=float(nominal_sfreq),
                                correct_sfreq=correct_sfreq,
                            )
                            shift_samples, effective_lag_s = resolve_sync_shift(estimate)
                            synced_raw = build_synced_raw(unsynced_raw, estimate)
                            synced_lfp0 = synced_raw.get_data(picks=["LFP_0"])[0]
                            sfreq_after = float(synced_raw.info["sfreq"])

                            if is_rep_case and pathway == pathways[0]:
                                rep_synced_by_mode[mode] = (
                                    synced_raw,
                                    shift_samples,
                                    effective_lag_s,
                                )

                            if shift_samples >= 0:
                                overlap_diff = float(
                                    np.max(
                                        np.abs(
                                            synced_lfp0 - unsynced_lfp0[shift_samples:]
                                        )
                                    )
                                )
                                valid_start_idx = 0
                            else:
                                pad = abs(shift_samples)
                                overlap_diff = float(
                                    np.max(np.abs(synced_lfp0[pad:] - unsynced_lfp0))
                                )
                                valid_start_idx = pad

                            valid_start_s = valid_start_idx / sfreq_after

                            ann_errors_ms: list[float] = []
                            ann_map = {
                                str(desc): float(onset)
                                for onset, desc in zip(
                                    synced_raw.annotations.onset,
                                    synced_raw.annotations.description,
                                )
                            }
                            for idx, t_ev in enumerate(spec.event_times_s):
                                key = f"event_{idx:02d}"
                                if key in ann_map:
                                    ann_errors_ms.append(
                                        abs(ann_map[key] - float(t_ev)) * 1000.0
                                    )
                            max_ann_err_ms = (
                                float(np.max(ann_errors_ms))
                                if ann_errors_ms
                                else float("nan")
                            )

                            max_xcorr_lag_ms, mean_transient_r = (
                                _measure_transient_alignment(
                                    synced_lfp0,
                                    sfreq_after,
                                    spec,
                                    valid_start_s=valid_start_s,
                                )
                            )
                            _, _, peak_freq_hz = _compute_psd_db_window(
                                synced_lfp0[valid_start_idx:],
                                sfreq_after,
                                fmin_hz=beta_freq_hz - 2.0,
                                fmax_hz=beta_freq_hz + 2.0,
                            )

                            rows.append(
                                {
                                    "NominalSfreqHz": float(nominal_sfreq),
                                    "TrueSfreqHz": f_true,
                                    "TrueLagS": float(true_lag_s),
                                    "LagSign": "Positive" if true_lag_s >= 0 else "Negative",
                                    "DriftPpm": float(drift_ppm),
                                    "Pathway": pathway,
                                    "Mode": mode,
                                    "Estimator": estimate.estimator,
                                    "CorrectSfreq": correct_sfreq,
                                    "PairCount": len(pairs),
                                    "PeakF1": peak_f1,
                                    "PeakMedianErrMs": peak_err_ms,
                                    "EstimatedLagS": float(estimate.lag_s),
                                    "EffectiveLagS": float(effective_lag_s),
                                    "ShiftSamples": int(shift_samples),
                                    "LagErrMs": abs(float(estimate.lag_s) - float(true_lag_s))
                                    * 1000.0,
                                    "EffectiveLagErrMs": abs(
                                        float(effective_lag_s) - float(true_lag_s)
                                    )
                                    * 1000.0,
                                    "HalfSampleBoundMs": 500.0 / f_true,
                                    "EstimatedSfreqHz": sfreq_after,
                                    "RateErrHz": abs(sfreq_after - f_true),
                                    "RateErrPpm": abs(sfreq_after - f_true) / f_true * 1e6,
                                    "FitRmseMs": float(estimate.rmse_ms)
                                    if estimate.rmse_ms is not None
                                    else float("nan"),
                                    "FitR2": float(estimate.r2)
                                    if estimate.r2 is not None
                                    else float("nan"),
                                    "MaxEventRetimingErrMs": max_ann_err_ms,
                                    "MaxTransientLagMs": max_xcorr_lag_ms,
                                    "MeanTransientR": mean_transient_r,
                                    "RecoveredBetaPeakHz": peak_freq_hz,
                                    "BetaPeakErrHz": abs(peak_freq_hz - beta_freq_hz),
                                    "MaxOverlapDiffV": overlap_diff,
                                }
                            )

                    if is_rep_case and rep_synced_by_mode:
                        trace_records.extend(
                            _extract_representative_trace_rows(
                                spec=spec,
                                unsynced_raw=unsynced_raw,
                                synced_by_mode=rep_synced_by_mode,
                                true_lag_s=float(true_lag_s),
                                beta_freq_hz=beta_freq_hz,
                            )
                        )

    return pd.DataFrame(rows), trace_records


def _vectorized_estimate_batch(
    *,
    ext_times: np.ndarray,
    obs_lfp: np.ndarray,
    sfreq_before_hz: float,
    correct_sfreq: bool,
    estimator: SyncEstimator,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized mirror of ``estimate_sync_from_pairs`` over batch shape ``(B, N)``."""
    f0 = float(sfreq_before_hz)
    batch_size, n = obs_lfp.shape
    if not correct_sfreq:
        delta = obs_lfp - ext_times[None, :]
        sfreq_after = np.full(batch_size, f0, dtype=float)
        if estimator == "ols":
            return np.mean(delta, axis=-1), sfreq_after
        if estimator == "median":
            return np.median(delta, axis=-1), sfreq_after
        # "reweighted_lts"
        if n <= 3:
            return np.median(delta, axis=-1), sfreq_after
        h = (n // 2) + 1
        ordered = np.sort(delta, axis=-1)
        n_win = n - h + 1
        sse_stack = np.empty((n_win, batch_size), dtype=float)
        mean_stack = np.empty((n_win, batch_size), dtype=float)
        for start in range(n_win):
            win = ordered[:, start : start + h]
            w_mean = np.mean(win, axis=-1)
            mean_stack[start] = w_mean
            sse_stack[start] = np.sum((win - w_mean[:, None]) ** 2, axis=-1)
        best_start = np.argmin(sse_stack, axis=0)
        best_mean = mean_stack[best_start, np.arange(batch_size)]
        residuals = np.abs(delta - best_mean[:, None])
        scale = np.maximum(
            _REWEIGHTED_LTS_MAD_SCALE * np.median(residuals, axis=-1),
            0.5 / f0,
        )
        inliers = residuals <= (_REWEIGHTED_LTS_INLIER_Z * scale[:, None])
        counts = np.sum(inliers, axis=-1)
        inlier_mean = np.sum(np.where(inliers, delta, 0.0), axis=-1) / np.maximum(
            counts, 1
        )
        lag = np.where(counts >= h, inlier_mean, best_mean)
        return lag, sfreq_after

    # correct_sfreq == True
    y = obs_lfp * f0
    if estimator == "ols":
        x_mean = float(np.mean(ext_times))
        xc = ext_times - x_mean
        denom = float(np.sum(xc**2))
        y_mean = np.mean(y, axis=-1)
        slope = np.sum((y - y_mean[:, None]) * xc[None, :], axis=-1) / denom
        intercept = y_mean - slope * x_mean
        return intercept / slope, slope

    if estimator == "median":
        idx_i, idx_j = np.triu_indices(n, k=1)
        dx = ext_times[idx_j] - ext_times[idx_i]
        slopes = (y[:, idx_j] - y[:, idx_i]) / dx[None, :]
        slope = np.median(slopes, axis=-1)
        intercept = np.median(y - slope[:, None] * ext_times[None, :], axis=-1)
        return intercept / slope, slope

    # "reweighted_lts" (exact 2D pairwise-line LTS for 4 <= N <= 30)
    if n <= 3:
        x_mean = float(np.mean(ext_times))
        xc = ext_times - x_mean
        denom = float(np.sum(xc**2))
        y_mean = np.mean(y, axis=-1)
        slope = np.sum((y - y_mean[:, None]) * xc[None, :], axis=-1) / denom
        intercept = y_mean - slope * x_mean
        return intercept / slope, slope

    h = (n // 2) + 1
    min_span = _REWEIGHTED_LTS_MIN_SPAN_RATIO * float(np.ptp(ext_times))
    idx_i, idx_j = np.triu_indices(n, k=1)
    dx = ext_times[idx_j] - ext_times[idx_i]
    cand_span = np.abs(dx)
    cand_k = (y[:, idx_j] - y[:, idx_i]) / dx[None, :]
    cand_b = y[:, idx_i] - cand_k * ext_times[None, idx_i]

    res2 = (
        y[:, None, :]
        - (cand_k[:, :, None] * ext_times[None, None, :] + cand_b[:, :, None])
    ) ** 2
    res2_masked = np.where(cand_k[:, :, None] > 0.0, res2, np.inf)
    rank_res2 = res2_masked.copy()
    cand_cols = np.arange(idx_i.size)
    rank_res2[:, cand_cols, idx_i] = -1.0
    rank_res2[:, cand_cols, idx_j] = -1.0
    h_order = np.argsort(rank_res2, axis=-1, kind="stable")[:, :, :h]
    trimmed_sse = np.sum(np.take_along_axis(res2_masked, h_order, axis=-1), axis=-1)
    h_spans = np.ptp(ext_times[h_order], axis=-1)
    span_ok = (h_spans >= min_span) & np.isfinite(trimmed_sse)
    has_span_ok = np.any(span_ok, axis=-1, keepdims=True)
    trimmed_sse = np.where(has_span_ok & ~span_ok, np.inf, trimmed_sse)

    min_sse = np.min(trimmed_sse, axis=-1, keepdims=True)
    tol = 1e-18 * np.maximum(1.0, min_sse)
    tied = trimmed_sse <= (min_sse + tol)
    tied_span = np.where(tied, cand_span[None, :], -1.0)
    best_c = np.argmax(tied_span, axis=-1)

    row_idx = np.arange(batch_size)
    h_idx = h_order[row_idx, best_c, :]
    x_h = ext_times[h_idx]
    y_h = np.take_along_axis(y, h_idx, axis=-1)
    xh_mean = np.mean(x_h, axis=-1, keepdims=True)
    yh_mean = np.mean(y_h, axis=-1, keepdims=True)
    xh_c = x_h - xh_mean
    k0 = np.sum(xh_c * (y_h - yh_mean), axis=-1) / np.sum(xh_c**2, axis=-1)
    b0 = yh_mean[:, 0] - k0 * xh_mean[:, 0]

    res_s = np.abs(y - (k0[:, None] * ext_times[None, :] + b0[:, None])) / k0[:, None]
    scale_s = np.maximum(
        _REWEIGHTED_LTS_MAD_SCALE * np.median(res_s, axis=-1),
        0.5 / f0,
    )
    inliers = res_s <= (_REWEIGHTED_LTS_INLIER_Z * scale_s[:, None])
    counts = np.sum(inliers, axis=-1)
    inlier_max = np.max(np.where(inliers, ext_times[None, :], -np.inf), axis=-1)
    inlier_min = np.min(np.where(inliers, ext_times[None, :], np.inf), axis=-1)
    inlier_span = inlier_max - inlier_min
    w = inliers.astype(float)
    w_sum = np.maximum(np.sum(w, axis=-1), 1.0)
    x_bar = np.sum(w * ext_times[None, :], axis=-1) / w_sum
    y_bar = np.sum(w * y, axis=-1) / w_sum
    dx_in = ext_times[None, :] - x_bar[:, None]
    denom = np.sum(w * (dx_in**2), axis=-1)
    valid_refit = (counts >= h) & (denom > 0.0) & (inlier_span >= min_span)
    k_final = np.where(
        valid_refit,
        np.sum(w * dx_in * (y - y_bar[:, None]), axis=-1)
        / np.where(valid_refit, denom, 1.0),
        k0,
    )
    b_final = np.where(valid_refit, y_bar - k_final * x_bar, b0)
    return b_final / k_final, k_final


def _e_max_ms_from_estimates(
    *,
    lag_s: np.ndarray,
    sfreq_after: np.ndarray,
    true_lag_s: np.ndarray,
    f_true: np.ndarray,
    duration_s: float,
) -> np.ndarray:
    shift_samples = np.rint(lag_s * sfreq_after)
    eff_lag = shift_samples / sfreq_after
    ratio = f_true / sfreq_after
    e0 = ratio * true_lag_s - eff_lag
    e_end = (ratio - 1.0) * float(duration_s) + e0
    return np.maximum(np.abs(e0), np.abs(e_end)) * 1000.0


def _production_cell_median_e_max_ms(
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
    correct_sfreq: bool,
    estimator: SyncEstimator | None,
    outlier_pair_idx: np.ndarray | None = None,
    outlier_offset_ms: np.ndarray | None = None,
) -> float:
    ext_times, obs_lfp, true_lags, f_true = build_cell_marker_arrays(
        nominal_sfreq_hz=nominal_sfreq_hz,
        duration_s=duration_s,
        drift_ppm=drift_ppm,
        span_coverage=span_coverage,
        jitter_ms=jitter_ms,
        base_lag_s=base_lag_s,
        edge_margin_frac=edge_margin_frac,
        subsample_phase_u=subsample_phase_u,
        unit_jitter_z=unit_jitter_z,
        outlier_pair_idx=outlier_pair_idx,
        outlier_offset_ms=outlier_offset_ms,
    )
    n_pairs = ext_times.size
    ext_markers = tuple(
        MarkerPoint(i, float(t), f"ext_{i}", "gt_ext")
        for i, t in enumerate(ext_times)
    )
    pairs = tuple(MarkerPair(i, i, i) for i in range(n_pairs))
    vals = np.empty(obs_lfp.shape[0], dtype=float)
    for r in range(obs_lfp.shape[0]):
        lfp_markers = tuple(
            MarkerPoint(i, float(t), f"lfp_{i}", "gt_lfp")
            for i, t in enumerate(obs_lfp[r])
        )
        est = estimate_sync_from_pairs(
            lfp_markers=lfp_markers,
            external_markers=ext_markers,
            pairs=pairs,
            sfreq_before_hz=nominal_sfreq_hz,
            correct_sfreq=correct_sfreq,
            estimator=estimator,
        )
        _, eff_lag = resolve_sync_shift(est)
        ratio = f_true / est.sfreq_after_hz
        e0 = ratio * float(true_lags[r]) - eff_lag
        e_end = (ratio - 1.0) * float(duration_s) + e0
        vals[r] = max(abs(e0), abs(e_end)) * 1000.0
    return float(np.median(vals))


def run_s2_heatmap(
    config: SyncBenchmarkConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, SyncHeatmapGridGT]:
    """Run paper S2 smooth 100x100 heatmap and 500-cell production equivalence audit."""
    cfg = config.s2_heatmap
    gt = generate_sync_heatmap_gt(
        seed=config.seed,
        nominal_sfreq_hz=float(cfg["nominal_sfreq_hz"]),
        base_lag_s=float(cfg["base_lag_s"]),
        marker_count=int(cfg["marker_count"]),
        edge_margin_frac=float(cfg["edge_margin_frac"]),
        replicates=int(cfg["replicates"]),
        drift_min_ppm=float(cfg["drift_min_ppm"]),
        drift_max_ppm=float(cfg["drift_max_ppm"]),
        drift_steps=int(cfg["drift_steps"]),
        duration_min_s=float(cfg["duration_min_s"]),
        duration_max_s=float(cfg["duration_max_s"]),
        duration_steps=int(cfg["duration_steps"]),
        scenarios=[
            (s["label"], s["jitter_ms"], s["span_coverage"]) for s in cfg["scenarios"]
        ],
    )

    f0 = gt.nominal_sfreq_hz
    drifts = gt.drift_ppm_grid
    durations = gt.duration_s_grid
    n_drift = drifts.size
    n_rep = gt.replicates
    n_markers = gt.marker_count
    f_true_vec = f0 * (1.0 + drifts * 1e-6)  # (D,)
    ratio_vec = f_true_vec / f0  # (D,)
    true_lags_mat = gt.base_lag_s + gt.subsample_phase_u[None, :] / f_true_vec[:, None]  # (D, M)
    f_true_flat = np.repeat(f_true_vec, n_rep)
    true_lags_flat = true_lags_mat.reshape(-1)

    grid_rows: list[dict[str, Any]] = []
    modes = list(cfg["modes"])

    for sc in gt.scenarios:
        jitter_s_mat = gt.unit_jitter_z * (sc.jitter_ms * 1e-3)  # (M, N)
        for dur in durations:
            t_start = gt.edge_margin_frac * float(dur)
            t_end = min(
                (1.0 - gt.edge_margin_frac) * float(dur),
                t_start + sc.span_coverage * float(dur),
            )
            ext_times = np.linspace(t_start, t_end, n_markers, dtype=float)
            obs_lfp = (
                (ext_times[None, None, :] + true_lags_mat[:, :, None])
                * ratio_vec[:, None, None]
                + jitter_s_mat[None, :, :]
            ).reshape(n_drift * n_rep, n_markers)

            for mode in modes:
                correct_sfreq = mode == "lag_and_sfreq"
                est_name = resolve_sync_estimator(correct_sfreq, None)
                lag_s, sfreq_after = _vectorized_estimate_batch(
                    ext_times=ext_times,
                    obs_lfp=obs_lfp,
                    sfreq_before_hz=f0,
                    correct_sfreq=correct_sfreq,
                    estimator=est_name,
                )
                e_max = _e_max_ms_from_estimates(
                    lag_s=lag_s,
                    sfreq_after=sfreq_after,
                    true_lag_s=true_lags_flat,
                    f_true=f_true_flat,
                    duration_s=float(dur),
                ).reshape(n_drift, n_rep)
                q25, med, q75, p95 = np.percentile(e_max, [25.0, 50.0, 75.0, 95.0], axis=1)
                vmax = np.max(e_max, axis=1)
                for di in range(n_drift):
                    grid_rows.append(
                        {
                            "Scenario": sc.label,
                            "JitterMs": sc.jitter_ms,
                            "SpanCoverage": sc.span_coverage,
                            "Mode": mode,
                            "Estimator": est_name,
                            "DurationS": float(dur),
                            "DriftPpm": float(drifts[di]),
                            "MaxAlignErrMs_Median": float(med[di]),
                            "MaxAlignErrMs_IQR": float(q75[di] - q25[di]),
                            "MaxAlignErrMs_P95": float(p95[di]),
                            "MaxAlignErrMs_Max": float(vmax[di]),
                        }
                    )

    grid_df = pd.DataFrame(grid_rows)

    # 500-cell production-code equivalence audit.
    audit_n = min(int(cfg["audit_cells"]), len(grid_df))
    audit_rng = derive_rng(config.seed, "gt6_sync", "s2_audit_sample")
    sample_indices = np.sort(audit_rng.choice(len(grid_df), size=audit_n, replace=False))
    audit_rows: list[dict[str, Any]] = []
    for idx in sample_indices:
        row = grid_df.iloc[int(idx)]
        correct_sfreq = str(row["Mode"]) == "lag_and_sfreq"
        prod_med = _production_cell_median_e_max_ms(
            nominal_sfreq_hz=f0,
            duration_s=float(row["DurationS"]),
            drift_ppm=float(row["DriftPpm"]),
            span_coverage=float(row["SpanCoverage"]),
            jitter_ms=float(row["JitterMs"]),
            base_lag_s=gt.base_lag_s,
            edge_margin_frac=gt.edge_margin_frac,
            subsample_phase_u=gt.subsample_phase_u,
            unit_jitter_z=gt.unit_jitter_z,
            correct_sfreq=correct_sfreq,
            estimator=None,
        )
        vec_med = float(row["MaxAlignErrMs_Median"])
        abs_diff = abs(vec_med - prod_med)
        audit_rows.append(
            {
                "Scenario": str(row["Scenario"]),
                "Mode": str(row["Mode"]),
                "Estimator": str(row["Estimator"]),
                "DurationS": float(row["DurationS"]),
                "DriftPpm": float(row["DriftPpm"]),
                "VectorizedMedianMs": vec_med,
                "ProductionMedianMs": prod_med,
                "AbsDiffMs": abs_diff,
                "Pass": abs_diff < EQUIVALENCE_AUDIT_TOL_MS,
            }
        )
    audit_df = pd.DataFrame(audit_rows)
    if not audit_df["Pass"].all():
        worst = float(audit_df["AbsDiffMs"].max())
        raise RuntimeError(
            f"S2 vectorized-vs-production equivalence audit failed (max diff {worst:.3e} ms)."
        )
    return grid_df, audit_df, gt


def run_t1_estimator_comparison(
    config: SyncBenchmarkConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SyncEstimatorComparisonGT]:
    """Run tutorial-only 3x2 estimator comparison 100x100 heatmap (500 Hz, 1 outlier)."""
    cfg = config.t1_estimator_comparison
    gt = generate_sync_estimator_comparison_gt(
        seed=config.seed,
        nominal_sfreq_hz=float(cfg["nominal_sfreq_hz"]),
        base_lag_s=float(cfg["base_lag_s"]),
        marker_count=int(cfg["marker_count"]),
        edge_margin_frac=float(cfg["edge_margin_frac"]),
        span_coverage=float(cfg["span_coverage"]),
        jitter_ms=float(cfg["jitter_ms"]),
        outlier_range_ms=(
            float(cfg["outlier_range_ms"][0]),
            float(cfg["outlier_range_ms"][1]),
        ),
        replicates=int(cfg["replicates"]),
        duration_min_s=float(cfg["duration_min_s"]),
        duration_max_s=float(cfg["duration_max_s"]),
        duration_steps=int(cfg["duration_steps"]),
        drift_min_ppm=float(cfg["drift_min_ppm"]),
        drift_max_ppm=float(cfg["drift_max_ppm"]),
        drift_steps=int(cfg["drift_steps"]),
    )

    f0 = gt.nominal_sfreq_hz
    drifts = gt.drift_ppm_grid
    durations = gt.duration_s_grid
    n_drift = drifts.size
    n_rep = gt.replicates
    n_markers = gt.marker_count
    f_true_vec = f0 * (1.0 + drifts * 1e-6)
    ratio_vec = f_true_vec / f0
    true_lags_mat = gt.base_lag_s + gt.subsample_phase_u[None, :] / f_true_vec[:, None]
    f_true_flat = np.repeat(f_true_vec, n_rep)
    true_lags_flat = true_lags_mat.reshape(-1)

    # Pre-build replicate noise + single injected random outlier in [100, 250] ms.
    noise_mat = gt.unit_jitter_z * (gt.jitter_ms * 1e-3)
    noise_mat = noise_mat.copy()
    noise_mat[np.arange(n_rep), gt.outlier_pair_idx] += gt.outlier_offset_ms * 1e-3

    modes = list(cfg["modes"])
    estimators: list[SyncEstimator] = list(cfg["estimators"])  # type: ignore[arg-type]
    grid_rows: list[dict[str, Any]] = []

    for dur in durations:
        t_start = gt.edge_margin_frac * float(dur)
        t_end = min(
            (1.0 - gt.edge_margin_frac) * float(dur),
            t_start + gt.span_coverage * float(dur),
        )
        ext_times = np.linspace(t_start, t_end, n_markers, dtype=float)
        obs_lfp = (
            (ext_times[None, None, :] + true_lags_mat[:, :, None])
            * ratio_vec[:, None, None]
            + noise_mat[None, :, :]
        ).reshape(n_drift * n_rep, n_markers)

        for mode in modes:
            correct_sfreq = mode == "lag_and_sfreq"
            for est_name in estimators:
                lag_s, sfreq_after = _vectorized_estimate_batch(
                    ext_times=ext_times,
                    obs_lfp=obs_lfp,
                    sfreq_before_hz=f0,
                    correct_sfreq=correct_sfreq,
                    estimator=est_name,
                )
                e_max = _e_max_ms_from_estimates(
                    lag_s=lag_s,
                    sfreq_after=sfreq_after,
                    true_lag_s=true_lags_flat,
                    f_true=f_true_flat,
                    duration_s=float(dur),
                ).reshape(n_drift, n_rep)
                q25, med, q75, p95 = np.percentile(
                    e_max, [25.0, 50.0, 75.0, 95.0], axis=1
                )
                vmax = np.max(e_max, axis=1)
                for di in range(n_drift):
                    grid_rows.append(
                        {
                            "Mode": mode,
                            "Estimator": est_name,
                            "DurationS": float(dur),
                            "DriftPpm": float(drifts[di]),
                            "MaxAlignErrMs_Median": float(med[di]),
                            "MaxAlignErrMs_IQR": float(q75[di] - q25[di]),
                            "MaxAlignErrMs_P95": float(p95[di]),
                            "MaxAlignErrMs_Max": float(vmax[di]),
                        }
                    )

    grid_df = pd.DataFrame(grid_rows)

    # Compact summary across the full plane and low/high drift slices.
    summary_rows: list[dict[str, Any]] = []
    for (mode, est_name), grp in grid_df.groupby(["Mode", "Estimator"], sort=False):
        low_d = grp[grp["DriftPpm"] <= 100.0]["MaxAlignErrMs_Median"]
        high_d = grp[grp["DriftPpm"] >= 1000.0]["MaxAlignErrMs_Median"]
        summary_rows.append(
            {
                "Mode": str(mode),
                "Estimator": str(est_name),
                "GridCells": int(len(grp)),
                "PlaneMedianOfMediansMs": float(grp["MaxAlignErrMs_Median"].median()),
                "PlaneP95OfMediansMs": float(grp["MaxAlignErrMs_Median"].quantile(0.95)),
                "PlaneMaxOfMediansMs": float(grp["MaxAlignErrMs_Median"].max()),
                "LowDriftLe100Ppm_MedianMs": float(low_d.median()) if not low_d.empty else float("nan"),
                "HighDriftGe1000Ppm_MedianMs": float(high_d.median()) if not high_d.empty else float("nan"),
                "FractionCellsLe5Ms": float((grp["MaxAlignErrMs_Median"] <= 5.0).mean()),
                "FractionCellsLe20Ms": float((grp["MaxAlignErrMs_Median"] <= 20.0).mean()),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    # Production-code equivalence audit across all (mode, estimator) combinations.
    audit_k = int(cfg["audit_cells_per_combo"])
    audit_rng = derive_rng(config.seed, "gt6_sync", "t1_audit_sample")
    audit_rows: list[dict[str, Any]] = []
    for (mode, est_name), grp in grid_df.groupby(["Mode", "Estimator"], sort=False):
        n_pick = min(audit_k, len(grp))
        chosen = np.sort(audit_rng.choice(len(grp), size=n_pick, replace=False))
        correct_sfreq = str(mode) == "lag_and_sfreq"
        for pos in chosen:
            row = grp.iloc[int(pos)]
            prod_med = _production_cell_median_e_max_ms(
                nominal_sfreq_hz=f0,
                duration_s=float(row["DurationS"]),
                drift_ppm=float(row["DriftPpm"]),
                span_coverage=gt.span_coverage,
                jitter_ms=gt.jitter_ms,
                base_lag_s=gt.base_lag_s,
                edge_margin_frac=gt.edge_margin_frac,
                subsample_phase_u=gt.subsample_phase_u,
                unit_jitter_z=gt.unit_jitter_z,
                correct_sfreq=correct_sfreq,
                estimator=str(est_name),  # type: ignore[arg-type]
                outlier_pair_idx=gt.outlier_pair_idx,
                outlier_offset_ms=gt.outlier_offset_ms,
            )
            vec_med = float(row["MaxAlignErrMs_Median"])
            abs_diff = abs(vec_med - prod_med)
            audit_rows.append(
                {
                    "Mode": str(mode),
                    "Estimator": str(est_name),
                    "DurationS": float(row["DurationS"]),
                    "DriftPpm": float(row["DriftPpm"]),
                    "VectorizedMedianMs": vec_med,
                    "ProductionMedianMs": prod_med,
                    "AbsDiffMs": abs_diff,
                    "Pass": abs_diff < EQUIVALENCE_AUDIT_TOL_MS,
                }
            )
    audit_df = pd.DataFrame(audit_rows)
    if not audit_df["Pass"].all():
        worst = float(audit_df["AbsDiffMs"].max())
        raise RuntimeError(
            f"T1 vectorized-vs-production equivalence audit failed (max diff {worst:.3e} ms)."
        )
    return grid_df, summary_df, audit_df, gt


def run_s3_contracts(config: SyncBenchmarkConfig) -> pd.DataFrame:
    """Run S3 deterministic engineering contract checks using core GT fixtures."""
    cfg = config.s3_contracts
    frac_steps = int(cfg["fractional_shift_steps"])
    rows: list[dict[str, Any]] = []

    for nominal_sfreq in cfg["nominal_sfreq_hz"]:
        f0 = float(nominal_sfreq)
        for pathway in ("waveform_audio", "annotations_csv"):
            for lag_sign in ("Positive", "Negative"):
                fx = generate_sync_contract_fixtures(
                    nominal_sfreq_hz=f0,
                    seed=config.seed,
                    medtronic_stim_source=MEDTRONIC_STIM_SOURCE,
                )
                data = fx["base_data"]
                n_times = int(fx["n_times"])

                # 1. pos_lag_trim
                est_pos = estimate_sync_from_pairs(
                    lfp_markers=[
                        MarkerPoint(0, 4.0, "m0", pathway),
                        MarkerPoint(1, 14.0, "m1", pathway),
                    ],
                    external_markers=[
                        MarkerPoint(0, 2.0, "e0", pathway),
                        MarkerPoint(1, 12.0, "e1", pathway),
                    ],
                    pairs=[MarkerPair(0, 0, 0), MarkerPair(1, 1, 1)],
                    sfreq_before_hz=f0,
                    correct_sfreq=False,
                )
                shift_pos, eff_pos = resolve_sync_shift(est_pos)
                synced_pos = build_synced_raw(fx["raw_pos"], est_pos)
                pos_descs = list(synced_pos.annotations.description)
                straddle_idx = pos_descs.index("straddle")
                pos_overlap = float(
                    np.max(np.abs(synced_pos.get_data() - data[:, shift_pos:]))
                )
                pos_straddle_err = abs(
                    float(synced_pos.annotations.onset[straddle_idx])
                ) + abs(
                    float(synced_pos.annotations.duration[straddle_idx])
                    - (3.5 - eff_pos)
                )
                pos_pass = (
                    synced_pos.first_samp == 0
                    and synced_pos.n_times == n_times - shift_pos
                    and "pre_drop" not in pos_descs
                    and "keep_span" in pos_descs
                    and pos_overlap == 0.0
                    and pos_straddle_err <= 1e-12
                )
                rows.append(
                    {
                        "NominalSfreqHz": f0,
                        "Pathway": pathway,
                        "LagSign": lag_sign,
                        "Check": "pos_lag_trim",
                        "Status": "Pass" if pos_pass else "Fail",
                        "MaxResidual": max(pos_overlap, pos_straddle_err),
                        "Annotation": f"{max(pos_overlap, pos_straddle_err):.1e}",
                    }
                )

                # 2. neg_lag_pad_bad
                est_neg = estimate_sync_from_pairs(
                    lfp_markers=[MarkerPoint(0, 2.0, "m0", pathway)],
                    external_markers=[MarkerPoint(0, 3.5, "e0", pathway)],
                    pairs=[MarkerPair(0, 0, 0)],
                    sfreq_before_hz=f0,
                    correct_sfreq=False,
                )
                shift_neg, eff_neg = resolve_sync_shift(est_neg)
                synced_neg = build_synced_raw(fx["raw_neg"], est_neg)
                pad_n = abs(shift_neg)
                pad_max = float(np.max(np.abs(synced_neg.get_data()[:, :pad_n])))
                pad_overlap = float(
                    np.max(np.abs(synced_neg.get_data()[:, pad_n:] - data))
                )
                neg_descs = list(synced_neg.annotations.description)
                has_bad_pad = "BAD_sync_padding" in neg_descs
                bad_pad_err = float("inf")
                task_err = float("inf")
                extras_ok = False
                if has_bad_pad and "task_event" in neg_descs:
                    bi = neg_descs.index("BAD_sync_padding")
                    ti = neg_descs.index("task_event")
                    bad_pad_err = abs(float(synced_neg.annotations.onset[bi])) + abs(
                        float(synced_neg.annotations.duration[bi]) - (pad_n / f0)
                    )
                    task_err = abs(
                        float(synced_neg.annotations.onset[ti]) - (3.0 - eff_neg)
                    )
                    extras_list = getattr(synced_neg.annotations, "extras", None)
                    extras_ok = (
                        extras_list is not None
                        and extras_list[ti].get("source") == "unit_contract"
                    )
                neg_res = max(pad_max, pad_overlap, bad_pad_err, task_err)
                neg_pass = (
                    has_bad_pad
                    and extras_ok
                    and pad_max == 0.0
                    and pad_overlap == 0.0
                    and bad_pad_err <= 1e-6
                    and task_err <= 1e-6
                )
                rows.append(
                    {
                        "NominalSfreqHz": f0,
                        "Pathway": pathway,
                        "LagSign": lag_sign,
                        "Check": "neg_lag_pad_bad",
                        "Status": "Pass" if neg_pass else "Fail",
                        "MaxResidual": neg_res,
                        "Annotation": f"{neg_res:.1e}",
                    }
                )

                # 3. first_samp_meas_date
                signed_lag = 1.25 if lag_sign == "Positive" else -1.25
                est_fs = estimate_sync_from_pairs(
                    lfp_markers=[MarkerPoint(0, 5.0 + signed_lag, "m0", pathway)],
                    external_markers=[MarkerPoint(0, 5.0, "e0", pathway)],
                    pairs=[MarkerPair(0, 0, 0)],
                    sfreq_before_hz=f0,
                    correct_sfreq=False,
                )
                _, eff_fs = resolve_sync_shift(est_fs)
                synced_fs = build_synced_raw(fx["raw_fs"], est_fs)
                fs_descs = list(synced_fs.annotations.description)
                marker_idx = fs_descs.index("marker_rel6")
                ann_fs_err = abs(
                    float(synced_fs.annotations.onset[marker_idx]) - (6.0 - eff_fs)
                )
                dt_delta = (synced_fs.info["meas_date"] - fx["base_dt"]).total_seconds()
                expected_dt_delta = int(fx["first_samp"]) / f0 + eff_fs
                dt_err = abs(dt_delta - expected_dt_delta)
                fs_res = max(ann_fs_err, dt_err)
                fs_pass = synced_fs.first_samp == 0 and fs_res <= 1e-6
                rows.append(
                    {
                        "NominalSfreqHz": f0,
                        "Pathway": pathway,
                        "LagSign": lag_sign,
                        "Check": "first_samp_meas_date",
                        "Status": "Pass" if fs_pass else "Fail",
                        "MaxResidual": fs_res,
                        "Annotation": f"{fs_res:.1e}",
                    }
                )

                # 4. subsample_quantization
                fracs = np.linspace(0.0, 0.95, frac_steps)
                half_bound = 0.5 / f0
                max_excess = 0.0
                max_quant_err = 0.0
                for frac in fracs:
                    lag_val = (1.0 + float(frac) / f0) * (
                        1.0 if lag_sign == "Positive" else -1.0
                    )
                    est_q = estimate_sync_from_pairs(
                        lfp_markers=[MarkerPoint(0, 5.0 + lag_val, "m0", pathway)],
                        external_markers=[MarkerPoint(0, 5.0, "e0", pathway)],
                        pairs=[MarkerPair(0, 0, 0)],
                        sfreq_before_hz=f0,
                        correct_sfreq=False,
                    )
                    _, eff_q = resolve_sync_shift(est_q)
                    q_err = abs(eff_q - est_q.lag_s)
                    max_quant_err = max(max_quant_err, q_err)
                    max_excess = max(max_excess, q_err - half_bound)
                quant_pass = max_excess <= 1e-12
                rows.append(
                    {
                        "NominalSfreqHz": f0,
                        "Pathway": pathway,
                        "LagSign": lag_sign,
                        "Check": "subsample_quantization",
                        "Status": "Pass" if quant_pass else "Fail",
                        "MaxResidual": max_quant_err * 1000.0,
                        "Annotation": f"{max_quant_err * 1000.0:.2f}ms",
                    }
                )

                # 5. immutability_lowpass
                raw_imm = fx["raw_imm"]
                snap_data = raw_imm.get_data().copy()
                snap_sfreq = float(raw_imm.info["sfreq"])
                lower_rate = f0 * 0.96
                est_imm = estimate_sync_from_pairs(
                    lfp_markers=[
                        MarkerPoint(0, 2.0 * (lower_rate / f0), "m0", pathway),
                        MarkerPoint(1, 12.0 * (lower_rate / f0), "m1", pathway),
                    ],
                    external_markers=[
                        MarkerPoint(0, 2.0, "e0", pathway),
                        MarkerPoint(1, 12.0, "e1", pathway),
                    ],
                    pairs=[MarkerPair(0, 0, 0), MarkerPair(1, 1, 1)],
                    sfreq_before_hz=f0,
                    correct_sfreq=True,
                )
                synced_imm = build_synced_raw(raw_imm, est_imm)
                imm_diff = float(np.max(np.abs(raw_imm.get_data() - snap_data)))
                lp_ok = (
                    float(synced_imm.info["lowpass"])
                    <= float(synced_imm.info["sfreq"]) / 2.0 + 1e-12
                )
                imm_pass = (
                    imm_diff == 0.0
                    and float(raw_imm.info["sfreq"]) == snap_sfreq
                    and lp_ok
                )
                rows.append(
                    {
                        "NominalSfreqHz": f0,
                        "Pathway": pathway,
                        "LagSign": lag_sign,
                        "Check": "immutability_lowpass",
                        "Status": "Pass" if imm_pass else "Fail",
                        "MaxResidual": imm_diff,
                        "Annotation": f"{imm_diff:.1e}",
                    }
                )

                # 6. marker_seed_filter
                seeded = seed_lfp_markers_from_raw(fx["raw_seed"])
                seeded_labels = [m.label for m in seeded]
                seed_pass = seeded_labels == ["valid_a", "valid_b"]
                rows.append(
                    {
                        "NominalSfreqHz": f0,
                        "Pathway": pathway,
                        "LagSign": lag_sign,
                        "Check": "marker_seed_filter",
                        "Status": "Pass" if seed_pass else "Fail",
                        "MaxResidual": 0.0 if seed_pass else 1.0,
                        "Annotation": "2/2" if seed_pass else "ERR",
                    }
                )

    return pd.DataFrame(rows)


def _selected_stages(stage: str, config: SyncBenchmarkConfig) -> list[str]:
    if stage not in VALID_STAGES:
        raise ValueError(
            f"Unsupported stage {stage!r}; expected one of {list(VALID_STAGES)}."
        )
    if stage == "all":
        requested = ["s1", "s2", "s3", "t1"]
    elif stage == "paper":
        requested = ["s1", "s2", "s3"]
    else:
        requested = [stage]
    active: list[str] = []
    if "s1" in requested and config.s1_e2e["enabled"]:
        active.append("s1")
    if "s2" in requested and config.s2_heatmap["enabled"]:
        active.append("s2")
    if "s3" in requested and config.s3_contracts["enabled"]:
        active.append("s3")
    if "t1" in requested and config.t1_estimator_comparison["enabled"]:
        active.append("t1")
    return active


def _planned_output_paths(
    config: SyncBenchmarkConfig, stages: Sequence[str]
) -> list[Path]:
    paths: list[Path] = []
    if "s1" in stages:
        paths.extend(
            [config.table_path("e2e_recovery"), config.table_path("e2e_traces")]
        )
    if "s2" in stages:
        s2_stem = config.gt_stems["s2_heatmap"]
        paths.extend(
            [
                config.table_path("s2_heatmap_grid"),
                config.table_path("s2_equivalence_audit"),
                config.output_root / f"{s2_stem}.npz",
                config.output_root / f"{s2_stem}.json",
            ]
        )
    if "s3" in stages:
        paths.append(config.table_path("contracts"))
    if "t1" in stages:
        t1_stem = config.gt_stems["t1_estimator_comparison"]
        paths.extend(
            [
                config.table_path("t1_estimator_heatmap_grid"),
                config.table_path("t1_estimator_summary"),
                config.table_path("t1_equivalence_audit"),
                config.output_root / f"{t1_stem}.npz",
                config.output_root / f"{t1_stem}.json",
            ]
        )
    if {"s1", "s2", "s3"}.issubset(set(stages)):
        paths.append(config.workbook_path)
    paths.append(config.outputs_manifest_path)
    return paths


def _write_summary_workbook(sheets: dict[str, pd.DataFrame], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name[:31], index=False)


def run_sync_benchmark(
    config: SyncBenchmarkConfig,
    *,
    stage: str = "all",
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute configured Sync benchmark stages and export CSV/XLSX + manifest."""
    stages = _selected_stages(stage, config)
    planned_paths = _planned_output_paths(config, stages)
    summary: dict[str, Any] = {
        "benchmark_id": config.benchmark_id,
        "seed": config.seed,
        "stages": stages,
        "output_root": str(config.output_root),
        "planned_outputs": [str(path) for path in planned_paths],
        "writes": 0,
    }
    if dry_run:
        return summary

    preserved_manifest_rows: list[dict[str, Any]] = []
    if config.outputs_manifest_path.exists():
        prev_manifest = pd.read_csv(config.outputs_manifest_path)
        rerun_stages = set(stages)
        if {"s1", "s2", "s3"}.issubset(rerun_stages):
            rerun_stages.add("paper")
        if "Stage" in prev_manifest.columns:
            preserved_manifest_rows = prev_manifest[
                ~prev_manifest["Stage"].astype(str).isin(rerun_stages)
            ].to_dict(orient="records")

    guard_planned_outputs(planned_paths, overwrite=overwrite)
    config.output_root.mkdir(parents=True, exist_ok=True)
    config.manifest_root.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    workbook_sheets: dict[str, pd.DataFrame] = {}

    if "s1" in stages:
        e2e_df, trace_rows = run_s1_e2e(config)
        p_e2e = config.table_path("e2e_recovery")
        p_traces = config.table_path("e2e_traces")
        atomic_write_csv(e2e_df, p_e2e)
        atomic_write_pickle(pd.DataFrame(trace_rows), p_traces)
        workbook_sheets["S1_E2E_Recovery"] = e2e_df
        manifest_rows.extend(
            [
                {
                    "BenchmarkID": config.benchmark_id,
                    "Stage": "s1",
                    "ArtifactKey": "e2e_recovery",
                    "Path": str(p_e2e),
                    "Rows": len(e2e_df),
                    "Seed": config.seed,
                    "Status": "ok",
                },
                {
                    "BenchmarkID": config.benchmark_id,
                    "Stage": "s1",
                    "ArtifactKey": "e2e_traces",
                    "Path": str(p_traces),
                    "Rows": len(trace_rows),
                    "Seed": config.seed,
                    "Status": "ok",
                },
            ]
        )

    if "s2" in stages:
        s2_grid_df, s2_audit_df, s2_gt = run_s2_heatmap(config)
        p_grid = config.table_path("s2_heatmap_grid")
        p_audit = config.table_path("s2_equivalence_audit")
        atomic_write_csv(s2_grid_df, p_grid)
        atomic_write_csv(s2_audit_df, p_audit)
        gt_files = save_sync_heatmap_gt_archive(
            s2_gt, config.output_root, stem=config.gt_stems["s2_heatmap"]
        )
        s2_headline = (
            s2_grid_df.groupby(["Scenario", "Mode", "Estimator"], sort=False)[
                "MaxAlignErrMs_Median"
            ]
            .agg(["median", "max", lambda s: float(s.quantile(0.95))])
            .reset_index()
        )
        s2_headline.columns = [
            "Scenario",
            "Mode",
            "Estimator",
            "PlaneMedianMs",
            "PlaneMaxMs",
            "PlaneP95Ms",
        ]
        workbook_sheets["S2_Heatmap_Headline"] = s2_headline
        workbook_sheets["S2_Equivalence_Audit"] = s2_audit_df
        manifest_rows.extend(
            [
                {
                    "BenchmarkID": config.benchmark_id,
                    "Stage": "s2",
                    "ArtifactKey": "s2_heatmap_grid",
                    "Path": str(p_grid),
                    "Rows": len(s2_grid_df),
                    "Seed": config.seed,
                    "Status": "ok",
                },
                {
                    "BenchmarkID": config.benchmark_id,
                    "Stage": "s2",
                    "ArtifactKey": "s2_equivalence_audit",
                    "Path": str(p_audit),
                    "Rows": len(s2_audit_df),
                    "Seed": config.seed,
                    "Status": "ok",
                },
                {
                    "BenchmarkID": config.benchmark_id,
                    "Stage": "s2",
                    "ArtifactKey": "s2_ground_truth_npz",
                    "Path": str(gt_files["npz"]),
                    "Rows": s2_gt.replicates,
                    "Seed": config.seed,
                    "Status": "ok",
                },
                {
                    "BenchmarkID": config.benchmark_id,
                    "Stage": "s2",
                    "ArtifactKey": "s2_ground_truth_json",
                    "Path": str(gt_files["json"]),
                    "Rows": 1,
                    "Seed": config.seed,
                    "Status": "ok",
                },
            ]
        )

    if "s3" in stages:
        contract_df = run_s3_contracts(config)
        p_contract = config.table_path("contracts")
        atomic_write_csv(contract_df, p_contract)
        workbook_sheets["S3_Contracts"] = contract_df
        manifest_rows.append(
            {
                "BenchmarkID": config.benchmark_id,
                "Stage": "s3",
                "ArtifactKey": "contracts",
                "Path": str(p_contract),
                "Rows": len(contract_df),
                "Seed": config.seed,
                "Status": "ok",
            }
        )

    if "t1" in stages:
        t1_grid_df, t1_sum_df, t1_audit_df, t1_gt = run_t1_estimator_comparison(config)
        p_grid = config.table_path("t1_estimator_heatmap_grid")
        p_sum = config.table_path("t1_estimator_summary")
        p_audit = config.table_path("t1_equivalence_audit")
        atomic_write_csv(t1_grid_df, p_grid)
        atomic_write_csv(t1_sum_df, p_sum)
        atomic_write_csv(t1_audit_df, p_audit)
        gt_files = save_sync_estimator_comparison_gt_archive(
            t1_gt,
            config.output_root,
            stem=config.gt_stems["t1_estimator_comparison"],
        )
        manifest_rows.extend(
            [
                {
                    "BenchmarkID": config.benchmark_id,
                    "Stage": "t1",
                    "ArtifactKey": "t1_estimator_heatmap_grid",
                    "Path": str(p_grid),
                    "Rows": len(t1_grid_df),
                    "Seed": config.seed,
                    "Status": "ok",
                },
                {
                    "BenchmarkID": config.benchmark_id,
                    "Stage": "t1",
                    "ArtifactKey": "t1_estimator_summary",
                    "Path": str(p_sum),
                    "Rows": len(t1_sum_df),
                    "Seed": config.seed,
                    "Status": "ok",
                },
                {
                    "BenchmarkID": config.benchmark_id,
                    "Stage": "t1",
                    "ArtifactKey": "t1_equivalence_audit",
                    "Path": str(p_audit),
                    "Rows": len(t1_audit_df),
                    "Seed": config.seed,
                    "Status": "ok",
                },
                {
                    "BenchmarkID": config.benchmark_id,
                    "Stage": "t1",
                    "ArtifactKey": "t1_ground_truth_npz",
                    "Path": str(gt_files["npz"]),
                    "Rows": t1_gt.replicates,
                    "Seed": config.seed,
                    "Status": "ok",
                },
                {
                    "BenchmarkID": config.benchmark_id,
                    "Stage": "t1",
                    "ArtifactKey": "t1_ground_truth_json",
                    "Path": str(gt_files["json"]),
                    "Rows": 1,
                    "Seed": config.seed,
                    "Status": "ok",
                },
            ]
        )

    if {"s1", "s2", "s3"}.issubset(set(stages)) and workbook_sheets:
        _write_summary_workbook(workbook_sheets, config.workbook_path)
        manifest_rows.append(
            {
                "BenchmarkID": config.benchmark_id,
                "Stage": "paper",
                "ArtifactKey": "workbook",
                "Path": str(config.workbook_path),
                "Rows": sum(len(df) for df in workbook_sheets.values()),
                "Seed": config.seed,
                "Status": "ok",
            }
        )

    atomic_write_csv(
        pd.DataFrame(preserved_manifest_rows + manifest_rows),
        config.outputs_manifest_path,
    )
    summary["writes"] = len(manifest_rows) + 1
    summary["artifacts"] = {row["ArtifactKey"]: row["Rows"] for row in manifest_rows}
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the LFP-TensorPipe import-time Sync ground-truth benchmark."
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--stage", choices=VALID_STAGES, default="all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = sync_benchmark_config(args.output_root)
    result = run_sync_benchmark(
        config,
        stage=args.stage,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
