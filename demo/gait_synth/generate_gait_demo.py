"""Generate a deterministic 2-minute Repetitive 180° Walk-and-Turn demo bundle.

Reuses the benchmark ground-truth primitives under ``lfptensorpipe.ground_truth``
(``BaseLfpSpec``, ``synthesize_psd``, ``component_spectra``, ``band_rms``,
``frequency_walk``, ``generate_heartbeat_train``, ``e2_modulation``,
``unit_ecg_train``, and Tukey-tapered dual-carrier bursts) while driving every
dynamic spectral, burst, and connectivity modulation directly from
``annotations.csv`` for a 2-minute Repetitive 180° Walk-and-Turn Paradigm:

- ``stand`` (at session start ``4.0-16.0 s`` and session end ``106.0-116.0 s``)
- ``walk`` (4 walking laps with gait-cycle events ``strike_L``, ``off_R``,
  ``strike_R``, ``off_L``)
- ``turn_L`` (three 3.5 s 180-degree egocentric left turns between laps)
- ``BAD_motion`` (1.8 s motion transient overlapping 1-2 walking cycles)

Produces a complete ``sub-001-gait`` dataset drop-in compatible with the
de-identified Lead-DBS ``demo.zip`` shell (6 bipolar channels ``0_1..10_11``
derived from 8 monopolar contacts ``0_7..11_15``) and zero-MATLAB
``User Labels``, plus ``sync_audio.wav``, headerless ``sync_markers.csv``,
synchronized CFR ``gait_video.mp4``, ``ground_truth_manifest.json``, and a
complete V0.4 GUI/CLI configuration suite.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
from typing import Any

import av
import mne
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.integrate import cumulative_trapezoid
from scipy.io import wavfile
from scipy.signal import butter, filtfilt

from lfptensorpipe.ground_truth.base_lfp import BaseLfpSpec, synthesize_psd
from lfptensorpipe.ground_truth.burst import TAPER_FRACTION
from lfptensorpipe.ground_truth.common import derive_rng
from lfptensorpipe.ground_truth.connectivity import component_spectra
from lfptensorpipe.ground_truth.ecg import (
    e2_modulation,
    generate_heartbeat_train,
    unit_ecg_train,
)
from lfptensorpipe.ground_truth.filter import F1_SIGNAL, F2_SIGNAL, frequency_walk
from lfptensorpipe.ground_truth.spectral import STATE_A_PEAKS, band_rms

SEED = 20260401
EXTERNAL_DURATION_S = 120.0
NOMINAL_SFREQ_HZ = 500.0
DRIFT_PPM = 200.0
TRUE_SFREQ_HZ = NOMINAL_SFREQ_HZ * (1.0 + DRIFT_PPM * 1e-6)
TRUE_LAG_S = 2.350
POST_MARGIN_S = 2.0
AUDIO_SFREQ_HZ = 8000
VIDEO_FPS = 100

MONOPOLAR_CHANNELS = ("0_7", "1_7", "2_7", "3_7", "8_15", "9_15", "10_15", "11_15")
BIPOLAR_CHANNELS = ("0_1", "1_2", "2_3", "8_9", "9_10", "10_11")

SYNC_TRUE_TIMES_S = (
    2.10,
    11.40,
    23.70,
    31.20,
    44.50,
    53.10,
    61.80,
    74.20,
    82.60,
    93.90,
    104.30,
    114.80,
)
SYNC_OUTLIER_INDEX = 5
SYNC_OUTLIER_SHIFT_S = 0.045

GAP_SAMPLE_COUNT = 4
SPIKE_AMPLITUDES_UV = (650.0, -620.0)

ECG_AMPLITUDES_UV = {
    "0_1": 120.0,
    "1_2": 105.0,
    "2_3": 80.0,
    "8_9": 65.0,
    "9_10": 55.0,
    "10_11": 45.0,
}

CONNECTIVITY_PAIRS = (
    {
        "source": "1_2",
        "target": "2_3",
        "delay_ms": 12.0,
        "coupling_stand": 0.25,
        "coupling_swing": 0.30,
        "coupling_stance": 0.78,
        "coupling_turn": 0.82,
    },
    {
        "source": "9_10",
        "target": "10_11",
        "delay_ms": 14.0,
        "coupling_stand": 0.25,
        "coupling_swing": 0.30,
        "coupling_stance": 0.76,
        "coupling_turn": 0.82,
    },
)


@dataclass(frozen=True)
class GaitCycle:
    strike_l: float
    off_r: float
    strike_r: float
    off_l: float
    next_strike_l: float

    @property
    def duration(self) -> float:
        return self.next_strike_l - self.strike_l


def _bandpass_noise(
    n_samples: int,
    sfreq: float,
    low_hz: float,
    high_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return unit-RMS zero-phase band-limited Gaussian waveform."""
    white = rng.standard_normal(n_samples)
    sos = butter(4, [low_hz, high_hz], btype="bandpass", fs=sfreq, output="ba")
    sig = filtfilt(sos[0], sos[1], white)
    rms = float(np.sqrt(np.mean(sig**2)))
    return sig / max(rms, 1e-12)


def _lowpass_noise(
    n_samples: int,
    sfreq: float,
    cutoff_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    white = rng.standard_normal(n_samples)
    b, a = butter(3, cutoff_hz, btype="lowpass", fs=sfreq)
    sig = filtfilt(b, a, white)
    rms = float(np.sqrt(np.mean(sig**2)))
    return sig / max(rms, 1e-12)


def _build_gait_schedule(seed: int) -> list[dict[str, Any]]:
    """Generate the 2-minute Repetitive 180° Walk-and-Turn annotation table.

    Applies deterministic random fluctuations to both event durations (start/end
    ``stand``, four ``walk`` laps, three egocentric ``turn_L`` turns, transition
    pauses, and cycle-to-cycle strides) and gait-cycle anchor proportions around
    the PD reference ``0% / 18% / 50% / 68% / 100%``.
    """
    rng = derive_rng(seed, "schedule")
    rows: list[dict[str, Any]] = []

    # 1. Start stand & end stand (with >= 3.6 s edge padding on both ends)
    t_start_stand = round(float(rng.uniform(3.8, 4.5)), 4)
    start_stand_dur = round(float(rng.uniform(10.8, 13.0)), 4)
    t_end_stand_end = round(float(rng.uniform(115.4, 116.2)), 4)
    end_stand_dur = round(float(rng.uniform(9.5, 11.4)), 4)
    t_end_stand_start = round(t_end_stand_end - end_stand_dur, 4)

    rows.append({"description": "stand", "onset": t_start_stand, "duration": start_stand_dur})
    rows.append({"description": "stand", "onset": t_end_stand_start, "duration": end_stand_dur})

    # 2. Three variable-duration 180-degree left turns (turn_L) and four walk laps
    turn_durs = [round(float(rng.uniform(2.8, 4.3)), 4) for _ in range(3)]
    pauses = [round(float(rng.uniform(0.38, 0.72)), 4) for _ in range(8)]
    lap_targets = [round(float(rng.uniform(18.5, 22.0)), 4) for _ in range(3)]

    cursor = round(t_start_stand + start_stand_dur + pauses[0], 4)
    walk_bouts_actual: list[tuple[float, float]] = []

    for lap_idx in range(4):
        if lap_idx < 3:
            bout_limit = cursor + lap_targets[lap_idx]
        else:
            bout_limit = t_end_stand_start - pauses[7]

        t = cursor
        bout_cycles: list[GaitCycle] = []
        while True:
            stride = float(np.clip(rng.normal(1.22, 0.085), 0.95, 1.55))
            if t + stride > bout_limit:
                break
            p_off_r = float(np.clip(rng.normal(0.18, 0.022), 0.12, 0.24))
            p_strike_r = float(np.clip(rng.normal(0.50, 0.024), 0.43, 0.57))
            p_off_l = float(np.clip(rng.normal(0.68, 0.022), 0.62, 0.74))
            cycle = GaitCycle(
                strike_l=round(t, 4),
                off_r=round(t + p_off_r * stride, 4),
                strike_r=round(t + p_strike_r * stride, 4),
                off_l=round(t + p_off_l * stride, 4),
                next_strike_l=round(t + stride, 4),
            )
            bout_cycles.append(cycle)
            t = cycle.next_strike_l

        bout_start = bout_cycles[0].strike_l
        bout_end = bout_cycles[-1].next_strike_l
        walk_bouts_actual.append((bout_start, bout_end))
        rows.append(
            {
                "description": "walk",
                "onset": bout_start,
                "duration": round(bout_end - bout_start, 4),
            }
        )
        for idx, c in enumerate(bout_cycles):
            rows.append({"description": "strike_L", "onset": c.strike_l, "duration": 0.0})
            rows.append({"description": "off_R", "onset": c.off_r, "duration": 0.0})
            rows.append({"description": "strike_R", "onset": c.strike_r, "duration": 0.0})
            rows.append({"description": "off_L", "onset": c.off_l, "duration": 0.0})
            if idx == len(bout_cycles) - 1:
                rows.append({"description": "strike_L", "onset": c.next_strike_l, "duration": 0.0})

        if lap_idx < 3:
            turn_start = round(bout_end + pauses[1 + 2 * lap_idx], 4)
            turn_dur = turn_durs[lap_idx]
            rows.append({"description": "turn_L", "onset": turn_start, "duration": turn_dur})
            cursor = round(turn_start + turn_dur + pauses[2 + 2 * lap_idx], 4)

    # 3. Place one 1.8 s BAD_motion transient squarely inside Lap 3 walking
    lap3_start, lap3_end = walk_bouts_actual[2]
    bad_dur = round(float(rng.uniform(1.6, 2.0)), 4)
    bad_start = round(0.5 * (lap3_start + lap3_end) - 0.5 * bad_dur, 4)
    rows.append({"description": "BAD_motion", "onset": bad_start, "duration": bad_dur})

    rows.sort(key=lambda r: (float(r["onset"]), str(r["description"])))
    return rows


def _plan_repair_artifacts(parsed: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Place Signal Repair gaps and spikes safely away from BAD_motion and turns."""
    stand0_s, stand0_e = parsed["stand_spans"][0]
    lap1_s, lap1_e = parsed["walk_bouts"][0]
    lap2_s, lap2_e = parsed["walk_bouts"][1]
    gaps = [
        {
            "time_ext_s": round(lap1_s + 0.42 * (lap1_e - lap1_s), 4),
            "n_samples": GAP_SAMPLE_COUNT,
            "mono_channel": "0_7",
            "bipolar_channel": "0_1",
        },
        {
            "time_ext_s": round(lap2_s + 0.55 * (lap2_e - lap2_s), 4),
            "n_samples": GAP_SAMPLE_COUNT,
            "mono_channel": None,
            "bipolar_channel": "all",
        },
    ]
    spikes = [
        {
            "time_ext_s": round(0.55 * (stand0_s + stand0_e), 4),
            "amplitude_uv": SPIKE_AMPLITUDES_UV[0],
            "bipolar_channel": "0_1",
        },
        {
            "time_ext_s": round(lap1_s + 0.72 * (lap1_e - lap1_s), 4),
            "amplitude_uv": SPIKE_AMPLITUDES_UV[1],
            "bipolar_channel": "8_9",
        },
    ]
    return gaps, spikes


def _parse_schedule_from_annotations(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Extract stand, walk bouts, gait cycles, turns, and BAD spans from annotation rows."""
    stand_spans = [
        (float(r["onset"]), float(r["onset"]) + float(r["duration"]))
        for r in rows
        if r["description"] == "stand"
    ]
    walk_bouts = [
        (float(r["onset"]), float(r["onset"]) + float(r["duration"]))
        for r in rows
        if r["description"] == "walk"
    ]
    turn_spans = [
        (str(r["description"]), float(r["onset"]), float(r["onset"]) + float(r["duration"]))
        for r in rows
        if str(r["description"]) in {"turn_L", "turn_R"}
    ]
    bad_spans = [
        (float(r["onset"]), float(r["onset"]) + float(r["duration"]))
        for r in rows
        if str(r["description"]).startswith("BAD")
    ]

    strike_ls = sorted(float(r["onset"]) for r in rows if r["description"] == "strike_L")
    off_rs = sorted(float(r["onset"]) for r in rows if r["description"] == "off_R")
    strike_rs = sorted(float(r["onset"]) for r in rows if r["description"] == "strike_R")
    off_ls = sorted(float(r["onset"]) for r in rows if r["description"] == "off_L")

    cycles: list[GaitCycle] = []
    for t0, t1 in zip(strike_ls[:-1], strike_ls[1:]):
        dur = t1 - t0
        if not (0.6 <= dur <= 2.0):
            continue
        or_hits = [x for x in off_rs if t0 < x < t1]
        sr_hits = [x for x in strike_rs if t0 < x < t1]
        ol_hits = [x for x in off_ls if t0 < x < t1]
        if len(or_hits) == 1 and len(sr_hits) == 1 and len(ol_hits) == 1:
            if or_hits[0] < sr_hits[0] < ol_hits[0]:
                cycles.append(GaitCycle(t0, or_hits[0], sr_hits[0], ol_hits[0], t1))

    return {
        "stand_spans": stand_spans,
        "walk_bouts": walk_bouts,
        "turn_spans": turn_spans,
        "bad_spans": bad_spans,
        "cycles": cycles,
    }


def _piecewise_gait_phase(times_s: np.ndarray, cycles: list[GaitCycle]) -> tuple[np.ndarray, np.ndarray]:
    """Map external times to piecewise-linear gait cycle phase in [0, 1) and active mask."""
    phase = np.full(times_s.shape, np.nan, dtype=float)
    in_walk = np.zeros(times_s.shape, dtype=bool)
    for c in cycles:
        mask = (times_s >= c.strike_l) & (times_s < c.next_strike_l)
        if not np.any(mask):
            continue
        t_sub = times_s[mask]
        xp = np.array([c.strike_l, c.off_r, c.strike_r, c.off_l, c.next_strike_l], dtype=float)
        fp = np.array([0.0, 0.18, 0.50, 0.68, 1.0], dtype=float)
        phase[mask] = np.interp(t_sub, xp, fp)
        in_walk[mask] = True
    return phase, in_walk


def _smooth_window(times_s: np.ndarray, start: float, end: float, ramp_s: float = 0.25) -> np.ndarray:
    up = np.clip((times_s - start) / ramp_s, 0.0, 1.0)
    down = np.clip((end - times_s) / ramp_s, 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * np.minimum(up, down)))


def _add_tukey_burst_packet(
    signal: np.ndarray,
    *,
    sfreq: float,
    center_idx: int,
    duration_samples: int,
    peak_low_v: float,
    peak_high_v: float,
    phase_low: float,
    phase_high: float,
) -> tuple[int, int]:
    """Inject a benchmark-style Tukey-tapered dual-carrier (16/25 Hz) burst packet."""
    width = duration_samples / (1.0 - TAPER_FRACTION / 2.0)
    pad = int(math.ceil((width - duration_samples) / 2.0))
    onset = center_idx - duration_samples // 2
    support_start = onset - pad
    support_stop = onset + duration_samples + pad
    if support_start < 0 or support_stop > signal.size:
        return -1, -1
    relative = np.arange(-pad, duration_samples + pad, dtype=float)
    radius = np.abs(relative + 0.5 - duration_samples / 2.0)
    ramp = np.clip(
        (radius - (1.0 - TAPER_FRACTION) * width / 2.0) / (TAPER_FRACTION * width / 2.0),
        0.0,
        1.0,
    )
    taper = 0.5 * (1.0 + np.cos(np.pi * ramp))
    carrier_low = np.cos(2.0 * np.pi * 16.0 * relative / sfreq + phase_low)
    carrier_high = np.cos(2.0 * np.pi * 25.0 * relative / sfreq + phase_high)
    sl = slice(support_start, support_stop)
    signal[sl] += taper * (peak_low_v * carrier_low + peak_high_v * carrier_high)
    return onset, onset + duration_samples


def _synthesize_bipolar_signals(
    t_ext: np.ndarray,
    annotation_rows: list[dict[str, Any]],
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Synthesize benchmark-calibrated bipolar LFP signals driven by annotation_rows."""
    n_samples = t_ext.size
    sfreq = TRUE_SFREQ_HZ
    parsed = _parse_schedule_from_annotations(annotation_rows)
    cycles: list[GaitCycle] = parsed["cycles"]
    stand_spans: list[tuple[float, float]] = parsed["stand_spans"]
    turn_spans: list[tuple[str, float, float]] = parsed["turn_spans"]
    bad_spans: list[tuple[float, float]] = parsed["bad_spans"]

    phase, in_walk = _piecewise_gait_phase(t_ext, cycles)

    # Annotation-driven continuous state masks (power weights sum to 1)
    turn_weight = np.zeros(n_samples, dtype=float)
    for _, t0, t1 in turn_spans:
        turn_weight = np.maximum(turn_weight, _smooth_window(t_ext, t0, t1, 0.30))

    # Left and Right gait stance probability in [0, 1]:
    #   Left STN high-beta stance peaks around phi=0.20 (left stance), ERD around phi=0.70 (swing).
    #   Right STN mirror-symmetric: ERD around phi=0.20, high-beta stance around phi=0.70.
    stance_l = np.full(n_samples, 0.72, dtype=float)
    stance_r = np.full(n_samples, 0.72, dtype=float)
    if np.any(in_walk):
        phi = phase[in_walk]
        stance_l[in_walk] = 0.50 + 0.50 * np.cos(2.0 * np.pi * (phi - 0.20))
        stance_r[in_walk] = 0.50 + 0.50 * np.cos(2.0 * np.pi * (phi - 0.70))

    # During stand baseline, hold moderate steady resting beta weight
    for t0, t1 in stand_spans:
        sw = _smooth_window(t_ext, t0, t1, 0.35)
        stance_l = stance_l * (1.0 - sw) + 0.65 * sw
        stance_r = stance_r * (1.0 - sw) + 0.65 * sw

    # 1. Benchmark spectral states (BaseLfpSpec, calibrated on 1-100 Hz)
    #    - SNR channels: 1/f^1.55 with mild alpha peak (9.5 Hz)
    #    - STN stance state: benchmark STATE_A_PEAKS ((16, 2, 0.8), (25, 2.5, 0.6)), exp=1.5
    #    - STN swing state: suppressed beta + movement gamma (60 Hz), exp=1.75
    #    - STN turn state: elevated low-beta (18 Hz) + theta (7 Hz), exp=1.5
    snr_spec = BaseLfpSpec(sfreq=sfreq, channels=2, rms_uv=15.0, exponent=1.55, peaks=((9.5, 1.8, 0.45),))
    stn_stance_spec = BaseLfpSpec(sfreq=sfreq, channels=1, rms_uv=20.0, exponent=1.50, peaks=STATE_A_PEAKS)
    stn_swing_spec = BaseLfpSpec(
        sfreq=sfreq,
        channels=1,
        rms_uv=14.0,
        exponent=1.75,
        peaks=((16.0, 2.0, 0.15), (60.0, 4.0, 0.55)),
    )
    stn_turn_spec = BaseLfpSpec(
        sfreq=sfreq,
        channels=1,
        rms_uv=24.0,
        exponent=1.50,
        peaks=((7.0, 1.5, 0.55), (18.0, 2.2, 1.05), (26.0, 2.5, 0.65)),
    )

    freq = np.fft.rfftfreq(n_samples, 1.0 / sfreq)
    snr_base = synthesize_psd(snr_spec.psd(freq), sfreq, n_samples, 2, derive_rng(seed, "base_snr"))

    # 2. Lagged coupled STN pairs using benchmark component_spectra() + exact delay mixing
    #    Each pair shares delayed periodic beta components according to dynamic coupling c(t).
    def _build_coupled_stn_pair(
        pair_cfg: dict[str, Any],
        stance_prob: np.ndarray,
        pair_key: str,
        add_alpha_on_target: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        delay_samples = int(round(pair_cfg["delay_ms"] * 1e-3 * sfreq))
        src_len = n_samples + delay_samples
        src_freq = np.fft.rfftfreq(src_len, 1.0 / sfreq)

        # Decompose stance & turn specs into background + periodic beta peaks
        stance_comp_psd = component_spectra(stn_stance_spec, src_freq)
        turn_comp_psd = component_spectra(stn_turn_spec, src_freq)

        stance_comps = np.stack([
            synthesize_psd(psd, sfreq, src_len, 2, derive_rng(seed, pair_key, "stance_c", i))
            for i, psd in enumerate(stance_comp_psd)
        ])
        turn_comps = np.stack([
            synthesize_psd(psd, sfreq, src_len, 2, derive_rng(seed, pair_key, "turn_c", i))
            for i, psd in enumerate(turn_comp_psd)
        ])
        swing_pair = synthesize_psd(
            stn_swing_spec.psd(freq), sfreq, n_samples, 2, derive_rng(seed, pair_key, "swing")
        )

        # Dynamic coupling schedule c(t) driven strictly by annotations
        c_walk = pair_cfg["coupling_swing"] + (
            pair_cfg["coupling_stance"] - pair_cfg["coupling_swing"]
        ) * stance_prob
        c_t = c_walk.copy()
        for t0, t1 in stand_spans:
            sw = _smooth_window(t_ext, t0, t1, 0.35)
            c_t = c_t * (1.0 - sw) + pair_cfg["coupling_stand"] * sw
        c_t = c_t * (1.0 - turn_weight) + pair_cfg["coupling_turn"] * turn_weight
        c_t = np.clip(c_t, 0.0, 0.95)
        indep_w = np.sqrt(1.0 - c_t**2)

        def _mix_pair(comps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            cur = comps[..., delay_samples:]
            src_sig = cur[:, 0].sum(axis=0)
            delayed_peaks = comps[1:, 0, :n_samples]
            indep_peaks = cur[1:, 1]
            coupled_peaks = c_t[None, :] * delayed_peaks + indep_w[None, :] * indep_peaks
            tgt_sig = cur[0, 1] + coupled_peaks.sum(axis=0)
            return src_sig, tgt_sig

        src_stance, tgt_stance = _mix_pair(stance_comps)
        src_turn, tgt_turn = _mix_pair(turn_comps)

        # Quadrature power-preserving mixing across stance, swing, and turn states
        w_turn = np.sqrt(np.clip(turn_weight, 0.0, 1.0))
        w_nonturn = np.sqrt(np.clip(1.0 - turn_weight, 0.0, 1.0))
        w_stance = np.sqrt(np.clip(stance_prob, 0.0, 1.0))
        w_swing = np.sqrt(np.clip(1.0 - stance_prob, 0.0, 1.0))

        src_out = w_nonturn * (w_stance * src_stance + w_swing * swing_pair[0]) + w_turn * src_turn
        tgt_out = w_nonturn * (w_stance * tgt_stance + w_swing * swing_pair[1]) + w_turn * tgt_turn

        if add_alpha_on_target:
            alpha_spec = BaseLfpSpec(sfreq=sfreq, channels=1, rms_uv=7.0, exponent=1.5, peaks=((10.0, 1.4, 1.1),))
            alpha_sig = synthesize_psd(alpha_spec.psd(freq), sfreq, n_samples, 1, derive_rng(seed, pair_key, "alpha"))[0]
            alpha_env = np.full(n_samples, 0.45, dtype=float)
            if np.any(in_walk):
                alpha_env[in_walk] = 0.35 + 0.65 * (0.5 + 0.5 * np.cos(4.0 * np.pi * (phase[in_walk] - 0.05)))
            tgt_out = tgt_out + alpha_env * alpha_sig

        # Reference background band RMS for burst SNR calibration (13-20 Hz and 20-35 Hz)
        bg_low_rms = float(band_rms(src_out, sfreq, (13.0, 20.0)))
        bg_high_rms = float(band_rms(src_out, sfreq, (20.0, 35.0)))
        return src_out, tgt_out, bg_low_rms, bg_high_rms

    ch_1_2, ch_2_3, bg_l_low, bg_l_high = _build_coupled_stn_pair(
        CONNECTIVITY_PAIRS[0], stance_l, "left_stn", add_alpha_on_target=False
    )
    ch_9_10, ch_10_11, bg_r_low, bg_r_high = _build_coupled_stn_pair(
        CONNECTIVITY_PAIRS[1], stance_r, "right_stn", add_alpha_on_target=True
    )

    bipolar: dict[str, np.ndarray] = {
        "0_1": snr_base[0].copy(),
        "1_2": ch_1_2,
        "2_3": ch_2_3,
        "8_9": snr_base[1].copy(),
        "9_10": ch_9_10,
        "10_11": ch_10_11,
    }

    # 3. Annotation-driven Tukey-tapered dual-carrier bursts (referencing ground_truth/burst.py)
    burst_rng = derive_rng(seed, "burst_packets")
    burst_events: list[dict[str, Any]] = []

    def _in_bad(t_val: float) -> bool:
        return any(b0 - 0.4 <= t_val <= b1 + 0.4 for b0, b1 in bad_spans)

    def _inject_pair_burst(
        src_ch: str,
        tgt_ch: str,
        delay_ms: float,
        center_s: float,
        dur_cycles: float,
        snr_db: float,
        bg_low: float,
        bg_high: float,
        context_label: str,
    ) -> None:
        center_idx = int(np.argmin(np.abs(t_ext - center_s)))
        dur_samples = int(round(dur_cycles * sfreq / 16.5))
        gain = 10.0 ** (snr_db / 20.0)
        p_low = float(burst_rng.uniform(0.0, 2.0 * np.pi))
        p_high = float(burst_rng.uniform(0.0, 2.0 * np.pi))
        onset, offset = _add_tukey_burst_packet(
            bipolar[src_ch],
            sfreq=sfreq,
            center_idx=center_idx,
            duration_samples=dur_samples,
            peak_low_v=bg_low * gain,
            peak_high_v=0.75 * bg_high * gain,
            phase_low=p_low,
            phase_high=p_high,
        )
        if onset < 0:
            return
        lag_idx = center_idx + int(round(delay_ms * 1e-3 * sfreq))
        _add_tukey_burst_packet(
            bipolar[tgt_ch],
            sfreq=sfreq,
            center_idx=lag_idx,
            duration_samples=dur_samples,
            peak_low_v=0.70 * bg_low * gain,
            peak_high_v=0.55 * bg_high * gain,
            phase_low=p_low,
            phase_high=p_high,
        )
        burst_events.append(
            {
                "channel": src_ch,
                "context": context_label,
                "center_s": round(center_s, 4),
                "duration_s": round((offset - onset) / sfreq, 4),
                "snr_db": snr_db,
            }
        )

    # Sparse baseline bursts during stand
    for s0, s1 in stand_spans:
        for t_b in np.arange(s0 + 2.0, s1 - 1.5, 3.8):
            _inject_pair_burst("1_2", "2_3", 12.0, float(t_b), float(burst_rng.uniform(3.5, 5.5)), 8.0, bg_l_low, bg_l_high, "stand")
            _inject_pair_burst("9_10", "10_11", 14.0, float(t_b + 1.4), float(burst_rng.uniform(3.5, 5.5)), 8.0, bg_r_low, bg_r_high, "stand")

    # Gait stance-phase bursts (Left STN during left stance ~22%; Right STN during right stance ~72%)
    for c in cycles:
        if _in_bad(c.strike_l):
            continue
        if burst_rng.random() < 0.72:
            _inject_pair_burst("1_2", "2_3", 12.0, c.strike_l + 0.22 * c.duration, float(burst_rng.uniform(4.0, 6.5)), 11.5, bg_l_low, bg_l_high, "walk_stance_L")
        if burst_rng.random() < 0.72:
            _inject_pair_burst("9_10", "10_11", 14.0, c.strike_l + 0.72 * c.duration, float(burst_rng.uniform(4.0, 6.5)), 11.5, bg_r_low, bg_r_high, "walk_stance_R")

    # Elevated turning bursts during turn_L (proportional to each turn's duration)
    for t_lbl, t0, t1 in turn_spans:
        dur = t1 - t0
        for frac in (0.28, 0.68):
            _inject_pair_burst("1_2", "2_3", 12.0, t0 + frac * dur, 7.0, 13.0, bg_l_low, bg_l_high, t_lbl)
            _inject_pair_burst("9_10", "10_11", 14.0, t0 + frac * dur + 0.18, 7.0, 13.0, bg_r_low, bg_r_high, t_lbl)

    clean_bipolar = {ch: arr.copy() for ch, arr in bipolar.items()}

    # 4. Benchmark-calibrated Filter F1 drift & F2 random-walk 50/100 Hz line noise
    line_rng = derive_rng(seed, "filter_f2_line")
    dev_50 = frequency_walk(n_samples, sfreq, line_rng, bound=0.10, diffusion=0.05, smooth_s=4.0)
    phase_50 = 2.0 * np.pi * cumulative_trapezoid(50.0 + dev_50, dx=1.0 / sfreq, initial=0.0)
    t_raw = np.arange(n_samples, dtype=float) / sfreq
    line_db = float(F2_SIGNAL["line_db"])
    for ch in BIPOLAR_CHANNELS:
        ch_rng = derive_rng(seed, "artifact_channel", ch)
        # Benchmark F1 slow drift (0.2 Hz) scaled cleanly for bipolar differential residual
        drift = (0.40 * F1_SIGNAL["drift_peak_uv"] * 1e-6) * np.sin(
            2.0 * np.pi * F1_SIGNAL["drift_hz"] * t_raw + ch_rng.uniform(0.0, 2.0 * np.pi)
        )
        ref_spec = snr_spec if ch in {"0_1", "8_9"} else stn_stance_spec
        pli = np.zeros(n_samples, dtype=float)
        for harmonic, center in ((1, 50.0), (2, 100.0)):
            ang = ch_rng.uniform(0.0, 2.0 * np.pi)
            comp = np.cos(harmonic * phase_50 + ang)
            target_power = ref_spec.local_power(center) * (10.0 ** ((line_db - 4.0 * (harmonic - 1)) / 10.0))
            pli += comp * math.sqrt(target_power / float(np.mean(comp**2)))
        bipolar[ch] += drift + pli

    # 5. Benchmark B3 McSharry PQRST ECG contamination (reusing ground_truth/ecg.py)
    raw_duration_s = n_samples / sfreq
    ecg_beats_raw_s = generate_heartbeat_train(seed, replicate=0, sfreq=sfreq, duration=raw_duration_s)
    ecg_mod = e2_modulation(seed, replicate=0, times=ecg_beats_raw_s)
    ecg_unit = unit_ecg_train(ecg_beats_raw_s, sfreq, n_samples, full=True, modulation=ecg_mod)
    for ch, amp_uv in ECG_AMPLITUDES_UV.items():
        bipolar[ch] += (-amp_uv * 1e-6) * ecg_unit

    # 6. BAD_motion high-amplitude broadband transient driven by BAD_motion annotation
    bad_samples = 0
    for b0, b1 in bad_spans:
        bad_mask = (t_ext >= b0) & (t_ext <= b1)
        bad_samples += int(np.count_nonzero(bad_mask))
        bad_win = _smooth_window(t_ext, b0, b1, 0.10)
        for ch in BIPOLAR_CHANNELS:
            m_rng = derive_rng(seed, "bad_motion", ch, b0)
            motion = 220.0e-6 * _lowpass_noise(n_samples, sfreq, 12.0, m_rng) + 90.0e-6 * m_rng.standard_normal(n_samples)
            bipolar[ch] += bad_win * motion

    # 7. Step-1 Signal Repair single-sample spikes (placed dynamically relative to schedule)
    gap_specs, spike_specs = _plan_repair_artifacts(parsed)
    spike_manifest = []
    for sp in spike_specs:
        idx = int(np.argmin(np.abs(t_ext - sp["time_ext_s"])))
        ch = sp["bipolar_channel"]
        orig_uv = float(bipolar[ch][idx] * 1e6)
        bipolar[ch][idx] += sp["amplitude_uv"] * 1e-6
        spike_manifest.append(
            {
                **sp,
                "raw_sample_index": idx,
                "exact_ext_time_s": float(t_ext[idx]),
                "pre_spike_uv": round(orig_uv, 3),
                "post_spike_uv": round(float(bipolar[ch][idx] * 1e6), 3),
            }
        )

    cycle_durs = [c.duration for c in cycles]
    off_r_pcts = [(c.off_r - c.strike_l) / c.duration * 100.0 for c in cycles]
    strike_r_pcts = [(c.strike_r - c.strike_l) / c.duration * 100.0 for c in cycles]
    off_l_pcts = [(c.off_l - c.strike_l) / c.duration * 100.0 for c in cycles]

    gt_info = {
        "ecg_beat_count": int(ecg_beats_raw_s.size),
        "ecg_mean_hr_bpm": round(float(60.0 / np.mean(np.diff(ecg_beats_raw_s))), 2),
        "ecg_amplitudes_uv": dict(ECG_AMPLITUDES_UV),
        "burst_events": burst_events,
        "gap_specs": gap_specs,
        "spikes": spike_manifest,
        "clean_rms_uv": {
            ch: round(float(np.sqrt(np.mean(clean_bipolar[ch] ** 2)) * 1e6), 3)
            for ch in BIPOLAR_CHANNELS
        },
        "bad_motion_samples": bad_samples,
        "parsed_schedule": {
            "stand_spans": stand_spans,
            "walk_bouts": parsed["walk_bouts"],
            "turn_spans": turn_spans,
            "bad_spans": bad_spans,
            "gait_cycle_count": len(cycles),
            "stride_duration_s": {
                "mean": round(float(np.mean(cycle_durs)), 4),
                "sd": round(float(np.std(cycle_durs)), 4),
                "min": round(float(np.min(cycle_durs)), 4),
                "max": round(float(np.max(cycle_durs)), 4),
            },
            "anchor_percent_stats": {
                "off_R": {"mean": round(float(np.mean(off_r_pcts)), 2), "sd": round(float(np.std(off_r_pcts)), 2)},
                "strike_R": {"mean": round(float(np.mean(strike_r_pcts)), 2), "sd": round(float(np.std(strike_r_pcts)), 2)},
                "off_L": {"mean": round(float(np.mean(off_l_pcts)), 2), "sd": round(float(np.std(off_l_pcts)), 2)},
            },
        },
    }
    return bipolar, gt_info


def _embed_monopolar_and_raw(
    t_ext: np.ndarray,
    bipolar: dict[str, np.ndarray],
    gap_specs: list[dict[str, Any]],
    seed: int,
) -> tuple[mne.io.RawArray, list[dict[str, Any]]]:
    """Embed 6 bipolar signals into 8 monopolar contacts + SYNC channel in MNE RawArray."""
    n_samples = t_ext.size
    sfreq_true = TRUE_SFREQ_HZ

    # Hemisphere common-mode references (completely cancelled by Reset Reference)
    rng_l = derive_rng(seed, "common_mode_l")
    rng_r = derive_rng(seed, "common_mode_r")
    t_raw = np.arange(n_samples, dtype=float) / sfreq_true
    c_l = 220.0e-6 * _lowpass_noise(n_samples, sfreq_true, 0.25, rng_l) + 40.0e-6 * np.sin(2.0 * np.pi * 50.0 * t_raw + 0.4)
    c_r = 210.0e-6 * _lowpass_noise(n_samples, sfreq_true, 0.25, rng_r) + 38.0e-6 * np.sin(2.0 * np.pi * 50.0 * t_raw + 1.1)

    mono: dict[str, np.ndarray] = {}
    mono["3_7"] = c_l.copy()
    mono["2_7"] = mono["3_7"] + bipolar["2_3"]
    mono["1_7"] = mono["2_7"] + bipolar["1_2"]
    mono["0_7"] = mono["1_7"] + bipolar["0_1"]

    mono["11_15"] = c_r.copy()
    mono["10_15"] = mono["11_15"] + bipolar["10_11"]
    mono["9_15"] = mono["10_15"] + bipolar["9_10"]
    mono["8_15"] = mono["9_15"] + bipolar["8_9"]

    # Inject Step-1 Signal Repair packet-loss gaps on monopolar channels + BAD_gap annotations
    gap_manifest = []
    annot_onsets: list[float] = []
    annot_durations: list[float] = []
    annot_descriptions: list[str] = []
    annot_ch_names: list[tuple[str, ...]] = []

    for gap in gap_specs:
        start = int(np.argmin(np.abs(t_ext - gap["time_ext_s"])))
        stop = start + int(gap["n_samples"])
        target_ch = gap["mono_channel"]
        if target_ch is None:
            for ch in MONOPOLAR_CHANNELS:
                mono[ch][start:stop] = mono[ch][start - 1]
            ch_scope: tuple[str, ...] = ()
        else:
            mono[target_ch][start:stop] = mono[target_ch][start - 1]
            ch_scope = (target_ch,)
        onset_nom = float(start / NOMINAL_SFREQ_HZ)
        dur_nom = float(gap["n_samples"] / NOMINAL_SFREQ_HZ)
        annot_onsets.append(onset_nom)
        annot_durations.append(dur_nom)
        annot_descriptions.append("BAD_gap")
        annot_ch_names.append(ch_scope)
        gap_manifest.append(
            {
                **gap,
                "raw_start_sample": start,
                "raw_stop_sample": stop,
                "exact_ext_start_s": float(t_ext[start]),
                "exact_ext_stop_s": float(t_ext[stop]),
            }
        )

    # SYNC channel pulses + parsed sync_marker annotations on the raw nominal LFP clock
    sync_signal = np.zeros(n_samples, dtype=float)
    sigma_s = 0.004
    for idx, t_marker_ext in enumerate(SYNC_TRUE_TIMES_S):
        sample_exact = (t_marker_ext + TRUE_LAG_S) * TRUE_SFREQ_HZ
        t_marker_nom = sample_exact / NOMINAL_SFREQ_HZ
        annot_onsets.append(float(t_marker_nom))
        annot_durations.append(0.0)
        annot_descriptions.append(f"sync_{idx + 1:02d}")
        annot_ch_names.append(())
        sync_signal += np.exp(-0.5 * ((t_ext - t_marker_ext) / sigma_s) ** 2)

    data = np.vstack([mono[ch] for ch in MONOPOLAR_CHANNELS] + [sync_signal])
    ch_names = [*MONOPOLAR_CHANNELS, "SYNC"]
    ch_types = ["dbs"] * len(MONOPOLAR_CHANNELS) + ["misc"]
    info = mne.create_info(ch_names=ch_names, sfreq=NOMINAL_SFREQ_HZ, ch_types=ch_types)
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_annotations(
        mne.Annotations(
            onset=annot_onsets,
            duration=annot_durations,
            description=annot_descriptions,
            ch_names=annot_ch_names,
        )
    )
    return raw, gap_manifest


def _write_sync_files(out_dir: Path) -> tuple[Path, Path, list[float]]:
    """Write 8 kHz PCM16 mono WAV click track and headerless CSV marker times."""
    ext_times = list(SYNC_TRUE_TIMES_S)
    ext_times[SYNC_OUTLIER_INDEX] = round(ext_times[SYNC_OUTLIER_INDEX] + SYNC_OUTLIER_SHIFT_S, 6)

    n_audio = int(round(EXTERNAL_DURATION_S * AUDIO_SFREQ_HZ))
    t_audio = np.arange(n_audio, dtype=float) / float(AUDIO_SFREQ_HZ)
    audio = np.zeros(n_audio, dtype=np.float64)
    sigma_s = 0.0035
    half_win = int(math.ceil(6.0 * sigma_s * AUDIO_SFREQ_HZ))
    for center in ext_times:
        c_idx = int(round(center * AUDIO_SFREQ_HZ))
        lo = max(0, c_idx - half_win)
        hi = min(n_audio, c_idx + half_win + 1)
        dt = t_audio[lo:hi] - center
        envelope = np.exp(-0.5 * (dt / sigma_s) ** 2)
        # Audible crisp click with positive central peak for peak detection
        audio[lo:hi] += 0.85 * envelope * (0.65 + 0.35 * np.cos(2.0 * np.pi * 1000.0 * dt))

    audio_pcm16 = np.clip(np.round(audio * 32767.0), -32768, 32767).astype(np.int16)
    wav_path = out_dir / "sync_audio.wav"
    wavfile.write(str(wav_path), AUDIO_SFREQ_HZ, audio_pcm16)

    csv_path = out_dir / "sync_markers.csv"
    csv_path.write_text("\n".join(f"{t:.6f}" for t in ext_times) + "\n", encoding="utf-8")
    return wav_path, csv_path, ext_times


def _write_annotations_csv(out_dir: Path, rows: list[dict[str, Any]]) -> Path:
    path = out_dir / "annotations.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["description", "onset", "duration"])
        for row in rows:
            writer.writerow([row["description"], f"{row['onset']:.4f}", f"{row['duration']:.4f}"])
    return path


def _write_user_labels_csv(out_dir: Path) -> Path:
    """Write record-scoped User Labels CSV matching Lead-DBS sub-001 STN + SNr layout."""
    path = out_dir / "user_labels.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["channel", "assignment_method", "SNr_in", "STN_in"])
        writer.writerow(["0_1", "demo_synthetic_anatomy", "1", "0"])
        writer.writerow(["1_2", "demo_synthetic_anatomy", "0", "1"])
        writer.writerow(["2_3", "demo_synthetic_anatomy", "0", "1"])
        writer.writerow(["8_9", "demo_synthetic_anatomy", "1", "0"])
        writer.writerow(["9_10", "demo_synthetic_anatomy", "1", "1"])
        writer.writerow(["10_11", "demo_synthetic_anatomy", "0", "1"])
    return path


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _foot_kinematics(
    t: float,
    strike_times: list[float],
    off_times: list[float],
    hip_x: float,
    ground_y: float,
    dir_screen: float,
    stride_px: float,
) -> tuple[tuple[float, float], float, bool]:
    """Compute exact annotation-locked ankle (x, y), foot pitch (rad), and grounded flag.

    - Heel touches ``ground_y`` on each exact ``strike`` timestamp (pitch +0.30 rad).
    - Foot stays planted on ``ground_y`` through ``[strike, off]`` (flat mid-stance,
      then heel-rise pre-swing with toe pinned on the floor).
    - Toe lifts cleanly above ``ground_y`` immediately after ``off`` and arcs through
      the air until the next ``strike``.
    """
    ankle_h = 12.0  # ankle height above sole when foot is flat
    toe_len = 24.0
    heel_len = 9.0

    # Find enclosing stance [s_i, o_j] or swing (o_j, s_k) interval
    prev_strikes = [s for s in strike_times if s <= t]
    next_strikes = [s for s in strike_times if s > t]
    prev_offs = [o for o in off_times if o <= t]
    next_offs = [o for o in off_times if o > t]

    last_s = prev_strikes[-1] if prev_strikes else None
    last_o = prev_offs[-1] if prev_offs else None
    next_s = next_strikes[0] if next_strikes else None
    next_o = next_offs[0] if next_offs else None

    # Determine whether foot is currently in stance (planted) or swing (airborne)
    if last_s is not None and (last_o is None or last_s >= last_o):
        # In STANCE from last_s to next_o (or fallback duration)
        t0 = last_s
        t1 = next_o if (next_o is not None and next_o > t0 and (next_o - t0) < 1.5) else (t0 + 0.80)
        u = float(np.clip((t - t0) / max(t1 - t0, 1e-6), 0.0, 1.0))
        ax = hip_x + dir_screen * stride_px * (1.0 - 2.0 * u)
        if u < 0.12:
            # Heel strike -> foot flat
            pitch = 0.30 * (1.0 - u / 0.12)
            # Keep heel on ground_y
            ay = ground_y - ankle_h - heel_len * math.sin(pitch)
        elif u <= 0.72:
            # Flat-foot stance
            pitch = 0.0
            ay = ground_y - ankle_h
        else:
            # Heel rise pre-swing: toe stays pinned to ground_y
            w = (u - 0.72) / 0.28
            pitch = -0.45 * w
            ay = ground_y - ankle_h + toe_len * math.sin(pitch)
        return (ax, ay), pitch, True

    if last_o is not None and (last_s is None or last_o > last_s):
        # In SWING from last_o to next_s
        t0 = last_o
        t1 = next_s if (next_s is not None and next_s > t0 and (next_s - t0) < 1.2) else (t0 + 0.42)
        v = float(np.clip((t - t0) / max(t1 - t0, 1e-6), 0.0, 1.0))
        ax = hip_x + dir_screen * stride_px * (-math.cos(math.pi * v))
        lift = 38.0 * (math.sin(math.pi * v) ** 0.85)
        pitch = -0.45 * (1.0 - v) ** 1.6 + 0.30 * (v**1.6)
        ay = ground_y - ankle_h - lift
        return (ax, ay), pitch, False

    # First partial half-cycle before first strike/off of a lap (e.g. Right foot before off_R)
    if next_o is not None and (next_s is None or next_o < next_s) and (next_o - t) < 0.8:
        t1 = next_o
        t0 = t1 - 0.80
        u = float(np.clip((t - t0) / 0.80, 0.5, 1.0))
        ax = hip_x + dir_screen * stride_px * (1.0 - 2.0 * u)
        w = max(0.0, (u - 0.72) / 0.28)
        pitch = -0.45 * w
        ay = ground_y - ankle_h + toe_len * math.sin(pitch)
        return (ax, ay), pitch, True

    return (hip_x, ground_y - ankle_h), 0.0, True


def _solve_knee_ik(
    hip: tuple[float, float],
    ankle: tuple[float, float],
    l_thigh: float,
    l_shin: float,
    dir_screen: float,
) -> tuple[float, float]:
    """Analytical 2-link IK placing the knee strictly forward in ``dir_screen``."""
    hx, hy = hip
    ax, ay = ankle
    dx = ax - hx
    dy = ay - hy
    dist = math.hypot(dx, dy)
    min_d = abs(l_thigh - l_shin) + 2.0
    max_d = l_thigh + l_shin - 1.5
    d = float(np.clip(dist, min_d, max_d))
    base_ang = math.atan2(dx, dy)
    cos_b = float(np.clip((l_thigh**2 + d**2 - l_shin**2) / (2.0 * l_thigh * d), -1.0, 1.0))
    bend = math.acos(cos_b)
    facing_sign = 1.0 if dir_screen >= 0.0 else -1.0
    thigh_ang = base_ang + facing_sign * bend
    return (hx + l_thigh * math.sin(thigh_ang), hy + l_thigh * math.cos(thigh_ang))


def _draw_shoe(
    draw: ImageDraw.ImageDraw,
    ankle: tuple[float, float],
    pitch: float,
    facing: float,
    color: tuple[int, int, int, int],
    scale: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Draw a clear heel-and-toe shoe silhouette at ``scale`` (for 2x supersampling)."""
    ax, ay = ankle
    f = 1.0 if facing >= 0.0 else -1.0
    c, s = math.cos(pitch), math.sin(pitch)

    def _pt(fwd: float, down: float) -> tuple[float, float]:
        # Local frame: +fwd along walking direction, +down toward ground
        rx = f * (fwd * c + down * s)
        ry = -fwd * s + down * c
        return (ax + rx * scale, ay + ry * scale)

    heel = _pt(-9.0, 12.0)
    toe = _pt(24.0, 12.0)
    toe_top = _pt(22.0, 4.0)
    instep = _pt(6.0, 0.0)
    heel_top = _pt(-8.0, 2.0)
    draw.polygon([heel, toe, toe_top, instep, heel_top], fill=color)
    # Crisp dark sole line so ground contact is unmistakable
    draw.line([heel, toe], fill=(15, 23, 42, 255), width=max(2, int(2.5 * scale)))
    return heel, toe


def _build_corridor_background(
    width: int,
    height: int,
    *,
    cam_label: str,
    cam_sign: float,
    font_title: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    font_med: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    font_small: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> Image.Image:
    """Pre-render crisp static clinic corridor background for one side camera."""
    img = Image.new("RGBA", (width, height), (244, 247, 251, 255))
    draw = ImageDraw.Draw(img)

    ground_y = 432
    x_left, x_right = 130, 830

    # Wall & floor separation
    draw.rectangle((0, 52, width, ground_y), fill=(241, 245, 249, 255))
    draw.rectangle((0, ground_y, width, height), fill=(226, 232, 240, 255))
    # Subtle wall baseboard & vertical panel lines
    draw.rectangle((0, ground_y - 16, width, ground_y), fill=(203, 213, 225, 255))
    for wx in range(80, width, 120):
        draw.line((wx, 52, wx, ground_y - 16), fill=(226, 232, 240, 255), width=1)

    # Walkway floor line & 0m..6m distance ticks
    draw.line((50, ground_y, width - 50, ground_y), fill=(71, 85, 105, 255), width=4)
    for meter in range(7):
        s = meter / 6.0
        mx = int(round((x_left + (x_right - x_left) * s) if cam_sign > 0 else (x_right - (x_right - x_left) * s)))
        draw.line((mx, ground_y, mx, ground_y + 12), fill=(71, 85, 105, 255), width=2)
        draw.text((mx - 10, ground_y + 16), f"{meter}m", fill=(71, 85, 105, 255), font=font_small)

    # Start Cone A (s=0) and Turn Cone B (s=1)
    cone_a_x = x_left if cam_sign > 0 else x_right
    cone_b_x = x_right if cam_sign > 0 else x_left
    for cx, title, col in (
        (cone_a_x, "START / TURN A", (37, 99, 235, 255)),
        (cone_b_x, "180° TURN B", (147, 51, 234, 255)),
    ):
        draw.polygon([(cx - 14, ground_y), (cx + 14, ground_y), (cx + 4, ground_y - 38), (cx - 4, ground_y - 38)], fill=col)
        draw.rectangle((cx - 18, ground_y - 4, cx + 18, ground_y + 2), fill=(51, 65, 85, 255))
        draw.text((cx - 44, ground_y + 34), title, fill=(30, 41, 59, 255), font=font_small)

    # Top header chrome
    draw.rectangle((0, 0, width, 52), fill=(15, 23, 42, 255))
    draw.text((20, 14), f"{cam_label}  |  Repetitive 180° Walk-and-Turn", fill=(248, 250, 252, 255), font=font_title)

    # Bottom footer legend bar
    draw.rectangle((0, height - 44, width, height), fill=(248, 250, 252, 255))
    draw.line((0, height - 44, width, height - 44), fill=(203, 213, 225, 255), width=2)
    draw.rounded_rectangle((20, height - 30, 36, height - 14), radius=3, fill=(37, 99, 235, 255))
    draw.text((44, height - 30), "Left Leg (L)", fill=(30, 41, 59, 255), font=font_med)
    draw.rounded_rectangle((150, height - 30, 166, height - 14), radius=3, fill=(234, 88, 12, 255))
    draw.text((174, height - 30), "Right Leg (R)", fill=(30, 41, 59, 255), font=font_med)
    return img


def _build_obstacle_overlay(
    width: int,
    height: int,
    *,
    s_range: tuple[float, float],
    cam_sign: float,
    title: str,
    subtitle: str,
    accent: tuple[int, int, int, int],
    font_med: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    font_small: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> tuple[Image.Image, tuple[int, int]]:
    """Pre-render an opaque foreground obstacle occluding corridor range ``s_range``."""
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    x_left, x_right = 130, 830
    ground_y = 432

    def _sx(s: float) -> int:
        return int(round((x_left + (x_right - x_left) * s) if cam_sign > 0 else (x_right - (x_right - x_left) * s)))

    x0, x1 = sorted((_sx(s_range[0]), _sx(s_range[1])))
    top_y = 178
    bot_y = ground_y + 12

    # Soft floor shadow
    draw.rounded_rectangle((x0 + 6, bot_y - 4, x1 + 10, bot_y + 8), radius=4, fill=(15, 23, 42, 48))
    # Main opaque partition / cart body (completely hides walker behind it)
    draw.rounded_rectangle((x0, top_y, x1, bot_y), radius=8, fill=(203, 213, 225, 255), outline=(71, 85, 105, 255), width=3)
    draw.rounded_rectangle((x0 + 8, top_y + 10, x1 - 8, top_y + 62), radius=5, fill=accent)
    draw.text((x0 + 16, top_y + 18), title, fill=(255, 255, 255, 255), font=font_med)
    draw.text((x0 + 16, top_y + 39), subtitle, fill=(241, 245, 249, 255), font=font_small)

    # Diagonal subtle hatching across lower opaque panel (keep alpha=255 so panel stays 100% opaque)
    for hx in range(x0 - 160, x1 + 40, 22):
        p0 = (max(x0 + 6, hx), min(bot_y - 12, top_y + 74 + max(0, (x0 + 6) - hx)))
        p1 = (min(x1 - 6, hx + 140), max(top_y + 74, top_y + 74 + 140 - max(0, (hx + 140) - (x1 - 6))))
        if p0[0] < p1[0] and p0[1] < p1[1]:
            draw.line((p0, p1), fill=(180, 192, 208, 255), width=2)

    # Caster wheels / stand feet
    for wx in (x0 + 22, x1 - 22):
        draw.ellipse((wx - 9, bot_y - 5, wx + 9, bot_y + 13), fill=(51, 65, 85, 255))
    return overlay, (x0, x1)


def _render_single_camera_video(
    video_path: Path,
    *,
    cam_label: str,
    cam_sign: float,
    occlude_s: tuple[float, float],
    obstacle_title: str,
    obstacle_subtitle: str,
    obstacle_accent: tuple[int, int, int, int],
    rows: list[dict[str, Any]],
) -> Path:
    """Render one crisp 960x540 100fps CFR H.264 side-view video with 2x-supersampled IK."""
    width, height = 960, 540
    fps = VIDEO_FPS
    n_frames = int(round(EXTERNAL_DURATION_S * fps))
    frame_times = np.arange(n_frames, dtype=float) / float(fps)

    parsed = _parse_schedule_from_annotations(rows)
    cycles: list[GaitCycle] = parsed["cycles"]
    stand_spans: list[tuple[float, float]] = parsed["stand_spans"]
    walk_bouts: list[tuple[float, float]] = parsed["walk_bouts"]
    turn_spans: list[tuple[str, float, float]] = parsed["turn_spans"]
    bad_spans: list[tuple[float, float]] = parsed["bad_spans"]
    phases, in_walk = _piecewise_gait_phase(frame_times, cycles)

    strike_l_times = sorted(float(r["onset"]) for r in rows if r["description"] == "strike_L")
    off_l_times = sorted(float(r["onset"]) for r in rows if r["description"] == "off_L")
    strike_r_times = sorted(float(r["onset"]) for r in rows if r["description"] == "strike_R")
    off_r_times = sorted(float(r["onset"]) for r in rows if r["description"] == "off_R")
    point_events = [(float(r["onset"]), str(r["description"])) for r in rows if float(r["duration"]) == 0.0]

    font_title = _load_font(20)
    font_med = _load_font(15)
    font_small = _load_font(13)

    bg_static = _build_corridor_background(
        width,
        height,
        cam_label=cam_label,
        cam_sign=cam_sign,
        font_title=font_title,
        font_med=font_med,
        font_small=font_small,
    )
    obs_overlay, (ox0, ox1) = _build_obstacle_overlay(
        width,
        height,
        s_range=occlude_s,
        cam_sign=cam_sign,
        title=obstacle_title,
        subtitle=obstacle_subtitle,
        accent=obstacle_accent,
        font_med=font_med,
        font_small=font_small,
    )
    bg_with_obs = bg_static.copy()
    bg_with_obs.alpha_composite(obs_overlay)
    bg_rgb = bg_with_obs.convert("RGB")
    obs_y0, obs_y1 = 174, 462
    obs_x0, obs_x1 = max(0, ox0 - 2), min(width, ox1 + 14)
    obs_patch = obs_overlay.crop((obs_x0, obs_y0, obs_x1, obs_y1))

    x_left, x_right = 130.0, 830.0
    ground_y = 432.0
    l_thigh, l_shin, l_torso = 68.0, 66.0, 72.0
    stride_px = 40.0

    # Precompute continuous world corridor coordinate s(t) and facing_world(t)
    s_starts = (0.04, 0.96, 0.04, 0.96)
    s_ends = (0.96, 0.04, 0.96, 0.06)

    def _corridor_pose(t: float) -> tuple[float, float, int, tuple[int, str, float, float] | None]:
        for lap_idx, (w0, w1) in enumerate(walk_bouts):
            if w0 <= t <= w1:
                u = float(np.clip((t - w0) / max(w1 - w0, 1e-6), 0.0, 1.0))
                s = s_starts[lap_idx] + u * (s_ends[lap_idx] - s_starts[lap_idx])
                f_world = 1.0 if lap_idx % 2 == 0 else -1.0
                return s, f_world, lap_idx + 1, None
        for t_idx, (lbl, t0, t1) in enumerate(turn_spans):
            if t0 <= t <= t1:
                u = float(np.clip((t - t0) / max(t1 - t0, 1e-6), 0.0, 1.0))
                s = s_ends[t_idx]
                start_f = 1.0 if t_idx % 2 == 0 else -1.0
                return s, start_f * math.cos(math.pi * u), 0, (t_idx, lbl, t0, t1)
        # Transition pauses or start/end stand: hold nearest bout endpoint
        if t < walk_bouts[0][0]:
            return s_starts[0], 1.0, 0, None
        for lap_idx in range(len(walk_bouts) - 1):
            if walk_bouts[lap_idx][1] < t < walk_bouts[lap_idx + 1][0]:
                if t < turn_spans[lap_idx][1]:
                    return s_ends[lap_idx], (1.0 if lap_idx % 2 == 0 else -1.0), 0, None
                return s_starts[lap_idx + 1], (1.0 if (lap_idx + 1) % 2 == 0 else -1.0), 0, None
        return s_ends[-1], -1.0, 0, None

    container = av.open(str(video_path), mode="w")
    try:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, fps)
        stream.max_b_frames = 0
        stream.gop_size = fps
        stream.options = {"crf": "31", "preset": "fast", "tune": "animation", "bf": "0"}

        col_l = (37, 99, 235, 255)
        col_l_arm = (96, 165, 250, 255)
        col_r = (234, 88, 12, 255)
        col_r_arm = (251, 146, 60, 255)
        col_body = (30, 41, 59, 255)

        ss = 2  # 2x supersampling on walker bounding patch for crisp anti-aliased limbs

        for idx in range(n_frames):
            t = float(frame_times[idx])
            frame_img = bg_rgb.copy()

            s_pos, f_world, lap_num, active_turn = _corridor_pose(t)
            active_bad = next(((b0, b1) for b0, b1 in bad_spans if b0 <= t <= b1), None)
            is_bad = active_bad is not None
            bad_u = 0.0
            bad_env = 0.0
            if active_bad is not None:
                b0, b1 = active_bad
                bad_u = float(np.clip((t - b0) / max(b1 - b0, 1e-6), 0.0, 1.0))
                bad_env = math.sin(math.pi * bad_u) ** 1.3
            is_stand = any(s0 <= t <= s1 for s0, s1 in stand_spans)
            is_walk = bool(in_walk[idx]) and lap_num > 0
            is_occluded = occlude_s[0] <= s_pos <= occlude_s[1]

            hip_x = (x_left + (x_right - x_left) * s_pos) if cam_sign > 0 else (x_right - (x_right - x_left) * s_pos)
            dir_screen = f_world * cam_sign

            # Compute exact limb joints in screen coordinates
            torso_lean = 0.0
            if is_walk:
                phi = float(phases[idx])
                bob = -4.0 * math.cos(4.0 * math.pi * phi)
                # Smooth low-frequency stumble lurch & balance recovery during BAD_motion
                stumble_lean = bad_env * (
                    0.40 * math.sin(2.0 * math.pi * bad_u) + 0.16 * math.sin(math.pi * bad_u)
                )
                torso_lean = dir_screen * (0.04 + stumble_lean)
                hip_lurch_x = dir_screen * 8.0 * bad_env * math.sin(2.0 * math.pi * bad_u)
                hip_dip_y = 14.0 * bad_env * (
                    (math.sin(math.pi * bad_u) ** 2) + 0.30 * math.sin(2.0 * math.pi * bad_u)
                )
                hip = (hip_x + hip_lurch_x, ground_y - 134.0 + bob + hip_dip_y)
                la, l_pitch, l_ground = _foot_kinematics(t, strike_l_times, off_l_times, hip[0], ground_y, dir_screen, stride_px)
                ra, r_pitch, r_ground = _foot_kinematics(t, strike_r_times, off_r_times, hip[0], ground_y, dir_screen, stride_px)
                lk = _solve_knee_ik(hip, la, l_thigh, l_shin, dir_screen)
                rk = _solve_knee_ik(hip, ra, l_thigh, l_shin, dir_screen)
                arm_amp = 0.42
                arm_phi = phi
            elif active_turn is not None:
                _, _, t0, t1 = active_turn
                u = float(np.clip((t - t0) / max(t1 - t0, 1e-6), 0.0, 1.0))
                # Turning in place: frontal hip separation when facing camera, natural straight stance legs
                hip = (hip_x, ground_y - 138.0)
                turn_scale = dir_screen
                frontal = math.sqrt(max(0.0, 1.0 - min(1.0, turn_scale**2)))
                step_cyc = (u * 2.5) % 1.0
                l_lift = 14.0 * max(0.0, math.sin(2.0 * math.pi * step_cyc))
                r_lift = 14.0 * max(0.0, -math.sin(2.0 * math.pi * step_cyc))
                spread = 11.0 * frontal + 12.0 * abs(turn_scale)
                la = (hip[0] - spread, ground_y - 12.0 - l_lift)
                ra = (hip[0] + spread, ground_y - 12.0 - r_lift)
                if abs(turn_scale) < 0.30:
                    # Frontal view: knees sit vertically aligned between hip and ankle
                    lk = (hip[0] - spread * 0.9, 0.5 * (hip[1] + la[1]) - 0.15 * l_lift)
                    rk = (hip[0] + spread * 0.9, 0.5 * (hip[1] + ra[1]) - 0.15 * r_lift)
                else:
                    lk = _solve_knee_ik(hip, la, l_thigh, l_shin, turn_scale)
                    rk = _solve_knee_ik(hip, ra, l_thigh, l_shin, turn_scale)
                l_pitch, r_pitch = 0.0, 0.0
                l_ground, r_ground = l_lift < 1.5, r_lift < 1.5
                arm_amp = 0.15
                arm_phi = step_cyc
            else:
                hip = (hip_x, ground_y - 139.0)
                la = (hip[0] - dir_screen * 8.0, ground_y - 12.0)
                ra = (hip[0] + dir_screen * 8.0, ground_y - 12.0)
                lk = _solve_knee_ik(hip, la, l_thigh, l_shin, dir_screen)
                rk = _solve_knee_ik(hip, ra, l_thigh, l_shin, dir_screen)
                l_pitch, r_pitch = 0.0, 0.0
                l_ground, r_ground = True, True
                arm_amp = 0.0
                arm_phi = 0.0

            shoulder = (
                hip[0] + l_torso * math.sin(torso_lean),
                hip[1] - l_torso * math.cos(torso_lean),
            )
            head_c = (
                shoulder[0] + 24.0 * math.sin(torso_lean * 0.75),
                shoulder[1] - 24.0 * math.cos(torso_lean * 0.75),
            )

            # Render walker on a 2x-supersampled cropped RGBA patch for crisp anti-aliased quality
            patch_w, patch_h = 220, 290
            px0 = int(round(hip[0] - patch_w / 2))
            py0 = int(round(ground_y - patch_h + 24))
            hi = Image.new("RGBA", (patch_w * ss, patch_h * ss), (0, 0, 0, 0))
            hd = ImageDraw.Draw(hi)

            def _p(pt: tuple[float, float]) -> tuple[float, float]:
                return ((pt[0] - px0) * ss, (pt[1] - py0) * ss)

            # Ground contact floor glow pads directly beneath planted feet
            for ankle_pt, is_g, pad_col in (
                (la, l_ground, (37, 99, 235, 110)),
                (ra, r_ground, (234, 88, 12, 110)),
            ):
                if is_g:
                    gx, gy = _p((ankle_pt[0], ground_y))
                    hd.ellipse((gx - 22 * ss, gy - 4 * ss, gx + 22 * ss, gy + 5 * ss), fill=pad_col)

            def _draw_leg(knee_pt, ankle_pt, pitch_val, leg_col, arm_col, arm_sign):
                # Arm (swings opposite to ipsilateral leg; extends outward for balance during BAD_motion)
                normal_a_ang = arm_sign * arm_amp * math.cos(2.0 * math.pi * arm_phi)
                if bad_env > 0.0:
                    wave = 0.28 * math.sin(4.0 * math.pi * bad_u)
                    balance_ang = (1.45 + wave) if arm_sign > 0 else (-1.18 - wave)
                    a_ang = (1.0 - bad_env) * normal_a_ang + bad_env * balance_ang
                    forearm_off = (1.0 - bad_env) * (0.25 * abs(arm_amp)) + bad_env * (
                        0.45 if arm_sign > 0 else -0.25
                    )
                else:
                    a_ang = normal_a_ang
                    forearm_off = 0.25 * abs(arm_amp)
                elbow = (
                    shoulder[0] + dir_screen * 28.0 * math.sin(a_ang),
                    shoulder[1] + 28.0 * math.cos(a_ang),
                )
                hand = (
                    elbow[0] + dir_screen * 26.0 * math.sin(a_ang + forearm_off),
                    elbow[1] + 26.0 * math.cos(a_ang + forearm_off),
                )
                hd.line([_p(shoulder), _p(elbow), _p(hand)], fill=arm_col, width=5 * ss, joint="curve")
                # Thigh & shin
                hd.line([_p(hip), _p(knee_pt)], fill=leg_col, width=8 * ss)
                hd.line([_p(knee_pt), _p(ankle_pt)], fill=leg_col, width=7 * ss)
                for jt in (knee_pt, ankle_pt):
                    jx, jy = _p(jt)
                    hd.ellipse((jx - 5 * ss, jy - 5 * ss, jx + 5 * ss, jy + 5 * ss), fill=leg_col)
                _draw_shoe(hd, _p(ankle_pt), pitch_val, dir_screen, leg_col, scale=ss)

            # Depth order: Left leg is closer in Cam 1 (cam_sign > 0); Right leg closer in Cam 2
            back_is_right = cam_sign > 0
            if back_is_right:
                _draw_leg(rk, ra, r_pitch, col_r, col_r_arm, -1.0)
            else:
                _draw_leg(lk, la, l_pitch, col_l, col_l_arm, 1.0)

            # Torso, pelvis, neck, head + directional nose/visor
            hd.line([_p(hip), _p(shoulder)], fill=col_body, width=10 * ss)
            hx_s, hy_s = _p(hip)
            sx_s, sy_s = _p(shoulder)
            hd.ellipse((hx_s - 7 * ss, hy_s - 7 * ss, hx_s + 7 * ss, hy_s + 7 * ss), fill=col_body)
            hd.ellipse((sx_s - 7 * ss, sy_s - 7 * ss, sx_s + 7 * ss, sy_s + 7 * ss), fill=col_body)
            hcx, hcy = _p(head_c)
            r_head = 17 * ss
            hd.ellipse((hcx - r_head, hcy - r_head, hcx + r_head, hcy + r_head), fill=(248, 250, 252, 255), outline=col_body, width=4 * ss)
            # Directional visor showing exact facing direction even mid-turn
            vx = hcx + dir_screen * 11 * ss
            hd.rounded_rectangle((vx - 6 * ss, hcy - 5 * ss, vx + 6 * ss, hcy + 3 * ss), radius=2 * ss, fill=(14, 165, 233, 255))

            if back_is_right:
                _draw_leg(lk, la, l_pitch, col_l, col_l_arm, 1.0)
            else:
                _draw_leg(rk, ra, r_pitch, col_r, col_r_arm, -1.0)

            patch_aa = hi.resize((patch_w, patch_h), Image.Resampling.LANCZOS)
            frame_img.paste(patch_aa, (px0, py0), patch_aa)

            # Re-paste cropped opaque obstacle OVER walker when walker overlaps it
            if px0 < obs_x1 and (px0 + patch_w) > obs_x0:
                frame_img.paste(obs_patch, (obs_x0, obs_y0), obs_patch)

            # Dynamic HUD overlays (status & visibility badges; player shows exact time/frame)
            draw = ImageDraw.Draw(frame_img)

            if is_bad:
                state_label, state_col = f"BAD_MOTION (LAP {lap_num})", (220, 38, 38, 255)
            elif is_walk:
                state_label, state_col = f"WALK LAP {lap_num}", (37, 99, 235, 255)
            elif active_turn is not None:
                state_label, state_col = "180° TURN LEFT (turn_L)", (147, 51, 234, 255)
            elif is_stand:
                state_label, state_col = "STAND (BASELINE)", (71, 85, 105, 255)
            else:
                state_label, state_col = "TRANSITION", (100, 116, 139, 255)

            draw.rounded_rectangle((20, 64, 260, 96), radius=6, fill=state_col)
            draw.text((34, 71), state_label, fill=(255, 255, 255, 255), font=font_med)

            # Camera visibility pill
            if is_occluded:
                vis_txt = "OCCLUDED — SWITCH CAMERA"
                vis_col = (217, 119, 6, 255)
            else:
                vis_txt = "VIEW: CLEAR"
                vis_col = (22, 163, 74, 255)
            draw.rounded_rectangle((274, 64, 552, 96), radius=6, fill=vis_col)
            draw.text((288, 71), vis_txt, fill=(255, 255, 255, 255), font=font_med)

            # Exact point-event flash badge (160 ms from annotation onset)
            active_events = [label for ev_t, label in point_events if 0.0 <= (t - ev_t) < 0.16]
            if active_events:
                ev_txt = "EVENT: " + ", ".join(active_events)
                draw.rounded_rectangle((690, 64, 940, 96), radius=6, fill=(220, 38, 38, 255))
                draw.text((704, 71), ev_txt, fill=(255, 255, 255, 255), font=font_med)

            # Footer live contact & phase indicator
            l_tag = "L: FLOOR" if l_ground else "L: SWING"
            r_tag = "R: FLOOR" if r_ground else "R: SWING"
            draw.rounded_rectangle((310, height - 34, 412, height - 10), radius=4, fill=col_l if l_ground else (148, 163, 184, 255))
            draw.text((322, height - 29), l_tag, fill=(255, 255, 255, 255), font=font_small)
            draw.rounded_rectangle((422, height - 34, 526, height - 10), radius=4, fill=col_r if r_ground else (148, 163, 184, 255))
            draw.text((434, height - 29), r_tag, fill=(255, 255, 255, 255), font=font_small)

            # Compact gait-cycle progress bar in footer right
            bx0, bx1, by0, by1 = 620, 940, height - 28, height - 14
            draw.rounded_rectangle((bx0, by0, bx1, by1), radius=4, fill=(226, 232, 240, 255), outline=(148, 163, 184, 255), width=1)
            for pct in (0.18, 0.50, 0.68):
                mx = int(bx0 + pct * (bx1 - bx0))
                draw.line((mx, by0 - 2, mx, by1 + 2), fill=(71, 85, 105, 255), width=2)
            if is_walk:
                phi = float(phases[idx])
                fx = max(bx0 + 4, int(bx0 + phi * (bx1 - bx0)))
                draw.rounded_rectangle((bx0, by0, fx, by1), radius=4, fill=col_l)
                draw.text((542, height - 29), f"{phi * 100.0:4.0f}%", fill=(15, 23, 42, 255), font=font_small)
            else:
                draw.text((542, height - 29), "  -- ", fill=(100, 116, 139, 255), font=font_small)

            av_frame = av.VideoFrame.from_image(frame_img)
            av_frame.pts = idx
            for packet in stream.encode(av_frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()

    return video_path


def _render_gait_videos(
    out_dir: Path,
    rows: list[dict[str, Any]],
) -> dict[str, Path]:
    """Render synchronized dual-camera side-view gait videos with disjoint occlusion."""
    cam_left = _render_single_camera_video(
        out_dir / "gait_cam_left.mp4",
        cam_label="Cam 1 (Left Side)",
        cam_sign=1.0,
        occlude_s=(0.54, 0.78),
        obstacle_title="EQUIPMENT CART",
        obstacle_subtitle="Cam 1 Occluded",
        obstacle_accent=(71, 85, 105, 255),
        rows=rows,
    )
    cam_right = _render_single_camera_video(
        out_dir / "gait_cam_right.mp4",
        cam_label="Cam 2 (Right Side)",
        cam_sign=-1.0,
        occlude_s=(0.20, 0.44),
        obstacle_title="PRIVACY SCREEN",
        obstacle_subtitle="Cam 2 Occluded",
        obstacle_accent=(100, 116, 139, 255),
        rows=rows,
    )
    return {"cam_left": cam_left, "cam_right": cam_right}


def _write_configs(configs_dir: Path, data_dir: Path) -> dict[str, Path]:
    """Write validated V0.4 GUI/CLI JSON configs pointing at the generated demo files."""
    configs_dir.mkdir(parents=True, exist_ok=True)
    rel_data = Path("..") / data_dir.name if configs_dir.parent == data_dir.parent else data_dir.resolve()

    undirected_pairs = [
        ["0_1", "1_2"],
        ["0_1", "2_3"],
        ["1_2", "2_3"],
        ["8_9", "9_10"],
        ["8_9", "10_11"],
        ["9_10", "10_11"],
    ]
    directed_pairs = list(undirected_pairs)
    notches = [50.0, 100.0]

    common_tfr = {
        "low_freq_hz": 4.0,
        "high_freq_hz": 75.0,
        "freq_step_hz": 0.5,
        "time_resolution_s": 0.3,
        "hop_s": 0.025,
        "method": "morlet",
        "min_cycles": 3.0,
        "max_cycles": None,
        "mt_time_bandwidth_product": 4.0,
        "mt_min_cycles": 3.0,
        "mt_max_cycles": None,
        "notches": notches,
        "notch_radii": 2.0,
    }

    bands_5 = [
        {"name": "theta", "start": 4.0, "end": 8.0},
        {"name": "alpha", "start": 8.0, "end": 13.0},
        {"name": "beta_low", "start": 13.0, "end": 20.0},
        {"name": "beta_high", "start": 20.0, "end": 35.0},
        {"name": "gamma", "start": 35.0, "end": 75.0},
    ]
    bands_burst_6 = [
        {"name": "delta", "start": 1.0, "end": 4.0},
        *bands_5,
    ]

    # Exact PD gait cycle-l phases (including split strike_L union [0-5] & [95-100])
    pd_gait_phases = [
        {"name": "strike_L", "start": 0.0, "end": 5.0},
        {"name": "off_R", "start": 13.0, "end": 23.0},
        {"name": "strike_R", "start": 45.0, "end": 55.0},
        {"name": "off_L", "start": 63.0, "end": 73.0},
        {"name": "strike_L", "start": 95.0, "end": 100.0},
    ]

    # Exact PD turn phases (pre / onset / offset / post)
    pd_turn_phases = [
        {"name": "pre", "start": 0.0, "end": 25.0},
        {"name": "onset", "start": 25.0, "end": 50.0},
        {"name": "offset", "start": 50.0, "end": 75.0},
        {"name": "post", "start": 75.0, "end": 100.0},
    ]

    pd_all_phase = [
        {"name": "all", "start": 0.0, "end": 100.0},
    ]

    preprocess_cfg = {
        "schema": "lfptensorpipe.preprocess-config",
        "version": 1,
        "preprocess": {
            "signal_repair": {
                "action": "apply",
                "settings": {
                    "gaps": {
                        "enabled": True,
                        "method": "linear",
                        "per_channel": True,
                        "max_samples": 10,
                        "context_samples": 2,
                    },
                    "peaks": {
                        "enabled": True,
                        "detection_method": "local_discontinuity",
                        "background_window_s": 1.0,
                        "guard_interval_ms": 10.0,
                        "prediction_threshold": 8.0,
                        "slope_threshold": 8.0,
                        "method": "linear",
                        "max_samples": 1,
                        "context_samples": 2,
                    },
                },
            },
            "filter": {
                "action": "apply",
                "low_freq": 1.0,
                "high_freq": 200.0,
                "notches": notches,
                "advance": {
                    "notch_widths": 2.0,
                    "epoch_duration": 1.0,
                    "p2p_thresh": [1e-7, 2e-3],
                    "autoreject_correct_factor": 1.5,
                    "mark_filter_edges": False,
                    "notch_model": {
                        "enabled": True,
                        "method": "cleanline",
                        "params_by_method": {
                            "cleanline": {
                                "window_length_s": 4.0,
                                "window_overlap_percent": 50.0,
                                "frequency_search_enabled": True,
                                "search_radius_hz": 0.5,
                                "significance_threshold": 0.01,
                                "per_channel_thresholds_enabled": False,
                                "significance_thresholds_by_channel": {},
                                "multitaper_bandwidth_hz": 2.0,
                                "limit_over_subtraction": True,
                                "background_radius_hz": 10.0,
                                "background_bandwidth_hz": 1.0,
                            }
                        },
                    },
                },
                "review": "detected",
            },
            "ecg_artifact_removal": {
                "action": "apply",
                "method": "svd",
                "picks": list(BIPOLAR_CHANNELS),
                "mark_filter_edges": False,
            },
            "annotations": {
                "action": "apply",
                "csv": str(rel_data / "annotations.csv"),
                "mark_filter_edges": False,
            },
        },
    }

    localize_user_labels_cfg = {
        "schema": "lfptensorpipe.localize-config",
        "version": 1,
        "localize": {
            "source": "user_labels",
            "labels_csv": str(rel_data / "user_labels.csv"),
        },
    }

    tensor_cfg = {
        "schema": "lfptensorpipe.tensor-config",
        "version": 4,
        "tensor": {
            "selected_metrics": [
                "raw_power",
                "periodic_aperiodic",
                "coherence",
                "imcoh_abs",
                "plv",
                "ciplv",
                "pli",
                "wpli",
                "trgc",
                "psi",
                "burst",
            ],
            "active_metric": "raw_power",
            "mask_edge_effects": True,
            "cpu_percent": 1.0,
            "metric_params": {
                "raw_power": {**common_tfr, "selected_channels": list(BIPOLAR_CHANNELS)},
                "periodic_aperiodic": {
                    **common_tfr,
                    "freq_range_hz": [1.0, 80.0],
                    "freq_smooth_enabled": True,
                    "freq_smooth_sigma": 1.5,
                    "time_smooth_enabled": True,
                    "time_smooth_kernel_size": 13,
                    "aperiodic_mode": "fixed",
                    "peak_width_limits_hz": [2.0, 12.0],
                    "max_n_peaks": 8.0,
                    "min_peak_height": 0.15,
                    "peak_threshold": 2.0,
                    "fit_qc_threshold": 0.6,
                    "selected_channels": list(BIPOLAR_CHANNELS),
                },
                "coherence": {**common_tfr, "selected_pairs": undirected_pairs},
                "imcoh_abs": {**common_tfr, "selected_pairs": undirected_pairs},
                "plv": {**common_tfr, "selected_pairs": undirected_pairs},
                "ciplv": {**common_tfr, "selected_pairs": undirected_pairs},
                "pli": {**common_tfr, "selected_pairs": undirected_pairs},
                "wpli": {**common_tfr, "selected_pairs": undirected_pairs},
                "trgc": {
                    **common_tfr,
                    "gc_lag_ms": 100.0,
                    "group_by_samples": False,
                    "round_ms": 50.0,
                    "selected_pairs": directed_pairs,
                },
                "psi": {
                    "freq_step_hz": 2.0,
                    "bands": bands_5,
                    "time_resolution_s": 0.3,
                    "hop_s": 0.025,
                    "method": "morlet",
                    "min_cycles": 3.0,
                    "max_cycles": None,
                    "mt_time_bandwidth_product": 4.0,
                    "mt_min_cycles": 3.0,
                    "mt_max_cycles": None,
                    "notches": notches,
                    "notch_radii": 2.0,
                    "selected_pairs": directed_pairs,
                },
                "burst": {
                    "bands": bands_burst_6,
                    "percentile": 75.0,
                    "baseline_keep": ["stand"],
                    "min_cycles": 2.0,
                    "max_cycles": None,
                    "boundary_isolated_filter": True,
                    "method": "morlet",
                    "hilbert_filter_method": "iir",
                    "freq_step_hz": 2.0,
                    "morlet_n_cycles": 7.0,
                    "mt_n_cycles": 7.0,
                    "mt_time_bandwidth_product": 4.0,
                    "hilbert_edge_tolerance_pct": 10.0,
                    "thresholds": None,
                    "notches": notches,
                    "notch_radii": 2.0,
                    "selected_channels": list(BIPOLAR_CHANNELS),
                },
            },
        },
    }

    alignment_cycle_l_cfg = {
        "schema": "lfptensorpipe.alignment-config",
        "version": 1,
        "alignment": {
            "method": "linear_warper",
            "method_params": {
                "anchors_percent": {
                    "0.0": "strike_L",
                    "18.0": "off_R",
                    "50.0": "strike_R",
                    "68.0": "off_L",
                    "100.0": "strike_L",
                },
                "epoch_duration_range": [0.6, 2.0],
                "linear_warp": True,
                "percent_tolerance": 10.0,
                "drop_bad": True,
                "drop_fields": ["bad", "edge"],
                "sample_rate": 5.0,
            },
        },
    }

    alignment_turn_cfg = {
        "schema": "lfptensorpipe.alignment-config",
        "version": 1,
        "alignment": {
            "method": "pad_warper",
            "method_params": {
                "annotations": ["turn_L"],
                "pad_left": 0.5,
                "anno_left": 0.5,
                "anno_right": 0.5,
                "pad_right": 0.5,
                "duration_range": [1.0, 10.0],
                "drop_bad": True,
                "drop_fields": ["bad", "edge"],
                "sample_rate": 50.0,
            },
        },
    }

    alignment_turn_stack_cfg = {
        "schema": "lfptensorpipe.alignment-config",
        "version": 1,
        "alignment": {
            "method": "stack_warper",
            "method_params": {
                "annotations": ["turn_L"],
                "duration_range": [1.0, 1000000.0],
                "drop_bad": True,
                "drop_fields": ["bad", "edge"],
                "sample_rate": 5.0,
            },
        },
    }

    alignment_walk_cfg = {
        "schema": "lfptensorpipe.alignment-config",
        "version": 1,
        "alignment": {
            "method": "concat_warper",
            "method_params": {
                "annotations": ["walk"],
                "drop_bad": False,
                "drop_fields": ["bad", "edge"],
                "sample_rate": 50.0,
            },
        },
    }

    alignment_stand_cfg = {
        "schema": "lfptensorpipe.alignment-config",
        "version": 1,
        "alignment": {
            "method": "concat_warper",
            "method_params": {
                "annotations": ["stand"],
                "drop_bad": False,
                "drop_fields": ["bad", "edge"],
                "sample_rate": 50.0,
            },
        },
    }

    auto_band_metrics = {"aperiodic", "burst", "psi"}
    all_feature_metrics = (
        "raw_power",
        "periodic",
        "aperiodic",
        "coherence",
        "imcoh_abs",
        "plv",
        "ciplv",
        "pli",
        "wpli",
        "trgc",
        "psi",
        "burst",
    )

    def _features_payload(phases: list[dict[str, Any]], active: str = "raw_power") -> dict[str, Any]:
        return {
            "schema": "lfptensorpipe.features-config",
            "version": 1,
            "features": {
                "active_metric": active,
                "axes_by_metric": {
                    m: {
                        "bands": [] if m in auto_band_metrics else bands_5,
                        "times": phases,
                    }
                    for m in all_feature_metrics
                },
            },
        }

    features_cycle_l_cfg = _features_payload(pd_gait_phases, active="pli")
    features_turn_cfg = _features_payload(pd_turn_phases, active="trgc")
    features_turn_stack_cfg = _features_payload(pd_all_phase, active="periodic")
    features_walk_cfg = _features_payload(pd_all_phase, active="ciplv")
    features_stand_cfg = _features_payload(pd_all_phase, active="raw_power")

    tensor_ecg_sensitivity_cfg = {
        "schema": "lfptensorpipe.tensor-config",
        "version": 4,
        "tensor": {
            "selected_metrics": ["raw_power", "burst"],
            "active_metric": "raw_power",
            "mask_edge_effects": True,
            "cpu_percent": 1.0,
            "metric_params": {
                k: tensor_cfg["tensor"]["metric_params"][k]
                for k in ("raw_power", "burst")
            },
        },
    }

    variant_plan_ecg_cfg = {
        "base": {
            "preprocess": "preprocess.json",
            "tensor": "tensor_ecg_sensitivity.json",
            "alignment": "alignment_turn.json",
            "features": "features_turn.json",
        },
        "variants": [
            {"name": "baseline", "repeats": 2},
            {
                "name": "skip_ecg",
                "overrides": {
                    "preprocess": {
                        "ecg_artifact_removal": {"action": "skip"},
                    }
                },
            },
        ],
    }

    written: dict[str, Path] = {}
    payloads = {
        "preprocess.json": preprocess_cfg,
        "localize_user_labels.json": localize_user_labels_cfg,
        "tensor.json": tensor_cfg,
        "tensor_ecg_sensitivity.json": tensor_ecg_sensitivity_cfg,
        "alignment_cycle_l.json": alignment_cycle_l_cfg,
        "alignment_turn.json": alignment_turn_cfg,
        "alignment_turn_stack.json": alignment_turn_stack_cfg,
        "alignment_walk.json": alignment_walk_cfg,
        "alignment_stand.json": alignment_stand_cfg,
        "features_cycle_l.json": features_cycle_l_cfg,
        "features_turn.json": features_turn_cfg,
        "features_turn_stack.json": features_turn_stack_cfg,
        "features_walk.json": features_walk_cfg,
        "features_stand.json": features_stand_cfg,
        "variant_plan_ecg.json": variant_plan_ecg_cfg,
    }
    for name, payload in payloads.items():
        path = configs_dir / name
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written[name] = path
    return written


def generate_demo_bundle(out_root: Path, *, seed: int = SEED) -> dict[str, Any]:
    """Generate the complete synthetic U-turn Walk demo dataset, video, and configs."""
    data_dir = out_root / "sub-001-gait"
    configs_dir = out_root / "configs"
    data_dir.mkdir(parents=True, exist_ok=True)
    configs_dir.mkdir(parents=True, exist_ok=True)

    annotation_rows = _build_gait_schedule(seed)
    n_samples = int(math.ceil((EXTERNAL_DURATION_S + TRUE_LAG_S + POST_MARGIN_S) * TRUE_SFREQ_HZ))
    sample_idx = np.arange(n_samples, dtype=float)
    t_ext = sample_idx / TRUE_SFREQ_HZ - TRUE_LAG_S

    bipolar, gt_info = _synthesize_bipolar_signals(t_ext, annotation_rows, seed)
    raw, gap_manifest = _embed_monopolar_and_raw(t_ext, bipolar, gt_info["gap_specs"], seed)

    fif_path = data_dir / "sub-001_gait_raw.fif"
    raw.save(str(fif_path), overwrite=True, verbose="ERROR")

    wav_path, csv_path, ext_sync_times = _write_sync_files(data_dir)
    annot_path = _write_annotations_csv(data_dir, annotation_rows)
    labels_path = _write_user_labels_csv(data_dir)
    videos = _render_gait_videos(data_dir, annotation_rows)
    config_paths = _write_configs(configs_dir, data_dir)

    sched = gt_info["parsed_schedule"]
    manifest = {
        "seed": seed,
        "paradigm": "repetitive_180_walk_and_turn",
        "paradigm_display_name": "Repetitive 180° Walk-and-Turn Paradigm",
        "external_duration_s": EXTERNAL_DURATION_S,
        "nominal_sfreq_hz": NOMINAL_SFREQ_HZ,
        "true_sfreq_hz": TRUE_SFREQ_HZ,
        "drift_ppm": DRIFT_PPM,
        "true_lag_s": TRUE_LAG_S,
        "monopolar_channels": list(MONOPOLAR_CHANNELS),
        "bipolar_channels": list(BIPOLAR_CHANNELS),
        "sync": {
            "true_marker_times_ext_s": list(SYNC_TRUE_TIMES_S),
            "external_marker_times_s": ext_sync_times,
            "outlier_index": SYNC_OUTLIER_INDEX,
            "outlier_shift_s": SYNC_OUTLIER_SHIFT_S,
            "audio_sfreq_hz": AUDIO_SFREQ_HZ,
        },
        "schedule": {
            "stand_spans_s": [list(s) for s in sched["stand_spans"]],
            "walk_bouts_s": [list(b) for b in sched["walk_bouts"]],
            "turn_spans_s": [[lbl, t0, t1] for lbl, t0, t1 in sched["turn_spans"]],
            "bad_motion_spans_s": [list(b) for b in sched["bad_spans"]],
            "gait_cycle_count": sched["gait_cycle_count"],
            "stride_duration_s": sched["stride_duration_s"],
            "anchor_percent_stats": sched["anchor_percent_stats"],
        },
        "signal_repair": {
            "gaps": gap_manifest,
            "spikes": gt_info["spikes"],
        },
        "connectivity": list(CONNECTIVITY_PAIRS),
        "ecg": {
            "beat_count": gt_info["ecg_beat_count"],
            "mean_hr_bpm": gt_info["ecg_mean_hr_bpm"],
            "amplitudes_uv": gt_info["ecg_amplitudes_uv"],
        },
        "burst": {
            "event_count": len(gt_info["burst_events"]),
            "events": gt_info["burst_events"],
        },
        "clean_rms_uv": gt_info["clean_rms_uv"],
        "videos": {
            "cam_left": {
                "path": videos["cam_left"].name,
                "fps": VIDEO_FPS,
                "frames": int(round(EXTERNAL_DURATION_S * VIDEO_FPS)),
                "resolution": "960x540",
                "occluded_corridor_s_range": [0.54, 0.78],
                "size_bytes": videos["cam_left"].stat().st_size,
            },
            "cam_right": {
                "path": videos["cam_right"].name,
                "fps": VIDEO_FPS,
                "frames": int(round(EXTERNAL_DURATION_S * VIDEO_FPS)),
                "resolution": "960x540",
                "occluded_corridor_s_range": [0.20, 0.44],
                "size_bytes": videos["cam_right"].stat().st_size,
            },
        },
        "files": {
            "fif": fif_path.name,
            "fif_bytes": fif_path.stat().st_size,
            "sync_audio": wav_path.name,
            "sync_audio_bytes": wav_path.stat().st_size,
            "sync_csv": csv_path.name,
            "annotations_csv": annot_path.name,
            "user_labels_csv": labels_path.name,
            "videos_mp4": [videos["cam_left"].name, videos["cam_right"].name],
            "configs": sorted(config_paths.keys()),
        },
    }
    manifest_path = data_dir / "ground_truth_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic gait ground-truth demo bundle.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("tests/demo_synth/output"),
        help="Output directory receiving sub-001-gait/ and configs/.",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Deterministic RNG seed.")
    parser.add_argument(
        "--videos-only",
        action="store_true",
        help="Re-render only the dual-camera videos from existing annotations.csv and update manifest.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.videos_only:
        data_dir = args.out_dir / "sub-001-gait"
        annot_path = data_dir / "annotations.csv"
        with annot_path.open("r", encoding="utf-8", newline="") as handle:
            rows = [
                {
                    "description": r["description"],
                    "onset": float(r["onset"]),
                    "duration": float(r["duration"]),
                }
                for r in csv.DictReader(handle)
            ]
        videos = _render_gait_videos(data_dir, rows)
        manifest_path = data_dir / "ground_truth_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest.pop("video", None)
            manifest["videos"] = {
                "cam_left": {
                    "path": videos["cam_left"].name,
                    "fps": VIDEO_FPS,
                    "frames": int(round(EXTERNAL_DURATION_S * VIDEO_FPS)),
                    "resolution": "960x540",
                    "occluded_corridor_s_range": [0.54, 0.78],
                    "size_bytes": videos["cam_left"].stat().st_size,
                },
                "cam_right": {
                    "path": videos["cam_right"].name,
                    "fps": VIDEO_FPS,
                    "frames": int(round(EXTERNAL_DURATION_S * VIDEO_FPS)),
                    "resolution": "960x540",
                    "occluded_corridor_s_range": [0.20, 0.44],
                    "size_bytes": videos["cam_right"].stat().st_size,
                },
            }
            manifest["files"].pop("video_mp4", None)
            manifest["files"]["videos_mp4"] = [videos["cam_left"].name, videos["cam_right"].name]
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(
            f"Rendered dual-camera videos at: {data_dir.resolve()}\n"
            f"  Cam 1: {videos['cam_left'].name} ({videos['cam_left'].stat().st_size / 1e6:.2f} MB) | "
            f"Cam 2: {videos['cam_right'].name} ({videos['cam_right'].stat().st_size / 1e6:.2f} MB)"
        )
        return 0

    manifest = generate_demo_bundle(args.out_dir, seed=args.seed)
    files = manifest["files"]
    vids = manifest["videos"]
    print(f"Generated synthetic gait demo at: {args.out_dir.resolve()}")
    print(
        f"  FIF: {files['fif']} ({files['fif_bytes'] / 1e6:.2f} MB) | "
        f"Audio: {files['sync_audio']} ({files['sync_audio_bytes'] / 1e6:.2f} MB) | "
        f"Cam1: {vids['cam_left']['path']} ({vids['cam_left']['size_bytes'] / 1e6:.2f} MB) | "
        f"Cam2: {vids['cam_right']['path']} ({vids['cam_right']['size_bytes'] / 1e6:.2f} MB)"
    )
    print(
        f"  Gait cycles: {manifest['schedule']['gait_cycle_count']} | "
        f"ECG beats: {manifest['ecg']['beat_count']} ({manifest['ecg']['mean_hr_bpm']} bpm) | "
        f"Configs: {len(files['configs'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
