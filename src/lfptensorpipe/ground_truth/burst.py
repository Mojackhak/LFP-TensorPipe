"""Dual-carrier synthetic packets and independent low-beta truth for Burst B4."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base_lfp import BaseLfpSpec, generate_base_lfp
from .common import derive_rng
from .spectral import band_rms

SFREQ = 500.0
HALF_SAMPLES = 30_000
CHANNEL = "ch01"
BAND_NAME = "beta_low"
BAND_HZ = (13.0, 20.0)
CARRIER_HZ = 16.0
COMPANION_BAND_HZ = (20.0, 35.0)
COMPANION_CARRIER_HZ = 25.0
DURATION_REFERENCE_HZ = (BAND_HZ[0] + BAND_HZ[1]) / 2.0
HALF_LABELS = ("low_snr", "high_snr")
SNR_DB = (6.0, 14.0)
BACKGROUND_RMS_UV = 8.0
TRUE_SAMPLES_PER_HALF = 6_000
TRUE_EVENTS_PER_HALF = 26
SHORT_EVENTS_PER_HALF = 5
TAPER_FRACTION = 0.20
MINIMUM_GAP_S = 0.4
HALF_MARGIN_S = 3.0
_BASE = BaseLfpSpec(
    sfreq=SFREQ,
    channels=1,
    rms_uv=BACKGROUND_RMS_UV,
    exponent=1.5,
    peaks=(),
    calibration_hz=(1.0, 100.0),
    minimum_hz=0.5,
)


@dataclass(frozen=True)
class BurstRecord:
    voltage_v: np.ndarray
    background_v: np.ndarray
    injected_envelope_v: np.ndarray
    companion_envelope_v: np.ndarray
    gt_burst_mask: np.ndarray
    events: list[dict[str, int | float | str]]


def _positive_lengths(rng: np.random.Generator) -> list[int]:
    """Allocate the exact half-maximum sample budget to feasible durations."""
    lower = int(np.ceil(3 * SFREQ / DURATION_REFERENCE_HZ))
    upper = int(np.floor(12 * SFREQ / DURATION_REFERENCE_HZ))
    remaining = TRUE_SAMPLES_PER_HALF
    lengths = []
    for slots_left in range(TRUE_EVENTS_PER_HALF - 1, -1, -1):
        low = max(lower, remaining - slots_left * upper)
        high = min(upper, remaining - slots_left * lower)
        length = int(rng.integers(low, high + 1))
        lengths.append(length)
        remaining -= length
    return lengths


def _packet_layout(rng: np.random.Generator):
    lower = int(np.ceil(SFREQ / DURATION_REFERENCE_HZ))
    upper = int(np.floor(1.4 * SFREQ / DURATION_REFERENCE_HZ))
    durations = np.asarray(
        [
            *_positive_lengths(rng),
            *rng.integers(lower, upper + 1, SHORT_EVENTS_PER_HALF),
            round(25 * SFREQ / DURATION_REFERENCE_HZ),
        ],
        dtype=int,
    )
    classes = np.asarray(
        ["burst"] * TRUE_EVENTS_PER_HALF
        + ["short_transient"] * SHORT_EVENTS_PER_HALF
        + ["sustained"],
    )
    order = rng.permutation(durations.size)
    durations, classes = durations[order], classes[order]
    # Continuous Tukey half-maximum width is (1 - alpha/2) times its support.
    widths = durations / (1.0 - TAPER_FRACTION / 2.0)
    padding = np.ceil((widths - durations) / 2.0).astype(int)
    support_lengths = durations + 2 * padding
    margin = round(HALF_MARGIN_S * SFREQ)
    gap = round(MINIMUM_GAP_S * SFREQ)
    offsets = np.r_[0, np.cumsum(support_lengths[:-1] + gap)]
    slack = HALF_SAMPLES - 2 * margin - offsets[-1] - support_lengths[-1]
    starts = margin + offsets + np.sort(rng.integers(0, slack + 1, durations.size))
    phases = rng.uniform(0.0, 2.0 * np.pi, durations.size)
    companion_phases = rng.uniform(0.0, 2.0 * np.pi, durations.size)
    return zip(
        starts,
        durations,
        widths,
        padding,
        phases,
        companion_phases,
        classes,
        strict=True,
    )


def generate_burst_record(seed: int) -> BurstRecord:
    """Return the calibrated dual-carrier waveform and its low-beta truth."""
    background = generate_base_lfp(
        _BASE, 2 * HALF_SAMPLES / SFREQ, derive_rng(seed, "background")
    )[0]
    background *= (
        BACKGROUND_RMS_UV * 1e-6 / band_rms(background, SFREQ, _BASE.calibration_hz)
    )
    beta_rms = float(band_rms(background, SFREQ, BAND_HZ))
    companion_rms = float(band_rms(background, SFREQ, COMPANION_BAND_HZ))
    voltage = background.copy()
    envelope = np.zeros_like(background)
    companion_envelope = np.zeros_like(background)
    true_mask = np.zeros(background.size, dtype=bool)
    events = []
    for packet_id, (
        start,
        length,
        width,
        pad,
        phase,
        companion_phase,
        label,
    ) in enumerate(_packet_layout(derive_rng(seed, "packets")), start=1):
        relative = np.arange(-pad, length + pad)
        radius = np.abs(relative + 0.5 - length / 2.0)
        ramp = np.clip(
            (radius - (1.0 - TAPER_FRACTION) * width / 2.0)
            / (TAPER_FRACTION * width / 2.0),
            0.0,
            1.0,
        )
        taper = (1.0 + np.cos(np.pi * ramp)) / 2.0
        carrier = np.cos(2.0 * np.pi * CARRIER_HZ * relative / SFREQ + phase)
        companion = np.cos(
            2.0 * np.pi * COMPANION_CARRIER_HZ * relative / SFREQ + companion_phase
        )
        for half_index, (half, snr) in enumerate(zip(HALF_LABELS, SNR_DB, strict=True)):
            support_start = int(start + half_index * HALF_SAMPLES)
            support_stop = support_start + relative.size
            onset = support_start + int(pad)
            offset = onset + int(length)
            snr_gain = 10.0 ** (snr / 20.0)
            peak = beta_rms * snr_gain
            companion_peak = companion_rms * snr_gain
            support = slice(support_start, support_stop)
            envelope[support] = peak * taper
            companion_envelope[support] = companion_peak * taper
            voltage[support] += envelope[support] * carrier
            voltage[support] += companion_envelope[support] * companion
            if label == "burst":
                true_mask[onset:offset] = True
            events.append(
                {
                    "packet_id": packet_id,
                    "half": half,
                    "channel": CHANNEL,
                    "band": BAND_NAME,
                    "event_class": str(label),
                    "onset_sample": onset,
                    "offset_sample": offset,
                    "onset_s": onset / SFREQ,
                    "offset_s": offset / SFREQ,
                    "duration_s": int(length) / SFREQ,
                    "support_start_sample": support_start,
                    "support_stop_sample": support_stop,
                    "peak_amp_v": peak,
                    "snr_db": snr,
                    "phase_rad": float(phase),
                    "companion_peak_amp_v": companion_peak,
                    "companion_phase_rad": float(companion_phase),
                }
            )
    events.sort(key=lambda event: event["onset_sample"])
    return BurstRecord(
        voltage_v=voltage,
        background_v=background,
        injected_envelope_v=envelope,
        companion_envelope_v=companion_envelope,
        gt_burst_mask=true_mask,
        events=events,
    )
