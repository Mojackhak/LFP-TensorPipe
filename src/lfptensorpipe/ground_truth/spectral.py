"""Ground truth for stationary spectral states and their linear-power transition."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .base_lfp import BaseLfpSpec, generate_base_lfp
from .common import derive_rng


MODES = ("fixed", "knee", "fixed_floor")
KNEE_HZ = 8.0
FLOOR_CROSSOVER_HZ = 80.0
STATE_A_PEAKS = ((16.0, 2.0, 0.8), (25.0, 2.5, 0.6))
STATE_B_PEAKS = ((19.0, 2.0, 0.8), (30.0, 2.5, 0.6))
STATE_EXPONENTS = (1.5, 2.0)


@dataclass(frozen=True)
class _SpectralState(BaseLfpSpec):
    mode: str = "fixed"

    def _aperiodic_shape(self, frequency):
        if self.mode == "knee":
            return 1 / (KNEE_HZ**self.exponent + frequency**self.exponent)
        power_law = super()._aperiodic_shape(frequency)
        if self.mode == "fixed_floor":
            return power_law + FLOOR_CROSSOVER_HZ ** (-self.exponent)
        return power_law


def band_rms(voltages, sample_rate_hz, band_hz):
    """Measure RMS after retaining the inclusive Fourier bins of the band."""
    samples = voltages.shape[-1]
    frequencies = np.fft.rfftfreq(samples, 1 / sample_rate_hz)
    band = (frequencies >= band_hz[0]) & (frequencies <= band_hz[1])
    in_band = np.fft.irfft(np.fft.rfft(voltages, axis=-1) * band, n=samples, axis=-1)
    return np.sqrt(np.mean(in_band**2, axis=-1))


def periodic_transition(
    mode,
    *,
    seed_root,
    seed_count,
    duration_s,
    ramp_s,
    target_rms_uv,
    frequencies_hz,
    time_indices,
):
    """Return calibrated records, nominal mixed spectra, and per-record gains."""
    state_a = _SpectralState(
        mode=mode, channels=1, rms_uv=target_rms_uv,
        exponent=STATE_EXPONENTS[0], peaks=STATE_A_PEAKS,
    )
    state_b = replace(state_a, exponent=STATE_EXPONENTS[1], peaks=STATE_B_PEAKS)
    sfreq = state_a.sfreq
    times = np.arange(round(duration_s * sfreq)) / sfreq
    ramp = np.clip((times - ramp_s[0]) / (ramp_s[1] - ramp_s[0]), 0, 1)
    angle = np.pi * (1 - np.cos(np.pi * ramp)) / 4
    weights = np.stack((np.cos(angle), np.sin(angle)))
    voltages = np.empty((seed_count, times.size))
    for index in range(seed_count):
        # Common draws pair the model conditions. The two states are independent.
        signal_a = generate_base_lfp(
            state_a, duration_s, derive_rng(seed_root, "spectral_s1", index, "A")
        )[0]
        signal_b = generate_base_lfp(
            state_b, duration_s, derive_rng(seed_root, "spectral_s1", index, "B")
        )[0]
        voltages[index] = weights[0] * signal_a + weights[1] * signal_b

    gains = target_rms_uv * 1e-6 / band_rms(voltages, sfreq, state_a.calibration_hz)
    voltages *= gains[:, None]
    power_weights = weights[:, time_indices] ** 2
    state_full = np.stack([state.psd(frequencies_hz) for state in (state_a, state_b)])
    state_aperiodic = np.stack([
        state.scale * state._aperiodic_shape(frequencies_hz)
        for state in (state_a, state_b)
    ])
    return voltages, state_full.T @ power_weights, state_aperiodic.T @ power_weights, gains
