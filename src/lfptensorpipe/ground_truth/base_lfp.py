"""Analytic one-sided LFP spectrum and Timmer–König Gaussian synthesis in volts."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import numpy as np
from scipy.integrate import quad


@dataclass(frozen=True)
class BaseLfpSpec:
    sfreq: float = 500.0
    channels: int = 8
    rms_uv: float = 20.0
    exponent: float = 1.5
    peaks: tuple = ((16.0, 2.0, 0.8), (25.0, 2.5, 0.6))
    calibration_hz: tuple = (1.0, 100.0)
    minimum_hz: float = 0.5

    def _aperiodic_shape(self, frequency):
        return frequency ** (-self.exponent)

    def _shape(self, frequency):
        f = np.maximum(frequency, self.minimum_hz)
        peaks = sum(
            height * np.exp(-0.5 * ((f - center) / width) ** 2)
            for center, width, height in self.peaks
        )
        return self._aperiodic_shape(f) * 10.0**peaks

    @cached_property
    def scale(self):
        integral = quad(self._shape, *self.calibration_hz, points=[p[0] for p in self.peaks])[0]
        return (self.rms_uv * 1e-6) ** 2 / integral

    def psd(self, frequency):
        f = np.asarray(frequency)
        return np.where(
            (f >= self.minimum_hz) & (f <= self.sfreq / 2), self.scale * self._shape(f), 0.0
        )

    def local_power(self, frequency, bandwidth=1.0):
        half = bandwidth / 2
        return self.scale * quad(self._shape, frequency - half, frequency + half)[0]


def synthesize_psd(psd, sfreq, n_samples, n_channels, rng):
    """Draw real stationary channels with the specified one-sided density in V²/Hz."""
    factors = np.sqrt(np.asarray(psd) * sfreq * n_samples / 4)
    shape = (n_channels, len(factors))
    coeff = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * factors
    coeff[:, 0] = 0
    if n_samples % 2 == 0:
        coeff[:, -1] = rng.normal(size=n_channels) * factors[-1] * 2
    return np.fft.irfft(coeff, n=n_samples, axis=-1)


def generate_base_lfp(spec, duration_s, rng):
    n = round(spec.sfreq * duration_s)
    freq = np.fft.rfftfreq(n, 1 / spec.sfreq)
    return synthesize_psd(spec.psd(freq), spec.sfreq, n, spec.channels, rng)
