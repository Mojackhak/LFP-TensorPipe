"""Dual-beta waveform and analytic coherency fixtures for connectivity."""

from __future__ import annotations

import numpy as np

from .base_lfp import BaseLfpSpec, synthesize_psd
from .common import derive_rng
from .spectral import band_rms


def component_spectra(spec: BaseLfpSpec, frequencies_hz: np.ndarray) -> np.ndarray:
    """Decompose the S1 PSD into its background and independent peak spectra."""
    frequencies = np.abs(np.asarray(frequencies_hz, dtype=float))
    gaussians = np.asarray([
        height * np.exp(-0.5 * ((frequencies - center) / width) ** 2)
        for center, width, height in spec.peaks
    ])
    combined = gaussians.sum(axis=0)
    fraction = np.divide(
        gaussians, combined, out=np.zeros_like(gaussians), where=combined > 0
    )
    total = spec.psd(frequencies)
    background = total * np.exp(-np.log(10.0) * combined)
    excess = total * -np.expm1(-np.log(10.0) * combined)
    return np.concatenate([background[None, :], fraction * excess])


def coupling_schedule(
    times_s: np.ndarray, transition_s: np.ndarray, plateau_coupling: np.ndarray
) -> np.ndarray:
    """Interpolate each beta coupling using the Spectral S1 power weights."""
    progress = np.clip(
        (times_s - transition_s[0]) / np.diff(transition_s)[0], 0.0, 1.0
    )
    angle = np.pi * (1.0 - np.cos(np.pi * progress)) / 4.0
    weights = np.stack([np.cos(angle) ** 2, np.sin(angle) ** 2])
    return plateau_coupling.T @ weights


def coherency_truth(
    frequencies_hz: np.ndarray, spectra: np.ndarray, coupling: np.ndarray, delay_s: float
) -> np.ndarray:
    """Return nominal coherency for the convention X_A times conjugate(X_B)."""
    shared = spectra[1:].T @ coupling
    total = spectra.sum(axis=0)[:, None]
    magnitude = np.divide(shared, total, out=np.zeros_like(shared), where=total > 0)
    return magnitude * np.exp(2j * np.pi * frequencies_hz[:, None] * delay_s)


def paired_waveforms(
    spec: BaseLfpSpec, *, seed_root: int, seed: int, delay_samples: int,
    coupling: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate matched coupled and independent A/B records and their voltage gains."""
    samples = coupling.shape[1]
    source_samples = samples + delay_samples
    frequencies = np.fft.rfftfreq(source_samples, 1.0 / spec.sfreq)
    spectra = component_spectra(spec, frequencies)
    components = np.stack([
        synthesize_psd(
            spectrum,
            spec.sfreq,
            source_samples,
            2,
            derive_rng(seed_root, "connectivity", seed, component),
        )
        for component, spectrum in enumerate(spectra)
    ])
    current = components[..., delay_samples:]
    result = np.stack([current.sum(axis=0), current.sum(axis=0)])
    delayed_a = components[1:, 0, :samples]
    independent_b = current[1:, 1]
    beta_b = coupling * delayed_a + np.sqrt(1.0 - coupling**2) * independent_b
    result[0, 1] = current[0, 1] + beta_b.sum(axis=0)
    gains = spec.rms_uv * 1e-6 / band_rms(result, spec.sfreq, spec.calibration_hz)
    result *= gains[..., None]
    return result, gains
