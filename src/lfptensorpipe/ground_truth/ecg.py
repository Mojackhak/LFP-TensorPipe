"""ECG and calibrated stationary LFP ground truth for the B3 study."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from .common import derive_rng


def generate_b3_base_lfp(seed, replicate, channels, sfreq, n_samples):
    freq = np.fft.rfftfreq(n_samples, 1 / sfreq)
    active = freq >= 0.5
    band = (freq >= 1) & (freq <= 100)
    f = freq[active]
    log_psd = -1.5 * np.log10(f)
    log_psd += 0.8 * np.exp(-0.5 * ((f - 16) / 2) ** 2)
    log_psd += 0.6 * np.exp(-0.5 * ((f - 25) / 2.5) ** 2)
    amplitude = np.sqrt(10**log_psd)
    signals = []
    for channel in channels:
        rng = derive_rng(seed, "gt1", "base_lfp", replicate, channel)
        real = rng.standard_normal(len(f))
        imag = rng.standard_normal(len(f))
        draws = (real + 1j * imag) / np.sqrt(2)
        if n_samples % 2 == 0:
            draws[-1] = real[-1]
        coeff = np.zeros(freq.shape, complex)
        coeff[active] = draws * amplitude
        band_rms = np.sqrt(2 * np.sum(np.abs(coeff[band]) ** 2)) / n_samples
        signals.append(np.fft.irfft(coeff, n=n_samples) * (20e-6 / band_rms))
    return np.stack(signals)


@dataclass(frozen=True)
class McSharryPqrstParams:
    centers: tuple = (-0.160, -0.025, 0.0, 0.025, 0.270)
    widths: tuple = (0.025, 0.008, 0.010, 0.009, 0.045)


def generate_heartbeat_train(seed, replicate, sfreq, duration):
    rng = derive_rng(seed, "gt1", "ecg_rr", replicate)
    peaks = [1.0 + rng.uniform(0.0, 1.0 / sfreq)]
    mean = 60000.0 / 72
    previous = None
    while True:
        center = mean if previous is None else mean + 0.60 * (previous - mean)
        interval = center + (30.0 if previous is None else 24.0) * rng.standard_normal()
        if interval <= 400:
            continue
        next_peak = peaks[-1] + interval / 1000
        if next_peak > duration - 1:
            return np.asarray(peaks)
        peaks.append(next_peak)
        previous = interval


def e2_modulation(seed, replicate, times):
    phase = derive_rng(seed, "gt1", "ecg_resp", replicate).uniform(0, 2 * np.pi)
    gains = 1 + 0.30 * np.sin(2 * np.pi * 0.25 * times + phase)

    def smooth(stream):
        draws = derive_rng(seed, "gt1", stream, replicate).uniform(
            -1, 1, times.size + 1
        )
        return (draws[:-1] + draws[1:]) / 2

    return np.stack([gains, 1 + 0.25 * smooth("ecg_s"), 1 + 0.15 * smooth("ecg_w")])


def synthesize_pqrst_beat(delta, centers, widths, weights):
    return (
        weights
        * np.exp(-0.5 * ((np.asarray(delta)[..., None] - centers) / widths) ** 2)
    ).sum(axis=-1)


def _beat_shape(full, depth, width):
    params = McSharryPqrstParams()
    centers = np.array(params.centers)
    widths = np.array(params.widths)
    centers[1:4] *= width
    widths[1:4] *= width
    weights = np.array(
        [0.10 if full else 0.02, -0.20, 1, -0.35 * depth, 0.25 if full else 0.03]
    )

    def curve(t):
        return synthesize_pqrst_beat(t, centers, widths, weights)

    options = {"xatol": 1e-14}
    r = minimize_scalar(
        lambda t: -curve(t),
        bounds=(-0.016 * width, 0.015 * width),
        method="bounded",
        options=options,
    )
    s = minimize_scalar(
        curve, bounds=(0.015 * width, 0.052 * width), method="bounded", options=options
    )
    return centers, widths, weights, -r.fun - s.fun


def unit_ecg_train(times, sfreq, n_samples, *, full=False, modulation=None):
    grid = np.arange(n_samples) / sfreq
    wave = np.zeros(n_samples)
    fixed = _beat_shape(full, 1.0, 1.0)
    for i, t in enumerate(times):
        if modulation is None:
            shape, gain = fixed, 1.0
        else:
            gain, depth, width = modulation[:, i]
            shape = _beat_shape(full, depth, width)
        centers, widths, weights, excursion = shape
        # Contributions beyond 40 SD underflow to zero in float64.
        start = max(0, int(np.ceil((t + (centers - 40 * widths).min()) * sfreq)))
        stop = min(
            n_samples, int(np.floor((t + (centers + 40 * widths).max()) * sfreq)) + 1
        )
        wave[start:stop] += synthesize_pqrst_beat(
            grid[start:stop] - t, centers, widths, weights
        ) * (gain / excursion)
    return wave


@dataclass(frozen=True)
class EcgGroundTruthCase:
    scenario: str
    amplitude: int
    polarity: int
    scope: str = "none"
    member: int = 0

    @property
    def name(self):
        sign = {-1: "neg", 0: "zero", 1: "pos"}[self.polarity]
        stem = f"{self.scenario.lower()}_{self.amplitude}_{sign}"
        if self.member:
            return f"{stem}_{self.scope}_{'plus' if self.member > 0 else 'minus'}"
        return stem


def conditions(scenario, amplitudes):
    for amplitude in amplitudes:
        if scenario == "E4":
            for scope in ("global", "ch01"):
                for step_sign in (1, -1):
                    yield EcgGroundTruthCase(scenario, amplitude, -1, scope, step_sign)
        elif amplitude == 0:
            yield EcgGroundTruthCase(scenario, amplitude, 0)
        else:
            for sign in (-1, 1) if scenario == "E1" else (-1,):
                yield EcgGroundTruthCase(scenario, amplitude, sign)


def generate_ecg_case(case, base, unit, times, sfreq):
    ecg = (case.polarity * case.amplitude * 1e-6) * unit
    data = base + ecg
    bad = np.zeros(base.shape, dtype=bool)
    if case.scenario == "E4":
        selected = slice(None) if case.scope == "global" else slice(0, 1)
        bad[selected, round(29 * sfreq) : round(31 * sfreq)] = True
        data[bad] += case.member * 1.5e-3
    return data, ecg, times if case.amplitude else times[:0], bad
