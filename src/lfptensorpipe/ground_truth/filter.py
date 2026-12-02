"""Synthetic Filter cases. No filtering or estimation code is imported here."""

from __future__ import annotations

from dataclasses import replace
import numpy as np
from scipy.integrate import cumulative_trapezoid, quad
from scipy.ndimage import gaussian_filter1d
from .base_lfp import generate_base_lfp, synthesize_psd
from .common import derive_rng

F1_SIGNAL = {
    "drift_hz": 0.2,
    "drift_peak_uv": 100.0,
    "noise_above_hz": 200.0,
    "noise_rms_uv": 30.0,
    "white_rms_uv": 20.0,
}
F2_SIGNAL = {
    "line_db": 20.0,
    "linear_bound_hz": 0.1,
    "am_depth": 0.5,
    "am_hz": 0.2,
    "block_s": 10.0,
    "ramp_s": 0.05,
    "adjacent_offset_hz": 2.0,
}
F3_SIGNAL = {
    "duration_s": 60.0,
    "bad_start_s": 30.0,
    "bad_duration_s": 0.5,
    "spike_mv": 1.0,
    "spike_s": 0.02,
    "step_mv": 0.5,
}
F4_SIGNAL = {"duration_s": 8.0, "fundamental_peak_uv": 30.0}


def generate_filter_f1_case(spec, duration, seed, replicate, settings=F1_SIGNAL):
    rng = derive_rng(seed, "filter", "f1", replicate)
    s = generate_base_lfp(spec, duration, rng)
    n = s.shape[-1]
    t = np.arange(n) / spec.sfreq
    f = np.fft.rfftfreq(n, 1 / spec.sfreq)
    coef = np.fft.rfft(rng.normal(size=s.shape), axis=-1)
    coef[:, f <= settings["noise_above_hz"]] = 0
    noise = np.fft.irfft(coef, n=n)
    noise *= (settings["noise_rms_uv"] / 1e6) / np.sqrt(np.mean(noise**2, axis=1, keepdims=True))
    drift = (settings["drift_peak_uv"] / 1e6) * np.sin(
        2 * np.pi * settings["drift_hz"] * t + rng.uniform(0, 2 * np.pi, (spec.channels, 1))
    )
    impulse = np.zeros((1, n))
    impulse[0, n // 2] = 1
    return dict(
        x=s + drift + noise,
        s=s,
        white=rng.normal(0, settings["white_rms_uv"] / 1e6, s.shape),
        impulse=impulse,
    )


def physiological_peak(spec, duration, centers, peak_db, width, rng):
    n = round(duration * spec.sfreq)
    f = np.fft.rfftfreq(n, 1 / spec.sfreq)
    shape = np.zeros(len(f))

    def gaussian(offset):
        return np.exp(-4 * np.log(2) * (offset / width) ** 2)

    area = quad(gaussian, -0.5, 0.5)[0]
    for center in centers:
        strength = (10 ** (peak_db / 10) - 1) * spec.local_power(center) / area
        shape += strength * gaussian(f - center)
    return synthesize_psd(shape, spec.sfreq, n, spec.channels, rng)


def frequency_walk(n, sfreq, rng, bound, diffusion, smooth_s):
    walk = np.empty(n)
    walk[0] = rng.uniform(-bound, bound)
    increments = rng.normal(0, diffusion / np.sqrt(sfreq), n - 1)
    for j, inc in enumerate(increments, 1):
        walk[j] = bound - abs((walk[j - 1] + inc + bound) % (4 * bound) - 2 * bound)
    return gaussian_filter1d(walk, smooth_s * sfreq, mode="reflect", truncate=4.0)


def generate_filter_f2_case(spec, duration, scenario, seed, replicate, settings):
    # Match the physiological realization between the with/without-line controls.
    family = scenario.replace("_with_line", "").replace("_no_line", "")
    rng = derive_rng(seed, "filter", "f2", duration, family, replicate, "clean")
    s = generate_base_lfp(spec, duration, rng)
    targets = np.asarray(settings["targets_hz"], dtype=float)
    n = s.shape[-1]
    t = np.arange(n) / spec.sfreq
    if family in ("peak_lower", "peak_upper"):
        offset = settings["adjacent_offset_hz"] * (-1 if family == "peak_lower" else 1)
        s += physiological_peak(
            spec, duration, targets + offset, settings["peak_db"], settings["peak_fwhm_hz"], rng
        )
    i = np.zeros_like(s)
    if scenario == "zero_line" or scenario.endswith("_no_line"):
        return dict(x=s.copy(), s=s, i=i)
    rng = derive_rng(seed, "filter", "f2", duration, scenario, replicate, "line")
    phase = 2 * np.pi * targets[0] * t
    env = np.ones(n)
    d = settings["line_db"]
    if scenario.startswith("stationary_"):
        d = int(scenario.split("_")[-1])
    elif scenario in ("linear_drift", "random_walk"):
        if scenario == "linear_drift":
            dev = np.linspace(-settings["linear_bound_hz"], settings["linear_bound_hz"], n)
        else:
            dev = frequency_walk(
                n,
                spec.sfreq,
                rng,
                settings["walk_bound_hz"],
                settings["walk_diffusion_hz_sqrt_s"],
                settings["walk_smooth_s"],
            )
        phase = 2 * np.pi * cumulative_trapezoid(targets[0] + dev, dx=1 / spec.sfreq, initial=0)
    elif scenario == "am":
        env += settings["am_depth"] * np.sin(2 * np.pi * settings["am_hz"] * t)
    elif scenario == "intermittent":
        block, ramp = settings["block_s"], settings["ramp_s"]
        u = t % (2 * block)
        env = np.where(u < block, 1.0, 0.0)
        rise, fall = u < ramp, (u >= block - ramp) & (u < block)
        env[rise] = 0.5 * (1 - np.cos(np.pi * u[rise] / ramp))
        env[fall] = 0.5 * (1 - np.cos(np.pi * (block - u[fall]) / ramp))
    elif not scenario.endswith("_with_line"):
        raise ValueError(f"Unknown interference scenario {scenario}")
    for m, center in enumerate(targets, 1):
        angles = rng.uniform(0, 2 * np.pi, (spec.channels, 1))
        component = env * np.cos(m * phase + angles)
        power = spec.local_power(center) * 10 ** (d / 10)
        i += component * np.sqrt(power / np.mean(component**2, axis=1, keepdims=True))
    return dict(x=s + i, s=s, i=i)


def generate_filter_f3_case(spec, seed, artifact, scope, settings=F3_SIGNAL):
    s = generate_base_lfp(spec, settings["duration_s"], derive_rng(seed, "filter", "f3", "clean"))
    x = s.copy()
    a = round(settings["bad_start_s"] * spec.sfreq)
    b = a + round(settings["bad_duration_s"] * spec.sfreq)
    picks = slice(None) if scope == "global" else slice(0, 1)
    if artifact == "spike":
        width = round(settings["spike_s"] * spec.sfreq)
        start = (a + b - width) // 2
        x[picks, start : start + width] += settings["spike_mv"] / 1e3
    elif artifact == "step":
        x[picks, a:b] += settings["step_mv"] / 1e3
    elif artifact == "gap":
        x[picks, a:b] = 0.0
    else:
        raise ValueError(f"Unknown artifact {artifact}")
    return dict(x=x, s=s)


def generate_filter_f4_cases(spec, seed, channels, settings=F4_SIGNAL):
    selected = replace(spec, channels=channels)
    s = generate_base_lfp(
        selected, settings["duration_s"], derive_rng(seed, "filter", "f4", channels)
    )
    t = np.arange(s.shape[-1]) / spec.sfreq
    line = sum(
        (settings["fundamental_peak_uv"] / 1e6 / m) * np.cos(2 * np.pi * 50 * m * t + 0.15 * m)
        for m in (1, 2, 3)
    )
    return dict(x=s + line, s=s)
