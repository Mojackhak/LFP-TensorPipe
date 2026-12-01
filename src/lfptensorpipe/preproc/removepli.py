"""Python translation of Mohammad Reza Keshtkaran's removePLI.

Copyright (c) 2013, Mohammad Reza Keshtkaran <keshtkaran.github@gmail.com>
All rights reserved.
This program is provided "AS IS" for non-commercial, educational
and reseach purpose only. Any commercial use, of any kind, of
this program is prohibited. The Copyright notice should remain intact.

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

See LICENSES/GPL-3.0.txt and LICENSES/THIRD_PARTY_NOTICES.txt. Both upstream
notices are retained, without resolving their inconsistency.
Source: https://github.com/mrezak/removePLI, commit 9cb446a4ea585adb5c19a1810313b75f7789074b.
Python adaptation (2026): Ankang Hu. Added V/mV conversion and mean restoration.
"""

import math
from itertools import combinations

import numpy as np
from scipy.signal import butter, sosfilt

FUNDAMENTAL_RADIUS_HZ = 2.0


@np.errstate(divide="ignore")
def remove_pli(data, sfreq, params, *, return_components=False):
    """Clean floating-point signals with time last, optionally returning removed harmonics.

    With return_components, the second result has shape (harmonics, *data.shape)
    and uses the input units. Its sum is the native subtraction.
    The optional frequency_initialization parameter selects original MATLAB
    startup or a nominal-frequency seed with initial weight 1.
    """
    fundamental = params["fundamental_frequency_hz"]
    count = params["harmonic_count"]
    bandwidth = params["frequency_tracking_bandwidth"]
    settling = params["frequency_tracking_settling_time"]
    if (
        fundamental <= FUNDAMENTAL_RADIUS_HZ
        or fundamental + FUNDAMENTAL_RADIUS_HZ >= sfreq / 2
    ):
        raise ValueError("removePLI fundamental +/-2 Hz must lie within Nyquist.")
    if bandwidth["final_hz"] >= sfreq / 2:
        raise ValueError("removePLI final tracking bandwidth must be below Nyquist.")
    initialization = params.get("frequency_initialization", "matlab")
    if initialization == "nominal":
        initial_kappa = math.cos(math.tau * fundamental / sfreq)
        initial_denominator = 1.0
        initial_numerator = initial_denominator * initial_kappa
    elif initialization == "matlab":
        initial_kappa, initial_numerator, initial_denominator = 0.0, 5.0, 10.0
    else:
        raise ValueError("removePLI frequency_initialization must be 'matlab' or 'nominal'.")
    sos = butter(
        2,
        [fundamental - FUNDAMENTAL_RADIUS_HZ, fundamental + FUNDAMENTAL_RADIUS_HZ],
        fs=sfreq,
        btype="bandpass",
        output="sos",
    )
    flat = np.asarray(data).reshape(-1, data.shape[-1])
    result = np.empty_like(flat)
    removed = np.empty((count, *flat.shape)) if return_components else None
    for channel, signal in enumerate(flat):
        mean = signal.mean()
        x = (signal - mean) * 1000
        filtered = sosfilt(sos, x)
        differentiated = np.concatenate(([0.0], np.diff(filtered)))
        initial = math.atan(math.pi * bandwidth["initial_hz"] / sfreq)
        final = math.tan(math.pi * bandwidth["final_hz"] / sfreq)
        alpha = (1 - initial) / (1 + initial)
        alpha_final = (1 - final) / (1 + final)
        alpha_step = math.exp(
            math.log(0.05) / (bandwidth["transition_time_s"] * sfreq + 1)
        )
        forgetting = math.exp(math.log(0.05) / (settling["initial_s"] * sfreq + 1))
        forgetting_final = math.exp(math.log(0.05) / (settling["final_s"] * sfreq + 1))
        forgetting_step = math.exp(
            math.log(0.05) / (settling["transition_time_s"] * sfreq + 1)
        )
        smoothing = math.tan(0.5 * math.pi * min(90, sfreq / 2) / sfreq)
        smoothing = (1 - smoothing) / (1 + smoothing)
        amplitude_forgetting = math.exp(
            math.log(0.05) / (params["amplitude_phase_settling_time_s"] * sfreq + 1)
        )
        kappa = initial_kappa
        previous = previous2 = 0.0
        numerator, denominator = initial_numerator, initial_denominator
        u, up = np.ones(count), np.ones(count)
        r1, r4 = np.full(count, 10.0), np.full(count, 10.0)
        a, b = np.zeros(count), np.zeros(count)
        for index, sample in enumerate(x):
            lattice = (
                differentiated[index]
                + kappa * (1 + alpha) * previous
                - alpha * previous2
            )
            numerator = forgetting * numerator + (1 - forgetting) * previous * (
                lattice + previous2
            )
            denominator = forgetting * denominator + (1 - forgetting) * 2 * previous**2
            if denominator > 0.0:
                estimate = min(1.0, max(-1.0, numerator / denominator))
                kappa = smoothing * kappa + (1 - smoothing) * estimate
            previous2, previous = previous, lattice
            alpha = alpha_step * alpha + (1 - alpha_step) * alpha_final
            forgetting = (
                forgetting_step * forgetting + (1 - forgetting_step) * forgetting_final
            )
            old_cos, current_cos = kappa, 1.0
            error = sample
            for harmonic in range(count):
                cosine = min(1.0, max(-1.0, 2 * kappa * current_cos - old_cos))
                old_cos, current_cos = current_cos, cosine
                tmp = cosine * (up[harmonic] + u[harmonic])
                tmp2 = up[harmonic]
                up[harmonic] = tmp - u[harmonic]
                u[harmonic] = tmp + tmp2
                if cosine == -1.0:
                    gain = 1.0
                else:
                    gain = 1.5 - (
                        up[harmonic] ** 2
                        - (cosine - 1) / (cosine + 1) * u[harmonic] ** 2
                    )
                    if gain <= 0:
                        gain = 1.0
                up[harmonic] *= gain
                u[harmonic] *= gain
                component = a[harmonic] * u[harmonic] + b[harmonic] * up[harmonic]
                error -= component
                if removed is not None:
                    removed[harmonic, channel, index] = component / 1000
                r1[harmonic] = amplitude_forgetting * r1[harmonic] + u[harmonic] ** 2
                r4[harmonic] = amplitude_forgetting * r4[harmonic] + up[harmonic] ** 2
                if r1[harmonic] > 0:
                    a[harmonic] += u[harmonic] * error / r1[harmonic]
                if r4[harmonic] > 0:
                    b[harmonic] += up[harmonic] * error / r4[harmonic]
            result[channel, index] = error / 1000 + mean
    if not np.isfinite(result).all():
        raise ValueError("removePLI estimator produced nonfinite samples.")
    cleaned = result.reshape(data.shape)
    if removed is not None:
        return cleaned, removed.reshape((count, *data.shape))
    return cleaned


def _harmonic_fit_bands(components, frequencies, sfreq, width, starts, bandwidth):
    """Attribute peaks of the removed waveforms before choosing background donors."""
    from .cleanline_adaptive import peak_intervals

    count = len(frequencies)
    grid = np.fft.rfftfreq(width, 1 / sfreq)
    bins = (grid > 0) & (grid < sfreq / 2)
    grid = grid[bins]
    radii = FUNDAMENTAL_RADIUS_HZ * np.arange(1, count + 1)
    owned = abs(grid - frequencies[:, None]) <= radii[:, None]
    midpoints = (frequencies[:-1] + frequencies[1:]) / 2
    owned[:-1] &= grid < midpoints[:, None]
    owned[1:] &= grid > midpoints[:, None]

    taper = np.hanning(width)
    total_power = np.zeros_like(owned, dtype=float)
    peaks = [set() for _ in frequencies]
    for start in starts:
        block = components[:, start : start + width]
        spectra = np.fft.rfft((block - block.mean(axis=1, keepdims=True)) * taper)
        power = abs(spectra[:, bins]) ** 2
        total_power += power
        for k, index in enumerate(power.argmax(axis=1)):
            if owned[k, index] and power[k, index] > 0:
                peaks[k].add(float(grid[index]))

    dominant = []
    reasons = [None] * count
    intervals = []
    for k, index in enumerate(total_power.argmax(axis=1)):
        peak = float(grid[index]) if total_power[k, index] > 0 else None
        dominant.append(peak)
        if peak is None or not owned[k, index] or not peaks[k]:
            reasons[k] = (
                "The removed waveform has no peak attributable to this harmonic across the segment and its windows."
            )
            peaks[k].clear()
        # Keep the nominal band out of other targets' background even if unresolved.
        intervals.append(peak_intervals(peaks[k] or [frequencies[k]], bandwidth / 2))

    for i, j in combinations((k for k in range(count) if peaks[k]), 2):
        if any(a <= d and c <= b for a, b in intervals[i] for c, d in intervals[j]):
            reasons[i] = reasons[j] = "Attributed harmonic evaluation bands overlap."
    for k, reason in enumerate(reasons):
        if reason:
            peaks[k].clear()
    return peaks, intervals, dominant, reasons


def scale_removed_harmonics(
    data,
    removed,
    frequencies,
    sfreq,
    width,
    starts,
    params,
    diagnostics,
    background_bounds,
):
    """Fit the shared segment coefficients after the native recursion has finished."""
    from .cleanline_adaptive import fit_subtraction, subtraction_report

    flat = data.reshape(-1, data.shape[-1])
    bandwidth = params["background_bandwidth_hz"]
    if width < 3 or width / sfreq * bandwidth < 3:
        if diagnostics is not None:
            diagnostics.extend(
                {
                    "method": "removepli",
                    "channel_index": channel,
                    "harmonic_order": k,
                    "window_samples": width,
                    "component_peak_hz": None,
                    **subtraction_report(
                        center,
                        [],
                        [],
                        status="background_unavailable",
                        reason="Segment is too short for two background tapers.",
                    ),
                }
                for channel in range(len(flat))
                for k, center in enumerate(frequencies, start=1)
            )
        return data.copy()
    components = removed.reshape(len(frequencies), *flat.shape)
    result = np.empty_like(flat)
    for channel, signal in enumerate(flat):
        peaks, intervals, dominant, reasons = _harmonic_fit_bands(
            components[:, channel], frequencies, sfreq, width, starts, bandwidth
        )
        result[channel], rows = fit_subtraction(
            signal,
            components[:, channel],
            peaks,
            frequencies,
            sfreq,
            width,
            starts,
            params,
            background_bounds,
            excluded_intervals=intervals,
        )
        if diagnostics is not None:
            for row, reason in zip(rows, reasons):
                if reason:
                    row.update(status="harmonic_unresolved", reason=reason)
            diagnostics.extend(
                {
                    "method": "removepli",
                    "channel_index": channel,
                    "harmonic_order": k + 1,
                    "component_peak_hz": dominant[k],
                    "window_samples": width,
                    **row,
                }
                for k, row in enumerate(rows)
            )
    return result.reshape(data.shape)
