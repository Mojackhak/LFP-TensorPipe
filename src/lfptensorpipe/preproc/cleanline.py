"""Python translation of SCCN's revised CleanLine (GPL version 2).

Tim Mullen, SCCN/INC/UCSD Copyright (C) 2011.
Source: https://github.com/sccn/cleanline,
commit 117bffa6e1fbc6d042a7e75cec9e289e1aa5be72.
Includes translated Chronux taper/spectral computations bundled by SCCN.
Python adaptation (2026): Ankang Hu. Includes end-aligned tail coverage,
continuous refinement of detected frequencies and per-line background scaling.
See LICENSES/THIRD_PARTY_NOTICES.txt and LICENSES/GPL-2.0.txt.
Distributed WITHOUT ANY WARRANTY, including MERCHANTABILITY or FITNESS
FOR A PARTICULAR PURPOSE, under the upstream GNU General Public License.
"""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal.windows import dpss
from scipy.special import expit
from scipy.stats import f as f_distribution

from lfptensorpipe.lfp.mask.annotations import (
    complete_window_starts,
    supported_window_centers,
)


def _harmonic_fit(spectra, h0, h0sq):
    """Fit a complex sinusoid and calculate its harmonic F statistic per column."""
    amplitude = np.sum(spectra[::2] * h0[:, None], axis=0) / h0sq
    error = spectra[::2] - h0[:, None] * amplitude
    residual = np.sum(abs(error) ** 2, axis=0) + np.sum(abs(spectra[1::2]) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        statistic = (len(spectra) - 1) * abs(amplitude) ** 2 * h0sq / residual
    return statistic, amplitude


def _candidate_frequencies(grid, center, radius):
    """Return the physical endpoints and interior FFT bins for one target."""
    if not radius:
        return grid[[np.argmin(abs(grid - center))]]
    low, high = center - radius, center + radius
    return np.r_[low, grid[(grid > low) & (grid < high)], high]


def _refine_line(block, time, sfreq, h0, h0sq, grid, index, center, radius):
    """Maximize the harmonic F statistic locally and refit its complex amplitude."""

    def fit(frequency):
        z = block @ np.exp((-2j * np.pi * frequency) * time) / sfreq
        amplitude = np.dot(z[::2], h0) / h0sq
        even_residual = z[::2] - h0 * amplitude
        residual = (
            np.vdot(even_residual, even_residual).real + np.vdot(z[1::2], z[1::2]).real
        )
        numerator = (len(z) - 1) * abs(amplitude) ** 2 * h0sq
        with np.errstate(divide="ignore", invalid="ignore"):
            statistic = np.divide(numerator, residual)
        return statistic, amplitude

    low = max(center - radius, grid[max(0, index - 1)])
    high = min(center + radius, grid[min(index + 1, len(grid) - 1)])
    choices = [low, high]
    if low <= grid[index] <= high:
        choices.append(grid[index])
    optimum = minimize_scalar(
        lambda frequency: -fit(frequency)[0],
        bounds=(low, high),
        method="bounded",
        options={"xatol": 1e-6},
    )
    choices.append(optimum.x)
    evaluated = []
    for value in choices:
        score, amplitude = fit(value)
        evaluated.append((score, value, amplitude))
    _, frequency, amplitude = max(evaluated, key=lambda item: item[0])
    return frequency, amplitude


def clean_line(
    data,
    sfreq,
    frequencies,
    params,
    *,
    significance_thresholds=None,
    diagnostics=None,
    background_bounds=None,
):
    """Subtract significant multitaper sinusoidal fits using upstream iteration."""
    if len(frequencies) == 0:
        return data.copy()
    adaptive = params.get("limit_over_subtraction", False)
    if adaptive:
        ordered = np.sort(frequencies)
        if np.any(np.diff(ordered) <= 2 * params["search_radius_hz"]):
            raise ValueError(
                "Adaptive CleanLine target search/exclusion intervals must not overlap."
            )
    duration = params["window_length_s"]
    width = int(np.floor(sfreq * duration + 0.5))
    step = max(
        1,
        int(
            np.floor(
                sfreq * duration * (1 - params["window_overlap_percent"] / 100) + 0.5
            )
        ),
    )
    product = duration * params["multitaper_bandwidth_hz"] / 2
    count = int(np.floor(2 * product - 1))
    if count < 2 or count > width or product >= width / 2:
        raise ValueError(
            "CleanLine requires at least two tapers and time-bandwidth product below half the window samples."
        )
    tapers = dpss(width, product, Kmax=count) * np.sqrt(sfreq)
    nfft = 2 ** (int(np.ceil(np.log2(width))) + 2)
    grid = np.fft.rfftfreq(nfft, 1 / sfreq)
    h0 = tapers[::2].sum(axis=1)
    h0sq = np.sum(h0**2)
    radius = params["search_radius_hz"] if params["frequency_search_enabled"] else 0.0
    if any(
        center - radius <= 0 or center + radius >= sfreq / 2 for center in frequencies
    ):
        raise ValueError("CleanLine search bands must lie strictly within Nyquist.")
    candidates = [
        _candidate_frequencies(grid, center, radius) for center in frequencies
    ]
    search_grid = np.unique(np.concatenate(candidates))
    target_indices = [np.searchsorted(search_grid, values) for values in candidates]
    fft_indices = np.searchsorted(grid, search_grid)
    on_grid = grid[fft_indices] == search_grid
    time = np.arange(width) / sfreq
    edge_phases = np.exp(-2j * np.pi * time[:, None] * search_grid[~on_grid])
    length = data.shape[-1]
    left_radius = width // 2
    right_radius = width - left_radius - 1
    starts = complete_window_starts(length, width, step).tolist()
    if starts[-1] != length - width:
        starts.append(length - width)
    # Chronux createdatamatc floors event starts but rounds the window length.
    spectrum_starts = np.floor(
        np.arange(max(1, int(np.floor((length / sfreq - duration) / duration)) + 1))
        * duration
        * sfreq
    ).astype(int)
    # All DPSS frequencies share this exact discrete time footprint. The
    # input is one independently valid segment in the isolated Filter path.
    spectrum_starts = spectrum_starts[
        supported_window_centers(
            spectrum_starts + left_radius, 0, length, left_radius, right_radius
        )
    ]

    def spectrum(signal):
        power = np.zeros(len(grid))
        for start in spectrum_starts:
            fft = (
                np.fft.rfft(tapers * signal[start : start + width], n=nfft, axis=-1)
                / sfreq
            )
            power += np.mean(np.abs(fft) ** 2, axis=0)
        with np.errstate(divide="ignore"):
            return 10 * np.log10(power / len(spectrum_starts))

    flat = np.asarray(data).reshape(-1, length)
    result = flat.copy()
    for channel in range(len(flat)):
        alpha = (
            params["significance_threshold"]
            if significance_thresholds is None
            else significance_thresholds[channel]
        )
        threshold = f_distribution.ppf(1 - alpha, 2, 2 * count - 2)
        signal = result[channel]
        active_indices = np.arange(len(frequencies))
        bins = np.array([np.argmin(abs(grid - center)) for center in frequencies])
        initial = None
        if adaptive:
            components = np.zeros((len(frequencies), length))
            peaks = [set() for _ in frequencies]
            if diagnostics is not None:
                detected_windows = [set() for _ in frequencies]
        for _ in range(10):
            significant = np.zeros(len(active_indices), dtype=bool)
            datafit = np.zeros(length)
            previous_fit = None
            if adaptive:
                component_fit = np.zeros_like(components)
                previous_components = None
            for window, start in enumerate(starts):
                block = tapers * signal[start : start + width]
                fft = np.fft.rfft(block, n=nfft, axis=-1) / sfreq
                spectra = fft[:, fft_indices]
                if edge_phases.size:
                    spectra[:, ~on_grid] = block @ edge_phases / sfreq
                statistic, amplitude = _harmonic_fit(spectra, h0, h0sq)
                selected = {}
                if adaptive:
                    window_components = np.zeros((len(frequencies), width))
                for index, owner in enumerate(active_indices):
                    indices = target_indices[owner]
                    scores = np.where(
                        statistic[indices] >= threshold, statistic[indices], 0
                    )
                    winner = int(np.argmax(scores))
                    if scores[winner] == 0:
                        continue
                    seed = indices[winner]
                    if seed in selected:
                        if adaptive:
                            raise ValueError(
                                "Adaptive CleanLine targets resolve to the same Fourier bin."
                            )
                        significant[index] = True
                        continue
                    frequency, coefficient = search_grid[seed], amplitude[seed]
                    if radius:
                        frequency, coefficient = _refine_line(
                            block,
                            time,
                            sfreq,
                            h0,
                            h0sq,
                            candidates[owner],
                            winner,
                            frequencies[owner],
                            radius,
                        )
                        fitted = block @ np.exp(-2j * np.pi * frequency * time) / sfreq
                        fitted_f, _ = _harmonic_fit(fitted[:, None], h0, h0sq)
                        if not fitted_f[0] >= threshold:
                            continue
                    selected[seed] = (frequency, coefficient)
                    if adaptive:
                        peaks[owner].add(float(frequency))
                        if diagnostics is not None:
                            detected_windows[owner].add(window)
                        window_components[owner] = 2 * np.real(
                            np.exp(2j * np.pi * time * frequency) * coefficient * sfreq
                        )
                    significant[index] = True
                fits = [selected[j] for j in sorted(selected)]
                fit_freqs = np.array([freq for freq, _amp in fits])
                fit_amplitudes = np.array([amp for _freq, amp in fits])
                fit = 2 * np.real(
                    np.exp(2j * np.pi * time[:, None] * fit_freqs)
                    @ (fit_amplitudes * sfreq)
                )
                if window:
                    overlap = starts[window - 1] + width - start
                    if overlap:
                        smooth = expit(
                            100 * (np.arange(1, overlap + 1) - overlap / 2) / overlap
                        )
                        fit[:overlap] = (
                            smooth * fit[:overlap]
                            + (1 - smooth) * previous_fit[-overlap:]
                        )
                if adaptive:
                    if window and overlap:
                        window_components[:, :overlap] = (
                            smooth * window_components[:, :overlap]
                            + (1 - smooth) * previous_components[:, -overlap:]
                        )
                    component_fit[:, start : start + width] = window_components
                    previous_components = window_components
                datafit[start : start + width] = fit
                previous_fit = fit
            if not significant.any():
                break
            if initial is None:
                initial = spectrum(signal)
            signal -= datafit
            if adaptive:
                components += component_fit
            cleaned = spectrum(signal)
            with np.errstate(invalid="ignore"):
                increasing = (initial - cleaned)[bins[active_indices]] < 0
            active_indices = active_indices[significant & ~increasing]
            initial = cleaned
            if not len(active_indices):
                break
        if adaptive:
            from .cleanline_adaptive import fit_subtraction

            result[channel], report = fit_subtraction(
                flat[channel],
                components,
                peaks,
                frequencies,
                sfreq,
                width,
                starts,
                params,
                background_bounds,
                **({"paired_qc": True} if diagnostics is not None else {}),
            )
            if diagnostics is not None:
                diagnostics.extend(
                    {
                        "method": "cleanline",
                        "channel_index": channel,
                        "window_samples": width,
                        "eligible_windows": len(starts),
                        "detected_windows": len(detected_windows[owner]),
                        "kernel_margin_samples": [left_radius, right_radius],
                        **entry,
                    }
                    for owner, entry in enumerate(report)
                )
    return result.reshape(data.shape)
