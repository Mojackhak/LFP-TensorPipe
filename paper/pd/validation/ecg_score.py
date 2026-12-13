"""Event matching, waveform and spectral scores for Figure 5C and Figure S12."""

from functools import lru_cache

import numpy as np
from mne.time_frequency.multitaper import _compute_mt_params, _mt_spectra, _psd_from_mt

BANDS = {"lowfreq": (4, 12), "lowbeta": (13, 20), "highbeta": (20, 35)}
REL_MS = np.arange(-250, 401, 2)
PSD_KEYS = [
    f"{band}_{measure}" for band in BANDS for measure in ("mae_db", "power_pct")
]


def _bounds(times, sfreq):
    return (
        np.ceil((times - 0.100) * sfreq).astype(int),
        np.floor((times + 0.150) * sfreq).astype(int) + 1,
    )


def match_events(truth, samples, sfreq, tolerance_ms):
    """Return prediction-to-truth indices. Nonoverlapping windows allow independent nearest matches."""
    truth = np.asarray(truth)
    samples = np.asarray(samples, dtype=int)
    order = np.argsort(samples, kind="stable")
    ordered = samples[order]
    matches = np.full(samples.size, -1, dtype=int)
    width = tolerance_ms * sfreq / 1000
    for i, center in enumerate(truth * sfreq):
        # The tiny allowance represents roundoff converting real times onto the sample axis.
        eps = 4 * np.spacing(max(abs(center), 1.0))
        lo, hi = np.searchsorted(
            ordered, [center - width - eps, center + width + eps], side="left"
        )
        if hi > lo:
            delta = np.abs(ordered[lo:hi] - center)
            closest = np.flatnonzero(delta <= delta.min() + eps)[0]
            matches[order[lo + closest]] = i
    return matches


def waveform_scores(y, s, e, truth, good, bad, sfreq, full):
    error = y - s
    qrs = np.zeros(y.size, bool)
    inter = ~bad.copy()
    lo, hi = _bounds(truth, sfreq)
    for a, b, valid in zip(lo, hi, good):
        section = slice(max(a, 0), min(b, len(y)))
        inter[section] = False
        if valid:
            qrs[section] = True
    values = dict.fromkeys(
        ("atten_db", "qrs_nrmse", "qrs_r", "inter_nrmse", "inter_r", "p_uv", "t_uv"),
        np.nan,
    )
    if qrs.any():
        var = np.var(error[qrs])
        values["atten_db"] = 10 * np.log10(np.var(e[qrs]) / var) if var else np.inf
    for name, mask in (("qrs", qrs), ("inter", inter)):
        if truth.size and np.count_nonzero(mask) >= 2:
            values[name + "_nrmse"] = np.sqrt(
                np.mean(error[mask] ** 2) / np.mean(s[mask] ** 2)
            )
            if np.ptp(y[mask]) and np.ptp(s[mask]):
                values[name + "_r"] = np.corrcoef(y[mask], s[mask])[0, 1]
    mean_trace = None
    if full:
        offsets = truth[:, None] + REL_MS / 1000
        mean_trace = (
            np.interp(offsets, np.arange(y.size) / sfreq, error).mean(axis=0) * 1e6
        )
        for label, a, b in (("p_uv", -210, -110), ("t_uv", 180, 360)):
            values[label] = np.sqrt(
                np.mean(mean_trace[(REL_MS >= a) & (REL_MS <= b)] ** 2)
            )
    return values, mean_trace


@lru_cache(maxsize=4)
def _tapers(n, sfreq, bandwidth):
    tapers, eig, _ = _compute_mt_params(n, sfreq, bandwidth, True, False, verbose=False)
    return tapers, np.sqrt(eig)[None, :, None]


def spectrum(x, sfreq, bandwidth, *, fmax=45.0):
    tapers, weights = _tapers(len(x), sfreq, bandwidth)
    spectra, freqs = _mt_spectra(x[None], tapers, sfreq)
    keep = (freqs >= 1) & (freqs <= fmax)
    return freqs[keep], _psd_from_mt(spectra[:, :, keep], weights)[0] / sfreq


def spectral_scores(y_spectra, s_spectra, spans):
    out = dict.fromkeys(PSD_KEYS, 0.0)
    total = sum(span.stop - span.start for span in spans)
    for (f, yp), (_, sp), span in zip(y_spectra, s_spectra, spans):
        weight = (span.stop - span.start) / total
        for label, (lo, hi) in BANDS.items():
            bins = (f >= lo) & ((f < hi) if label == "lowbeta" else (f <= hi))
            out[label + "_mae_db"] += weight * np.mean(
                np.abs(10 * np.log10(yp[bins] / sp[bins]))
            )
            out[label + "_power_pct"] += (
                weight * 100 * (yp[bins].sum() / sp[bins].sum() - 1)
            )
    return out
