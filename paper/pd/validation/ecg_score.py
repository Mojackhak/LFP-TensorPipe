"""Recompute B3 event, waveform, spectral and paired-mask scores from saved arrays."""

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


def eligible(times, sfreq, bad, *, masked):
    times = np.asarray(times, float)
    valid = (times >= 0) & (times * sfreq < len(bad))
    if masked:
        lo, hi = _bounds(times, sfreq)
        valid &= (lo >= 0) & (hi <= len(bad))
        prefix = np.r_[0, np.cumsum(bad)]
        valid[valid] = prefix[hi[valid]] == prefix[lo[valid]]
    return valid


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


def event_scores(truth, events, sfreq, bad, masked, amplitude, tolerance_ms, detector):
    good = eligible(truth, sfreq, bad, masked=masked)
    truth_ids = np.flatnonzero(good)
    rows = []
    lo, hi = _bounds(truth, sfreq)
    prefix = np.r_[0, np.cumsum(bad)]
    counts = {
        "n_truth": len(truth),
        "n_valid_truth": int(good.sum()),
        "n_truth_center_bad": int(bad[np.floor(truth * sfreq).astype(int)].sum()),
        "n_truth_window_bad": int(
            np.sum(prefix[np.clip(hi, 0, len(bad))] != prefix[np.clip(lo, 0, len(bad))])
        ),
    }
    matched_truth = set()
    for stage in ("detected", "corrected"):
        samples = np.asarray(events.get(stage, []), dtype=int)
        valid = eligible(samples / sfreq, sfreq, bad, masked=masked)
        matches = np.full(samples.size, -1, dtype=int)
        relative = match_events(truth[good], samples[valid], sfreq, tolerance_ms)
        aligned = np.flatnonzero(valid)[relative >= 0]
        matches[aligned] = truth_ids[relative[relative >= 0]]
        for sample, ok, hit in zip(samples, valid, matches):
            rows.append(
                (
                    stage,
                    int(sample),
                    sample / sfreq,
                    bool(ok),
                    int(hit) if hit >= 0 else None,
                    1000 * (sample / sfreq - truth[hit]) if hit >= 0 else None,
                )
            )
        n_hits = int(np.sum(matches >= 0))
        if stage == "detected":
            matched_truth.update(matches[matches >= 0].tolist())
            tp, fp, fn = n_hits, int(valid.sum()) - n_hits, int(good.sum()) - n_hits
            counts.update(
                final_detections=len(samples),
                tp=tp if detector else np.nan,
                fp=fp if detector else np.nan,
                fn=fn if detector else np.nan,
                precision=tp / (tp + fp)
                if detector and amplitude and tp + fp
                else np.nan,
                recall=tp / (tp + fn) if detector and amplitude and tp + fn else np.nan,
                f1=2 * tp / (2 * tp + fp + fn)
                if detector and amplitude and good.any()
                else np.nan,
            )
        else:
            counts.update(
                corrected_beats=len(samples),
                matched_corrections=n_hits,
                false_detections=counts["final_detections"]
                if not amplitude
                else np.nan,
                false_corrections=len(samples) if not amplitude else np.nan,
                false_corrections_per_min=len(samples) * 60 * sfreq / (~bad).sum()
                if not amplitude
                else np.nan,
            )
    if detector:
        for i, (t, ok) in enumerate(zip(truth, good)):
            rows.append(
                (
                    "truth_matched" if i in matched_truth else "truth_unmatched",
                    None,
                    t,
                    bool(ok),
                    i,
                    None,
                )
            )
    rejected = set()
    for stage, samples in events.items():
        if stage.startswith("rejected_"):
            for sample in samples:
                rejected.add(sample)
                rows.append((stage, sample, sample / sfreq, False, None, None))
    counts["rejected_unique"] = len(rejected)
    return counts, rows, good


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
    # The full record and the two contiguous E4 spans repeatedly use identical DPSS.
    tapers, eig, _ = _compute_mt_params(n, sfreq, bandwidth, True, False, verbose=False)
    return tapers, np.sqrt(eig)[None, :, None]


def spectrum(x, sfreq, bandwidth, *, fmax=45.0):
    tapers, weights = _tapers(len(x), sfreq, bandwidth)
    spectra, freqs = _mt_spectra(x[None], tapers, sfreq)
    keep = (freqs >= 1) & (freqs <= fmax)
    return freqs[keep], _psd_from_mt(spectra[:, :, keep], weights)[0] / sfreq


def valid_spans(bad):
    edges = np.flatnonzero(np.diff(np.r_[False, ~bad, False]))
    return [slice(a, b) for a, b in edges.reshape(-1, 2)]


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


def mask_checks(
    plus, minus, xplus, xminus, mask, plus_events, minus_events, control, metrics
):
    preserve = np.array_equal(plus[mask], xplus[mask]) and np.array_equal(
        minus[mask], xminus[mask]
    )
    isolate = np.array_equal(plus[~mask], minus[~mask])
    isolate &= all(plus_events[k] == minus_events[k] for k in ("detected", "corrected"))
    if control is not None:
        isolate &= np.array_equal(plus, control) and np.array_equal(minus, control)
    clean = all(
        row["matched_corrections"] > 0 and row["atten_db"] > 0 for row in metrics
    )
    return bool(preserve), bool(isolate), bool(clean)
