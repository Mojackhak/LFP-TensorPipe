"""Read-only spectral QC with channel-specific, discontinuous valid support."""

import numpy as np
from mne.time_frequency import (
    morlet,
    psd_array_welch,
    psd_array_multitaper,
    tfr_array_morlet,
    tfr_array_multitaper,
)
from lfptensorpipe.lfp.mask.annotations import (
    annotation_sample_support_by_channel,
    complete_window_starts,
    output_time_mask_by_annotations,
    supported_window_centers,
    valid_segments_from_annotation_support,
)
from lfptensorpipe.lfp.common.timefreq import (
    morlet_mask_radius_time_s_from_freqs_n_cycles,
    multitaper_mask_radius_time_s_from_freqs_n_cycles,
)


def finite_mean(values, axis=0):
    """Equal-weight finite mean, retaining all-missing cells without warnings."""
    valid = np.isfinite(values)
    count = valid.sum(axis=axis)
    return np.divide(
        np.where(valid, values, 0).sum(axis=axis),
        count,
        out=np.full(count.shape, np.nan),
        where=count > 0,
    )


def _window_hop(width, overlap_percent):
    return max(1, int(np.floor(width * (1 - overlap_percent / 100) + 0.5)))


def _window_psd(data, sfreq, freqs, width, overlap, bandwidth):
    """Accumulate only eligible complete-window linear powers on the display grid."""
    hop = _window_hop(width, overlap)
    starts = complete_window_starts(len(data), width, hop)
    if bandwidth is None:
        psd, native = psd_array_welch(
            data[: starts[-1] + width],
            sfreq,
            n_fft=width,
            n_per_seg=width,
            n_overlap=width - hop,
            average=None,
            verbose="ERROR",
        )
        spectra = psd.T
    else:
        windows = np.lib.stride_tricks.sliding_window_view(data, width)[::hop]
        spectra, native = psd_array_multitaper(
            windows,
            sfreq,
            bandwidth=bandwidth,
            normalization="full",
            adaptive=False,
            verbose="ERROR",
        )
    totals = np.zeros(len(freqs))
    weights = np.zeros(len(freqs))
    for spectrum in spectra:
        mapped = np.interp(freqs, native, spectrum, left=np.nan, right=np.nan)
        finite = np.isfinite(mapped)
        totals[finite] += mapped[finite] * width
        weights[finite] += width
    return totals, weights


def compute_spectral_qc(raw, picks, params, mode):
    """Compute normalized GUI settings; return axes, linear power and drops."""
    p = params
    fs = float(raw.info["sfreq"])
    if p["fmax"] > fs / 2:
        raise ValueError("fmax must not exceed Nyquist.")
    if p["method"] != "welch" and p["fmax"] >= fs / 2 and mode == "tfr":
        raise ValueError("TFR fmax must be below Nyquist.")
    if p["method"] == "multitaper" and p["bandwidth"] >= fs:
        raise ValueError("bandwidth must be below the sampling frequency.")
    def first_sample_at_or_after(seconds):
        nearest = round(seconds * fs)
        return nearest + int(seconds > nearest / fs)

    start = max(0, first_sample_at_or_after(p["tmin"] or 0))
    stop = min(
        raw.n_times,
        first_sample_at_or_after(p["tmax"]) if p["tmax"] is not None else raw.n_times,
    )
    if start >= stop:
        raise ValueError("Selected time range contains no samples.")
    if mode == "psd" and p["method"] == "welch":
        freqs = np.fft.rfftfreq(p["n_fft"], 1 / fs)
        freqs = freqs[(freqs >= p["fmin"]) & (freqs <= p["fmax"])]
        if not freqs.size:
            raise ValueError("Frequency range contains no Welch FFT bins.")
    else:
        grid = np.geomspace if p["spacing"] == "log" else np.linspace
        freqs = grid(p["fmin"], p["fmax"], p["n_freqs"])
    method = p["method"]
    windowed_mt = method == "multitaper" and (
        mode == "tfr" or p.get("mt_psd_mode", "whole") == "windowed"
    )
    mt_width = (
        max(1, int(np.floor(fs * p["window_length_s"] + 0.5))) if windowed_mt else None
    )
    if mode == "tfr" and windowed_mt and p.get("mt_overlap_percent") is not None:
        hop = _window_hop(mt_width, p["mt_overlap_percent"])
    else:
        hop = p["decim"] if mode == "tfr" else 1
    indices = np.arange(start, stop, hop)
    power = np.full(
        (
            (len(picks), len(freqs), len(indices))
            if mode == "tfr"
            else (len(picks), len(freqs))
        ),
        np.nan,
    )
    weights = np.zeros((len(picks), len(freqs)))
    totals = np.zeros_like(weights)
    if p["exclude_bad"]:
        invalid, points, _ = annotation_sample_support_by_channel(
            raw, channels=picks, keep=("bad", "edge"), mode="substring"
        )
    else:
        invalid = np.zeros((len(picks), raw.n_times), dtype=bool)
        points = [() for _ in picks]
    wavelet = mode == "tfr" or p["method"] == "morlet"
    if wavelet:
        if p["method"] == "morlet":
            cycles = (
                np.maximum(2.0, freqs / 4)
                if p["cycles"] is None
                else np.full(len(freqs), p["cycles"])
            )
            lengths = np.array(
                [len(w) for w in morlet(fs, freqs, n_cycles=cycles, zero_mean=True)]
            )
            radii = morlet_mask_radius_time_s_from_freqs_n_cycles(
                freqs, n_cycles=cycles
            )
        else:
            cycles = freqs * p["window_length_s"]
            lengths = np.array(
                [len(np.arange(0.0, c / f, 1 / fs)) for c, f in zip(cycles, freqs)]
            )
            radii = multitaper_mask_radius_time_s_from_freqs_n_cycles(
                freqs, n_cycles=cycles
            )
            if p["window_length_s"] * p["bandwidth"] / 2 >= lengths.min() / 2:
                raise ValueError(
                    "Multitaper time-bandwidth product exceeds kernel support."
                )
    drops = []
    for channel, name in enumerate(picks):
        for left, right in valid_segments_from_annotation_support(
            invalid[channel],
            [point for point in points[channel] if point < raw.n_times - 1],
        ):
            left, right = max(left, start), min(right, stop)
            if right <= left:
                continue
            n = right - left
            eligible = (
                (lengths <= n)
                if wavelet
                else np.ones(len(freqs), dtype=bool)
            )
            if not wavelet and (
                (p["method"] == "welch" and n < p["n_fft"])
                or (windowed_mt and n < mt_width)
                or (
                    p["method"] == "multitaper"
                    and (mt_width if windowed_mt else n) * p["bandwidth"] / fs < 1
                )
            ):
                eligible[:] = False
            if not eligible.all():
                drops.append(
                    dict(
                        channel=name,
                        start_sample=int(left),
                        stop_sample=int(right),
                        frequencies_hz=freqs[~eligible].tolist(),
                        reason="Insufficient estimator support",
                    )
                )
            if not eligible.any():
                continue
            data = raw.get_data(picks=[name], start=left, stop=right)[0]
            if wavelet:
                kwargs = dict(
                    sfreq=fs,
                    freqs=freqs[eligible],
                    n_cycles=cycles[eligible],
                    zero_mean=True,
                    output="power",
                    decim=1,
                    n_jobs=1,
                    verbose="ERROR",
                )
                if p["method"] == "morlet":
                    values = tfr_array_morlet(data[None, None, :], **kwargs)[0, 0]
                else:
                    values = tfr_array_multitaper(
                        data[None, None, :],
                        time_bandwidth=p["window_length_s"] * p["bandwidth"],
                        **kwargs,
                    )[0, 0]
                output_indices = np.flatnonzero((indices >= left) & (indices < right))
                centers = indices[output_indices]
                rows = np.flatnonzero(eligible)
                for radius in np.unique(radii[rows]):
                    valid = np.ones(centers.size, dtype=bool)
                    if p["exclude_bad"]:
                        drop, _ = output_time_mask_by_annotations(
                            raw,
                            centers / fs,
                            [(name,)],
                            ("bad", "edge"),
                            mode="substring",
                            pad_s=float(radius),
                            include_record_edges=True,
                        )
                        valid &= ~drop[0]
                    for row in np.flatnonzero(radii[rows] == radius):
                        fi = rows[row]
                        guard = int(lengths[fi] // 2)
                        keep = valid & supported_window_centers(
                            centers, left, right, guard, int(lengths[fi]) - guard - 1
                        )
                        block = values[row, centers[keep] - left]
                        if mode == "tfr":
                            power[channel, fi, output_indices[keep]] = block
                        else:
                            finite = np.isfinite(block)
                            totals[channel, fi] += block[finite].sum()
                            weights[channel, fi] += finite.sum()
            else:
                if method == "welch":
                    width, overlap, bandwidth = (
                        p["n_fft"],
                        p.get("welch_overlap_percent", 0.0),
                        None,
                    )
                elif windowed_mt:
                    width, overlap, bandwidth = (
                        mt_width,
                        p.get("mt_overlap_percent", 50.0),
                        p["bandwidth"],
                    )
                else:
                    width, overlap, bandwidth = n, 0.0, p["bandwidth"]
                segment_totals, segment_weights = _window_psd(
                    data, fs, freqs, width, overlap, bandwidth
                )
                totals[channel] += segment_totals
                weights[channel] += segment_weights
    if mode == "psd":
        np.divide(totals, weights, out=power, where=weights > 0)
    return dict(
        frequencies=freqs,
        times=indices / fs if mode == "tfr" else None,
        time_step_s=hop / fs if mode == "tfr" else None,
        power=power,
        dropped=drops,
        density=mode == "psd" and p["method"] != "morlet",
    )
