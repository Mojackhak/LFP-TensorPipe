"""Core helpers for import-time synchronization."""

from __future__ import annotations

import csv
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import find_peaks

from lfptensorpipe.io.timeline import raw_relative_onsets
from lfptensorpipe.io.source_metadata import MEDTRONIC_STIM_SOURCE

from .models import (
    MarkerPair,
    MarkerPoint,
    PeakDetectConfig,
    SyncEstimate,
    SyncEstimator,
    SyncFigureData,
)

VALID_SYNC_ESTIMATORS: tuple[SyncEstimator, ...] = (
    "ols",
    "median",
    "reweighted_lts",
)
DEFAULT_SYNC_ESTIMATOR_BY_MODE: dict[bool, SyncEstimator] = {
    False: "reweighted_lts",
    True: "reweighted_lts",
}
_REWEIGHTED_LTS_MAD_SCALE: float = 1.4826
_REWEIGHTED_LTS_INLIER_Z: float = 3.5
_EXACT_2D_LTS_MAX_PAIRS: int = 30
_REWEIGHTED_LTS_MIN_SPAN_RATIO: float = 0.25


def resolve_sync_estimator(
    correct_sfreq: bool,
    estimator: SyncEstimator | None = None,
) -> SyncEstimator:
    """Resolve explicit or mode-default Sync estimator."""
    if estimator is None:
        return DEFAULT_SYNC_ESTIMATOR_BY_MODE[bool(correct_sfreq)]
    normalized = str(estimator).strip()
    if normalized not in VALID_SYNC_ESTIMATORS:
        raise ValueError(
            f"Unsupported sync estimator {estimator!r}; "
            f"expected one of {list(VALID_SYNC_ESTIMATORS)}."
        )
    return normalized  # type: ignore[return-value]


def _fit_lag_only_reweighted_lts(
    delta_arr: np.ndarray,
    sfreq_before_hz: float,
) -> float:
    """Deterministic 1D Reweighted-LTS lag estimator with half-sample scale floor."""
    n = int(delta_arr.size)
    if n <= 3:
        return float(np.median(delta_arr))
    h = (n // 2) + 1
    ordered = np.sort(delta_arr)
    best_sse = float("inf")
    best_mean = float(np.median(delta_arr))
    for start in range(n - h + 1):
        window = ordered[start : start + h]
        mean_val = float(np.mean(window))
        sse = float(np.sum((window - mean_val) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_mean = mean_val

    residuals = np.abs(delta_arr - best_mean)
    scale = max(
        _REWEIGHTED_LTS_MAD_SCALE * float(np.median(residuals)),
        0.5 / float(sfreq_before_hz),
    )
    inliers = residuals <= (_REWEIGHTED_LTS_INLIER_Z * scale)
    if int(np.count_nonzero(inliers)) >= h:
        return float(np.mean(delta_arr[inliers]))
    return best_mean


def _fit_linear_theil_sen(
    ext_arr: np.ndarray,
    y: np.ndarray,
    *,
    min_span: float = 0.0,
) -> tuple[float, float]:
    """Standard Theil-Sen median-slope linear estimator."""
    n = int(ext_arr.size)
    idx_i, idx_j = np.triu_indices(n, k=1)
    dx = ext_arr[idx_j] - ext_arr[idx_i]
    valid = (np.abs(dx) >= min_span) & (dx != 0.0) if min_span > 0.0 else dx != 0.0
    if not np.any(valid):
        valid = dx != 0.0
    if not np.any(valid):
        raise ValueError(
            "Correct sfreq requires distinct paired times on both clocks."
        )
    slopes = (y[idx_j[valid]] - y[idx_i[valid]]) / dx[valid]
    slope = float(np.median(slopes))
    intercept = float(np.median(y - slope * ext_arr))
    return slope, intercept


def _fit_linear_reweighted_lts(
    ext_arr: np.ndarray,
    y: np.ndarray,
    sfreq_before_hz: float,
) -> tuple[float, float]:
    """Deterministic 2D Reweighted-LTS linear estimator with span and scale guards."""
    n = int(ext_arr.size)
    if n <= 3:
        slope, intercept = np.polyfit(ext_arr, y, 1)
        return float(slope), float(intercept)

    h = (n // 2) + 1
    min_span = _REWEIGHTED_LTS_MIN_SPAN_RATIO * float(np.ptp(ext_arr))
    if n <= _EXACT_2D_LTS_MAX_PAIRS:
        idx_i, idx_j = np.triu_indices(n, k=1)
        dx = ext_arr[idx_j] - ext_arr[idx_i]
        valid = dx != 0.0
        cand_k = (y[idx_j[valid]] - y[idx_i[valid]]) / dx[valid]
        cand_b = y[idx_i[valid]] - cand_k * ext_arr[idx_i[valid]]
        cand_span = np.abs(dx[valid])
        pos = np.isfinite(cand_k) & (cand_k > 0.0)
        if not np.any(pos):
            slope, intercept = np.polyfit(ext_arr, y, 1)
            return float(slope), float(intercept)
        cand_i = idx_i[valid][pos]
        cand_j = idx_j[valid][pos]
        cand_k = cand_k[pos]
        cand_b = cand_b[pos]
        cand_span = cand_span[pos]

        res2 = (y[None, :] - (cand_k[:, None] * ext_arr[None, :] + cand_b[:, None])) ** 2
        rank_res2 = res2.copy()
        cand_rows = np.arange(cand_k.size)
        rank_res2[cand_rows, cand_i] = -1.0
        rank_res2[cand_rows, cand_j] = -1.0
        h_order = np.argsort(rank_res2, axis=1, kind="stable")[:, :h]
        trimmed_sse = np.sum(np.take_along_axis(res2, h_order, axis=1), axis=1)
        h_spans = np.ptp(ext_arr[h_order], axis=1)
        span_ok = h_spans >= min_span
        if np.any(span_ok):
            trimmed_sse = np.where(span_ok, trimmed_sse, np.inf)
        min_sse = float(np.min(trimmed_sse))
        tol = 1e-18 * max(1.0, min_sse)
        tied = np.where(trimmed_sse <= min_sse + tol)[0]
        best_idx = int(tied[int(np.argmax(cand_span[tied]))])
        h_idx = h_order[best_idx]
        if np.ptp(ext_arr[h_idx]) > 0.0:
            k0_raw, b0_raw = np.polyfit(ext_arr[h_idx], y[h_idx], 1)
            k0, b0 = float(k0_raw), float(b0_raw)
        else:
            k0, b0 = float(cand_k[best_idx]), float(cand_b[best_idx])
    else:
        k_ts, b_ts = _fit_linear_theil_sen(ext_arr, y, min_span=min_span)
        res2 = (y - (k_ts * ext_arr + b_ts)) ** 2
        h_idx = np.argsort(res2, kind="stable")[:h]
        if np.ptp(ext_arr[h_idx]) >= min_span:
            k0_raw, b0_raw = np.polyfit(ext_arr[h_idx], y[h_idx], 1)
            k0, b0 = float(k0_raw), float(b0_raw)
        else:
            k0, b0 = k_ts, b_ts

    if not np.isfinite(k0) or k0 <= 0.0:
        slope, intercept = np.polyfit(ext_arr, y, 1)
        return float(slope), float(intercept)

    res_s = np.abs(y - (k0 * ext_arr + b0)) / k0
    scale_s = max(
        _REWEIGHTED_LTS_MAD_SCALE * float(np.median(res_s)),
        0.5 / float(sfreq_before_hz),
    )
    inliers = res_s <= (_REWEIGHTED_LTS_INLIER_Z * scale_s)
    if int(np.count_nonzero(inliers)) >= h and np.ptp(ext_arr[inliers]) >= min_span:
        slope, intercept = np.polyfit(ext_arr[inliers], y[inliers], 1)
        return float(slope), float(intercept)
    return k0, b0


def _normalize_markers(
    markers: list[MarkerPoint],
    *,
    default_label: str,
) -> list[MarkerPoint]:
    ordered = sorted(markers, key=lambda item: (float(item.time_s), str(item.label)))
    return [
        MarkerPoint(
            marker_index=index,
            time_s=float(item.time_s),
            label=str(item.label).strip() or f"{default_label}_{index}",
            source=str(item.source).strip() or default_label,
        )
        for index, item in enumerate(ordered)
    ]


def _float_tuple(values: np.ndarray | list[float]) -> tuple[float, ...]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    return tuple(float(value) for value in arr.tolist())


def _resolve_search_range(
    n_samples: int,
    sfreq_hz: float,
    search_range_s: tuple[float, float] | None,
) -> tuple[int, int]:
    if search_range_s is None:
        return 0, int(n_samples)
    start_s, stop_s = search_range_s
    if stop_s <= start_s:
        raise ValueError("search_range_s must satisfy stop > start.")
    start = max(0, int(np.floor(start_s * sfreq_hz)))
    stop = min(int(n_samples), int(np.ceil(stop_s * sfreq_hz)))
    if stop <= start:
        raise ValueError("search_range_s does not overlap the signal.")
    return start, stop


def _decimate_signal(
    signal_times_s: np.ndarray,
    signal_values: np.ndarray,
    *,
    max_points: int = 4000,
) -> tuple[np.ndarray, np.ndarray]:
    if signal_times_s.size <= max_points:
        return signal_times_s, signal_values
    step = max(1, int(np.ceil(signal_times_s.size / max_points)))
    return signal_times_s[::step], signal_values[::step]


def _detect_peaks(
    signal: np.ndarray,
    sfreq_hz: float,
    config: PeakDetectConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    start, stop = _resolve_search_range(
        signal.shape[0], sfreq_hz, config.search_range_s
    )
    signal_slice = np.asarray(signal[start:stop], dtype=float)
    detect_signal = np.abs(signal_slice) if config.use_abs else signal_slice
    distance = max(1, int(round(config.min_distance_s * sfreq_hz)))
    peaks, _ = find_peaks(
        detect_signal,
        distance=distance,
        height=config.height,
        prominence=config.prominence,
    )
    if peaks.size == 0:
        raise ValueError("No peaks detected with the current parameters.")
    if config.max_peaks is not None and peaks.size > int(config.max_peaks):
        scores = detect_signal[peaks]
        keep = np.argsort(scores)[::-1][: int(config.max_peaks)]
        peaks = np.sort(peaks[keep])
    peaks_abs = peaks + start
    times_s = np.arange(start, stop, dtype=float) / float(sfreq_hz)
    return peaks_abs.astype(int), times_s, signal_slice


def _load_audio_mono(audio_path: str) -> tuple[np.ndarray, int]:
    path = Path(audio_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        import soundfile as sf

        audio, sr = sf.read(str(path), always_2d=False)
        data = np.asarray(audio, dtype=float)
    except Exception:
        from scipy.io import wavfile

        sr, audio = wavfile.read(str(path))
        data = np.asarray(audio)
        if data.dtype == np.uint8:
            data = (data.astype(float) - 128.0) / 128.0
        elif np.issubdtype(data.dtype, np.integer):
            max_val = float(np.iinfo(data.dtype).max)
            data = data.astype(float) / max_val
        else:
            data = data.astype(float)

    if not np.isfinite(data).all():
        raise ValueError("External audio contains non-finite samples.")
    if data.ndim > 1:
        data = data.mean(axis=1)
    return np.asarray(data, dtype=float).reshape(-1), int(sr)


def seed_lfp_markers_from_raw(raw: Any) -> list[MarkerPoint]:
    """Seed synchronization events, excluding BAD spans and measured DBS states."""
    annotations = getattr(raw, "annotations", None)
    if annotations is None or len(annotations) == 0:
        return []
    markers: list[MarkerPoint] = []
    extras = getattr(annotations, "extras", None)
    for index, (onset, description) in enumerate(
        zip(raw_relative_onsets(raw), annotations.description)
    ):
        label = str(description).strip()
        if not label or label.upper().startswith("BAD"):
            continue
        if extras is not None and extras[index].get("source") == MEDTRONIC_STIM_SOURCE:
            continue
        markers.append(
            MarkerPoint(
                marker_index=len(markers),
                time_s=float(onset),
                label=label,
                source="parsed_annotations",
            )
        )
    return _normalize_markers(markers, default_label="lfp")


def detect_raw_channel_markers(
    raw: Any,
    channel_name: str,
    config: PeakDetectConfig,
) -> tuple[list[MarkerPoint], SyncFigureData | None]:
    """Detect waveform markers from one raw channel."""
    sfreq_hz = float(raw.info["sfreq"])
    signal = np.asarray(raw.get_data(picks=[channel_name])[0], dtype=float)
    peaks_abs, signal_times_s, signal_slice = _detect_peaks(signal, sfreq_hz, config)
    markers = _normalize_markers(
        [
            MarkerPoint(
                marker_index=index,
                time_s=float(sample) / sfreq_hz,
                label=f"lfp_peak_{index}",
                source="lfp_channel_peaks",
            )
            for index, sample in enumerate(peaks_abs.tolist())
        ],
        default_label="lfp_peak",
    )
    dec_times, dec_values = _decimate_signal(signal_times_s, signal_slice)
    figure_data = SyncFigureData(
        kind="waveform",
        source_label=channel_name,
        signal_times_s=_float_tuple(dec_times),
        signal_values=_float_tuple(dec_values),
        peak_times_s=tuple(marker.time_s for marker in markers),
        marker_times_s=tuple(marker.time_s for marker in markers),
        search_range_s=config.search_range_s,
        title=f"LFP Marker Source ({channel_name})",
    )
    return markers, figure_data


def load_external_markers_from_audio(
    audio_path: str,
    config: PeakDetectConfig,
) -> tuple[list[MarkerPoint], SyncFigureData]:
    """Load audio and detect peaks as external markers."""
    audio, sr = _load_audio_mono(audio_path)
    peaks_abs, signal_times_s, signal_slice = _detect_peaks(audio, float(sr), config)
    markers = _normalize_markers(
        [
            MarkerPoint(
                marker_index=index,
                time_s=float(sample) / float(sr),
                label=f"external_peak_{index}",
                source="external_audio_peaks",
            )
            for index, sample in enumerate(peaks_abs.tolist())
        ],
        default_label="external_peak",
    )
    dec_times, dec_values = _decimate_signal(signal_times_s, signal_slice)
    return markers, SyncFigureData(
        kind="waveform",
        source_label=Path(audio_path).name,
        signal_times_s=_float_tuple(dec_times),
        signal_values=_float_tuple(dec_values),
        peak_times_s=tuple(marker.time_s for marker in markers),
        marker_times_s=tuple(marker.time_s for marker in markers),
        search_range_s=config.search_range_s,
        title=f"External Marker Source ({Path(audio_path).name})",
    )


def load_external_markers_from_csv(csv_path: str) -> list[MarkerPoint]:
    """Load validated one-column marker times in seconds."""
    path = Path(csv_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"CSV marker file not found: {path}")

    accepted: list[float] = []
    first_line_by_time: dict[float, int] = {}
    errors: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            for row in reader:
                line_number = int(reader.line_num)
                if not row or all(not str(value).strip() for value in row):
                    continue
                if len(row) != 1:
                    errors.append(
                        f"line {line_number}: expected exactly one column, "
                        f"found {len(row)}"
                    )
                    continue

                raw_value = str(row[0]).strip()
                try:
                    value = float(raw_value)
                except ValueError:
                    errors.append(
                        f"line {line_number}: {raw_value!r} - marker time must be "
                        "numeric"
                    )
                    continue
                if not np.isfinite(value):
                    errors.append(
                        f"line {line_number}: {raw_value!r} - marker time must be "
                        "finite"
                    )
                    continue
                if value < 0.0:
                    errors.append(
                        f"line {line_number}: {raw_value!r} - marker time must be "
                        "nonnegative"
                    )
                    continue
                first_line = first_line_by_time.get(value)
                if first_line is not None:
                    errors.append(
                        f"line {line_number}: marker time {value:g} duplicates "
                        f"line {first_line}"
                    )
                    continue
                first_line_by_time[value] = line_number
                accepted.append(value)
        except csv.Error as exc:
            errors.append(f"line {int(reader.line_num)}: invalid CSV syntax: {exc}")

    if errors:
        raise ValueError("External marker CSV is invalid:\n" + "\n".join(errors))
    if not accepted:
        raise ValueError("CSV marker file does not contain any numeric marker times.")

    ordered_times = sorted(accepted)
    return _normalize_markers(
        [
            MarkerPoint(
                marker_index=index,
                time_s=float(value),
                label=f"external_csv_{index}",
                source="external_csv_times",
            )
            for index, value in enumerate(ordered_times)
        ],
        default_label="external_csv",
    )


def estimate_sync_from_pairs(
    *,
    lfp_markers: list[MarkerPoint] | tuple[MarkerPoint, ...],
    external_markers: list[MarkerPoint] | tuple[MarkerPoint, ...],
    pairs: list[MarkerPair] | tuple[MarkerPair, ...],
    sfreq_before_hz: float,
    correct_sfreq: bool,
    estimator: SyncEstimator | None = None,
) -> SyncEstimate:
    """Estimate lag and optional sampling-frequency correction from marker pairs."""
    if sfreq_before_hz <= 0:
        raise ValueError("sfreq_before_hz must be > 0.")
    if len(pairs) == 0:
        raise ValueError("At least one marker pair is required.")
    resolved_estimator = resolve_sync_estimator(correct_sfreq, estimator)
    lfp_by_index = {item.marker_index: item for item in lfp_markers}
    ext_by_index = {item.marker_index: item for item in external_markers}
    lfp_times: list[float] = []
    ext_times: list[float] = []
    deltas: list[float] = []
    for pair in pairs:
        lfp_marker = lfp_by_index.get(pair.lfp_marker_index)
        ext_marker = ext_by_index.get(pair.external_marker_index)
        if lfp_marker is None or ext_marker is None:
            raise ValueError("Marker pair references a missing marker.")
        lfp_times.append(float(lfp_marker.time_s))
        ext_times.append(float(ext_marker.time_s))
        deltas.append(float(lfp_marker.time_s - ext_marker.time_s))

    lfp_arr = np.asarray(lfp_times, dtype=float)
    ext_arr = np.asarray(ext_times, dtype=float)
    delta_arr = np.asarray(deltas, dtype=float)
    if correct_sfreq:
        if len(pairs) < 2:
            raise ValueError("Correct sfreq requires at least two marker pairs.")
        if np.ptp(ext_arr) == 0 or np.ptp(lfp_arr) == 0:
            raise ValueError(
                "Correct sfreq requires distinct paired times on both clocks."
            )
        y = lfp_arr * float(sfreq_before_hz)
        if resolved_estimator == "ols":
            slope_raw, intercept_raw = np.polyfit(ext_arr, y, 1)
            slope, intercept = float(slope_raw), float(intercept_raw)
        elif resolved_estimator == "median":
            slope, intercept = _fit_linear_theil_sen(ext_arr, y)
        else:  # "reweighted_lts"
            slope, intercept = _fit_linear_reweighted_lts(
                ext_arr, y, float(sfreq_before_hz)
            )
        if not np.isfinite(slope) or slope <= 0:
            raise ValueError("Estimated sync sampling frequency is invalid.")
        pred = slope * ext_arr + intercept
        residual_s = (pred - y) / float(slope)
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = None if ss_tot <= 0 else max(0.0, 1.0 - (ss_res / ss_tot))
        return SyncEstimate(
            lag_s=float(intercept / slope),
            sfreq_before_hz=float(sfreq_before_hz),
            sfreq_after_hz=float(slope),
            pair_count=len(pairs),
            correct_sfreq=True,
            rmse_ms=float(np.sqrt(np.mean(residual_s**2)) * 1000.0),
            r2=r2,
            intercept_samples=float(intercept),
            deltas_before_sync_s=_float_tuple(delta_arr),
            estimator=resolved_estimator,
        )

    if resolved_estimator == "ols":
        lag_s = float(np.mean(delta_arr))
    elif resolved_estimator == "median":
        lag_s = float(np.median(delta_arr))
    else:  # "reweighted_lts"
        lag_s = _fit_lag_only_reweighted_lts(delta_arr, float(sfreq_before_hz))
    residual_s = delta_arr - lag_s
    return SyncEstimate(
        lag_s=lag_s,
        sfreq_before_hz=float(sfreq_before_hz),
        sfreq_after_hz=float(sfreq_before_hz),
        pair_count=len(pairs),
        correct_sfreq=False,
        rmse_ms=float(np.sqrt(np.mean(residual_s**2)) * 1000.0),
        r2=None,
        intercept_samples=None,
        deltas_before_sync_s=_float_tuple(delta_arr),
        estimator=resolved_estimator,
    )


def build_synced_raw(raw: Any, estimate: SyncEstimate) -> Any:
    """Create a new synced raw object without mutating the parse result."""
    import mne

    sfreq_before_hz = float(raw.info["sfreq"])
    sfreq_after_hz = float(estimate.sfreq_after_hz)
    if sfreq_after_hz <= 0:
        raise ValueError("sfreq_after_hz must be > 0.")

    data = np.asarray(raw.get_data(), dtype=float)
    shift_samples, effective_lag_s = resolve_sync_shift(estimate)
    if shift_samples >= 0:
        if shift_samples >= data.shape[1]:
            raise ValueError("Positive lag trims all samples from the recording.")
        synced_data = data[:, shift_samples:].copy()
    else:
        pad = np.zeros((data.shape[0], abs(shift_samples)), dtype=float)
        synced_data = np.concatenate([pad, data], axis=1)

    info = raw.info.copy()
    if sfreq_after_hz != sfreq_before_hz:
        with info._unlock():
            info["sfreq"] = sfreq_after_hz
            lowpass = info.get("lowpass")
            if lowpass is not None:
                info["lowpass"] = min(float(lowpass), sfreq_after_hz / 2.0)
    synced_raw = mne.io.RawArray(synced_data, info, verbose="ERROR")

    annotations = getattr(raw, "annotations", None)
    mapped = synced_raw.annotations
    output_end_s = float(synced_data.shape[1]) / sfreq_after_hz
    if annotations is not None and len(annotations) > 0:
        # synced_raw restarts at first_samp == 0, so onsets must be pulled back
        # into the record-relative frame before the lag shift is applied.
        onsets = raw_relative_onsets(raw)
        durations = np.asarray(annotations.duration, dtype=float)
        if sfreq_after_hz != sfreq_before_hz:
            scale = sfreq_before_hz / sfreq_after_hz
            onsets = onsets * scale
            durations = durations * scale
        onsets = onsets - effective_lag_s
        retimed = annotations.copy()
        kept: list[int] = []
        for index, (onset, duration) in enumerate(zip(onsets, durations)):
            start_s = float(onset)
            duration_s = float(duration)
            if duration_s <= 0.0:
                if not 0.0 <= start_s < output_end_s:
                    continue
                duration_s = 0.0
            else:
                end_s = min(start_s + duration_s, output_end_s)
                start_s = max(start_s, 0.0)
                if start_s >= end_s:
                    continue
                duration_s = end_s - start_s
            kept.append(index)
            retimed.onset[index] = start_s
            retimed.duration[index] = duration_s
        # MNE reorders the clipped rows and their metadata together.
        mapped = retimed[kept]

    if shift_samples < 0:
        mapped.append(0.0, abs(shift_samples) / sfreq_after_hz, "BAD_sync_padding")
    if len(mapped):
        synced_raw.set_annotations(mapped)

    meas_date = raw.info.get("meas_date")
    if meas_date is not None:
        first_time_s = float(getattr(raw, "first_samp", 0)) / sfreq_before_hz
        synced_raw.set_meas_date(
            meas_date + timedelta(seconds=first_time_s + effective_lag_s)
        )
    return synced_raw


def resolve_sync_shift(estimate: SyncEstimate) -> tuple[int, float]:
    """Return the integer sample displacement and its effective duration."""
    sfreq_after_hz = float(estimate.sfreq_after_hz)
    if sfreq_after_hz <= 0:
        raise ValueError("sfreq_after_hz must be > 0.")
    shift_samples = int(round(float(estimate.lag_s) * sfreq_after_hz))
    return shift_samples, shift_samples / sfreq_after_hz
