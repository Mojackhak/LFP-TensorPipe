"""Statistical aggregation for the multi-reference DBS LFP re-referencing study.

Loads completed Build Tensor outputs (including TRGC when recorded) and Preprocess logs for the
balanced 4-subject x 5-montage x 2-replicate x 60 s primary cohort (40 records:
sub-PINS4 opening/closing 60 s crops + sub-Sceneray1..3) as well as the 5 full
300 s sub-PINS4 duration-sensitivity reference records, and exports tidy CSV
summary tables under the target benchmark directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import re
from typing import Any

import mne
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

DEFAULT_PROJECT_ROOT = Path("/Volumes/VAL/pd")
DEFAULT_OUTPUT_DIR = Path("/Volumes/VAL/pd/summary/benchmarks/rereference")

SUBJECTS: tuple[str, ...] = (
    "sub-PINS4",
    "sub-Sceneray1",
    "sub-Sceneray2",
    "sub-Sceneray3",
)

PINS_60S_SUFFIXES: tuple[str, str] = ("_start", "_end")

BAND_BOUNDS_HZ: dict[str, tuple[float, float]] = {
    "delta": (2.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta_low": (13.0, 20.0),
    "beta_high": (20.0, 35.0),
    "beta": (13.0, 35.0),
    "gamma": (35.0, 75.0),
    "hf_floor": (55.0, 75.0),
}

NATIVE_SIX_BANDS: tuple[str, ...] = (
    "delta",
    "theta",
    "alpha",
    "beta_low",
    "beta_high",
    "gamma",
)

UNDIRECTED_METRICS: tuple[str, ...] = (
    "coherence",
    "imcoh_abs",
    "plv",
    "ciplv",
    "pli",
    "wpli",
)

MONTAGE_ORDER: tuple[str, ...] = (
    "direct",
    "far_bip",
    "case_bip",
    "far_orig",
    "case_orig",
)

BIPOLAR_MONTAGES: frozenset[str] = frozenset({"direct", "far_bip", "case_bip"})


def _strip_pins_window_suffix(record: str) -> str:
    for suffix in PINS_60S_SUFFIXES:
        if record.endswith(suffix):
            return record[: -len(suffix)]
    return record


def classify_record(subject: str, record: str) -> tuple[str, str, int]:
    """Return (vendor, montage_group, replicate_index) for a cohort record."""
    vendor = "PINS" if "PINS" in subject else "SceneRay"
    base = _strip_pins_window_suffix(record)
    if base in {"r3_bipolar", "r1_adj", "r6_adj"}:
        montage = "direct"
    elif base.endswith("_far_bip"):
        montage = "far_bip"
    elif base.endswith("_case_bip"):
        montage = "case_bip"
    elif base.endswith("_far_orig"):
        montage = "far_orig"
    elif base.endswith("_case_orig"):
        montage = "case_orig"
    else:
        raise ValueError(f"Unrecognized record naming convention: {subject}/{record}")

    replicate = (
        2
        if (record.endswith("_end") or base.startswith(("r4_", "r5_", "r6_")))
        else 1
    )
    return vendor, montage, replicate


def parse_channel_geometry(
    vendor: str, montage_group: str, channel: str
) -> dict[str, Any]:
    """Parse hemisphere, contact span, active contacts, and reference contact."""
    parts = channel.strip().split("_")
    if len(parts) != 2:
        raise ValueError(
            f"Expected '<anode>_<cathode>' channel label, got {channel!r}."
        )
    anode, cathode = parts[0], parts[1]
    nums = [int(tok) for tok in re.findall(r"\d+", channel)]
    primary = nums[0]
    if vendor == "PINS":
        hemisphere = "L" if primary <= 4 else "R"
    else:
        hemisphere = "L" if primary <= 7 else "R"

    if montage_group in BIPOLAR_MONTAGES:
        active_contacts = frozenset({anode, cathode})
        reference_contact: str | None = None
        contact_span = abs(int(cathode) - int(anode))
    else:
        active_contacts = frozenset({anode})
        reference_contact = cathode
        contact_span = np.nan

    return {
        "hemisphere": hemisphere,
        "contact_span": contact_span,
        "active_contacts": active_contacts,
        "reference_contact": reference_contact,
    }


def _load_tensor_pkl(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    return np.asarray(payload["tensor"], dtype=float), dict(payload["meta"])


def _safe_nanmean(arr: np.ndarray, axis: int | None = None):
    if axis is None:
        fin = arr[np.isfinite(arr)]
        return float(np.mean(fin)) if fin.size else float("nan")
    count = np.sum(np.isfinite(arr), axis=axis)
    total = np.nansum(arr, axis=axis)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _safe_nanmedian(arr: np.ndarray) -> float:
    fin = arr[np.isfinite(arr)]
    return float(np.median(fin)) if fin.size else float("nan")


def _safe_idxmax(series: pd.Series) -> str | None:
    valid = series.dropna()
    if valid.empty:
        return None
    return str(valid.idxmax())


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return float("nan")
    xs, ys = x[mask], y[mask]
    if float(np.std(xs)) == 0.0 or float(np.std(ys)) == 0.0:
        return float("nan")
    return float(pearsonr(xs, ys).statistic)


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return float("nan")
    xs, ys = x[mask], y[mask]
    if float(np.std(xs)) == 0.0 or float(np.std(ys)) == 0.0:
        return float("nan")
    return float(spearmanr(xs, ys).statistic)


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda item: (item[0], item[1]))
    merged: list[tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _extract_burst_events(
    values: np.ndarray, sfreq: float, threshold_v: float
) -> dict[str, float]:
    """Summarize burst events for one channel-band time series."""
    valid = np.isfinite(values)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return {
            "valid_s": 0.0,
            "n_bursts": 0,
            "burst_rate_per_min": float("nan"),
            "occupancy_pct": float("nan"),
            "mean_duration_ms": float("nan"),
            "median_duration_ms": float("nan"),
            "mean_peak_ratio": float("nan"),
            "mean_peak_uv": float("nan"),
        }

    valid_s = n_valid / sfreq
    in_burst = valid & (values > 0.0)
    occupancy_pct = 100.0 * float(in_burst.sum()) / float(n_valid)

    padded = np.concatenate(([False], in_burst, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    n_bursts = int(starts.size)
    rate_per_min = n_bursts / (valid_s / 60.0) if valid_s > 0.0 else float("nan")

    if n_bursts == 0:
        return {
            "valid_s": valid_s,
            "n_bursts": 0,
            "burst_rate_per_min": rate_per_min,
            "occupancy_pct": occupancy_pct,
            "mean_duration_ms": float("nan"),
            "median_duration_ms": float("nan"),
            "mean_peak_ratio": float("nan"),
            "mean_peak_uv": float("nan"),
        }

    durations_ms = 1000.0 * (ends - starts) / sfreq
    peaks = np.array(
        [float(np.max(values[s:e])) for s, e in zip(starts, ends, strict=True)],
        dtype=float,
    )
    mean_peak_ratio = float(np.mean(peaks))
    return {
        "valid_s": valid_s,
        "n_bursts": n_bursts,
        "burst_rate_per_min": rate_per_min,
        "occupancy_pct": occupancy_pct,
        "mean_duration_ms": float(np.mean(durations_ms)),
        "median_duration_ms": float(np.median(durations_ms)),
        "mean_peak_ratio": mean_peak_ratio,
        "mean_peak_uv": mean_peak_ratio * float(threshold_v) * 1e6,
    }


def discover_cohort_records(
    project_root: Path, *, pins_mode: str = "60s"
) -> list[tuple[str, str]]:
    """Return sorted (subject, record) pairs for the 4-subject validation cohort.

    ``pins_mode="60s"`` selects the balanced 40-record cohort (10 cropped 60 s
    ``*_start`` / ``*_end`` records for ``sub-PINS4`` plus 30 SceneRay records).
    ``pins_mode="300s"`` selects the 5 full 300 s ``sub-PINS4`` records only.
    """
    if pins_mode not in {"60s", "300s"}:
        raise ValueError(f"Unsupported pins_mode={pins_mode!r}; expected '60s' or '300s'.")

    target_subjects = ("sub-PINS4",) if pins_mode == "300s" else SUBJECTS
    found: list[tuple[str, str]] = []
    for subject in target_subjects:
        sub_dir = project_root / "derivatives" / "lfptensorpipe" / subject
        if not sub_dir.is_dir():
            raise FileNotFoundError(f"Missing subject directory: {sub_dir}")
        for rec_dir in sorted(sub_dir.iterdir()):
            if not rec_dir.is_dir() or rec_dir.name.startswith("."):
                continue
            if not (rec_dir / "preproc" / "finish" / "raw.fif").is_file():
                continue
            if subject == "sub-PINS4":
                is_cropped = rec_dir.name.endswith(PINS_60S_SUFFIXES)
                if pins_mode == "60s" and not is_cropped:
                    continue
                if pins_mode == "300s" and is_cropped:
                    continue
            found.append((subject, rec_dir.name))
    return found


def _build_bipolar_comparison_pairs(
    records_by_subject: dict[str, list[tuple[str, str, int]]],
) -> list[tuple[str, str, str, str]]:
    """Return (subject, comparison_type, rec_a, rec_b) for bipolar comparisons."""
    pairs: list[tuple[str, str, str, str]] = []
    for subject, rec_list in records_by_subject.items():
        by_group: dict[str, list[tuple[int, str]]] = {}
        for rec, montage, replicate in rec_list:
            by_group.setdefault(montage, []).append((replicate, rec))

        directs = [rec for _, rec in sorted(by_group.get("direct", []))]
        fars = [rec for _, rec in sorted(by_group.get("far_bip", []))]
        cases = [rec for _, rec in sorted(by_group.get("case_bip", []))]

        if len(directs) == 2:
            pairs.append((subject, "test_retest_direct", directs[0], directs[1]))
        if len(fars) == 2:
            pairs.append((subject, "test_retest_far_bip", fars[0], fars[1]))
        if len(cases) == 2:
            pairs.append((subject, "test_retest_case_bip", cases[0], cases[1]))

        for rec_f in fars:
            for rec_d in directs:
                pairs.append((subject, "far_bip_vs_direct", rec_f, rec_d))
        for rec_c in cases:
            for rec_d in directs:
                pairs.append((subject, "case_bip_vs_direct", rec_c, rec_d))
        for rec_c in cases:
            for rec_f in fars:
                pairs.append((subject, "case_bip_vs_far_bip", rec_c, rec_f))
    return pairs


def _trgc_pair_spectra(
    path: Path,
    pairs: list[tuple[str, str]],
    freqs: np.ndarray,
    hop_s: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Summarize signed TRGC on the same ordered channel pairs as the other metrics."""
    tensor, metadata = _load_tensor_pkl(path)
    axes = metadata["axes"]
    np.testing.assert_allclose(axes["freq"], freqs, rtol=0, atol=1e-9)
    pair_index = {
        (str(a), str(b)): index for index, (a, b) in enumerate(axes["channel"])
    }
    indices, signs = [], []
    for a, b in pairs:
        if (a, b) in pair_index:
            indices.append(pair_index[a, b])
            signs.append(1.0)
        elif (b, a) in pair_index:
            indices.append(pair_index[b, a])
            signs.append(-1.0)
        else:
            raise ValueError(f"TRGC is missing the reference pair {(a, b)} in {path}.")

    values = tensor[0]
    signed = _safe_nanmean(values, axis=-1)[indices] * np.asarray(signs)[:, None]
    magnitude = _safe_nanmean(np.abs(values), axis=-1)[indices]
    valid_times = np.any(np.isfinite(values), axis=(0, 1))
    times = np.asarray(axes["time"], dtype=float)
    if times.size > 1:
        hop_s = float(np.median(np.diff(times)))
    coverage = {
        "trgc_valid_s": float(valid_times.sum()) * hop_s,
        "trgc_valid_pct": 100.0 * float(valid_times.mean()),
    }
    return signed, magnitude, coverage


def _extract_cohort_bundle(
    project_root: Path,
    records: list[tuple[str, str]],
) -> dict[str, Any]:
    """Summarize the completed tensors and montage comparisons for ``records``."""
    qc_rows: list[dict[str, Any]] = []
    spectral_rows: list[dict[str, Any]] = []
    psd_curve_rows: list[dict[str, Any]] = []
    conn_pair_rows: list[dict[str, Any]] = []
    conn_spec_rows: list[dict[str, Any]] = []
    burst_rows: list[dict[str, Any]] = []

    psd_cache: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    spec_profile_cache: dict[tuple[str, str, str], dict[str, float]] = {}
    conn_cache: dict[tuple[str, str], pd.DataFrame] = {}
    burst_cache: dict[tuple[str, str], pd.DataFrame] = {}
    records_by_subject: dict[str, list[tuple[str, str, int]]] = {}
    freqs_shared: np.ndarray | None = None

    for subject, record in records:
        vendor, montage, replicate = classify_record(subject, record)
        records_by_subject.setdefault(subject, []).append((record, montage, replicate))
        rec_dir = project_root / "derivatives" / "lfptensorpipe" / subject / record
        preproc_dir = rec_dir / "preproc"
        tensor_dir = rec_dir / "tensor"

        # 1. Preprocess QC metadata (BAD intervals & ECG-SVD lineage)
        raw = mne.io.read_raw_fif(
            str(preproc_dir / "finish" / "raw.fif"), preload=False, verbose="ERROR"
        )
        sfreq = float(raw.info["sfreq"])
        duration_s = float(raw.n_times) / sfreq
        usable_channels = [ch for ch in raw.ch_names if ch not in raw.info["bads"]]
        bad_intervals: list[tuple[float, float]] = []
        for ann in raw.annotations:
            desc = str(ann["description"]).lower()
            if "bad" in desc and float(ann["duration"]) > 0.0:
                onset = max(0.0, float(ann["onset"]))
                offset = min(duration_s, onset + float(ann["duration"]))
                if offset > onset:
                    bad_intervals.append((onset, offset))
        raw.close()

        merged_bad = _merge_intervals(bad_intervals)
        bad_total_s = float(sum(end - start for start, end in merged_bad))
        bad_pct = 100.0 * bad_total_s / duration_s

        finish_log = json.loads(
            (preproc_dir / "finish" / "lfptensorpipe_log.json").read_text(
                encoding="utf-8"
            )
        )
        signal_source = str(
            finish_log.get("params", {})
            .get("finish_fingerprint", {})
            .get("signal_source", "")
        )
        ecg_applied = "ecg_artifact_removal" in signal_source
        ecg_n_picks = 0
        if ecg_applied:
            ecg_log_path = (
                preproc_dir / "ecg_artifact_removal" / "lfptensorpipe_log.json"
            )
            if ecg_log_path.is_file():
                ecg_log = json.loads(ecg_log_path.read_text(encoding="utf-8"))
                ecg_n_picks = len(ecg_log.get("params", {}).get("picks", []))

        # 2. Raw Power & SpecParam (Periodic / Aperiodic)
        rp_arr, rp_meta = _load_tensor_pkl(tensor_dir / "raw_power" / "tensor.pkl")
        per_arr, per_meta = _load_tensor_pkl(tensor_dir / "periodic" / "tensor.pkl")
        ap_arr, ap_meta = _load_tensor_pkl(tensor_dir / "aperiodic" / "tensor.pkl")

        rp_channels = [str(ch) for ch in rp_meta["axes"]["channel"]]
        freqs = np.asarray(rp_meta["axes"]["freq"], dtype=float)
        if freqs_shared is None:
            freqs_shared = freqs
        else:
            np.testing.assert_allclose(freqs, freqs_shared, atol=1e-9, rtol=0.0)
        # Half-open bands give each bin to one band; bands ending at the grid edge keep it.
        band_masks = {
            name: (freqs >= lo) & ((freqs < hi) if hi < freqs[-1] else (freqs <= hi))
            for name, (lo, hi) in BAND_BOUNDS_HZ.items()
        }

        rp_times = np.asarray(rp_meta["axes"]["time"], dtype=float)
        hop_s_eff = float(np.median(np.diff(rp_times))) if rp_times.size > 1 else 0.25

        rp_db = np.full_like(rp_arr[0], np.nan, dtype=float)
        rp_pos = np.isfinite(rp_arr[0]) & (rp_arr[0] > 0.0)
        rp_db[rp_pos] = 10.0 * np.log10(rp_arr[0][rp_pos] * 1e12)

        per_db = np.full_like(per_arr[0], np.nan, dtype=float)
        per_pos = np.isfinite(per_arr[0]) & (per_arr[0] > 0.0)
        per_db[per_pos] = 10.0 * np.log10(per_arr[0][per_pos])

        ap_names = [str(item) for item in ap_meta["axes"]["freq"]]
        idx_offset = ap_names.index("offset")
        idx_exp = ap_names.index("exponent")
        idx_r2 = ap_names.index("gof_rsquared")

        rp_valid_col_mask = np.isfinite(rp_db[:, 0, :])
        sp_valid_col_mask = np.isfinite(ap_arr[0, :, idx_r2, :])
        rp_valid_pct = 100.0 * float(rp_valid_col_mask.mean())
        rp_valid_s = float(rp_valid_col_mask.mean(axis=0).sum()) * hop_s_eff
        sp_valid_s = float(sp_valid_col_mask.mean(axis=0).sum()) * hop_s_eff
        rp_finite_total = int(rp_valid_col_mask.sum())
        sp_qc_pass_pct = (
            100.0 * float(sp_valid_col_mask.sum()) / float(rp_finite_total)
            if rp_finite_total > 0
            else float("nan")
        )
        sp_median_r2 = _safe_nanmedian(ap_arr[0, :, idx_r2, :])

        hf_mask = (freqs >= 55.0) & (freqs <= 75.0)
        ch_hf_floors: list[float] = []

        for ch_i, ch_name in enumerate(rp_channels):
            geom = parse_channel_geometry(vendor, montage, ch_name)
            rp_curve = _safe_nanmean(rp_db[ch_i], axis=-1)
            per_curve = _safe_nanmean(per_db[ch_i], axis=-1)
            psd_cache[(subject, record, ch_name)] = {
                "raw_db": rp_curve,
                "periodic_db": per_curve,
            }

            for f_hz, rp_val, per_val in zip(freqs, rp_curve, per_curve, strict=True):
                psd_curve_rows.append(
                    {
                        "subject": subject,
                        "vendor": vendor,
                        "record": record,
                        "montage_group": montage,
                        "replicate": replicate,
                        "channel": ch_name,
                        "hemisphere": geom["hemisphere"],
                        "freq_hz": float(f_hz),
                        "raw_power_db": float(rp_val),
                        "periodic_db": float(per_val),
                    }
                )

            offset_series = ap_arr[0, ch_i, idx_offset, :]
            exp_series = ap_arr[0, ch_i, idx_exp, :]
            r2_series = ap_arr[0, ch_i, idx_r2, :]
            ch_rp_n = int(rp_valid_col_mask[ch_i].sum())
            ch_sp_n = int(sp_valid_col_mask[ch_i].sum())
            offset_mean = _safe_nanmean(offset_series)
            offset_med = _safe_nanmedian(offset_series)

            row: dict[str, Any] = {
                "subject": subject,
                "vendor": vendor,
                "record": record,
                "montage_group": montage,
                "replicate": replicate,
                "channel": ch_name,
                "hemisphere": geom["hemisphere"],
                "contact_span": geom["contact_span"],
                "aperiodic_offset_log10_v2": offset_mean,
                "aperiodic_offset_log10_uv2": (
                    offset_mean + 12.0 if np.isfinite(offset_mean) else float("nan")
                ),
                "aperiodic_offset_median_uv2": (
                    offset_med + 12.0 if np.isfinite(offset_med) else float("nan")
                ),
                "aperiodic_exponent_mean": _safe_nanmean(exp_series),
                "aperiodic_exponent_median": _safe_nanmedian(exp_series),
                "specparam_r2_median": _safe_nanmedian(r2_series),
                "specparam_qc_pass_pct": (
                    100.0 * ch_sp_n / ch_rp_n if ch_rp_n > 0 else float("nan")
                ),
            }
            for band_name, bmask in band_masks.items():
                row[f"raw_{band_name}_db"] = _safe_nanmean(rp_curve[bmask])
                row[f"periodic_{band_name}_db"] = _safe_nanmean(per_curve[bmask])
            ch_hf_floors.append(_safe_nanmean(rp_curve[hf_mask]))
            spectral_rows.append(row)
            spec_profile_cache[(subject, record, ch_name)] = {
                "raw_beta_db": row["raw_beta_db"],
                "periodic_beta_db": row["periodic_beta_db"],
                "raw_hf_floor_db": row["raw_hf_floor_db"],
                "offset_log10_uv2": row["aperiodic_offset_log10_uv2"],
                "exponent": row["aperiodic_exponent_mean"],
            }

        # 3. Undirected connectivity, PSI and recorded TRGC.
        undir_arrays: dict[str, np.ndarray] = {}
        pair_labels_raw: list[tuple[str, str]] | None = None
        conn_valid_pct = float("nan")
        conn_valid_s = float("nan")

        for mkey in UNDIRECTED_METRICS:
            arr, meta = _load_tensor_pkl(tensor_dir / mkey / "tensor.pkl")
            pairs_here = [(str(a), str(b)) for a, b in meta["axes"]["channel"]]
            if pair_labels_raw is None:
                pair_labels_raw = pairs_here
                valid_cols = np.isfinite(arr[0, 0, 0, :])
                conn_valid_pct = 100.0 * float(valid_cols.mean())
                conn_valid_s = float(valid_cols.sum()) * hop_s_eff
            elif pairs_here != pair_labels_raw:
                raise ValueError(f"Pair axis mismatch in {subject}/{record}/{mkey}.")
            undir_arrays[mkey] = _safe_nanmean(arr[0], axis=-1)

        psi_arr, psi_meta = _load_tensor_pkl(tensor_dir / "psi" / "tensor.pkl")
        psi_pairs = [(str(a), str(b)) for a, b in psi_meta["axes"]["channel"]]
        psi_bands = [str(b) for b in psi_meta["axes"]["freq"]]
        psi_map: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        psi_mean_all = _safe_nanmean(psi_arr[0], axis=-1)
        psi_inst_abs_all = _safe_nanmean(np.abs(psi_arr[0]), axis=-1)
        for p_i, pair in enumerate(psi_pairs):
            psi_map[pair] = (psi_mean_all[p_i], psi_inst_abs_all[p_i])

        assert pair_labels_raw is not None
        trgc_path = tensor_dir / "trgc" / "tensor.pkl"
        trgc = (
            _trgc_pair_spectra(trgc_path, pair_labels_raw, freqs, hop_s_eff)
            if trgc_path.is_file()
            else None
        )

        rec_pair_rows: list[dict[str, Any]] = []
        pair_scopes_list: list[str] = []

        for p_i, (ch_a, ch_b) in enumerate(pair_labels_raw):
            ga = parse_channel_geometry(vendor, montage, ch_a)
            gb = parse_channel_geometry(vendor, montage, ch_b)
            scope = (
                "within_hemi" if ga["hemisphere"] == gb["hemisphere"] else "cross_hemi"
            )
            shares_active = bool(ga["active_contacts"] & gb["active_contacts"])
            shares_ref = (
                ga["reference_contact"] is not None
                and ga["reference_contact"] == gb["reference_contact"]
            )
            pair_scopes_list.append(scope)

            if (ch_a, ch_b) in psi_map:
                psi_vec, psi_inst_vec = psi_map[(ch_a, ch_b)]
            elif (ch_b, ch_a) in psi_map:
                psi_rev, psi_inst_vec = psi_map[(ch_b, ch_a)]
                psi_vec = -psi_rev
            else:
                raise ValueError(
                    f"Pair {(ch_a, ch_b)} missing from PSI in {subject}/{record}."
                )

            for band_name, bmask in band_masks.items():
                prow: dict[str, Any] = {
                    "subject": subject,
                    "vendor": vendor,
                    "record": record,
                    "montage_group": montage,
                    "replicate": replicate,
                    "pair_label": f"{ch_a}->{ch_b}",
                    "ch_a": ch_a,
                    "ch_b": ch_b,
                    "pair_scope": scope,
                    "shares_active_contact": shares_active,
                    "shares_reference_contact": shares_ref,
                    "band": band_name,
                }
                for mkey in UNDIRECTED_METRICS:
                    prow[mkey] = _safe_nanmean(undir_arrays[mkey][p_i, bmask])
                if band_name in psi_bands:
                    b_idx = psi_bands.index(band_name)
                    psi_val = float(psi_vec[b_idx])
                    prow["psi"] = psi_val
                    prow["psi_abs"] = abs(psi_val)
                    prow["psi_inst_abs"] = float(psi_inst_vec[b_idx])
                else:
                    prow["psi"] = float("nan")
                    prow["psi_abs"] = float("nan")
                    prow["psi_inst_abs"] = float("nan")
                if trgc is not None:
                    signed, magnitude, _ = trgc
                    signed_band = _safe_nanmean(signed[p_i, bmask])
                    prow["trgc"] = signed_band
                    prow["trgc_abs"] = abs(signed_band)
                    prow["trgc_inst_abs"] = _safe_nanmean(magnitude[p_i, bmask])
                rec_pair_rows.append(prow)
                conn_pair_rows.append(prow)

        conn_cache[(subject, record)] = pd.DataFrame(rec_pair_rows)

        scope_arr = np.asarray(pair_scopes_list)
        for scope in ("within_hemi", "cross_hemi"):
            smask = scope_arr == scope
            if not np.any(smask):
                continue
            for f_i, f_hz in enumerate(freqs):
                srow: dict[str, Any] = {
                    "subject": subject,
                    "vendor": vendor,
                    "record": record,
                    "montage_group": montage,
                    "replicate": replicate,
                    "pair_scope": scope,
                    "n_pairs": int(smask.sum()),
                    "freq_hz": float(f_hz),
                }
                for mkey in UNDIRECTED_METRICS:
                    srow[mkey] = _safe_nanmean(undir_arrays[mkey][smask, f_i])
                if trgc is not None:
                    signed = trgc[0][smask, f_i]
                    srow["trgc"] = _safe_nanmean(signed)
                    srow["trgc_abs"] = _safe_nanmean(np.abs(signed))
                conn_spec_rows.append(srow)

        # 4. Burst (native sampling grid)
        burst_arr, burst_meta = _load_tensor_pkl(tensor_dir / "burst" / "tensor.pkl")
        burst_channels = [str(ch) for ch in burst_meta["axes"]["channel"]]
        burst_bands = [str(b) for b in burst_meta["axes"]["freq"]]
        thresh_payload = json.loads(
            (tensor_dir / "burst" / "thresholds.json").read_text(encoding="utf-8")
        )
        thresh_vals = np.asarray(thresh_payload["values"], dtype=float)
        burst_valid_pct = 100.0 * float(np.isfinite(burst_arr[0]).mean())

        rec_burst_rows: list[dict[str, Any]] = []
        for ch_i, ch_name in enumerate(burst_channels):
            geom = parse_channel_geometry(vendor, montage, ch_name)
            for b_i, band_name in enumerate(burst_bands):
                thr_v = float(thresh_vals[b_i, ch_i])
                stats = _extract_burst_events(burst_arr[0, ch_i, b_i, :], sfreq, thr_v)
                brow = {
                    "subject": subject,
                    "vendor": vendor,
                    "record": record,
                    "montage_group": montage,
                    "replicate": replicate,
                    "channel": ch_name,
                    "hemisphere": geom["hemisphere"],
                    "band": band_name,
                    "threshold_uv": thr_v * 1e6,
                    **stats,
                }
                rec_burst_rows.append(brow)
                burst_rows.append(brow)
        burst_cache[(subject, record)] = pd.DataFrame(rec_burst_rows)

        qc_rows.append(
            {
                "subject": subject,
                "vendor": vendor,
                "record": record,
                "montage_group": montage,
                "replicate": replicate,
                "sfreq_hz": sfreq,
                "duration_s": duration_s,
                "n_channels": len(usable_channels),
                "ecg_svd_applied": ecg_applied,
                "ecg_n_picks": ecg_n_picks,
                "bad_total_s": bad_total_s,
                "bad_pct": bad_pct,
                "n_bad_segments": len(merged_bad),
                "raw_power_valid_s": rp_valid_s,
                "raw_power_valid_pct": rp_valid_pct,
                "specparam_valid_s": sp_valid_s,
                "specparam_qc_pass_pct": sp_qc_pass_pct,
                "specparam_median_r2": sp_median_r2,
                "conn_valid_s": conn_valid_s,
                "conn_valid_pct": conn_valid_pct,
                **(trgc[2] if trgc is not None else {}),
                "burst_valid_pct": burst_valid_pct,
                "hf_floor_55_75_db_mean": float(np.mean(ch_hf_floors)),
            }
        )

    assert freqs_shared is not None
    mask_4_40 = (freqs_shared >= 4.0) & (freqs_shared <= 40.0)
    mask_2_75 = (freqs_shared >= 2.0) & (freqs_shared <= 75.0)

    # 5. Pairwise bipolar agreement tables
    comp_pairs = _build_bipolar_comparison_pairs(records_by_subject)
    bip_spec_rows: list[dict[str, Any]] = []
    ranking_rows: list[dict[str, Any]] = []
    bip_conn_rows: list[dict[str, Any]] = []
    bip_burst_rows: list[dict[str, Any]] = []

    df_spec_all = pd.DataFrame(spectral_rows)
    df_burst_all = pd.DataFrame(burst_rows)

    for subject, comp_type, rec_a, rec_b in comp_pairs:
        vendor = "PINS" if "PINS" in subject else "SceneRay"
        sub_a = df_spec_all[
            (df_spec_all["subject"] == subject) & (df_spec_all["record"] == rec_a)
        ].set_index("channel")
        sub_b = df_spec_all[
            (df_spec_all["subject"] == subject) & (df_spec_all["record"] == rec_b)
        ].set_index("channel")
        shared_chs = [ch for ch in sub_a.index if ch in sub_b.index]

        for ch in shared_chs:
            ca = psd_cache[(subject, rec_a, ch)]
            cb = psd_cache[(subject, rec_b, ch)]
            pa = spec_profile_cache[(subject, rec_a, ch)]
            pb = spec_profile_cache[(subject, rec_b, ch)]
            bip_spec_rows.append(
                {
                    "subject": subject,
                    "vendor": vendor,
                    "comparison_type": comp_type,
                    "rec_a": rec_a,
                    "rec_b": rec_b,
                    "channel": ch,
                    "hemisphere": str(sub_a.loc[ch, "hemisphere"]),
                    "raw_r_4_40": _safe_pearson(
                        ca["raw_db"][mask_4_40], cb["raw_db"][mask_4_40]
                    ),
                    "raw_r_2_75": _safe_pearson(
                        ca["raw_db"][mask_2_75], cb["raw_db"][mask_2_75]
                    ),
                    "raw_mae_db_4_40": _safe_nanmean(
                        np.abs(ca["raw_db"][mask_4_40] - cb["raw_db"][mask_4_40])
                    ),
                    "raw_delta_beta_db": pa["raw_beta_db"] - pb["raw_beta_db"],
                    "raw_delta_hf_55_75_db": (
                        pa["raw_hf_floor_db"] - pb["raw_hf_floor_db"]
                    ),
                    "per_r_4_40": _safe_pearson(
                        ca["periodic_db"][mask_4_40], cb["periodic_db"][mask_4_40]
                    ),
                    "per_r_2_75": _safe_pearson(
                        ca["periodic_db"][mask_2_75], cb["periodic_db"][mask_2_75]
                    ),
                    "per_mae_db_4_40": _safe_nanmean(
                        np.abs(
                            ca["periodic_db"][mask_4_40] - cb["periodic_db"][mask_4_40]
                        )
                    ),
                    "per_delta_beta_db": (
                        pa["periodic_beta_db"] - pb["periodic_beta_db"]
                    ),
                    "delta_offset_db": 10.0
                    * (pa["offset_log10_uv2"] - pb["offset_log10_uv2"]),
                    "delta_exponent": pa["exponent"] - pb["exponent"],
                }
            )

        ba_df = burst_cache[(subject, rec_a)]
        bb_df = burst_cache[(subject, rec_b)]
        ba_beta = (
            ba_df[ba_df["band"].isin(["beta_low", "beta_high"])]
            .groupby("channel")[["occupancy_pct", "burst_rate_per_min"]]
            .mean()
        )
        bb_beta = (
            bb_df[bb_df["band"].isin(["beta_low", "beta_high"])]
            .groupby("channel")[["occupancy_pct", "burst_rate_per_min"]]
            .mean()
        )
        feature_pairs = {
            "raw_beta_db": (
                sub_a.loc[shared_chs, "raw_beta_db"],
                sub_b.loc[shared_chs, "raw_beta_db"],
            ),
            "periodic_beta_db": (
                sub_a.loc[shared_chs, "periodic_beta_db"],
                sub_b.loc[shared_chs, "periodic_beta_db"],
            ),
            "burst_beta_occ": (
                ba_beta.loc[shared_chs, "occupancy_pct"],
                bb_beta.loc[shared_chs, "occupancy_pct"],
            ),
            "burst_beta_rate": (
                ba_beta.loc[shared_chs, "burst_rate_per_min"],
                bb_beta.loc[shared_chs, "burst_rate_per_min"],
            ),
        }
        left_chs = [ch for ch in shared_chs if str(sub_a.loc[ch, "hemisphere"]) == "L"]
        right_chs = [ch for ch in shared_chs if str(sub_a.loc[ch, "hemisphere"]) == "R"]
        for feat_name, (sa, sb) in feature_pairs.items():
            top1_a = _safe_idxmax(sa)
            top1_b = _safe_idxmax(sb)
            top2_a = set(sa.dropna().nlargest(2).index.astype(str))
            top2_b = set(sb.dropna().nlargest(2).index.astype(str))
            left_a = _safe_idxmax(sa.loc[left_chs]) if left_chs else None
            left_b = _safe_idxmax(sb.loc[left_chs]) if left_chs else None
            right_a = _safe_idxmax(sa.loc[right_chs]) if right_chs else None
            right_b = _safe_idxmax(sb.loc[right_chs]) if right_chs else None
            ranking_rows.append(
                {
                    "subject": subject,
                    "vendor": vendor,
                    "comparison_type": comp_type,
                    "rec_a": rec_a,
                    "rec_b": rec_b,
                    "feature": feat_name,
                    "top1_ch_a": top1_a if top1_a is not None else "",
                    "top1_ch_b": top1_b if top1_b is not None else "",
                    "top1_match": (top1_a is not None and top1_a == top1_b),
                    "top2_overlap": len(top2_a & top2_b),
                    "spearman_rho": _safe_spearman(
                        sa.to_numpy(dtype=float), sb.to_numpy(dtype=float)
                    ),
                    "left_top1_match": (left_a is not None and left_a == left_b),
                    "right_top1_match": (right_a is not None and right_a == right_b),
                }
            )

        ca_df = conn_cache[(subject, rec_a)]
        cb_df = conn_cache[(subject, rec_b)]
        merged_conn = ca_df.merge(
            cb_df,
            on=[
                "pair_label",
                "ch_a",
                "ch_b",
                "pair_scope",
                "shares_active_contact",
                "band",
            ],
            suffixes=("_a", "_b"),
        )
        agreement_metrics = (*UNDIRECTED_METRICS, "psi")
        if "trgc_a" in merged_conn and "trgc_b" in merged_conn:
            agreement_metrics += ("trgc",)
        for (scope, band), grp in merged_conn.groupby(
            ["pair_scope", "band"], sort=False
        ):
            for mkey in agreement_metrics:
                va = grp[f"{mkey}_a"].to_numpy(dtype=float)
                vb = grp[f"{mkey}_b"].to_numpy(dtype=float)
                if not np.any(np.isfinite(va) & np.isfinite(vb)):
                    continue
                valid_m = np.isfinite(va) & np.isfinite(vb)
                va_v, vb_v = va[valid_m], vb[valid_m]
                sign_agree = (
                    100.0 * float(np.mean(np.sign(va_v) == np.sign(vb_v)))
                    if mkey in {"psi", "trgc"}
                    else float("nan")
                )
                bip_conn_rows.append(
                    {
                        "subject": subject,
                        "vendor": vendor,
                        "comparison_type": comp_type,
                        "rec_a": rec_a,
                        "rec_b": rec_b,
                        "pair_scope": str(scope),
                        "band": str(band),
                        "metric": mkey,
                        "n_pairs": int(va_v.size),
                        "mean_a": float(np.mean(va_v)),
                        "mean_b": float(np.mean(vb_v)),
                        "mean_delta": float(np.mean(va_v - vb_v)),
                        "mae": float(np.mean(np.abs(va_v - vb_v))),
                        "pearson_r": _safe_pearson(va_v, vb_v),
                        "sign_agreement_pct": sign_agree,
                    }
                )

        merged_burst = ba_df.merge(
            bb_df, on=["channel", "hemisphere", "band"], suffixes=("_a", "_b")
        )
        for band, grp in merged_burst.groupby("band", sort=False):
            for metric_col in (
                "burst_rate_per_min",
                "occupancy_pct",
                "mean_duration_ms",
                "threshold_uv",
            ):
                va = grp[f"{metric_col}_a"].to_numpy(dtype=float)
                vb = grp[f"{metric_col}_b"].to_numpy(dtype=float)
                valid_m = np.isfinite(va) & np.isfinite(vb)
                va_v, vb_v = va[valid_m], vb[valid_m]
                bip_burst_rows.append(
                    {
                        "subject": subject,
                        "vendor": vendor,
                        "comparison_type": comp_type,
                        "rec_a": rec_a,
                        "rec_b": rec_b,
                        "band": str(band),
                        "metric": metric_col,
                        "n_channels": int(va_v.size),
                        "mean_a": float(np.mean(va_v)) if va_v.size else float("nan"),
                        "mean_b": float(np.mean(vb_v)) if vb_v.size else float("nan"),
                        "mean_delta": (
                            float(np.mean(va_v - vb_v)) if va_v.size else float("nan")
                        ),
                        "mae": (
                            float(np.mean(np.abs(va_v - vb_v)))
                            if va_v.size
                            else float("nan")
                        ),
                        "spearman_rho": _safe_spearman(va_v, vb_v),
                    }
                )

    return {
        "record_qc_summary": pd.DataFrame(qc_rows),
        "channel_spectral_profiles": df_spec_all,
        "channel_psd_curves": pd.DataFrame(psd_curve_rows),
        "bipolar_spectral_agreement": pd.DataFrame(bip_spec_rows),
        "channel_ranking_agreement": pd.DataFrame(ranking_rows),
        "pair_connectivity_summary": pd.DataFrame(conn_pair_rows),
        "pair_connectivity_spectra": pd.DataFrame(conn_spec_rows),
        "bipolar_connectivity_agreement": pd.DataFrame(bip_conn_rows),
        "burst_summary": df_burst_all,
        "bipolar_burst_agreement": pd.DataFrame(bip_burst_rows),
    }


def _summarize_pins4_duration_table(
    primary_bundle: dict[str, pd.DataFrame],
    pins300_bundle: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compare the PINS metrics between full 300 s and cropped 60 s records."""
    rows: list[dict[str, Any]] = []
    sources = (
        ("300s", "far_bip_vs_direct", pins300_bundle),
        ("300s", "case_bip_vs_direct", pins300_bundle),
        ("60s", "test_retest_direct", primary_bundle),
        ("60s", "far_bip_vs_direct", primary_bundle),
        ("60s", "case_bip_vs_direct", primary_bundle),
    )

    for duration_label, comp_type, bundle in sources:
        bspec = bundle["bipolar_spectral_agreement"]
        bspec = bspec[
            (bspec["subject"] == "sub-PINS4") & (bspec["comparison_type"] == comp_type)
        ]
        brank = bundle["channel_ranking_agreement"]
        brank = brank[
            (brank["subject"] == "sub-PINS4") & (brank["comparison_type"] == comp_type)
        ]
        bconn = bundle["bipolar_connectivity_agreement"]
        bconn = bconn[
            (bconn["subject"] == "sub-PINS4") & (bconn["comparison_type"] == comp_type)
        ]
        bburst = bundle["bipolar_burst_agreement"]
        bburst = bburst[
            (bburst["subject"] == "sub-PINS4")
            & (bburst["comparison_type"] == comp_type)
        ]

        if bspec.empty:
            continue

        row: dict[str, Any] = {
            "duration_regime": duration_label,
            "comparison_type": comp_type,
            "n_record_pairs": int(
                bspec[["rec_a", "rec_b"]].drop_duplicates().shape[0]
            ),
            "raw_r_4_40_median": float(bspec["raw_r_4_40"].median()),
            "raw_beta_abs_delta_db_mean": float(bspec["raw_delta_beta_db"].abs().mean()),
            "raw_beta_top1_pct": 100.0
            * float(brank.loc[brank["feature"] == "raw_beta_db", "top1_match"].mean()),
            "raw_beta_rho_median": float(
                brank.loc[brank["feature"] == "raw_beta_db", "spearman_rho"].median()
            ),
            "periodic_r_4_40_median": float(bspec["per_r_4_40"].median()),
            "periodic_beta_abs_delta_db_mean": float(
                bspec["per_delta_beta_db"].abs().mean()
            ),
            "periodic_beta_top1_pct": 100.0
            * float(
                brank.loc[brank["feature"] == "periodic_beta_db", "top1_match"].mean()
            ),
            "offset_abs_delta_db_mean": float(bspec["delta_offset_db"].abs().mean()),
            "exponent_abs_delta_mean": float(bspec["delta_exponent"].abs().mean()),
        }

        for mkey in UNDIRECTED_METRICS:
            sub_m = bconn[
                (bconn["pair_scope"] == "within_hemi")
                & (bconn["band"] == "beta")
                & (bconn["metric"] == mkey)
            ]
            row[f"{mkey}_within_beta_r"] = float(sub_m["pearson_r"].mean())
            row[f"{mkey}_within_beta_mae"] = float(sub_m["mae"].mean())

        psi_all = bconn[
            (bconn["pair_scope"] == "within_hemi")
            & (bconn["band"].isin(NATIVE_SIX_BANDS))
            & (bconn["metric"] == "psi")
        ]
        psi_lowb = psi_all[psi_all["band"] == "beta_low"]
        row["psi_within_6band_r"] = float(psi_all["pearson_r"].mean())
        row["psi_within_6band_mae"] = float(psi_all["mae"].mean())
        row["psi_within_6band_sign_pct"] = float(psi_all["sign_agreement_pct"].mean())
        row["psi_within_lowb_r"] = float(psi_lowb["pearson_r"].mean())
        row["psi_within_lowb_mae"] = float(psi_lowb["mae"].mean())
        row["psi_within_lowb_sign_pct"] = float(psi_lowb["sign_agreement_pct"].mean())

        trgc = bconn[(bconn["pair_scope"] == "within_hemi") & (bconn["metric"] == "trgc")]
        if not trgc.empty:
            for group, bands in (
                ("6band", NATIVE_SIX_BANDS),
                ("beta", ("beta",)),
                ("lowb", ("beta_low",)),
            ):
                subset = trgc[trgc["band"].isin(bands)]
                prefix = f"trgc_within_{group}"
                row[f"{prefix}_r"] = float(subset["pearson_r"].mean())
                row[f"{prefix}_mae"] = float(subset["mae"].mean())
                row[f"{prefix}_sign_pct"] = float(subset["sign_agreement_pct"].mean())

        for bmetric, col_key in (
            ("burst_rate_per_min", "burst_beta_rate_mae"),
            ("mean_duration_ms", "burst_beta_dur_mae_ms"),
            ("occupancy_pct", "burst_beta_occ_mae_pct"),
            ("threshold_uv", "burst_beta_thr_mae_uv"),
        ):
            sub_b = bburst[
                bburst["band"].isin(["beta_low", "beta_high"])
                & (bburst["metric"] == bmetric)
            ]
            row[col_key] = float(sub_b["mae"].mean())
            if bmetric == "threshold_uv":
                row["burst_beta_thr_rho"] = float(sub_b["spearman_rho"].mean())

        rows.append(row)
    return pd.DataFrame(rows)


def run_analysis(project_root: Path, output_dir: Path) -> dict[str, Path]:
    """Compute all statistical tables from completed tensors and write CSV outputs."""
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    primary_records = discover_cohort_records(project_root, pins_mode="60s")
    pins300_records = discover_cohort_records(project_root, pins_mode="300s")

    primary_bundle = _extract_cohort_bundle(project_root, primary_records)
    pins300_bundle = _extract_cohort_bundle(project_root, pins300_records)

    df_bip_spec = primary_bundle["bipolar_spectral_agreement"]
    headline_rows: list[dict[str, Any]] = []
    for vendor, grp in df_bip_spec.groupby("vendor", sort=True):
        for comp_type, cgrp in grp.groupby("comparison_type", sort=True):
            headline_rows.append(
                {
                    "vendor": vendor,
                    "comparison_type": comp_type,
                    "n_channel_pairs": int(len(cgrp)),
                    "raw_r_4_40_median": float(cgrp["raw_r_4_40"].median()),
                    "raw_r_2_75_median": float(cgrp["raw_r_2_75"].median()),
                    "per_r_4_40_median": float(cgrp["per_r_4_40"].median()),
                    "raw_delta_beta_db_median": float(
                        cgrp["raw_delta_beta_db"].median()
                    ),
                    "per_delta_beta_db_median": float(
                        cgrp["per_delta_beta_db"].median()
                    ),
                    "raw_delta_hf_55_75_db_median": float(
                        cgrp["raw_delta_hf_55_75_db"].median()
                    ),
                    "delta_offset_db_median": float(cgrp["delta_offset_db"].median()),
                    "delta_exponent_median": float(cgrp["delta_exponent"].median()),
                }
            )
    df_headline = pd.DataFrame(headline_rows)
    df_duration = _summarize_pins4_duration_table(primary_bundle, pins300_bundle)

    written: dict[str, Path] = {}
    outputs: dict[str, pd.DataFrame] = {
        **primary_bundle,
        "summary_headline_metrics": df_headline,
        "pins4_duration_comparison": df_duration,
    }
    for name, frame in outputs.items():
        path = tables_dir / f"{name}.csv"
        frame.to_csv(path, index=False)
        written[name] = path

    manifest = {
        "project_root": str(project_root),
        "output_dir": str(output_dir),
        "primary_cohort_design": "4 subjects x 5 montages x 2 replicates x 60 s (balanced)",
        "n_subjects": len(SUBJECTS),
        "n_primary_records": len(primary_records),
        "n_pins300_reference_records": len(pins300_records),
        "subjects": list(SUBJECTS),
        "tables": {name: str(path) for name, path in written.items()},
    }
    manifest_path = tables_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    written["run_manifest"] = manifest_path
    return written


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate multi-reference Build Tensor validation statistics."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=DEFAULT_PROJECT_ROOT,
        help="Path to the LFP-TensorPipe project root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination archive directory for summary tables.",
    )
    args = parser.parse_args()
    written = run_analysis(args.project_root, args.output_dir)
    print(
        f"Wrote {len(written)} summary table artifact(s) to {args.output_dir / 'tables'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
