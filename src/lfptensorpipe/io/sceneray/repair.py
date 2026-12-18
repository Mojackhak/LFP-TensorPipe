"""CLI-only hardware-artifact restoration for raw SceneRay CSV recordings.

Repairs Nordic packet-clock ripples (mod 2B), 50-packet super-frame comb headers
(mod 50B), packet-level two-state switching, single-step changepoints, zero-mean
AC slow amplitude modulation, slow-DC phase drift, and periodic ~2 s time-gated
transient spikes directly in source ``*_uv.csv`` and ``*_uv_reorg.csv`` files.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal
import io
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy import ndimage, signal
from scipy.linalg import solve_toeplitz

from lfptensorpipe.io.atomic_file import atomic_binary_file, write_json_atomically
from lfptensorpipe.io.converter import parse_packet_integer
from lfptensorpipe.io.sceneray.brainsense import (
    _build_tag_code_series,
    _collect_channel_block_columns,
    _find_header_and_meta_rows,
    _infer_n_channels_from_columns,
    _parse_channel_names,
    _read_txt_meta,
    _sample_row_steps,
    csv_layout,
)

ORIG_SUFFIX_UV = "_uv.orig.csv"
ORIG_SUFFIX_REORG = "_uv_reorg.orig.csv"
SUPERFRAME_GROUPS = 25


@dataclass(slots=True)
class _ParsedCsvSource:
    path: Path
    layout: str  # "_uv.csv" or "_uv_reorg.csv"
    sfreq_hz: float
    meta_lines: list[str]
    header_line: str
    columns: list[str]
    raw_rows: list[list[str]]
    channel_names: list[str]
    n_blocks: int
    # Hardware packet-aligned dense matrix (n_channels, n_hw_samples)
    grid_data_uv: NDArray[np.float64]
    valid_sample_mask: NDArray[np.bool_]
    # Mapping back from observed CSV rows to hardware grid positions
    row_pkt_offsets: NDArray[np.int64] | None  # for _uv.csv (len = n_rows)
    cols_by_ch: list[list[int]] | None  # for _uv.csv
    row_hw_positions: NDArray[np.int64] | None  # for _uv_reorg.csv
    reorg_ch_cols: list[int] | None  # for _uv_reorg.csv
    # For synthesizing paired _uv_reorg.csv from _uv.csv
    unique_row_indices: NDArray[np.int64] | None
    unique_packet_ids: list[str] | None
    unique_tag_codes_per_slot: list[list[str]] | None


def _format_uv(value: float) -> str:
    text = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _contiguous_runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    if not mask.size:
        return []
    padded = np.r_[False, mask, False]
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return [(int(s), int(e)) for s, e in zip(starts, stops)]


def _filtfilt_segments(
    sos: NDArray[np.float64],
    data: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Apply zero-phase SOS filter independently on each contiguous valid run."""
    out = np.zeros_like(data, dtype=np.float64)
    min_len = 3 * (sos.shape[0] * 2 + 1)
    for start, stop in _contiguous_runs(valid_mask):
        seg_len = stop - start
        if seg_len <= min_len:
            continue
        if data.ndim == 1:
            out[start:stop] = signal.sosfiltfilt(sos, data[start:stop])
        else:
            out[start:stop, :] = signal.sosfiltfilt(sos, data[start:stop, :], axis=0)
    return out


def _yule_walker_segments(
    resid: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    order: int,
    startup: int,
) -> NDArray[np.float64]:
    """Estimate stationary AR(order) coefficients from valid non-startup segments."""
    acf = np.zeros(order + 1, dtype=np.float64)
    total_n = 0
    for start, stop in _contiguous_runs(valid_mask):
        s = max(start, startup)
        if stop - s <= order + 8:
            continue
        seg = resid[s:stop] - float(np.mean(resid[s:stop]))
        n = len(seg)
        nfft = 1 << int(math.ceil(math.log2(2 * n - 1)))
        f_seg = np.fft.rfft(seg, n=nfft)
        acf += np.fft.irfft(f_seg * np.conj(f_seg), n=nfft)[: order + 1]
        total_n += n
    if total_n <= order or acf[0] <= 1e-18:
        return np.zeros(order, dtype=np.float64)
    acf /= float(total_n)
    acf[0] *= 1.0 + 1e-8
    try:
        coeffs = np.asarray(solve_toeplitz(acf[:order], acf[1 : order + 1]), dtype=np.float64)
    except np.linalg.LinAlgError:
        return np.zeros(order, dtype=np.float64)
    if not np.all(np.isfinite(coeffs)):
        return np.zeros(order, dtype=np.float64)
    return coeffs


def _whiten_segments(
    w_filt: NDArray[np.float64],
    data: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    warmup: int,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Apply causal whitening FIR independently per contiguous valid segment."""
    out = np.zeros_like(data, dtype=np.float64)
    usable = np.zeros(len(valid_mask), dtype=np.bool_)
    for start, stop in _contiguous_runs(valid_mask):
        if stop - start <= warmup:
            continue
        if data.ndim == 1:
            out[start:stop] = signal.lfilter(w_filt, [1.0], data[start:stop])
        else:
            out[start:stop, :] = signal.lfilter(w_filt, [1.0], data[start:stop, :], axis=0)
        usable[start + warmup : stop] = True
    return out, usable


def _robust_mad(values: NDArray[np.float64]) -> float:
    if values.size == 0:
        return 0.0
    med = float(np.median(values))
    return float(1.4826 * np.median(np.abs(values - med)))


def _detect_special_groups(
    hp: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    n_group: int,
    startup: int,
) -> tuple[list[tuple[int, int]], set[int], float]:
    """Detect statistically significant (g % 25, slot) offsets in the 50-packet super-frame."""
    n_samples = len(hp)
    n_groups_total = n_samples // n_group
    n_super = n_groups_total // SUPERFRAME_GROUPS
    if n_super < 10:
        bg_vals = hp[valid_mask & (np.arange(n_samples) >= startup)]
        return [], set(), max(_robust_mad(bg_vals), 1e-3)

    m = n_super * SUPERFRAME_GROUPS * n_group
    hp_g = hp[:m].reshape(n_super * SUPERFRAME_GROUPS, n_group)
    vm_g = valid_mask[:m].reshape(n_super * SUPERFRAME_GROUPS, n_group)
    grp_valid = vm_g.all(axis=1) & (np.arange(n_super * SUPERFRAME_GROUPS) * n_group >= startup)
    if int(grp_valid.sum()) < 50:
        bg_vals = hp[valid_mask & (np.arange(n_samples) >= startup)]
        return [], set(), max(_robust_mad(bg_vals), 1e-3)

    med10 = np.median(hp_g[grp_valid], axis=0)
    slot_mad = np.array(
        [_robust_mad(hp_g[grp_valid, s] - med10[s]) for s in range(n_group)],
        dtype=np.float64,
    )
    bg_mad = max(float(np.percentile(slot_mad, 30)), 1e-3)

    hp_sf = (hp_g - med10[None, :]).reshape(n_super, SUPERFRAME_GROUPS, n_group)
    gv_sf = grp_valid.reshape(n_super, SUPERFRAME_GROUPS)

    triggered: list[tuple[int, int]] = []
    group_max_abs: dict[int, float] = {}
    group_hits: dict[int, int] = {}
    for g25 in range(SUPERFRAME_GROUPS):
        ok = gv_sf[:, g25]
        n_ok = int(ok.sum())
        if n_ok < 8:
            continue
        med_g = np.median(hp_sf[ok, g25, :], axis=0)
        # Subtract per-group median across slots to cancel flat HP-filter ringing
        med_g_centered = med_g - float(np.median(med_g))
        se = 1.2533 * bg_mad / math.sqrt(float(n_ok))
        for slot in range(n_group):
            amp = abs(float(med_g_centered[slot]))
            if amp > max(1.5, 0.5 * bg_mad) and (amp / max(se, 1e-6)) > 5.0:
                triggered.append((g25, slot))
                group_hits[g25] = group_hits.get(g25, 0) + 1
                group_max_abs[g25] = max(group_max_abs.get(g25, 0.0), amp)

    strong_groups = {
        g25 for g25, cnt in group_hits.items() if cnt >= 2 and group_max_abs[g25] > 3.0 * bg_mad
    }
    return triggered, strong_groups, bg_mad


def _cluster_1d_robust(values: NDArray[np.float64]) -> tuple[float, float, float, float, NDArray[np.bool_]]:
    """Run robust 1D two-cluster median fit and return (sep, min_frac, r2, threshold, is_hi)."""
    if values.size < 40:
        return 0.0, 0.0, 0.0, 0.0, np.zeros(values.size, dtype=np.bool_)
    c0 = float(np.percentile(values, 10))
    c1 = float(np.percentile(values, 90))
    if abs(c1 - c0) < 1e-9:
        return 0.0, 0.0, 0.0, 0.0, np.zeros(values.size, dtype=np.bool_)
    mask = np.abs(values - c1) < np.abs(values - c0)
    for _ in range(12):
        n1 = int(mask.sum())
        n0 = values.size - n1
        if n1 < 10 or n0 < 10:
            break
        c0 = float(np.median(values[~mask]))
        c1 = float(np.median(values[mask]))
        new_mask = np.abs(values - c1) < np.abs(values - c0)
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask
    if c1 < c0:
        c0, c1 = c1, c0
        mask = ~mask
    frac = float(mask.mean())
    min_frac = min(frac, 1.0 - frac)
    sep = float(c1 - c0)
    vc = np.clip(values, -150.0, 150.0)
    tot_var = float(np.var(vc))
    if tot_var <= 1e-12 or min_frac <= 0.0:
        return sep, min_frac, 0.0, 0.5 * (c0 + c1), mask
    w_var = frac * float(np.var(vc[mask])) + (1.0 - frac) * float(np.var(vc[~mask]))
    r2 = max(0.0, 1.0 - w_var / tot_var)
    return sep, min_frac, r2, 0.5 * (c0 + c1), mask


def _detect_channel_switching(
    hp: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    n_blocks: int,
    sfreq_hz: float,
    strong_special_groups: set[int],
    bg_mad: float,
    startup: int,
) -> tuple[bool, list[int], NDArray[np.int8], set[int]]:
    """Detect whether a channel exhibits genuine two-state packet switching."""
    n_group = 2 * n_blocks
    n_samples = len(hp)
    n_pkts = n_samples // n_blocks
    n_groups = n_samples // n_group
    z_init = np.zeros(n_pkts, dtype=np.int8)
    if n_groups < 60:
        return False, [], z_init, set()

    m = n_groups * n_group
    hp_g = hp[:m].reshape(n_groups, n_group)
    vm_g = valid_mask[:m].reshape(n_groups, n_group)
    g25 = np.arange(n_groups) % SUPERFRAME_GROUPS
    ord_mask = (
        vm_g.all(axis=1)
        & (np.arange(n_groups) * n_group >= startup)
        & (~np.isin(g25, list(strong_special_groups)))
    )
    ord_idx = np.flatnonzero(ord_mask)
    if len(ord_idx) < 50:
        return False, [], z_init, set()

    # Center each group and remove 5 s slow drift before 1D clustering so slow amplitude
    # drift never triggers false packet switching while true fast/moderate switching stays sharp.
    hp_c = hp_g - np.median(hp_g, axis=1, keepdims=True)
    med10 = np.median(hp_c[ord_mask], axis=0)
    res_ord = hp_c[ord_mask] - med10[None, :]
    sigma_detrend = max(5.0, 5.0 * sfreq_hz / float(n_group))
    smooth_ord = ndimage.gaussian_filter1d(res_ord, sigma=sigma_detrend, axis=0)
    res_hp5 = res_ord - smooth_ord

    # Estimate un-inflated bg_mad AFTER 5 s slow-drift removal so drifting static
    # carriers never blind switching detection.
    slot_mad_hp5 = np.array([_robust_mad(res_hp5[:, s]) for s in range(n_group)], dtype=np.float64)
    bg_mad_eff = max(min(bg_mad, float(np.percentile(slot_mad_hp5, 30))), 1e-3)

    # Outlier-clipped 5 s baseline + g25 +- 1 exclusion around strong super-frame headers for
    # sparse minority-state detection so BLE burst tails next to g25=0 never trigger false switching.
    res_clip = np.clip(res_ord, -4.0 * bg_mad_eff, 4.0 * bg_mad_eff)
    smooth_clip = ndimage.gaussian_filter1d(res_clip, sigma=sigma_detrend, axis=0)
    res_dt_clip = res_ord - smooth_clip
    excl_g25: set[int] = set()
    for g_sp in strong_special_groups:
        for off in (-1, 0, 1):
            excl_g25.add((g_sp + off) % SUPERFRAME_GROUPS)
    min_eval_mask = (
        ~np.isin(g25[ord_idx], sorted(excl_g25))
        if excl_g25
        else np.ones(len(ord_idx), dtype=np.bool_)
    )

    # Seed tuples: (slot, sep, score, thresh, is_positive_minority, use_clip_smooth)
    seed_slots: list[tuple[int, float, float, float, bool, bool]] = []
    for slot in range(n_group):
        sep, min_frac, r2, thresh, _ = _cluster_1d_robust(res_hp5[:, slot])
        z_sep = sep / max(bg_mad_eff, 1e-3)
        # Strict bimodality (r2 >= 0.68 exceeds unimodal Gaussian 2/pi = 0.637)
        if z_sep >= 2.5 and r2 >= 0.68 and min_frac >= 0.03 and sep >= 5.0:
            seed_slots.append((slot, sep, r2, thresh, False, False))
            continue

        if int(min_eval_mask.sum()) < 80:
            continue
        v = res_dt_clip[min_eval_mask, slot]
        best_min: tuple[int, float, float, float, bool, bool] | None = None
        for sign_pos in (True, False):
            m_tail = (v > 3.8 * bg_mad_eff) if sign_pos else (v < -3.8 * bg_mad_eff)
            cnt = int(m_tail.sum())
            if cnt < 20 or cnt > int(0.35 * len(v)):
                continue
            c_main = float(np.median(v[~m_tail]))
            c_tail = float(np.median(v[m_tail]))
            mask2 = np.abs(v - c_tail) < np.abs(v - c_main)
            for _ in range(10):
                n1 = int(mask2.sum())
                n0 = len(v) - n1
                if n1 < 15 or n0 < 20:
                    break
                c_main = float(np.median(v[~mask2]))
                c_tail = float(np.median(v[mask2]))
                nm = np.abs(v - c_tail) < np.abs(v - c_main)
                if np.array_equal(nm, mask2):
                    break
                mask2 = nm
            n1 = int(mask2.sum())
            frac1 = float(n1) / float(len(v))
            if n1 < 20 or frac1 < 0.005 or frac1 > 0.35:
                continue
            sep_m = abs(c_tail - c_main)
            z_m = sep_m / max(bg_mad_eff, 1e-3)
            tail_mad = _robust_mad(v[mask2])
            if tail_mad > 0.45 * sep_m:
                continue
            mid = 0.5 * (c_main + c_tail)
            bw = max(1.0, 0.15 * sep_m)
            n_mid = int(np.sum(np.abs(v - mid) <= bw))
            n_core = int(np.sum(np.abs(v - c_tail) <= bw))
            v_ratio = float(n_mid) / float(max(n_core, 1))
            ok_strong = z_m >= 5.0 and sep_m >= 10.0 and v_ratio <= 2.0
            ok_crisp = (
                z_m >= 3.4
                and sep_m >= 7.5
                and frac1 >= 0.015
                and v_ratio <= 1.25
                and tail_mad <= 0.38 * sep_m
            )
            if ok_strong or ok_crisp:
                if best_min is None or sep_m > best_min[1]:
                    best_min = (slot, sep_m, z_m, mid, sign_pos, True)
        if best_min is not None:
            seed_slots.append(best_min)

    if not seed_slots:
        return False, [], z_init, set()

    # Choose the strongest seed slot per half-group (packet parity 0 vs 1) to initialize z_p
    seed_by_half: dict[int, tuple[int, float, float, float, bool, bool]] = {}
    for entry in seed_slots:
        half = entry[0] // n_blocks
        prev = seed_by_half.get(half)
        if prev is None or entry[1] > prev[1]:
            seed_by_half[half] = entry

    # Align half-group polarities on the 5 s detrended slot residuals
    all_g = np.arange(n_groups, dtype=np.float64)
    ord_g = ord_idx.astype(np.float64)
    half_masks: dict[int, NDArray[np.bool_]] = {}
    for half, (slot, _, _, thresh, sign_pos, use_clip) in seed_by_half.items():
        sm_ref = smooth_clip[:, slot] if use_clip else smooth_ord[:, slot]
        smooth_all = np.interp(all_g, ord_g, sm_ref)
        centered = (hp_c[:, slot] - med10[slot]) - smooth_all
        half_masks[half] = (centered > thresh) if sign_pos else (centered < thresh)
    if 0 in half_masks and 1 in half_masks:
        if not (seed_by_half[0][5] and seed_by_half[1][5]):
            agree = float(np.mean(half_masks[0][ord_mask] == half_masks[1][ord_mask]))
            if agree < 0.5:
                half_masks[1] = ~half_masks[1]

    # Populate packet-level z_init (if only one half had a seed slot, copy to the other half temporarily
    # to test whether the other half actually carries any correlated switching effect)
    active_halves = set(seed_by_half.keys())
    for g_idx in range(n_groups):
        for half in (0, 1):
            pkt_idx = 2 * g_idx + half
            if pkt_idx >= n_pkts:
                continue
            if half in half_masks:
                z_init[pkt_idx] = 1 if half_masks[half][g_idx] else 0
            else:
                other = 1 - half
                z_init[pkt_idx] = 1 if half_masks[other][g_idx] else 0

    # Expand active slots to include weaker slots correlated with z_init (e.g. m2 +2.4 uV).
    # Subtract the median shift across all 2B slots first to cancel HP-35Hz DC ringing on clean slots.
    raw_diffs = np.zeros(n_group, dtype=np.float64)
    raw_ses = np.full(n_group, np.inf, dtype=np.float64)
    for slot in range(n_group):
        half = slot // n_blocks
        pkt_states = z_init[half : 2 * n_groups : 2]
        m_hi = ord_mask & (pkt_states == 1)
        m_lo = ord_mask & (pkt_states == 0)
        if int(m_hi.sum()) < 15 or int(m_lo.sum()) < 15:
            continue
        raw_diffs[slot] = float(np.median(hp_g[m_hi, slot]) - np.median(hp_g[m_lo, slot]))
        raw_ses[slot] = 1.2533 * bg_mad_eff * math.sqrt(1.0 / m_hi.sum() + 1.0 / m_lo.sum())

    diff_centered = raw_diffs - float(np.median(raw_diffs))
    active_slots: list[int] = []
    for slot in range(n_group):
        amp = abs(float(diff_centered[slot]))
        if amp >= max(1.0, 0.35 * bg_mad_eff) and (amp / max(float(raw_ses[slot]), 1e-6)) >= 6.0:
            active_slots.append(slot)
            active_halves.add(slot // n_blocks)

    if not active_slots:
        return False, [], np.zeros(n_pkts, dtype=np.int8), set()

    # Re-evaluate which triggered special groups are truly deterministic (locked) vs switching
    locked_special: set[int] = set()
    for g25_cand in strong_special_groups:
        g_mask = vm_g.all(axis=1) & (g25 == g25_cand) & (np.arange(n_groups) * n_group >= startup)
        if int(g_mask.sum()) < 6:
            locked_special.add(g25_cand)
            continue
        # If variance on seed slots collapses near bg_mad_eff inside g25_cand, it is a fixed header
        seed_mads = [_robust_mad(hp_g[g_mask, s[0]]) for s in seed_slots]
        if max(seed_mads) <= 1.8 * bg_mad_eff:
            locked_special.add(g25_cand)

    return True, sorted(active_slots), z_init, locked_special


def _build_channel_design(
    n_samples: int,
    n_blocks: int,
    z_pkt: NDArray[np.int8],
    active_slots: Sequence[int],
    special_cells: Sequence[tuple[int, int]],
    locked_special_groups: set[int],
    step_specs: Sequence[tuple[int, int]],
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Build compact binary design matrix X(z) for one channel."""
    n_group = 2 * n_blocks
    idx = np.arange(n_samples, dtype=np.int64)
    slot = idx % n_group
    pkt = idx // n_blocks
    grp = idx // n_group
    g25 = grp % SUPERFRAME_GROUPS
    is_locked = (
        np.isin(g25, list(locked_special_groups))
        if locked_special_groups
        else np.zeros(n_samples, dtype=np.bool_)
    )

    cols: list[NDArray[np.float64]] = []
    # 1. Static mod-2B offsets (n_group - 1 parameters; last slot fixed at 0)
    for s in range(n_group - 1):
        col = np.zeros(n_samples, dtype=np.float64)
        col[slot == s] = 1.0
        cols.append(col)
    b_start = len(cols)

    # 2. Packet-level switching offsets b_s * z_p on non-locked groups
    z_samp = z_pkt[np.minimum(pkt, len(z_pkt) - 1)].astype(np.float64)
    non_locked = ~is_locked
    for s in active_slots:
        col = np.zeros(n_samples, dtype=np.float64)
        m = non_locked & (slot == s)
        col[m] = z_samp[m]
        cols.append(col)
    b_end = len(cols)

    # 3. Statistically triggered (g25, slot) super-frame header cells
    for g_val, s_val in special_cells:
        col = np.zeros(n_samples, dtype=np.float64)
        col[(g25 == g_val) & (slot == s_val)] = 1.0
        cols.append(col)

    # 4. Auto-detected single-step changepoints (cp_group, slot)
    for cp_grp, s_val in step_specs:
        col = np.zeros(n_samples, dtype=np.float64)
        col[(grp >= cp_grp) & (slot == s_val) & non_locked] = 1.0
        cols.append(col)

    X = np.column_stack(cols) if cols else np.zeros((n_samples, 0), dtype=np.float64)
    meta = {"b_start": b_start, "b_end": b_end, "active_slots": list(active_slots)}
    return X, meta


def _fit_gls_ar_single(
    y_hp: NDArray[np.float64],
    X_tilde: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    ar_order: int,
    warmup: int,
    startup: int,
    n_inner: int = 3,
    w_init: NDArray[np.float64] | None = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
]:
    """Estimate beta, SE(beta), and AR(order) whitening filter via iterated GLS."""
    fit_mask = valid_mask & (np.arange(len(y_hp)) >= startup)
    if X_tilde.shape[1] == 0:
        empty = np.zeros(0, dtype=np.float64)
        w0 = np.zeros(ar_order, dtype=np.float64)
        return empty, empty, w0, y_hp.copy(), valid_mask.copy()

    if w_init is None:
        beta = np.linalg.lstsq(X_tilde[fit_mask], y_hp[fit_mask], rcond=None)[0]
        e = y_hp - X_tilde @ beta
        w = _yule_walker_segments(e, valid_mask, order=ar_order, startup=startup)
    else:
        w = w_init.copy()
        beta = np.zeros(X_tilde.shape[1], dtype=np.float64)

    usable = np.zeros(len(y_hp), dtype=np.bool_)
    eps = np.zeros(len(y_hp), dtype=np.float64)
    wx_fit = np.zeros((0, X_tilde.shape[1]), dtype=np.float64)
    wy_fit = np.zeros(0, dtype=np.float64)
    for _ in range(n_inner):
        w_filt = np.r_[1.0, -w]
        wy, usable = _whiten_segments(w_filt, y_hp, valid_mask, warmup=warmup)
        wx, _ = _whiten_segments(w_filt, X_tilde, valid_mask, warmup=warmup)
        use_fit = usable & (np.arange(len(y_hp)) >= startup)
        if int(use_fit.sum()) <= X_tilde.shape[1] + 10:
            use_fit = fit_mask
        wx_fit = wx[use_fit]
        wy_fit = wy[use_fit]
        beta = np.linalg.lstsq(wx_fit, wy_fit, rcond=None)[0]
        e = y_hp - X_tilde @ beta
        w = _yule_walker_segments(e, valid_mask, order=ar_order, startup=startup)

    w_filt = np.r_[1.0, -w]
    eps, usable = _whiten_segments(w_filt, y_hp - X_tilde @ beta, valid_mask, warmup=warmup)
    resid_var = float(np.var(wy_fit - wx_fit @ beta)) if wy_fit.size > X_tilde.shape[1] else 0.0
    xtx = wx_fit.T @ wx_fit + 1e-12 * np.eye(X_tilde.shape[1], dtype=np.float64)
    try:
        se_beta = np.sqrt(np.maximum(resid_var * np.diag(np.linalg.inv(xtx)), 0.0))
    except np.linalg.LinAlgError:
        se_beta = np.full(X_tilde.shape[1], np.inf, dtype=np.float64)
    return (
        np.asarray(beta, dtype=np.float64),
        np.asarray(se_beta, dtype=np.float64),
        w,
        eps,
        usable,
    )


def _detect_step_changepoints(
    resid_hp: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    n_group: int,
    sfreq_hz: float,
    locked_special_groups: set[int],
    bg_mad: float,
    startup: int,
) -> list[tuple[int, int]]:
    """Detect statistically significant discontinuous single-step changepoints after g(t)."""
    n_groups = len(resid_hp) // n_group
    if n_groups < 300:
        return []
    m = n_groups * n_group
    r_g = resid_hp[:m].reshape(n_groups, n_group)
    vm_g = valid_mask[:m].reshape(n_groups, n_group)
    g25 = np.arange(n_groups) % SUPERFRAME_GROUPS
    ord_mask = (
        vm_g.all(axis=1)
        & (np.arange(n_groups) * n_group >= startup)
        & (~np.isin(g25, list(locked_special_groups)))
    )
    sub_idx = np.flatnonzero(ord_mask)
    if len(sub_idx) < 250:
        return []

    steps: list[tuple[int, int]] = []
    n_sub = len(sub_idx)
    margin = max(200, int(round(10.0 * sfreq_hz / float(n_group))))
    if n_sub <= 2 * margin + 50:
        return []
    # Center each 2B group by its median across slots to cancel flat HP-filter ringing
    r_centered = r_g - np.median(r_g, axis=1, keepdims=True)
    t_norm = np.linspace(-1.0, 1.0, n_sub, dtype=np.float64)
    vander3 = np.vander(t_norm, 4)
    loc_half_target = max(50, int(round(20.0 * sfreq_hz / float(n_group))))

    for slot in range(n_group):
        vals = r_centered[sub_idx, slot]
        # Clip extreme isolated spikes so a single transient cannot create a false step
        med = float(np.median(vals))
        clip_lim = max(25.0, 6.0 * bg_mad)
        vc = np.clip(vals - med, -clip_lim, clip_lim)
        cs = np.cumsum(np.r_[0.0, vc])
        cs2 = np.cumsum(np.r_[0.0, vc**2])
        sse_total = float(cs2[-1] - (cs[-1] ** 2) / n_sub)
        if sse_total <= 1e-12:
            continue
        # Compare against a cubic smooth-drift baseline so curved drift never triggers a step
        poly_coef = np.linalg.lstsq(vander3, vc, rcond=None)[0]
        sse_poly3 = float(np.sum((vc - vander3 @ poly_coef) ** 2))

        grid = np.arange(margin, n_sub - margin)
        sse_l = cs2[grid] - (cs[grid] ** 2) / grid
        sse_r = (cs2[-1] - cs2[grid]) - ((cs[-1] - cs[grid]) ** 2) / (n_sub - grid)
        sse_sum = sse_l + sse_r
        best_i = int(np.argmin(sse_sum))
        best_k = int(grid[best_i])
        sse_min = float(sse_sum[best_i])
        mean_l = float(cs[best_k] / best_k)
        mean_r = float((cs[-1] - cs[best_k]) / (n_sub - best_k))
        signed_delta = mean_r - mean_l
        delta = abs(signed_delta)
        f_stat = (sse_total - sse_min) / max(sse_min / max(n_sub - 2, 1), 1e-12)
        f_vs_poly3 = (sse_poly3 - sse_min) / max(sse_min / max(n_sub - 5, 1), 1e-12)

        # Require a sharp local jump matching the global step direction and magnitude
        loc_w = min(best_k, n_sub - best_k, loc_half_target)
        loc_jump = float(np.median(vc[best_k : best_k + loc_w]) - np.median(vc[best_k - loc_w : best_k]))
        if (
            delta >= max(2.0, 0.5 * bg_mad)
            and loc_jump * signed_delta > 0.0
            and abs(loc_jump) >= 0.55 * delta
            and f_stat >= 120.0
            and f_vs_poly3 >= 100.0
        ):
            steps.append((int(sub_idx[best_k]), slot))
    return steps


def _local_linear_smooth(
    t_val: NDArray[np.float64],
    y_val: NDArray[np.float64],
    w_val: NDArray[np.float64],
    t_eval: NDArray[np.float64],
    sigma_s: float,
) -> NDArray[np.float64]:
    """Weighted 1D local-linear Gaussian smoother (zero boundary bias at edges)."""
    dt = t_val[None, :] - t_eval[:, None]  # (n_eval, n_val)
    inv_s = 1.0 / max(sigma_s, 1e-4)
    kw = np.exp(-0.5 * (dt * inv_s) ** 2) * w_val[None, :]
    s0 = kw.sum(axis=1)
    s1 = (kw * dt).sum(axis=1)
    s2 = (kw * dt * dt).sum(axis=1)
    det = s0 * s2 - s1 * s1
    good = det > 1e-12 * np.maximum(s0 * s2, 1.0)
    if y_val.ndim == 1:
        sy0 = kw @ y_val
        sy1 = (kw * dt) @ y_val
        return np.where(
            good,
            (s2 * sy0 - s1 * sy1) / np.maximum(det, 1e-18),
            sy0 / np.maximum(s0, 1e-18),
        )
    sy0 = kw @ y_val
    sy1 = (kw * dt) @ y_val
    return np.where(
        good[:, None],
        (s2[:, None] * sy0 - s1[:, None] * sy1) / np.maximum(det[:, None], 1e-18),
        sy0 / np.maximum(s0[:, None], 1e-18),
    )


def _estimate_zero_mean_gain(
    y_resid_after_mean: NDArray[np.float64],
    o_ac: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    sos_hp10: NDArray[np.float64],
    n_group: int,
    sfreq_hz: float,
    sigma_g: float,
    *,
    baseline_gain: float = 1.0,
) -> tuple[NDArray[np.float64], bool]:
    """Estimate 1-DoF adaptive-bandwidth slow scalar gain g(t) for a zero-mean AC carrier."""
    n_samples = len(y_resid_after_mean)
    n_groups = n_samples // n_group
    const_full = np.full(n_samples, baseline_gain, dtype=np.float64)
    if n_groups < 40:
        return const_full, False

    # High-pass y_resid at 10 Hz (estimation only!) to strip steep startup DC ramps while
    # keeping >99.3% of all mod-2B clock harmonics unbiased.
    y_hp10 = _filtfilt_segments(sos_hp10, y_resid_after_mean, valid_mask)
    m = n_groups * n_group
    y_g = y_hp10[:m].reshape(n_groups, n_group)
    y_zm = y_g - y_g.mean(axis=1, keepdims=True)
    t_zm = o_ac[:m].reshape(n_groups, n_group)
    vm_g: NDArray[np.bool_] = np.asarray(
        valid_mask[:m].reshape(n_groups, n_group).all(axis=1),
        dtype=np.bool_,
    )
    weights = np.sum(t_zm**2, axis=1)
    valid_g = vm_g & (weights > 1e-6)
    if int(valid_g.sum()) < 40:
        return const_full, False

    carrier_rms = float(np.median(np.sqrt(weights[valid_g] / float(n_group))))
    if carrier_rms < 0.20:
        return const_full, False

    g_raw = np.full(n_groups, baseline_gain, dtype=np.float64)
    g_raw[valid_g] = np.clip(
        np.sum(y_zm[valid_g] * t_zm[valid_g], axis=1) / weights[valid_g],
        baseline_gain - 3.0,
        baseline_gain + 11.0,
    )
    # Reject broadband glitches via orthogonal residual so genuine high/low-gain epochs stay inliers
    orth_rms = np.sqrt(np.mean((y_zm - g_raw[:, None] * t_zm) ** 2, axis=1))
    rms_med = float(np.median(orth_rms[valid_g]))
    rms_mad = max(_robust_mad(orth_rms[valid_g]), 1e-6)
    inlier = valid_g & (orth_rms < rms_med + 4.5 * rms_mad)
    n_in = int(inlier.sum())
    if n_in < 30:
        return const_full, False

    t_groups = (np.arange(n_groups) * n_group + 0.5 * n_group) / sfreq_hz
    t_val = t_groups[inlier]
    g_val = g_raw[inlier]
    w_val = weights[inlier]
    # Evaluate nested bandwidth F-test on steady-state (t >= 5 s when dur > 20 s) so a brief
    # startup ramp never forces sigma_g = 0.60 s over a 500 s stationary channel (preventing dips!).
    eval_in = (t_val >= 5.0) if (float(t_val[-1] - t_val[0]) > 20.0 and int(np.sum(t_val >= 5.0)) >= 40) else np.ones(n_in, dtype=np.bool_)
    t_eval_in = t_val[eval_in]
    g_eval_in = g_val[eval_in]
    w_eval_in = w_val[eval_in]
    n_eval_in = int(eval_in.sum())
    dur_s = max(float(t_eval_in[-1] - t_eval_in[0]), 1.0)
    trace_factor = (2.0 / math.sqrt(2.0 * math.pi)) - (1.0 / (2.0 * math.sqrt(math.pi)))

    # Adaptive nested F-test from smoothest (12 s) down to sigma_g so stationary/slowly drifting
    # channels never overfit local noise and carve spectral dips around clock harmonics.
    cand_sigmas = sorted({s for s in (12.0, 4.0, 1.5, float(sigma_g)) if s >= float(sigma_g) - 1e-9}, reverse=True)
    ss_0 = float(np.sum(w_eval_in * (g_eval_in - baseline_gain) ** 2))
    if ss_0 <= 1e-12:
        return const_full, False

    chosen_g: NDArray[np.float64] | None = None
    prev_ss = ss_0
    prev_df = 0.0
    for sig_cand in cand_sigmas:
        grid_step = min(0.5, max(0.08, sig_cand / 4.0))
        n_grid = max(2, int(math.ceil((t_groups[-1] - t_groups[0]) / grid_step)) + 1)
        grid_t = np.linspace(t_groups[0], t_groups[-1], n_grid)
        g_grid = _local_linear_smooth(t_val, g_val, w_val, grid_t, sig_cand)
        g_grp = np.interp(t_groups, grid_t, g_grid)
        g_on_eval = g_grp[inlier][eval_in]
        ss_curr = float(np.sum(w_eval_in * (g_eval_in - g_on_eval) ** 2))
        df_curr = max(1.0, trace_factor * dur_s / sig_cand)
        if df_curr >= 0.4 * float(n_eval_in):
            continue
        if chosen_g is None:
            f_0 = ((ss_0 - ss_curr) / df_curr) / max(ss_curr / max(1.0, float(n_eval_in) - df_curr), 1e-12)
            f_crit_0 = 1.0 + 6.0 * math.sqrt(2.0 / max(df_curr, 1.0))
            if f_0 >= f_crit_0 and (ss_0 - ss_curr) / ss_0 >= 0.015:
                chosen_g = g_grp
                prev_ss = ss_curr
                prev_df = df_curr
            else:
                continue
        else:
            df_inc = max(1.0, df_curr - prev_df)
            f_inc = ((prev_ss - ss_curr) / df_inc) / max(ss_curr / max(1.0, float(n_eval_in) - df_curr), 1e-12)
            f_crit_inc = 1.0 + 6.0 * math.sqrt(2.0 / df_inc)
            if f_inc >= f_crit_inc and (prev_ss - ss_curr) / max(prev_ss, 1e-12) >= 0.03:
                w_inc = max(0.0, 1.0 - 1.0 / f_inc)
                chosen_g = chosen_g + w_inc * (g_grp - chosen_g)
                prev_ss = float(np.sum(w_eval_in * (g_eval_in - chosen_g[inlier][eval_in]) ** 2))
                prev_df = df_curr
            else:
                break

    if chosen_g is None:
        return const_full, False

    g_full = np.full(n_samples, baseline_gain, dtype=np.float64)
    g_full[:m] = np.repeat(chosen_g, n_group)
    if m < n_samples:
        g_full[m:] = chosen_g[-1]
    return g_full, True


def _apply_slow_dc_phase_regression(
    y_uv: NDArray[np.float64],
    raw_dc_uv: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    sos_hp10: NDArray[np.float64],
    n_group: int,
    sfreq_hz: float,
    special_groups: set[int],
) -> tuple[NDArray[np.float64], bool]:
    """Optional per-group zero-mean residual regression on 0.5 s smoothed DC voltage."""
    n_samples = len(y_uv)
    n_groups = n_samples // n_group
    if n_groups < 100:
        return y_uv, False

    m = n_groups * n_group
    vm_g: NDArray[np.bool_] = np.asarray(
        valid_mask[:m].reshape(n_groups, n_group).all(axis=1),
        dtype=np.bool_,
    )
    g25 = np.arange(n_groups) % SUPERFRAME_GROUPS
    centers = np.arange(n_group // 2, m, n_group)

    # Compute 0.5 s moving average of raw DC voltage on contiguous valid segments
    win = max(5, int(round(0.5 * sfreq_hz)))
    level_full = np.zeros(n_samples, dtype=np.float64)
    for start, stop in _contiguous_runs(valid_mask):
        seg_len = stop - start
        if seg_len < 16:
            level_full[start:stop] = raw_dc_uv[start:stop]
            continue
        level_full[start:stop] = ndimage.uniform_filter1d(
            raw_dc_uv[start:stop], size=min(win, seg_len)
        )

    y_hp10 = _filtfilt_segments(sos_hp10, y_uv, valid_mask)
    high = y_hp10[:m].reshape(n_groups, n_group)
    high = high - high.mean(axis=1, keepdims=True)
    row_rms = np.sqrt(np.mean(high**2, axis=1))
    valid_base = vm_g & (~np.isin(g25, list(special_groups)))
    if int(valid_base.sum()) < 80:
        return y_uv, False

    rms_med = float(np.median(row_rms[valid_base]))
    rms_mad = max(_robust_mad(row_rms[valid_base]), 1e-6)
    train = valid_base & (row_rms < rms_med + 6.0 * rms_mad)
    if int(train.sum()) < 80:
        return y_uv, False

    lvl = level_full[centers]
    lvl_centered = lvl - float(np.mean(lvl[train]))
    if float(np.std(lvl_centered[train])) < 1.0:
        return y_uv, False
    design = np.column_stack((np.ones(n_groups, dtype=np.float64), lvl_centered))

    coeff = np.linalg.lstsq(design[train], high[train], rcond=None)[0]
    pred_train = design[train] @ coeff
    # Gate strictly on whether the DC-voltage slope improves over the static mean
    mean_train = np.mean(high[train], axis=0, keepdims=True)
    ss_null = float(np.sum((high[train] - mean_train) ** 2))
    ss_res = float(np.sum((high[train] - pred_train) ** 2))
    df1 = n_group - 1
    df2 = max(1, (int(train.sum()) - 2) * (n_group - 1))
    f_stat = ((ss_null - ss_res) / max(df1, 1)) / max(ss_res / df2, 1e-12)
    if f_stat < 12.0:
        return y_uv, False

    lvl_lo = float(np.percentile(lvl_centered[train], 1.0))
    lvl_hi = float(np.percentile(lvl_centered[train], 99.0))
    lvl_span = max(lvl_hi - lvl_lo, 1.0)
    design_apply = np.column_stack(
        (
            np.ones(n_groups, dtype=np.float64),
            np.clip(lvl_centered, lvl_lo - 5.0 * lvl_span, lvl_hi + 5.0 * lvl_span),
        )
    )
    offsets = design_apply @ coeff
    offsets -= offsets.mean(axis=1, keepdims=True)
    out = y_uv.copy()
    valid_m = valid_mask[:m]
    out[:m][valid_m] -= offsets.ravel()[valid_m]
    if m < n_samples:
        tail_valid = valid_mask[m:]
        out[m:][tail_valid] -= offsets[-1, : n_samples - m][tail_valid]
    return out, True


def _apply_slow_slot_drift(
    y_uv: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    sos_hp10: NDArray[np.float64],
    n_group: int,
    sfreq_hz: float,
    special_groups: set[int],
    sigma_drift: float = 12.0,
) -> tuple[NDArray[np.float64], bool]:
    """Per-harmonic nested-F adaptive (static -> sigma_drift) Wiener-shrunk drift."""
    n_samples = len(y_uv)
    n_groups = n_samples // n_group
    if n_groups < 80:
        return y_uv, False

    m = n_groups * n_group
    vm_g: NDArray[np.bool_] = np.asarray(
        valid_mask[:m].reshape(n_groups, n_group).all(axis=1),
        dtype=np.bool_,
    )
    g25 = np.arange(n_groups) % SUPERFRAME_GROUPS
    valid_base = vm_g & (~np.isin(g25, list(special_groups)))
    if int(valid_base.sum()) < 60:
        return y_uv, False

    y_hp10 = _filtfilt_segments(sos_hp10, y_uv, valid_mask)
    high = y_hp10[:m].reshape(n_groups, n_group)
    high = high - high.mean(axis=1, keepdims=True)
    row_rms = np.sqrt(np.mean(high**2, axis=1))
    rms_med = float(np.median(row_rms[valid_base]))
    rms_mad = max(_robust_mad(row_rms[valid_base]), 1e-6)
    inlier = valid_base & (row_rms < rms_med + 4.5 * rms_mad)
    n_in = int(inlier.sum())
    if n_in < 60:
        return y_uv, False

    t_groups = (np.arange(n_groups) * n_group + 0.5 * n_group) / sfreq_hz
    t_val = t_groups[inlier]
    h_val = high[inlier]
    eval_in = (
        (t_val >= 5.0)
        if (float(t_val[-1] - t_val[0]) > 20.0 and int(np.sum(t_val >= 5.0)) >= 60)
        else np.ones(n_in, dtype=np.bool_)
    )
    n_eval = int(eval_in.sum())
    dur_s = max(float(t_val[eval_in][-1] - t_val[eval_in][0]), 1.0)
    trace_factor = (2.0 / math.sqrt(2.0 * math.pi)) - (1.0 / (2.0 * math.sqrt(math.pi)))

    # Smooth strictly at sigma_drift (default 12.0 s -> -42 dB at 0.041 Hz, disjoint from Stage 4d >= 0.02 Hz)
    cand_sigmas = [float(sigma_drift)]
    smooth_by_sig: list[tuple[float, NDArray[np.float64]]] = []
    ones_in = np.ones(n_in, dtype=np.float64)
    for sig in cand_sigmas:
        df_1d = max(1.0, trace_factor * dur_s / sig)
        if df_1d >= 0.25 * float(n_eval):
            continue
        grid_step = min(1.0, max(0.5, sig / 4.0))
        n_grid = max(2, int(math.ceil((t_groups[-1] - t_groups[0]) / grid_step)) + 1)
        grid_t = np.linspace(t_groups[0], t_groups[-1], n_grid)
        d_grid = _local_linear_smooth(t_val, h_val, ones_in, grid_t, sig)
        d_raw = np.column_stack([np.interp(t_groups, grid_t, d_grid[:, s]) for s in range(n_group)])
        d_raw -= d_raw.mean(axis=1, keepdims=True)
        smooth_by_sig.append((sig, d_raw))

    s_idx = np.arange(n_group, dtype=np.float64)
    bases: list[NDArray[np.float64]] = []
    for k in range(1, (n_group + 1) // 2):
        ang = 2.0 * math.pi * float(k) * s_idx / float(n_group)
        norm = math.sqrt(2.0 / float(n_group))
        bases.append(np.column_stack((np.cos(ang) * norm, np.sin(ang) * norm)))
    if n_group % 2 == 0:
        nyq = (((-1.0) ** s_idx) / math.sqrt(float(n_group)))[:, None]
        bases.append(nyq)

    drift_out = np.zeros((n_groups, n_group), dtype=np.float64)
    any_applied = False
    for basis in bases:
        d_dim = float(basis.shape[1])
        h_k = h_val[eval_in] @ basis
        ss_0 = float(np.sum(h_k**2))
        if ss_0 <= 1e-12:
            continue

        chosen_k: NDArray[np.float64] | None = None
        prev_ss = ss_0
        prev_df = 0.0

        # Level 0: pure static residual bias (0.000 Hz BW, df = d_dim) left after g(t)/dc-reg
        mean_k = np.mean(h_k, axis=0, keepdims=True)
        ss_st = float(np.sum((h_k - mean_k) ** 2))
        df2_st = max(1.0, (float(n_eval) - 1.0) * d_dim)
        f_st = ((ss_0 - ss_st) / d_dim) / max(ss_st / df2_st, 1e-12)
        f_crit_st = 1.0 + 6.0 * math.sqrt(2.0 / d_dim)
        if f_st >= f_crit_st and float(np.sqrt(np.mean(mean_k**2))) >= 0.03:
            w_st = max(0.0, 1.0 - 1.0 / f_st)
            chosen_k = np.repeat(w_st * mean_k, n_groups, axis=0)
            prev_ss = float(np.sum((h_k - chosen_k[inlier][eval_in]) ** 2))
            prev_df = d_dim

        # Levels 1..2: nested-F adaptive slow harmonic drift (12.0 s -> 4.0 s) with Wiener shrinkage
        for sig, d_raw in smooth_by_sig:
            d_k_all = d_raw @ basis
            d_k_ev = d_k_all[inlier][eval_in]
            df_curr = max(1.0, trace_factor * dur_s / sig) * d_dim
            df2 = max(1.0, float(n_eval) * d_dim - df_curr)
            ss_curr = float(np.sum((h_k - d_k_ev) ** 2))
            if chosen_k is None:
                if float(np.sqrt(np.mean(d_k_ev**2))) < 0.05:
                    continue
                f_0 = ((ss_0 - ss_curr) / df_curr) / max(ss_curr / df2, 1e-12)
                f_crit_0 = 1.0 + 6.0 * math.sqrt(2.0 / max(df_curr, 1.0))
                if f_0 >= f_crit_0:
                    w_0 = max(0.0, 1.0 - 1.0 / f_0)
                    chosen_k = w_0 * d_k_all
                    prev_ss = float(np.sum((h_k - chosen_k[inlier][eval_in]) ** 2))
                    prev_df = df_curr
            else:
                df_inc = max(1.0, df_curr - prev_df)
                f_inc = ((prev_ss - ss_curr) / df_inc) / max(ss_curr / df2, 1e-12)
                f_crit_inc = 1.0 + 6.0 * math.sqrt(2.0 / df_inc)
                if f_inc >= f_crit_inc:
                    w_inc = max(0.0, 1.0 - 1.0 / f_inc)
                    chosen_k = chosen_k + w_inc * (d_k_all - chosen_k)
                    prev_ss = float(np.sum((h_k - chosen_k[inlier][eval_in]) ** 2))
                    prev_df = df_curr
                else:
                    break

        if chosen_k is not None:
            drift_out += chosen_k @ basis.T
            any_applied = True

    if not any_applied:
        return y_uv, False

    drift_out -= drift_out.mean(axis=1, keepdims=True)
    out = y_uv.copy()
    valid_m = valid_mask[:m]
    out[:m][valid_m] -= drift_out.ravel()[valid_m]
    if m < n_samples:
        tail_valid = valid_mask[m:]
        out[m:][tail_valid] -= drift_out[-1, : n_samples - m][tail_valid]
    return out, True


def _repair_superframe_carrier_dropouts(
    y_uv: NDArray[np.float64],
    o_static_no_sp: NDArray[np.float64],
    g_ac: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    sos_hp10: NDArray[np.float64],
    n_blocks: int,
    sp_groups: set[int],
    bg_mad: float,
) -> tuple[NDArray[np.float64], bool]:
    """Gated 1-DoF repair for variable-duration mod-50 superframe clock drop-outs."""
    if not sp_groups:
        return y_uv, False
    n_samples = len(y_uv)
    n_pkts = n_samples // n_blocks
    if n_pkts < 200:
        return y_uv, False

    m = n_pkts * n_blocks
    vm_p = valid_mask[:m].reshape(n_pkts, n_blocks).all(axis=1)
    t_p = (g_ac[:m] * o_static_no_sp[:m]).reshape(n_pkts, n_blocks)
    t_p = t_p - t_p.mean(axis=1, keepdims=True)
    tnorm2 = np.sum(t_p**2, axis=1)
    ok_p = vm_p & (tnorm2 > 1e-6)
    if int(ok_p.sum()) < 150:
        return y_uv, False

    med_tnorm = float(np.median(np.sqrt(tnorm2[ok_p])))
    if med_tnorm < 12.0:
        return y_uv, False

    n_sf_pkts = 2 * SUPERFRAME_GROUPS
    edge_set: set[int] = set()
    for g_val in sp_groups:
        for base_p in (2 * g_val, 2 * g_val + 1):
            for off in range(-3, 4):
                edge_set.add((base_p + off) % n_sf_pkts)
    p_mod = np.arange(n_pkts) % n_sf_pkts
    edge_mask = ok_p & np.isin(p_mod, sorted(edge_set))
    mid_mask = ok_p & (~edge_mask)
    if int(edge_mask.sum()) < 20 or int(mid_mask.sum()) < 100:
        return y_uv, False

    y_hp10 = _filtfilt_segments(sos_hp10, y_uv, valid_mask)
    r_p = y_hp10[:m].reshape(n_pkts, n_blocks)
    r_p = r_p - r_p.mean(axis=1, keepdims=True)
    r_rel = np.zeros(n_pkts, dtype=np.float64)
    r_rel[ok_p] = np.sum(r_p[ok_p] * t_p[ok_p], axis=1) / tnorm2[ok_p]

    sig_mid = max(_robust_mad(r_rel[mid_mask]), 1e-4)
    q90_mid = float(np.percentile(np.abs(r_rel[mid_mask]), 90))
    q90_edge = float(np.percentile(np.abs(r_rel[edge_mask]), 90))
    if q90_edge < 1.55 * max(q90_mid, 1e-4) or q90_edge * med_tnorm < max(6.0, 2.0 * bg_mad):
        return y_uv, False

    adj = np.zeros(n_pkts, dtype=np.float64)
    # Inside variable-length superframe burst window: Wiener-shrunk 1-DoF adjustment
    w_edge = np.clip(1.0 - (sig_mid**2) / np.maximum(r_rel**2, 1e-12), 0.0, 1.0)
    adj[edge_mask] = np.clip(w_edge[edge_mask] * r_rel[edge_mask], -1.25, 1.05)
    # Outside window: only extreme intermittent carrier drop-outs (>4*MAD toward zero)
    mid_drop = mid_mask & (r_rel < -4.0 * sig_mid) & (r_rel > -1.45)
    adj[mid_drop] = np.clip(r_rel[mid_drop], -1.25, 0.0)

    corr = (adj[:, None] * t_p).ravel()
    out = y_uv.copy()
    valid_m = valid_mask[:m]
    out[:m][valid_m] -= corr[valid_m]
    return out, True


def _apply_startup_settling_cleaner(
    y_uv: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    sos_hp10: NDArray[np.float64],
    n_group: int,
    sfreq_hz: float,
    special_groups: set[int],
) -> tuple[NDArray[np.float64], bool]:
    """Gated startup settling-mode cleaner restricted strictly to t < 8 s."""
    n_samples = len(y_uv)
    n_groups = n_samples // n_group
    dur_total = float(n_samples) / sfreq_hz
    if dur_total < 20.0 or n_groups < 200:
        return y_uv, False

    m = n_groups * n_group
    vm_g: NDArray[np.bool_] = np.asarray(
        valid_mask[:m].reshape(n_groups, n_group).all(axis=1),
        dtype=np.bool_,
    )
    g25 = np.arange(n_groups) % SUPERFRAME_GROUPS
    ord_g = vm_g & (~np.isin(g25, list(special_groups)))
    t_groups = (np.arange(n_groups) * n_group + 0.5 * n_group) / sfreq_hz

    y_hp10 = _filtfilt_segments(sos_hp10, y_uv, valid_mask)
    high = y_hp10[:m].reshape(n_groups, n_group)
    high = high - high.mean(axis=1, keepdims=True)

    # Evaluate 0.4 s smoothed per-slot RMS on ordinary groups to detect strong startup settling
    ord_idx = np.flatnonzero(ord_g)
    if len(ord_idx) < 120:
        return y_uv, False
    sig_chk = max(3.0, 0.4 * sfreq_hz / float(n_group))
    sm_chk = ndimage.gaussian_filter1d(high[ord_idx], sigma=sig_chk, axis=0)
    rms_chk = np.sqrt(np.mean(sm_chk**2, axis=1))
    t_ord = t_groups[ord_idx]
    t0 = float(t_ord[0])
    dur_active = max(dur_total - t0, 1.0)
    m_start = (t_ord - t0) < 5.5
    m_steady = (t_ord - t0) > min(30.0, 0.25 * dur_active)
    if int(m_start.sum()) < 15 or int(m_steady.sum()) < 80:
        return y_uv, False

    steady_med = float(np.median(rms_chk[m_steady]))
    steady_mad = max(_robust_mad(rms_chk[m_steady]), 1e-4)
    peak_start = float(np.max(rms_chk[m_start]))
    if peak_start < max(3.5, steady_med + 6.0 * steady_mad, 2.5 * steady_med):
        return y_uv, False

    # Follow contiguous elevated startup decay from t0 up to min(25 s, 15% of active recording)
    max_tail_s = t0 + min(25.0, 0.15 * dur_active)
    elev = (t_ord <= max_tail_s) & (rms_chk > steady_med + 3.0 * steady_mad)
    if not np.any(elev):
        return y_uv, False
    elev_idx = np.flatnonzero(elev)
    t_end = float(t_ord[elev_idx[0]])
    for k_i in elev_idx[1:]:
        if float(t_ord[k_i]) - t_end <= 2.0:
            t_end = float(t_ord[k_i])
        else:
            break
    t_end = min(max_tail_s, max(t_end, t0 + 1.0))
    t_taper_end = min(t_end + 1.5, t0 + 0.2 * dur_active)

    fit_mask = ord_g & (t_groups <= t_taper_end + 2.0)
    if int(fit_mask.sum()) < 25:
        return y_uv, False
    t_fit = np.asarray(t_groups[fit_mask], dtype=np.float64)
    h_fit = np.asarray(high[fit_mask], dtype=np.float64)
    eval_mask = (t_groups >= t0 - 0.5) & (t_groups <= t_taper_end)
    eval_idx = np.flatnonzero(eval_mask)
    if eval_idx.size == 0:
        return y_uv, False
    t_eval = np.asarray(t_groups[eval_idx], dtype=np.float64)
    d_start = _local_linear_smooth(t_fit, h_fit, np.ones(len(t_fit), dtype=np.float64), t_eval, 0.35)
    d_start -= d_start.mean(axis=1, keepdims=True)

    # Smooth cosine taper to identically zero over [t_end, t_taper_end]
    taper = np.ones(len(t_eval), dtype=np.float64)
    t_span = max(t_taper_end - t_end, 1e-3)
    in_taper = t_eval > t_end
    taper[in_taper] = 0.5 * (1.0 + np.cos(math.pi * np.clip((t_eval[in_taper] - t_end) / t_span, 0.0, 1.0)))
    d_start *= taper[:, None]

    corr_g = np.zeros((n_groups, n_group), dtype=np.float64)
    corr_g[eval_idx] = d_start
    out = y_uv.copy()
    valid_m = valid_mask[:m]
    out[:m][valid_m] -= corr_g.ravel()[valid_m]
    return out, True


def _detect_and_repair_periodic_2s_spikes(
    data_uv: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    sfreq_hz: float,
    startup: int,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Auto-detect periodic ~2 s whole-IPG glitch train and interpolate strictly inside +-15 ms."""
    n_ch, n_samples = data_uv.shape
    out = data_uv.copy()
    devs = np.zeros_like(data_uv)
    mads = np.zeros(n_ch, dtype=np.float64)

    for ci in range(n_ch):
        for start, stop in _contiguous_runs(valid_mask):
            if stop - start <= 25:
                continue
            seg = out[ci, start:stop]
            devs[ci, start:stop] = seg - ndimage.median_filter(seg, size=21)
        eval_m = valid_mask & (np.arange(n_samples) >= startup)
        mads[ci] = max(_robust_mad(devs[ci, eval_m]), 1e-6)

    # Build multi-channel impulse indicator strictly away from segment edges
    inner_valid = np.zeros(n_samples, dtype=np.bool_)
    edge_pad = 15
    for start, stop in _contiguous_runs(valid_mask):
        s = max(start + edge_pad, startup)
        e = stop - edge_pad
        if e > s:
            inner_valid[s:e] = True

    # Strong impulse mask for clean period search: either >=1 channel >4.5*MAD
    # or >=2 channels simultaneously >3.5*MAD (rejects single-channel Gaussian tails)
    strong_hits = np.sum(np.abs(devs) > 4.5 * mads[:, None], axis=0)
    coinc_hits = np.sum(np.abs(devs) > 3.5 * mads[:, None], axis=0)
    imp_score = strong_hits + np.where(coinc_hits >= 2, coinc_hits, 0)
    imp_score[~inner_valid] = 0
    hit_idx = np.flatnonzero(imp_score >= 1)
    if hit_idx.size < 10 or n_samples / sfreq_hz < 20.0:
        return out, {"detected": False, "interpolated_samples": 0}

    weights = np.minimum(imp_score[hit_idx].astype(np.float64), float(2 * n_ch))
    # Center indices at n_mid so period and phase estimates are orthogonal
    n_mid = 0.5 * float(n_samples)
    d_idx = hit_idx.astype(np.float64) - n_mid
    n_cycles = max(10.0, float(n_samples) / (2.0 * sfreq_hz))

    # Multi-harmonic comb Rayleigh search (h=1..5) around 2.00 s for sharp impulse alignment
    p_lo = 1.96 * sfreq_hz
    p_hi = 2.04 * sfreq_hz
    dp_coarse = min(0.02, 2.0 / n_cycles)
    periods_coarse = np.arange(p_lo, p_hi + dp_coarse, dp_coarse, dtype=np.float64)
    base_ang = (2.0 * np.pi * d_idx[:, None]) / periods_coarse[None, :]
    comb_power = np.zeros(len(periods_coarse), dtype=np.float64)
    phasor1 = weights @ np.exp(1j * base_ang)
    comb_power += np.abs(phasor1)
    for h_idx in (2, 3, 4, 5):
        comb_power += np.abs(weights @ np.exp(1j * (float(h_idx) * base_ang)))
    best_ci = int(np.argmax(comb_power))
    best_p_coarse = float(periods_coarse[best_ci])
    mid_phase_c = float((np.angle(phasor1[best_ci]) % (2.0 * np.pi)) / (2.0 * np.pi) * best_p_coarse)

    # Fine 2D refinement maximizing narrow +-6 ms Gaussian pulse alignment score
    sigma_align = max(1.5, 0.006 * sfreq_hz)
    dp_fine = min(0.005, 0.4 / n_cycles)
    p_span = max(0.25, 4.0 * dp_coarse)
    periods_fine = np.arange(best_p_coarse - p_span, best_p_coarse + p_span + dp_fine, dp_fine, dtype=np.float64)
    phase_offsets = np.arange(-20.0, 20.5, 0.5, dtype=np.float64)
    best_score = -1.0
    best_p = best_p_coarse
    best_mid_phase = mid_phase_c
    for p_cand in periods_fine:
        rel_p = (d_idx - mid_phase_c + 0.5 * p_cand) % p_cand - 0.5 * p_cand
        diff_mat = rel_p[:, None] - phase_offsets[None, :]
        diff_mat = ((diff_mat + 0.5 * p_cand) % p_cand) - 0.5 * p_cand
        scores = weights @ np.exp(-0.5 * (diff_mat / sigma_align) ** 2)
        bi = int(np.argmax(scores))
        sc = float(scores[bi])
        if sc > best_score:
            best_score = sc
            best_p = float(p_cand)
            best_mid_phase = float((mid_phase_c + phase_offsets[bi]) % p_cand)

    best_phase_samp = float((n_mid + best_mid_phase) % best_p)

    # Verify periodic gate enrichment (+-18 ms window, ~1.8% of recording)
    half_gate = 0.018 * sfreq_hz
    idx_all = np.arange(n_samples, dtype=np.float64)
    dist_samp = np.abs(((idx_all - best_phase_samp + 0.5 * best_p) % best_p) - 0.5 * best_p)
    gate = inner_valid & (dist_samp <= half_gate)
    bg = inner_valid & (~gate)
    if int(gate.sum()) < 20 or int(bg.sum()) < 100:
        return out, {"detected": False, "interpolated_samples": 0}

    gate_rate = float(np.mean(imp_score[gate] >= 1))
    bg_rate = float(np.mean(imp_score[bg] >= 1))
    enrichment = gate_rate / max(bg_rate, 1e-6)
    gate_hits = int(np.sum(imp_score[gate] >= 1))
    if enrichment < 4.0 or gate_hits < 10:
        return out, {
            "detected": False,
            "enrichment": enrichment,
            "interpolated_samples": 0,
        }

    # Interpolate isolated 1-3 sample >4*MAD (or <=4 sample >6*MAD) spikes strictly inside the gate
    total_interp = 0
    per_ch_interp: list[int] = []
    for ci in range(n_ch):
        spike_mask = gate & (np.abs(devs[ci]) > 4.0 * mads[ci])
        ch_count = 0
        for s, e in _contiguous_runs(spike_mask):
            run_len = e - s
            max_z = float(np.max(np.abs(devs[ci, s:e])) / mads[ci])
            if (
                (run_len <= 3 or (run_len <= 4 and max_z > 6.0))
                and s > 0
                and e < n_samples
                and valid_mask[s - 1]
                and valid_mask[e]
            ):
                out[ci, s:e] = np.interp(
                    np.arange(s, e, dtype=np.float64),
                    [float(s - 1), float(e)],
                    [out[ci, s - 1], out[ci, e]],
                )
                ch_count += run_len
        per_ch_interp.append(ch_count)
        total_interp += ch_count

    return out, {
        "detected": True,
        "period_samples": best_p,
        "period_s": best_p / sfreq_hz,
        "phase_samples": best_phase_samp,
        "enrichment": enrichment,
        "interpolated_samples": total_interp,
        "per_channel_interpolated": per_ch_interp,
    }


def _detect_whitened_pca_switching(
    y_hp05: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    n_blocks: int,
    ar_order: int,
    warmup: int,
    startup: int,
    locked_special_groups: set[int],
) -> tuple[bool, list[int], NDArray[np.int8], NDArray[np.float64], float]:
    """Detect residual discrete slot-locked switching via AR(40)-whitened packet PCA."""
    n_group = 2 * n_blocks
    n_samples = len(y_hp05)
    n_pkts = n_samples // n_blocks
    n_groups = n_samples // n_group
    z_init = np.zeros(n_pkts, dtype=np.int8)
    empty_e = np.zeros((n_groups, n_group), dtype=np.float64)
    if n_groups < 80:
        return False, [], z_init, empty_e, 0.0

    w = _yule_walker_segments(y_hp05, valid_mask, order=ar_order, startup=startup)
    eps, usable = _whiten_segments(np.r_[1.0, -w], y_hp05, valid_mask, warmup=warmup)
    m = n_groups * n_group
    eg = eps[:m].reshape(n_groups, n_group)
    ug = usable[:m].reshape(n_groups, n_group).all(axis=1)
    g25 = np.arange(n_groups) % SUPERFRAME_GROUPS
    excl = set(locked_special_groups)
    for g_sp in locked_special_groups:
        excl.add((g_sp - 1) % SUPERFRAME_GROUPS)
        excl.add((g_sp + 1) % SUPERFRAME_GROUPS)
    ord_m = ug & (np.arange(n_groups) * n_group >= startup) & (~np.isin(g25, sorted(excl)))
    if int(ord_m.sum()) < 80:
        return False, [], z_init, empty_e, 0.0

    e_all = eg - np.median(eg[ord_m], axis=0, keepdims=True)
    e_ord = e_all[ord_m]
    slot_mads = np.array([_robust_mad(e_ord[:, s]) for s in range(n_group)], dtype=np.float64)
    base_mad = max(float(np.percentile(slot_mads, 30)), 1e-3)
    e_clip = np.clip(e_ord, -12.0 * base_mad, 12.0 * base_mad)
    slot_vars = np.var(e_clip, axis=0)
    base_var = max(float(np.percentile(slot_vars, 30)), 1e-6)
    base_sd = math.sqrt(base_var)

    half_triggers: dict[int, NDArray[np.bool_]] = {}
    for h in (0, 1):
        eh = e_clip[:, h * n_blocks : (h + 1) * n_blocks]
        evals, evecs = np.linalg.eigh(np.cov(eh.T))
        vr = float(evals[-1]) / base_var
        if vr < 1.50:
            continue
        ev = evecs[:, -1]
        pc_ord = eh @ ev
        sep, mf, r2, thr, _ = _cluster_1d_robust(pc_ord)
        best_thr = thr
        best_pos = True
        # Require strict bimodality (r2 >= 0.68 exceeds unimodal Gaussian 2/pi = 0.637).
        found = vr >= 1.55 and r2 >= 0.68 and mf >= 0.025 and sep >= 2.2 * base_sd
        if not found:
            for sign_pos in (True, False):
                v = pc_ord if sign_pos else -pc_ord
                m_tail = v > 3.8 * base_sd
                cnt = int(m_tail.sum())
                if cnt < 20 or cnt > int(0.35 * len(v)):
                    continue
                c0 = float(np.median(v[~m_tail]))
                c1 = float(np.median(v[m_tail]))
                mk = np.abs(v - c1) < np.abs(v - c0)
                for _ in range(8):
                    if int(mk.sum()) < 15 or int((~mk).sum()) < 20:
                        break
                    c0 = float(np.median(v[~mk]))
                    c1 = float(np.median(v[mk]))
                    mk = np.abs(v - c1) < np.abs(v - c0)
                sep_m = abs(c1 - c0)
                t_mad = _robust_mad(v[mk]) if int(mk.sum()) >= 15 else np.inf
                mid = 0.5 * (c0 + c1)
                bw = max(0.5 * base_sd, 0.15 * sep_m)
                n_mid = int(np.sum(np.abs(v - mid) <= bw))
                n_core = int(np.sum(np.abs(v - c1) <= bw))
                v_ratio = float(n_mid) / float(max(n_core, 1))
                if (
                    sep_m >= 3.5 * base_sd
                    and int(mk.sum()) >= 20
                    and t_mad <= 0.42 * sep_m
                    and v_ratio <= 1.35
                ):
                    found = True
                    best_thr = mid
                    best_pos = sign_pos
                    break
        if found:
            pc_all = e_all[:, h * n_blocks : (h + 1) * n_blocks] @ ev
            half_triggers[h] = (pc_all > best_thr) if best_pos else (pc_all < -best_thr)

    if not half_triggers:
        return False, [], z_init, e_all, base_mad

    for g_idx in range(n_groups):
        for h in (0, 1):
            pp = 2 * g_idx + h
            if pp >= n_pkts:
                continue
            mask_h = half_triggers[h] if h in half_triggers else half_triggers[1 - h]
            z_init[pp] = 1 if mask_h[g_idx] else 0

    act_slots: list[int] = []
    for s in range(n_group):
        h = s // n_blocks
        st = z_init[h : 2 * n_groups : 2][ord_m]
        m1 = st == 1
        m0 = st == 0
        if int(m1.sum()) < 15 or int(m0.sum()) < 15:
            continue
        diff = abs(float(np.median(e_ord[m1, s]) - np.median(e_ord[m0, s])))
        se = 1.2533 * base_mad * math.sqrt(1.0 / m1.sum() + 1.0 / m0.sum())
        if diff >= max(0.5, 0.25 * base_mad) and diff / max(se, 1e-6) >= 6.0:
            act_slots.append(s)

    if not act_slots:
        return False, [], np.zeros(n_pkts, dtype=np.int8), e_all, base_mad
    return True, sorted(act_slots), z_init, e_all, base_mad


def _run_switching_cluster_pass(
    y_hp05: NDArray[np.float64],
    valid_sample_mask: NDArray[np.bool_],
    sos_hp05: NDArray[np.float64],
    n_samples: int,
    n_blocks: int,
    ar_order: int,
    warmup: int,
    startup: int,
    cluster: list[int],
    z_init_by_ch: list[NDArray[np.int8]],
    active_slots_by_ch: list[list[int]],
    special_cells_by_ch: list[list[tuple[int, int]]],
    locked_special_by_ch: list[set[int]],
    *,
    include_static: bool = True,
) -> tuple[
    dict[int, NDArray[np.float64]],
    dict[int, NDArray[np.float64]],
    dict[int, NDArray[np.float64]],
    dict[int, NDArray[np.float64]],
    dict[int, set[int]],
    dict[int, list[int]],
    NDArray[np.int8],
]:
    """Run joint multivariate AR(40)-GLS + packet LLR / excess-persistence Viterbi + backward warmup."""
    n_group = 2 * n_blocks
    n_pkts = n_samples // n_blocks
    m_c = len(cluster)
    z_pkt = z_init_by_ch[cluster[0]].copy()
    if m_c > 1:
        z_votes = np.mean([z_init_by_ch[ci] for ci in cluster], axis=0)
        z_pkt = (z_votes >= 0.5).astype(np.int8)

    union_locked: set[int] = set()
    for ci in cluster:
        union_locked |= locked_special_by_ch[ci]

    # Test ALL n_group slots via exact y_hp05 AR(40)-GLS t-stats so weaker genuine
    # switching slots are retained while HP-35Hz ringing false positives are pruned.
    all_slots_cand = list(range(n_group))
    for ci in cluster:
        X_pre, meta_pre = _build_channel_design(
            n_samples,
            n_blocks,
            z_pkt,
            all_slots_cand,
            special_cells_by_ch[ci] if include_static else [],
            union_locked,
            [],
        )
        X_t_pre = _filtfilt_segments(sos_hp05, X_pre, valid_sample_mask)
        b_pre, se_pre, _, _, _ = _fit_gls_ar_single(
            y_hp05[ci],
            X_t_pre,
            valid_sample_mask,
            ar_order=ar_order,
            warmup=warmup,
            startup=startup,
            n_inner=2,
        )
        b_s, b_e = meta_pre["b_start"], meta_pre["b_end"]
        pruned_slots = [
            slot_val
            for k_i, slot_val in enumerate(all_slots_cand)
            if abs(float(b_pre[b_s + k_i])) >= max(0.4, 6.0 * float(se_pre[b_s + k_i]))
        ]
        if pruned_slots:
            active_slots_by_ch[ci] = pruned_slots
        if include_static:
            pruned_sp = [
                cell
                for k_i, cell in enumerate(special_cells_by_ch[ci])
                if (
                    abs(float(b_pre[b_e + k_i])) >= max(1.5, 4.5 * float(se_pre[b_e + k_i]))
                    or (cell[0] in union_locked and cell[1] in active_slots_by_ch[ci])
                )
            ]
            special_cells_by_ch[ci] = sorted(set(pruned_sp))

    union_halves = {s // n_blocks for ci in cluster for s in active_slots_by_ch[ci]}
    valid_runs = _contiguous_runs(valid_sample_mask)
    updatable_pkts: list[tuple[int, int, int, int]] = []
    warmup_pkts: list[tuple[int, int, int, int]] = []
    for run_start, run_stop in valid_runs:
        first_p = int(math.ceil(run_start / n_blocks))
        last_p = min(n_pkts, run_stop // n_blocks)
        for pp in range(first_p, last_p):
            s = pp * n_blocks
            e = s + n_blocks
            half = pp % 2
            g25_val = (pp // 2) % SUPERFRAME_GROUPS
            if half not in union_halves or g25_val in union_locked:
                continue
            if s >= run_start + warmup:
                updatable_pkts.append((pp, s, e, run_stop))
            else:
                warmup_pkts.append((pp, s, e, run_start))

    w_list: list[NDArray[np.float64] | None] = [None] * m_c
    beta_list: list[NDArray[np.float64]] = []
    meta_list: list[dict[str, Any]] = []
    X_list: list[NDArray[np.float64]] = []
    flips_history: list[int] = []
    inv_cov = np.eye(m_c, dtype=np.float64)

    for _outer in range(10):
        X_list = []
        meta_list = []
        beta_list = []
        eps_mat = np.zeros((m_c, n_samples), dtype=np.float64)
        usable_common = np.ones(n_samples, dtype=np.bool_)

        for idx_c, ci in enumerate(cluster):
            X_c, meta_c = _build_channel_design(
                n_samples,
                n_blocks,
                z_pkt,
                active_slots_by_ch[ci],
                special_cells_by_ch[ci] if include_static else [],
                union_locked,
                [],
            )
            X_t = _filtfilt_segments(sos_hp05, X_c, valid_sample_mask)
            beta_c, _, w_c, eps_c, use_c = _fit_gls_ar_single(
                y_hp05[ci],
                X_t,
                valid_sample_mask,
                ar_order=ar_order,
                warmup=warmup,
                startup=startup,
                n_inner=3,
                w_init=w_list[idx_c],
            )
            X_list.append(X_c)
            meta_list.append(meta_c)
            beta_list.append(beta_c)
            w_list[idx_c] = w_c
            eps_mat[idx_c] = eps_c
            usable_common &= use_c

        cov_mask = usable_common & (np.arange(n_samples) >= startup)
        E_fit = eps_mat[:, cov_mask]
        e_norm = np.sqrt(np.mean(E_fit**2, axis=0))
        e_med = float(np.median(e_norm))
        e_mad = max(_robust_mad(e_norm), 1e-6)
        cov_ok = e_norm < e_med + 6.0 * e_mad
        if int(cov_ok.sum()) > 50:
            E_fit = E_fit[:, cov_ok]
        cov_mat = np.asarray(np.atleast_2d(np.cov(E_fit)), dtype=np.float64) + 1e-6 * np.eye(m_c, dtype=np.float64)
        inv_cov = np.asarray(np.linalg.inv(cov_mat), dtype=np.float64)

        full_win = n_blocks + ar_order
        kernels: dict[int, NDArray[np.float64]] = {}
        for half in (0, 1):
            K_h = np.zeros((m_c, full_win), dtype=np.float64)
            for idx_c, ci in enumerate(cluster):
                b_vals = beta_list[idx_c][meta_list[idx_c]["b_start"] : meta_list[idx_c]["b_end"]]
                u_loc = np.zeros(full_win, dtype=np.float64)
                for b_val, slot_val in zip(b_vals, meta_list[idx_c]["active_slots"]):
                    if slot_val // n_blocks == half:
                        u_loc[slot_val % n_blocks] = b_val
                w_curr = w_list[idx_c]
                w_vec = np.zeros(ar_order, dtype=np.float64) if w_curr is None else w_curr
                K_h[idx_c] = signal.lfilter(np.r_[1.0, -w_vec], [1.0], u_loc)
            kernels[half] = K_h

        quad_full = {
            h: 0.5 * float(np.sum(inv_cov * (kernels[h] @ kernels[h].T)))
            for h in (0, 1)
        }
        inv_cov_K = {h: inv_cov @ kernels[h] for h in (0, 1)}

        # Excess-persistence lag-1 Markov test relative to i.i.d. transition rate 2*q*(1-q):
        # sparse independent bursts have low p_between purely from low occupancy and must use LLR.
        n_up = len(updatable_pkts)
        between_flips = 0
        between_cnt = 0
        within_flips = 0
        within_cnt = 0
        q_occ = float(np.mean([int(z_pkt[p[0]]) for p in updatable_pkts])) if n_up else 0.0
        iid_rate = 2.0 * q_occ * (1.0 - q_occ)
        for i_u in range(1, n_up):
            pp_prev = updatable_pkts[i_u - 1][0]
            pp_curr = updatable_pkts[i_u][0]
            if pp_curr == pp_prev + 1:
                if (pp_prev % 2 == 0) and (pp_curr % 2 == 1):
                    within_cnt += 1
                    if z_pkt[pp_curr] != z_pkt[pp_prev]:
                        within_flips += 1
                else:
                    between_cnt += 1
                    if z_pkt[pp_curr] != z_pkt[pp_prev]:
                        between_flips += 1
        p_between = (between_flips / between_cnt) if between_cnt > 50 else 0.5
        p_within = (within_flips / within_cnt) if within_cnt > 50 else 0.5
        r1_between = 1.0 - p_between / max(iid_rate, 1e-6)
        use_viterbi = between_cnt > 50 and iid_rate > 0.04 and r1_between > 0.45

        flips = 0
        if use_viterbi and n_up > 1:
            llrs = np.zeros(n_up, dtype=np.float64)
            for i_u, (pp, s, _e, run_stop) in enumerate(updatable_pkts):
                half = pp % 2
                L_win = min(run_stop - s, full_win)
                K_loc = kernels[half][:, :L_win]
                eps_seg = eps_mat[:, s : s + L_win]
                old_z = int(z_pkt[pp])
                eps0 = eps_seg + old_z * K_loc if old_z else eps_seg
                if L_win == full_win:
                    llrs[i_u] = float(np.sum(inv_cov_K[half] * eps0)) - quad_full[half]
                else:
                    icK = inv_cov @ K_loc
                    llrs[i_u] = float(np.sum(icK * eps0)) - 0.5 * float(np.sum(icK * K_loc))
            pb_c = float(np.clip(p_between, 1e-4, 0.49))
            pw_c = float(np.clip(p_within, 1e-4, 0.49))
            pen_b = math.log((1.0 - pb_c) / pb_c)
            r1_within = 1.0 - p_within / max(iid_rate, 1e-6)
            pen_w = math.log((1.0 - pw_c) / pw_c) if r1_within > 0.30 else 0.0
            dp0 = 0.0
            dp1 = float(llrs[0])
            back = np.zeros((n_up, 2), dtype=np.int8)
            for i_u in range(1, n_up):
                pp_prev = updatable_pkts[i_u - 1][0]
                pp_curr = updatable_pkts[i_u][0]
                if pp_curr == pp_prev + 1:
                    pen = pen_w if (pp_prev % 2 == 0 and pp_curr % 2 == 1) else pen_b
                elif pp_curr - pp_prev <= 6:
                    pen = pen_b
                else:
                    pen = 0.0
                c00 = dp0
                c10 = dp1 - pen
                if c00 >= c10:
                    n0 = c00
                    back[i_u, 0] = 0
                else:
                    n0 = c10
                    back[i_u, 0] = 1
                c01 = dp0 - pen
                c11 = dp1
                if c11 >= c01:
                    n1 = c11 + float(llrs[i_u])
                    back[i_u, 1] = 1
                else:
                    n1 = c01 + float(llrs[i_u])
                    back[i_u, 1] = 0
                mx = max(n0, n1)
                dp0, dp1 = n0 - mx, n1 - mx
            z_path = np.zeros(n_up, dtype=np.int8)
            z_path[-1] = 1 if dp1 >= dp0 else 0
            for i_u in range(n_up - 2, -1, -1):
                z_path[i_u] = back[i_u + 1, z_path[i_u + 1]]
            for i_u, (pp, _s, _e, _rs) in enumerate(updatable_pkts):
                new_z = int(z_path[i_u])
                if new_z != int(z_pkt[pp]):
                    z_pkt[pp] = new_z
                    flips += 1
        else:
            for pp, s, _e, run_stop in updatable_pkts:
                half = pp % 2
                L_win = min(run_stop - s, full_win)
                K_loc = kernels[half][:, :L_win]
                eps_seg = eps_mat[:, s : s + L_win]
                old_z = int(z_pkt[pp])
                eps0 = eps_seg + old_z * K_loc if old_z else eps_seg
                if L_win == full_win:
                    llr = float(np.sum(inv_cov_K[half] * eps0)) - quad_full[half]
                else:
                    icK = inv_cov @ K_loc
                    llr = float(np.sum(icK * eps0)) - 0.5 * float(np.sum(icK * K_loc))
                new_z = 1 if llr > 0.0 else 0
                if new_z != old_z:
                    z_pkt[pp] = new_z
                    eps_mat[:, s : s + L_win] = eps0 - new_z * K_loc
                    flips += 1

        flips_history.append(flips)
        if flips == 0:
            break

    # Backward AR(40) LLR pass for initial warmup packets
    if warmup_pkts:
        eps_rev = np.zeros((m_c, n_samples), dtype=np.float64)
        for idx_c, ci in enumerate(cluster):
            w_curr = w_list[idx_c]
            w_vec = np.zeros(ar_order, dtype=np.float64) if w_curr is None else w_curr
            w_filt = np.r_[1.0, -w_vec]
            X_t = _filtfilt_segments(sos_hp05, X_list[idx_c], valid_sample_mask)
            resid_c = y_hp05[ci] - X_t @ beta_list[idx_c]
            for run_start, run_stop in valid_runs:
                if run_stop - run_start <= warmup:
                    continue
                rev_seg = signal.lfilter(w_filt, [1.0], resid_c[run_start:run_stop][::-1])[::-1]
                eps_rev[idx_c, run_start:run_stop] = rev_seg

        for pp, s, e_idx, run_start in reversed(warmup_pkts):
            half = pp % 2
            win_start = max(run_start, s - ar_order)
            L_win = e_idx - win_start
            K_rev = np.zeros((m_c, L_win), dtype=np.float64)
            for idx_c, ci in enumerate(cluster):
                b_vals = beta_list[idx_c][meta_list[idx_c]["b_start"] : meta_list[idx_c]["b_end"]]
                u_loc = np.zeros(L_win, dtype=np.float64)
                for b_val, slot_val in zip(b_vals, meta_list[idx_c]["active_slots"]):
                    if slot_val // n_blocks == half:
                        u_loc[(s - win_start) + (slot_val % n_blocks)] = b_val
                w_curr = w_list[idx_c]
                w_vec = np.zeros(ar_order, dtype=np.float64) if w_curr is None else w_curr
                K_rev[idx_c] = signal.lfilter(np.r_[1.0, -w_vec], [1.0], u_loc[::-1])[::-1]
            eps_seg = eps_rev[:, win_start:e_idx]
            old_z = int(z_pkt[pp])
            eps0 = eps_seg + old_z * K_rev if old_z else eps_seg
            icK = inv_cov @ K_rev
            llr = float(np.sum(icK * eps0)) - 0.5 * float(np.sum(icK * K_rev))
            new_z = 1 if llr > 0.0 else 0
            if new_z != old_z:
                z_pkt[pp] = new_z
                eps_rev[:, win_start:e_idx] = eps0 - new_z * K_rev

    o_gls_d: dict[int, NDArray[np.float64]] = {}
    o_st_d: dict[int, NDArray[np.float64]] = {}
    o_sw_d: dict[int, NDArray[np.float64]] = {}
    w_d: dict[int, NDArray[np.float64]] = {}
    lock_d: dict[int, set[int]] = {}
    fl_d: dict[int, list[int]] = {}

    idx_s = np.arange(n_samples, dtype=np.int64)
    slot_s = idx_s % n_group
    pkt_s = np.minimum(idx_s // n_blocks, len(z_pkt) - 1)
    g25_s = (idx_s // n_group) % SUPERFRAME_GROUPS
    non_lock_s = ~np.isin(g25_s, list(union_locked)) if union_locked else np.ones(n_samples, dtype=np.bool_)
    z_pm_s = np.where(z_pkt[pkt_s] == 1, 1.0, -1.0)

    for idx_c, ci in enumerate(cluster):
        X_c, meta_c = _build_channel_design(
            n_samples,
            n_blocks,
            z_pkt,
            active_slots_by_ch[ci],
            special_cells_by_ch[ci] if include_static else [],
            union_locked,
            [],
        )
        X_t = _filtfilt_segments(sos_hp05, X_c, valid_sample_mask)
        beta_c, _, w_c, _, _ = _fit_gls_ar_single(
            y_hp05[ci],
            X_t,
            valid_sample_mask,
            ar_order=ar_order,
            warmup=warmup,
            startup=startup,
            n_inner=2,
            w_init=w_list[idx_c],
        )
        o_gls_d[ci] = X_c @ beta_c
        o_st_d[ci] = X_c[:, : n_group - 1] @ beta_c[: n_group - 1]
        b_s = meta_c["b_start"]
        o_sw_sym = np.zeros(n_samples, dtype=np.float64)
        for k_i, slot_val in enumerate(active_slots_by_ch[ci]):
            m_sl = non_lock_s & (slot_s == slot_val)
            o_sw_sym[m_sl] = 0.5 * float(beta_c[b_s + k_i]) * z_pm_s[m_sl]
        o_sw_d[ci] = o_sw_sym
        w_d[ci] = w_c
        lock_d[ci] = set(union_locked)
        fl_d[ci] = flips_history
    return o_gls_d, o_st_d, o_sw_d, w_d, lock_d, fl_d, z_pkt


def _apply_whitened_slot_anisotropy_floor_match(
    y_uv: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    sos_hp05: NDArray[np.float64],
    n_blocks: int,
    ar_order: int,
    warmup: int,
    startup: int,
    locked_special_groups: set[int],
    *,
    sfreq_hz: float = 418.4,
) -> tuple[NDArray[np.float64], bool]:
    """20D colored quiet-slot Toeplitz floor matcher on HP48 with inter-harmonic stationarity gate."""
    del sos_hp05, ar_order, warmup
    n_group = 2 * n_blocks
    n_samples = len(y_uv)
    n_groups = n_samples // n_group
    guard_cut_hz = min(48.0, 0.31 * sfreq_hz)
    if n_groups < 100 or guard_cut_hz <= 5.0 or guard_cut_hz >= 0.45 * sfreq_hz:
        return y_uv, False

    m = n_groups * n_group
    vg = valid_mask[:m].reshape(n_groups, n_group).all(axis=1)
    g25 = np.arange(n_groups) % SUPERFRAME_GROUPS
    sp_sorted = sorted(locked_special_groups)
    ord_m = vg & (np.arange(n_groups) * n_group >= startup) & (~np.isin(g25, sp_sorted))
    if int(ord_m.sum()) < 80:
        return y_uv, False

    p0 = np.eye(n_group, dtype=np.float64) - np.ones((n_group, n_group), dtype=np.float64) / float(n_group)
    ev_p, q_all = np.linalg.eigh(p0)
    q_basis = q_all[:, ev_p > 0.5]
    if q_basis.shape[1] < 2:
        return y_uv, False
    idx = np.arange(n_group)

    # Inter-harmonic observed-Toeplitz stationarity gate on HP48 (immune to 1/f, <48 Hz, & clock lines)
    # and floor-capped HP48 (no zero holes) for 20D covariance estimation.
    sos_g = signal.butter(6, guard_cut_hz, btype="highpass", fs=sfreq_hz, output="sos")
    hp = _filtfilt_segments(sos_g, y_uv, valid_mask)
    f_clk = sfreq_hz / float(n_group)
    df_notch = min(8.0, 0.22 * f_clk)
    df_cap = min(6.0, 0.16 * f_clk)
    hp_nr = hp.copy()
    hp_cap = hp.copy()
    for rs, re in _contiguous_runs(valid_mask):
        seg_len = re - rs
        if seg_len < 512:
            continue
        freqs_nr = np.fft.rfftfreq(seg_len, d=1.0 / sfreq_hz)
        spec_orig = np.fft.rfft(hp[rs:re])
        spec_nr = spec_orig.copy()
        kill = np.zeros_like(freqs_nr, dtype=np.bool_)
        for k in range(1, n_group // 2 + 1):
            kill |= np.abs(freqs_nr - float(k) * f_clk) <= df_notch
        spec_nr[kill] = 0.0
        hp_nr[rs:re] = np.fft.irfft(spec_nr, n=seg_len)

        spec_cap = spec_orig.copy()
        mag = np.abs(spec_orig)
        not_clk = np.ones_like(freqs_nr, dtype=np.bool_)
        for k in range(1, n_group // 2 + 1):
            not_clk &= np.abs(freqs_nr - float(k) * f_clk) > df_cap
        df_bin = float(freqs_nr[1] - freqs_nr[0])
        win = max(5, int(round(1.0 / max(df_bin, 1e-6))) | 1)
        for k in range(1, n_group // 2 + 1):
            fc_k = float(k) * f_clk
            in_k = np.abs(freqs_nr - fc_k) <= df_cap
            bg_k = not_clk & (np.abs(freqs_nr - fc_k) > df_cap) & (np.abs(freqs_nr - fc_k) <= df_cap + 8.0)
            if not (np.any(in_k) and np.any(bg_k)):
                continue
            bg_rms = math.sqrt(float(np.mean(mag[bg_k] ** 2)))
            in_p = ndimage.uniform_filter1d(mag[in_k] ** 2, size=win, mode="nearest")
            scale = np.minimum(1.0, bg_rms / np.sqrt(np.maximum(in_p, 1e-30)))
            spec_cap[in_k] *= scale
        hp_cap[rs:re] = np.fft.irfft(spec_cap, n=seg_len)

    hg_gate = hp_nr[:m].reshape(n_groups, n_group)
    h_raw_ord = hg_gate[ord_m] - np.median(hg_gate[ord_m], axis=0, keepdims=True)
    mads_r = np.array([_robust_mad(h_raw_ord[:, s]) for s in range(n_group)], dtype=np.float64)
    base_mad_r = max(float(np.percentile(mads_r, 30)), 1e-4)
    c_raw = np.cov(np.clip(h_raw_ord, -10.0 * base_mad_r, 10.0 * base_mad_r).T)
    diag_r = np.diag(c_raw)
    quiet_r = diag_r <= float(np.percentile(diag_r, 40)) * 1.15
    if int(quiet_r.sum()) < 3:
        q_idx_r = np.argsort(diag_r)[: min(n_group, max(3, n_group // 2))]
        quiet_r = np.zeros(n_group, dtype=np.bool_)
        quiet_r[q_idx_r] = True
    sigma0_r = max(float(np.median(diag_r[quiet_r])), 1e-8)
    slot_var_ratio = float(np.max(diag_r) / sigma0_r)

    t_obs = np.array([float(np.mean(np.diag(c_raw, d))) for d in range(n_group)], dtype=np.float64)
    c_toep_obs = t_obs[np.abs(idx[:, None] - idx[None, :])]
    c_obs_gate_9 = q_basis.T @ (p0 @ c_raw @ p0) @ q_basis
    c_toep_9 = q_basis.T @ (p0 @ c_toep_obs @ p0) @ q_basis
    ev_to, evec_to = np.linalg.eigh(c_toep_9)
    ev_to_c = np.maximum(ev_to, 0.15 * max(float(np.median(ev_to)), 1e-12))
    l_to_inv = (evec_to / np.sqrt(ev_to_c)[None, :]) @ evec_to.T
    c_nt = l_to_inv @ c_obs_gate_9 @ l_to_inv
    ev_nt, _ = np.linalg.eigh(0.5 * (c_nt + c_nt.T))
    max_nt_ratio = float(np.max(ev_nt))
    if slot_var_ratio < 1.18 or max_nt_ratio < 1.20:
        return y_uv, False

    # Fit colored quiet-slot Toeplitz target in L=2*n_group (20D) on HP48 (or L=n_group if short)
    blk_len = 2 * n_group
    n_blk = n_samples // blk_len
    use_2x = n_blk >= 60
    if use_2x:
        m_l = n_blk * blk_len
        vg_l = valid_mask[:m_l].reshape(n_blk, blk_len).all(axis=1)
        g25_a = (2 * np.arange(n_blk)) % SUPERFRAME_GROUPS
        g25_b = (2 * np.arange(n_blk) + 1) % SUPERFRAME_GROUPS
        ord_l = vg_l & (np.arange(n_blk) * blk_len >= startup) & (~np.isin(g25_a, sp_sorted)) & (~np.isin(g25_b, sp_sorted))
        if int(ord_l.sum()) < 50:
            use_2x = False
    if not use_2x:
        blk_len = n_group
        n_blk = n_groups
        m_l = m
        vg_l = vg
        ord_l = ord_m

    hg_l_c = hp_cap[:m_l].reshape(n_blk, blk_len)
    h_ord = hg_l_c[ord_l] - np.median(hg_l_c[ord_l], axis=0, keepdims=True)
    slot_mads = np.array([_robust_mad(h_ord[:, s]) for s in range(blk_len)], dtype=np.float64)
    base_mad = max(float(np.percentile(slot_mads, 30)), 1e-4)
    c_obs_l = np.cov(np.clip(h_ord, -10.0 * base_mad, 10.0 * base_mad).T)
    diag_l = np.diag(c_obs_l)
    quiet_l = np.tile(quiet_r, blk_len // n_group)
    s0_l = max(float(np.median(diag_l[quiet_l])), 1e-8)

    n_fft_b = 4096
    f_b = np.fft.rfftfreq(n_fft_b, d=1.0 / sfreq_hz)
    _, h_b = signal.sosfreqz(sos_g, worN=f_b, fs=sfreq_hz)
    h4 = np.abs(h_b) ** 4
    r_white = np.fft.irfft(h4, n=n_fft_b)[:blk_len]
    r_white /= max(float(r_white[0]), 1e-18)
    r_pink = np.fft.irfft(h4 / np.maximum(f_b, 10.0) ** 2, n=n_fft_b)[:blk_len]
    r_pink /= max(float(r_pink[0]), 1e-18)
    t_obs_q: list[float] = []
    r0_q: list[float] = []
    r1_q: list[float] = []
    for d in range(1, min(5, blk_len)):
        qp = [float(c_obs_l[i, i + d]) for i in range(blk_len - d) if quiet_l[i] and quiet_l[i + d]]
        if len(qp) >= 3:
            t_obs_q.append(float(np.median(qp)) / s0_l)
            r0_q.append(float(r_white[d]))
            r1_q.append(float(r_pink[d]))
    if t_obs_q:
        y_v = np.asarray(t_obs_q, dtype=np.float64) - np.asarray(r0_q, dtype=np.float64)
        x_v = np.asarray(r1_q, dtype=np.float64) - np.asarray(r0_q, dtype=np.float64)
        denom = float(np.dot(x_v, x_v))
        alpha = float(np.clip(np.dot(x_v, y_v) / max(denom, 1e-12), 0.0, 1.0)) if denom > 1e-12 else 0.0
    else:
        alpha = 0.0
    t_stat = s0_l * ((1.0 - alpha) * r_white + alpha * r_pink)
    idx_l = np.arange(blk_len)
    c_stat_l = t_stat[np.abs(idx_l[:, None] - idx_l[None, :])]

    ev_s, evec_s = np.linalg.eigh(0.5 * (c_stat_l + c_stat_l.T))
    ev_s_c = np.maximum(ev_s, 0.18 * max(float(np.median(ev_s)), 1e-12))
    l_inv = (evec_s / np.sqrt(ev_s_c)[None, :]) @ evec_s.T
    l_fwd = (evec_s * np.sqrt(ev_s_c)[None, :]) @ evec_s.T

    c_w = l_inv @ c_obs_l @ l_inv
    c_w = 0.5 * (c_w + c_w.T)
    evals, evecs = np.linalg.eigh(c_w)
    if float(np.max(evals)) < 1.22:
        return y_uv, False
    alphas = np.where(evals > 1.08, 1.0 - np.sqrt(1.0 / np.maximum(evals, 1.0)), 0.0)
    if float(np.max(alphas)) < 0.04:
        return y_uv, False

    w_l = l_fwd @ (evecs @ np.diag(alphas) @ evecs.T) @ l_inv
    hg_l = hp[:m_l].reshape(n_blk, blk_len)
    h_all = hg_l - np.median(hg_l[ord_l], axis=0, keepdims=True)
    all_mads = np.array([_robust_mad(h_all[ord_l, s]) for s in range(blk_len)], dtype=np.float64)
    all_base_mad = max(float(np.percentile(all_mads, 30)), 1e-4)
    corr_g = np.clip(h_all, -10.0 * all_base_mad, 10.0 * all_base_mad) @ w_l.T
    corr_g[~vg_l] = 0.0

    corr_full = np.zeros(n_samples, dtype=np.float64)
    corr_full[:m_l] = corr_g.ravel()
    corr_hp = _filtfilt_segments(sos_g, corr_full, valid_mask)
    out = y_uv.copy()
    out[valid_mask] -= corr_hp[valid_mask]
    return out, True


def _apply_drifting_nonclock_harmonic_cleaner(
    data_uv: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    *,
    sfreq_hz: float,
    n_group: int,
) -> tuple[NDArray[np.float64], dict[int, float]]:
    """Clean multi-channel coherent FM-drifting non-clock harmonics (>= 55 Hz) with LOO Hilbert phase."""
    n_ch = data_uv.shape[0]
    if n_ch < 2 or 0.25 * sfreq_hz - 4.0 <= 56.0:
        return data_uv, {}

    f_clk = sfreq_hz / float(n_group)
    f_ref: NDArray[np.float64] = np.empty(0, dtype=np.float64)
    psds_db: list[NDArray[np.float64] | None] = []
    for ci in range(n_ch):
        if float(np.std(data_uv[ci, valid_mask])) < 1e-6:
            psds_db.append(None)
            continue
        f_c, db_c = _welch_valid_segments(data_uv[ci], valid_mask, sfreq_hz)
        f_ref = f_c
        psds_db.append(db_c)
    if f_ref.size < 64:
        return data_uv, {}

    m1 = (f_ref >= 55.0) & (f_ref <= 0.25 * sfreq_hz - 4.0)
    for k in range(1, n_group // 2 + 1):
        m1 &= np.abs(f_ref - float(k) * f_clk) > 3.5
    for mains in (50.0, 60.0, 100.0, 120.0):
        m1 &= np.abs(f_ref - mains) > 2.5
    if not np.any(m1):
        return data_uv, {}

    df = float(f_ref[1] - f_ref[0]) if f_ref.size > 1 else 0.1
    df_sf = sfreq_hz / float(SUPERFRAME_GROUPS * n_group)
    win = max(41, int(round(20.0 / max(df, 1e-3))) | 1)
    idx_v = np.flatnonzero(m1)
    cand_hits: list[tuple[float, int, float]] = []
    for ci, psd_db in enumerate(psds_db):
        if psd_db is None:
            continue
        prom = psd_db - ndimage.median_filter(psd_db, size=win)
        ib = idx_v[int(np.argmax(prom[idx_v]))]
        pk1 = float(prom[ib])
        f1 = float(f_ref[ib])
        if pk1 < 8.0:
            continue
        m2 = np.abs(f_ref - 2.0 * f1) <= 3.0
        if not np.any(m2) or float(np.max(prom[m2])) < 3.5:
            continue
        # Reject periodic mod-250 super-frame comb trains (tooth spacing = fs / 250)
        on_teeth = [
            float(np.max(prom[m_on]))
            for s in (-3, -2, -1, 1, 2, 3)
            if np.any(m_on := (np.abs(f_ref - (f1 + float(s) * df_sf)) <= 0.25))
        ]
        off_teeth = [
            float(np.median(prom[m_off]))
            for s in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)
            if np.any(m_off := (np.abs(f_ref - (f1 + float(s) * df_sf)) <= 0.25))
        ]
        if on_teeth and off_teeth and float(np.mean(on_teeth) - np.mean(off_teeth)) >= 2.5:
            continue
        cand_hits.append((pk1, ci, f1))
    if len(cand_hits) < 2:
        return data_uv, {}

    cand_hits.sort(reverse=True)
    _, ref_ci, f1_est = cand_hits[0]
    cluster = [ci for _, ci, f1_c in cand_hits if abs(f1_c - f1_est) <= 2.5]
    if len(cluster) < 2:
        return data_uv, {}

    runs = _contiguous_runs(valid_mask)
    long_runs = [(rs, re) for rs, re in runs if re - rs >= 2048]
    if not long_runs:
        return data_uv, {}
    rs0, re0 = max(long_runs, key=lambda r: r[1] - r[0])

    coh_chs = [ref_ci]
    nper_coh = min(2048, re0 - rs0)
    for ci in range(n_ch):
        if ci == ref_ci or psds_db[ci] is None:
            continue
        fc, coh = signal.coherence(
            data_uv[ci, rs0:re0],
            data_uv[ref_ci, rs0:re0],
            fs=sfreq_hz,
            nperseg=nper_coh,
        )
        mc = np.abs(fc - f1_est) <= 2.5
        if np.any(mc) and float(np.max(coh[mc])) >= 0.70:
            coh_chs.append(ci)
    if len(coh_chs) < 2:
        return data_uv, {}

    bp_lo = max(50.0, f1_est - 5.5)
    bp_hi = min(0.45 * sfreq_hz, f1_est + 5.5)
    if bp_hi <= bp_lo + 1.0:
        return data_uv, {}
    sos_bp = signal.butter(4, [bp_lo, bp_hi], btype="bandpass", fs=sfreq_hz, output="sos")

    out = data_uv.copy()
    cleaned_chs: set[int] = set()
    for rs, re in long_runs:
        ana_by_ch: dict[int, NDArray[np.complex128]] = {}
        for ci in coh_chs:
            bp = signal.sosfiltfilt(sos_bp, out[ci, rs:re])
            ana_by_ch[ci] = np.asarray(signal.hilbert(bp), dtype=np.complex128)
        ref_ana = ana_by_ch[ref_ci]
        align_w: dict[int, complex] = {}
        for ci in coh_chs:
            c_ip = complex(np.vdot(ana_by_ch[ci], ref_ana))
            align_w[ci] = c_ip / max(abs(c_ip), 1e-12)

        for ci in coh_chs:
            others = [ana_by_ch[cj] * align_w[cj] for cj in coh_chs if cj != ci]
            ana_loo = np.sum(others, axis=0)
            phi_raw = np.unwrap(np.angle(ana_loo))
            inst_f = np.gradient(phi_raw) * sfreq_hz / (2.0 * math.pi)
            inst_f_s = ndimage.gaussian_filter1d(
                np.clip(inst_f, f1_est - 5.0, f1_est + 5.0),
                sigma=0.20 * sfreq_hz,
            )
            phi = phi_raw[0] + 2.0 * math.pi * np.cumsum(inst_f_s) / sfreq_hz

            y = out[ci, rs:re].copy()
            n_seg = len(y)
            pad = min(2048, n_seg // 2)
            n_pad = n_seg + 2 * pad
            freqs_c = np.fft.fftfreq(n_pad, d=1.0 / sfreq_hz)
            abs_fc = np.abs(freqs_c)

            for h in (1, 2, 3):
                if float(h) * (f1_est + 5.0) >= 0.49 * sfreq_hz:
                    break
                carrier = np.exp(-1j * float(h) * phi)
                z = 2.0 * y * carrier
                fw, pw = signal.welch(
                    z,
                    fs=sfreq_hz,
                    nperseg=min(4096, n_seg),
                    return_onesided=False,
                    detrend=False,
                )
                ord_w = np.argsort(fw)
                fw_s = fw[ord_w]
                pw_abs = np.abs(pw[ord_w])
                pw_sm = ndimage.gaussian_filter1d(pw_abs, sigma=1.5, mode="nearest")
                pw_eff = np.minimum(pw_sm, pw_abs / 0.70)
                ref_ring = (np.abs(fw_s) >= 8.0) & (np.abs(fw_s) <= 18.0)
                if not np.any(ref_ring):
                    continue
                bg = float(np.median(pw_sm[ref_ring]))
                pk_m = np.abs(fw_s) <= 0.8 * float(h)
                if not np.any(pk_m) or float(np.max(pw_eff[pk_m]) / max(bg, 1e-18)) < 2.2:
                    continue

                bw_max = min(2.5 * float(h), 6.0)
                rat = np.interp(freqs_c, fw_s, pw_eff / max(bg, 1e-18), left=1.0, right=1.0)
                h_filt = np.zeros(n_pad, dtype=np.float64)
                act = (abs_fc <= bw_max) & (rat > 1.20)
                h_filt[act] = 1.0 - np.sqrt(1.0 / rat[act])
                t0 = 0.80 * bw_max
                in_t = (abs_fc > t0) & (abs_fc <= bw_max)
                h_filt[in_t] *= 0.5 * (
                    1.0 + np.cos(math.pi * (abs_fc[in_t] - t0) / max(bw_max - t0, 1e-6))
                )
                if float(np.max(h_filt)) > 0.03:
                    z_pad = np.pad(z, (pad, pad), mode="reflect")
                    z_sub = np.fft.ifft(np.fft.fft(z_pad) * h_filt)[pad : pad + n_seg]
                    y = y - np.real(z_sub * np.conj(carrier))
                    cleaned_chs.add(ci)
            out[ci, rs:re] = y

    return out, {ci: round(float(f1_est), 2) for ci in sorted(cleaned_chs)}


def _apply_superframe_burst_floor_match(
    y_uv: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    sos_hp05: NDArray[np.float64],
    n_blocks: int,
    ar_order: int,
    warmup: int,
    startup: int,
) -> tuple[NDArray[np.float64], bool]:
    """Gated whitened covariance floor-matching on elevated mod-250 super-frame radio-burst phases."""
    n_group = 2 * n_blocks
    n_samples = len(y_uv)
    n_groups = n_samples // n_group
    if n_groups < 150:
        return y_uv, False

    y_hp05 = _filtfilt_segments(sos_hp05, y_uv, valid_mask)
    w = _yule_walker_segments(y_hp05, valid_mask, order=ar_order, startup=startup)
    eps, usable = _whiten_segments(np.r_[1.0, -w], y_hp05, valid_mask, warmup=warmup)
    m = n_groups * n_group
    eg = eps[:m].reshape(n_groups, n_group)
    ug: NDArray[np.bool_] = np.asarray(
        usable[:m].reshape(n_groups, n_group).all(axis=1)
        & valid_mask[:m].reshape(n_groups, n_group).all(axis=1)
        & (np.arange(n_groups) * n_group >= startup),
        dtype=np.bool_,
    )
    if int(ug.sum()) < 100:
        return y_uv, False

    g25 = np.arange(n_groups) % SUPERFRAME_GROUPS
    g_var = np.zeros(SUPERFRAME_GROUPS, dtype=np.float64)
    for r in range(SUPERFRAME_GROUPS):
        mr = ug & (g25 == r)
        if int(mr.sum()) >= 8:
            g_var[r] = float(np.max(np.var(eg[mr], axis=0)))
    pos_vars = g_var[g_var > 0.0]
    if pos_vars.size == 0:
        return y_uv, False
    med_v = float(np.median(pos_vars))
    burst_g = [r for r in range(SUPERFRAME_GROUPS) if g_var[r] > 1.65 * med_v]
    if not burst_g or len(burst_g) > 7:
        return y_uv, False

    ord_m = ug & (~np.isin(g25, burst_g))
    if int(ord_m.sum()) < 100:
        return y_uv, False
    base_var = max(float(np.median(np.var(eg[ord_m], axis=0))), 1e-6)
    corr_g = np.zeros((n_groups, n_group), dtype=np.float64)
    applied = False
    for r in burst_g:
        mr = ug & (g25 == r)
        if int(mr.sum()) < 10:
            continue
        er = eg[mr]
        evals, evecs = np.linalg.eigh(np.cov(er.T))
        ratios = evals / base_var
        if float(np.max(ratios)) < 1.65:
            continue
        alphas = np.where(ratios > 1.35, 1.0 - np.sqrt(1.0 / np.maximum(ratios, 1.0)), 0.0)
        mat_r = evecs @ np.diag(alphas) @ evecs.T
        corr_g[mr] = er @ mat_r.T
        applied = True

    if not applied:
        return y_uv, False
    out = y_uv.copy()
    valid_m = valid_mask[:m]
    out[:m][valid_m] -= corr_g.ravel()[valid_m]
    return out, True


def _apply_residual_superframe_comb(
    y_uv: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    sos_hp05: NDArray[np.float64],
    n_group: int,
    sfreq_hz: float,
    bg_mad: float,
) -> tuple[NDArray[np.float64], int]:
    """Post-Stage-4 gated residual mod-250 super-frame comb refiner on y_hp05."""
    n_samples = len(y_uv)
    sf_len = SUPERFRAME_GROUPS * n_group
    n_super = n_samples // sf_len
    if n_super < 15:
        return y_uv, 0

    y_hp05 = _filtfilt_segments(sos_hp05, y_uv, valid_mask)
    m = n_super * sf_len
    y_sf = y_hp05[:m].reshape(n_super, SUPERFRAME_GROUPS, n_group)
    vm_sf: NDArray[np.bool_] = np.asarray(
        valid_mask[:m].reshape(n_super, SUPERFRAME_GROUPS, n_group).all(axis=2),
        dtype=np.bool_,
    )
    sf_ok = np.asarray(vm_sf.mean(axis=1) >= 0.80, dtype=np.bool_)
    if int(sf_ok.sum()) < 15:
        return y_uv, 0

    y_sf_c = y_sf.copy()
    for k_sf in np.flatnonzero(sf_ok):
        y_sf_c[k_sf] -= float(np.median(y_sf[k_sf, vm_sf[k_sf], :]))

    all_vals = y_sf_c[sf_ok]
    all_vm = vm_sf[sf_ok]
    slot_mads = np.array(
        [max(_robust_mad(all_vals[:, :, s][all_vm]), 1e-3) for s in range(n_group)],
        dtype=np.float64,
    )
    ref_mad = max(min(bg_mad, float(np.percentile(slot_mads, 30))), 1e-3)

    template = np.zeros((SUPERFRAME_GROUPS, n_group), dtype=np.float64)
    n_trig = 0
    for g25_i in range(SUPERFRAME_GROUPS):
        ok_g = sf_ok & vm_sf[:, g25_i]
        n_ok = int(ok_g.sum())
        if n_ok < 12:
            continue
        med_g = np.median(y_sf_c[ok_g, g25_i, :], axis=0)
        for s in range(n_group):
            se = 1.2533 * slot_mads[s] / math.sqrt(float(n_ok))
            amp = abs(float(med_g[s]))
            t_stat = amp / max(se, 1e-6)
            if amp >= max(0.35, 0.12 * ref_mad) and t_stat >= 4.5:
                w_sh = max(0.0, 1.0 - 1.0 / (t_stat * t_stat))
                template[g25_i, s] = w_sh * float(med_g[s])
                n_trig += 1

    out = y_uv.copy()
    if n_trig > 0:
        template -= float(np.mean(template))
        template -= np.mean(template, axis=0, keepdims=True)
        tmpl_flat = template.ravel()
        t_norm2 = float(np.dot(tmpl_flat, tmpl_flat))
        if t_norm2 > 1e-6:
            full_sf = sf_ok & vm_sf.all(axis=1)
            g_sf = np.ones(n_super, dtype=np.float64)
            if int(full_sf.sum()) >= 30 and math.sqrt(t_norm2 / float(sf_len)) >= 0.20:
                sf_flat = y_sf_c.reshape(n_super, sf_len)
                g_raw = np.ones(n_super, dtype=np.float64)
                g_raw[full_sf] = np.clip((sf_flat[full_sf] @ tmpl_flat) / t_norm2, -2.0, 6.0)
                orth_rms = np.sqrt(np.mean((sf_flat - g_raw[:, None] * tmpl_flat[None, :]) ** 2, axis=1))
                om = float(np.median(orth_rms[full_sf]))
                od = max(_robust_mad(orth_rms[full_sf]), 1e-6)
                in_sf = full_sf & (orth_rms < om + 4.5 * od)
                if int(in_sf.sum()) >= 25:
                    t_sf = (np.arange(n_super, dtype=np.float64) + 0.5) * float(sf_len) / sfreq_hz
                    t_in = t_sf[in_sf]
                    g_in = g_raw[in_sf]
                    dur_s = max(float(t_in[-1] - t_in[0]), 1.0)
                    tf = (2.0 / math.sqrt(2.0 * math.pi)) - (1.0 / (2.0 * math.sqrt(math.pi)))
                    ss_0 = float(np.sum((g_in - 1.0) ** 2))
                    if ss_0 > 1e-12:
                        prev_ss = ss_0
                        prev_df = 0.0
                        chosen: NDArray[np.float64] | None = None
                        for sig in (12.0, 4.0):
                            df_c = max(1.0, tf * dur_s / sig)
                            if df_c >= 0.35 * float(len(t_in)):
                                continue
                            g_sm = _local_linear_smooth(t_in, g_in, np.ones(len(t_in), dtype=np.float64), t_sf, sig)
                            ss_c = float(np.sum((g_in - g_sm[in_sf]) ** 2))
                            if chosen is None:
                                f0 = ((ss_0 - ss_c) / df_c) / max(ss_c / max(1.0, float(len(t_in)) - df_c), 1e-12)
                                fc0 = 1.0 + 5.0 * math.sqrt(2.0 / max(df_c, 1.0))
                                if f0 >= fc0 and (ss_0 - ss_c) / ss_0 >= 0.05:
                                    chosen = 1.0 + max(0.0, 1.0 - 1.0 / f0) * (g_sm - 1.0)
                                    prev_ss = float(np.sum((g_in - chosen[in_sf]) ** 2))
                                    prev_df = df_c
                            else:
                                df_i = max(1.0, df_c - prev_df)
                                fi = ((prev_ss - ss_c) / df_i) / max(
                                    ss_c / max(1.0, float(len(t_in)) - df_c), 1e-12
                                )
                                fci = 1.0 + 5.0 * math.sqrt(2.0 / df_i)
                                if fi >= fci and (prev_ss - ss_c) / max(prev_ss, 1e-12) >= 0.05:
                                    chosen = chosen + max(0.0, 1.0 - 1.0 / fi) * (g_sm - chosen)
                                    prev_ss = float(np.sum((g_in - chosen[in_sf]) ** 2))
                                    prev_df = df_c
                                else:
                                    break
                        if chosen is not None:
                            g_sf = chosen

            corr = np.zeros(n_samples, dtype=np.float64)
            corr[:m] = (g_sf[:, None] * tmpl_flat[None, :]).ravel()
            if m < n_samples:
                corr[m:] = g_sf[-1] * tmpl_flat[: n_samples - m]
            out[valid_mask] -= corr[valid_mask]
        else:
            n_trig = 0

    # Second pass: strictly gated slow-drifting mod-250 comb patterns (sigma=12 superframes)
    n_drift = 0
    if n_super >= 40:
        sos_hp10 = signal.butter(2, min(10.0, 0.25 * sfreq_hz), btype="highpass", fs=sfreq_hz, output="sos")
        y10 = _filtfilt_segments(sos_hp10, out, valid_mask)
        ysf_d = y10[:m].reshape(n_super, SUPERFRAME_GROUPS, n_group)
        ysf_g = ysf_d - ysf_d.mean(axis=2, keepdims=True)
        vm_d: NDArray[np.bool_] = np.asarray(
            valid_mask[:m].reshape(n_super, SUPERFRAME_GROUPS, n_group).all(axis=2),
            dtype=np.bool_,
        )
        w_sf_d = vm_d.astype(np.float64)
        sf_mean_d = np.sum(ysf_g * w_sf_d[:, :, None], axis=1, keepdims=True) / np.maximum(
            np.sum(w_sf_d, axis=1, keepdims=True)[:, :, None], 1.0
        )
        ysf_g = ysf_g - sf_mean_d
        sf_ok_d = np.asarray(vm_d.mean(axis=1) >= 0.80, dtype=np.bool_)
        ok_idx_d = np.flatnonzero(sf_ok_d)
        if len(ok_idx_d) >= 40:
            n_blk_d = 4
            blk_d = len(ok_idx_d) // n_blk_d
            slot_std_d = np.array(
                [max(_robust_mad(ysf_g[sf_ok_d, :, s][vm_d[sf_ok_d]]), 1e-3) for s in range(n_group)],
                dtype=np.float64,
            )
            active_g: list[int] = []
            for g25_i in range(SUPERFRAME_GROUPS):
                tot_c2 = 0.0
                n_used = 0
                for bi in range(n_blk_d):
                    sl = ok_idx_d[bi * blk_d : (bi + 1) * blk_d]
                    ok_b = sl[vm_d[sl, g25_i]]
                    if len(ok_b) < 8:
                        continue
                    mg = np.median(ysf_g[ok_b, g25_i, :], axis=0)
                    mg = mg - float(np.median(mg))
                    se_d = 1.2533 * slot_std_d / math.sqrt(float(len(ok_b)))
                    tot_c2 += float(np.sum((mg / se_d) ** 2))
                    n_used += 1
                if n_used == n_blk_d and tot_c2 >= 75.0:
                    active_g.append(g25_i)
            if active_g:
                corr_sf = np.zeros_like(ysf_g)
                for g25_i in active_g:
                    w_ok = vm_d[:, g25_i].astype(np.float64)
                    for s in range(n_group):
                        vals = np.clip(ysf_g[:, g25_i, s], -8.0 * slot_std_d[s], 8.0 * slot_std_d[s]) * w_ok
                        num = ndimage.gaussian_filter1d(vals, sigma=12.0, mode="nearest")
                        den = np.maximum(ndimage.gaussian_filter1d(w_ok, sigma=12.0, mode="nearest"), 1e-6)
                        corr_sf[:, g25_i, s] = num / den
                    corr_sf[:, g25_i, :] -= corr_sf[:, g25_i, :].mean(axis=1, keepdims=True)
                corr_sf -= corr_sf.mean(axis=1, keepdims=True)
                vm_m = valid_mask[:m]
                out[:m][vm_m] -= corr_sf.ravel()[vm_m]
                n_drift = len(active_g)

    return out, n_trig + n_drift


def _polarized_carrier_sideband_corrections(
    y_uv: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    sos_hp10: NDArray[np.float64],
    n_group: int,
    sfreq_hz: float,
    *,
    max_pol_df_hz: float = 10.0,
    max_narrow_df_hz: float = 0.60,
    sideband_sensitivity: float = 1.0,
    harmonics: set[int] | None = None,
) -> dict[int, NDArray[np.float64]]:
    """Compute per-harmonic polarized carrier-sideband, narrowband, & Nyquist corrections.

    Pools Welch/CSD spectra across contiguous valid runs with exact ``|H_lp(f)|^4``
    compensation for ``k = 1..4`` while applying corrections to unattenuated raw
    demodulates, uses rolloff-free direct full-rate Welch at Nyquist ``fs/2``, enforces
    strict ``k == 1`` protection for physiological ~40 Hz gamma, and uses unbiased
    ``min(P_sm, P / 0.70)`` anti-dip clamping.
    """
    n_samples = len(y_uv)
    fs_g = sfreq_hz / float(n_group)
    min_run = max(200 * n_group, 1024)
    valid_runs = _contiguous_runs(valid_mask)
    usable_runs = [(rs, re) for rs, re in valid_runs if re - rs >= min_run]
    if not usable_runs:
        return {}
    if max_pol_df_hz <= 0.0 and max_narrow_df_hz <= 0.0:
        return {}

    sens = float(sideband_sensitivity)
    y_hp10 = _filtfilt_segments(sos_hp10, y_uv, valid_mask)
    lp_cut_hz = min(max(12.0, 1.95 * max_pol_df_hz), 0.47 * fs_g)
    sos_lp = signal.butter(4, lp_cut_hz, btype="lowpass", fs=sfreq_hz, output="sos")
    ref_hi_hz = min(10.0, 0.85 * lp_cut_hz)

    def _lp_gain4(f_arr: NDArray[np.float64]) -> NDArray[np.float64]:
        _, h_resp = signal.sosfreqz(sos_lp, worN=np.abs(f_arr), fs=sfreq_hz)
        return np.asarray(np.maximum(np.abs(h_resp) ** 4, 0.15), dtype=np.float64)

    run_ctx: list[dict[str, Any]] = []
    for rs, re in usable_runs:
        n_seg = re - rs
        seg = y_hp10[rs:re]
        seg_mad = max(_robust_mad(seg), 1e-6)
        seg_c = np.clip(seg, -8.0 * seg_mad, 8.0 * seg_mad)
        pad = min(256 * n_group, n_seg // 2)
        n_pad = n_seg + 2 * pad
        freqs_r = np.fft.rfftfreq(n_pad, d=1.0 / sfreq_hz)
        freqs_c = np.fft.fftfreq(n_pad, d=1.0 / sfreq_hz)
        n_abs = np.arange(rs, re, dtype=np.float64)
        n_dec = (n_seg + n_group - 1) // n_group
        run_ctx.append(
            {
                "rs": rs,
                "re": re,
                "n_seg": n_seg,
                "seg_c": seg_c,
                "pad": pad,
                "n_pad": n_pad,
                "freqs_r": freqs_r,
                "freqs_c": freqs_c,
                "abs_fc": np.abs(freqs_c),
                "n_abs": n_abs,
                "n_dec": n_dec,
            }
        )

    nper = min(1024, max(int(ctx["n_dec"]) for ctx in run_ctx))
    if nper < 128:
        return {}

    corrs: dict[int, NDArray[np.float64]] = {}

    for k in range(1, (n_group + 1) // 2):
        if harmonics is not None and k not in harmonics:
            continue

        carriers: list[NDArray[np.complex128]] = []
        z_raw_runs: list[NDArray[np.complex128]] = []
        zk_runs: list[NDArray[np.complex128]] = []
        for ctx in run_ctx:
            carrier = np.exp(-1j * 2.0 * math.pi * float(k) * ctx["n_abs"] / float(n_group))
            z_raw = 2.0 * ctx["seg_c"] * carrier
            z_lp = signal.sosfiltfilt(sos_lp, np.real(z_raw)) + 1j * signal.sosfiltfilt(
                sos_lp, np.imag(z_raw)
            )
            carriers.append(carrier)
            z_raw_runs.append(z_raw)
            zk_runs.append(z_lp[::n_group])

        pool_idx = [i for i, zk in enumerate(zk_runs) if len(zk) >= nper]
        if not pool_idx:
            continue
        total_n_dec = sum(len(zk_runs[i]) for i in pool_idx)
        k_eff = max(2.0, 1.9 * float(total_n_dec) / float(nper))
        se = 1.0 / math.sqrt(k_eff)

        z_sub_runs = [np.zeros(int(ctx["n_seg"]), dtype=np.complex128) for ctx in run_ctx]
        applied_k = False

        if max_pol_df_hz > 0.0:
            fw = np.empty(0, dtype=np.float64)
            p_ii_list: list[NDArray[np.float64]] = []
            p_qq_list: list[NDArray[np.float64]] = []
            c_iq_list: list[NDArray[np.float64]] = []
            w_list: list[float] = []
            for r_i in pool_idx:
                zk = zk_runs[r_i]
                i_sig = np.real(zk)
                q_sig = np.imag(zk)
                fw_r, p_ii_r = signal.welch(i_sig, fs=fs_g, nperseg=nper, detrend=False)
                _, p_qq_r = signal.welch(q_sig, fs=fs_g, nperseg=nper, detrend=False)
                _, p_iq_r = signal.csd(i_sig, q_sig, fs=fs_g, nperseg=nper, detrend=False)
                fw = fw_r
                p_ii_list.append(p_ii_r)
                p_qq_list.append(p_qq_r)
                c_iq_list.append(np.real(p_iq_r))
                w_list.append(float(len(zk)))
            w_arr = np.asarray(w_list, dtype=np.float64)
            g4 = _lp_gain4(fw)
            p_ii = np.average(np.vstack(p_ii_list), axis=0, weights=w_arr) / g4
            p_qq = np.average(np.vstack(p_qq_list), axis=0, weights=w_arr) / g4
            c_iq = np.average(np.vstack(c_iq_list), axis=0, weights=w_arr) / g4

            pol_hi = min(max_pol_df_hz, ref_hi_hz) if k == 1 else min(1.95 * max_pol_df_hz, 0.47 * fs_g)
            ref_lo = 5.0 if k == 1 else min(10.0, 0.60 * pol_hi)
            ref_b = (fw >= ref_lo) & (fw <= min(pol_hi, 0.45 * fs_g))
            if not np.any(ref_b):
                ref_b = (fw >= 4.0) & (fw <= ref_hi_hz)
            if int(ref_b.sum()) >= 3:
                c_ref = np.array(
                    [
                        [float(np.mean(p_ii[ref_b])), float(np.mean(c_iq[ref_b]))],
                        [float(np.mean(c_iq[ref_b])), float(np.mean(p_qq[ref_b]))],
                    ],
                    dtype=np.float64,
                )
                ev_ref, _ = np.linalg.eigh(c_ref)
                p_floor_iso = max(float(ev_ref[0]), 1e-18)
            else:
                p_floor_iso = 1e-18

            bands = (
                ((0.04, 0.8), (0.4, 1.5), (0.8, 2.5), (2.0, 5.0), (5.0, min(9.5, pol_hi)))
                if k == 1
                else ((0.04, 0.8), (0.4, 1.8), (1.0, 3.5), (2.5, 7.0), (5.0, 12.0), (10.0, min(19.0, pol_hi)))
            )
            pol_c = np.zeros((2, 2), dtype=np.float64)
            trig_pol = False
            for lo, hi in bands:
                if hi <= lo + 0.15:
                    continue
                mb = (fw >= lo) & (fw <= hi)
                nb = int(mb.sum())
                if nb < 3:
                    continue
                if k == 1:
                    min_ex_b = 0.32 if hi <= 3.0 else 0.48
                    z_mult_b = 4.8 if hi <= 3.0 else 6.5
                else:
                    min_ex_b = 0.18
                    z_mult_b = 4.2
                cb = np.array(
                    [
                        [float(np.mean(p_ii[mb])), float(np.mean(c_iq[mb]))],
                        [float(np.mean(c_iq[mb])), float(np.mean(p_qq[mb]))],
                    ],
                    dtype=np.float64,
                )
                ev_b, _ = np.linalg.eigh(cb)
                denom_b = max(float(ev_b[0]), 0.85 * p_floor_iso, 1e-18)
                br = float(ev_b[1] / denom_b)
                se_b = se / math.sqrt(max(1.0, float(nb) / 1.5))
                if br >= 1.0 + sens * max(min_ex_b, z_mult_b * se_b):
                    trig_pol = True
                if br >= 1.0 + sens * max(0.75 * min_ex_b, 0.80 * z_mult_b * se_b):
                    pol_c += (cb - float(ev_b[0]) * np.eye(2)) * float(nb)

            if trig_pol and float(np.trace(pol_c)) > 0.0:
                _, evec_p = np.linalg.eigh(pol_c)
                u_th = evec_p[:, 1]
                u_c = complex(float(u_th[0]), float(u_th[1]))
                p_a_list: list[NDArray[np.float64]] = []
                p_b_list: list[NDArray[np.float64]] = []
                for r_i in pool_idx:
                    zk = zk_runs[r_i]
                    _, p_ar = signal.welch(np.real(zk * np.conj(u_c)), fs=fs_g, nperseg=nper, detrend=False)
                    _, p_br = signal.welch(np.imag(zk * np.conj(u_c)), fs=fs_g, nperseg=nper, detrend=False)
                    p_a_list.append(p_ar)
                    p_b_list.append(p_br)
                p_a = np.average(np.vstack(p_a_list), axis=0, weights=w_arr) / g4
                p_b = np.average(np.vstack(p_b_list), axis=0, weights=w_arr) / g4
                p_a_s = ndimage.gaussian_filter1d(p_a, sigma=2.5, mode="nearest")
                p_b_s = ndimage.gaussian_filter1d(p_b, sigma=2.5, mode="nearest")
                p_a_eff = np.minimum(p_a_s, p_a / 0.70)
                p_floor_b = float(np.median(p_b_s[ref_b])) if np.any(ref_b) else float(np.median(p_b_s))
                p_iso_ref = 0.5 * float(np.median((p_ii + p_qq)[ref_b])) if np.any(ref_b) else p_floor_b
                p_target = np.maximum(p_b_s, np.maximum(0.95 * p_floor_b, 0.90 * p_iso_ref))
                ratio_ab = p_a_eff / np.maximum(p_target, 1e-18)
                act_thr = 1.0 + sens * (max(0.25, 2.5 * se) if k == 1 else max(0.10, 1.3 * se))
                act_wing_thr = 1.0 + sens * (max(0.25, 2.5 * se) if k == 1 else max(0.22, 2.2 * se))
                pol_inner = min(max_pol_df_hz, pol_hi)
                t0 = 0.85 * pol_hi

                for r_i, ctx in enumerate(run_ctx):
                    freqs_r = ctx["freqs_r"]
                    r_interp = np.interp(freqs_r, fw, ratio_ab, left=1.0, right=1.0)
                    h_pol = np.zeros(len(freqs_r), dtype=np.float64)
                    act = (freqs_r >= 0.02) & (freqs_r <= pol_hi) & (
                        ((freqs_r <= pol_inner) & (r_interp > act_thr))
                        | ((freqs_r > pol_inner) & (r_interp > act_wing_thr))
                    )
                    h_pol[act] = 1.0 - np.sqrt(1.0 / r_interp[act])
                    in_t = (freqs_r > t0) & (freqs_r <= pol_hi)
                    h_pol[in_t] *= 0.5 * (
                        1.0 + np.cos(math.pi * (freqs_r[in_t] - t0) / max(pol_hi - t0, 1e-6))
                    )
                    if float(np.max(h_pol)) > 0.03:
                        pad = int(ctx["pad"])
                        n_pad = int(ctx["n_pad"])
                        n_seg = int(ctx["n_seg"])
                        a_full = np.real(z_raw_runs[r_i] * np.conj(u_c))
                        a_pad = np.pad(a_full, (pad, pad), mode="reflect")
                        a_sub = np.fft.irfft(np.fft.rfft(a_pad) * h_pol, n=n_pad)[pad : pad + n_seg]
                        z_sub_runs[r_i] += a_sub * u_c
                        applied_k = True

        # Unbiased narrowband & (for k >= 2) residual skirt floor-matching
        if max_narrow_df_hz > 0.0:
            z_rem_runs = [z_raw_runs[i] - z_sub_runs[i] for i in range(len(run_ctx))]
            fw_c = np.empty(0, dtype=np.float64)
            pw_abs_list: list[NDArray[np.float64]] = []
            w_nb_list: list[float] = []
            for r_i in pool_idx:
                z_rem_r = z_rem_runs[r_i]
                z_rem_lp = signal.sosfiltfilt(sos_lp, np.real(z_rem_r)) + 1j * signal.sosfiltfilt(
                    sos_lp, np.imag(z_rem_r)
                )
                zk_rem = z_rem_lp[::n_group]
                fw_cr, pw_cr = signal.welch(
                    zk_rem, fs=fs_g, nperseg=nper, return_onesided=False, detrend=False
                )
                fw_c = fw_cr
                pw_abs_list.append(np.abs(pw_cr))
                w_nb_list.append(float(len(zk_rem)))
            ord_w = np.argsort(fw_c)
            fw_s = fw_c[ord_w]
            pw_abs = (
                np.average(np.vstack(pw_abs_list), axis=0, weights=np.asarray(w_nb_list, dtype=np.float64))[
                    ord_w
                ]
                / _lp_gain4(fw_s)
            )
            pw_sm = ndimage.gaussian_filter1d(pw_abs, sigma=1.2, mode="nearest")
            pw_eff = np.minimum(pw_sm, pw_abs / 0.70)
            se_sm = se / 1.65
            ref_m = (np.abs(fw_s) >= 6.0) & (np.abs(fw_s) <= min(12.0, 0.42 * fs_g))
            if not np.any(ref_m):
                ref_m = (np.abs(fw_s) >= 2.5) & (np.abs(fw_s) <= ref_hi_hz)
            if np.any(ref_m):
                p_fl = float(np.median(pw_sm[ref_m]))
                bw_m = np.abs(fw_s) <= max_narrow_df_hz
                pk_rat = float(np.max(pw_eff[bw_m]) / p_fl) if (p_fl > 1e-18 and np.any(bw_m)) else 0.0
                nb_thr = 1.0 + sens * max(0.55, 5.5 * se_sm)
                if pk_rat >= nb_thr:
                    nb_act_thr = 1.0 + sens * max(0.14, 1.6 * se_sm)
                    t0 = 0.80 * max_narrow_df_hz
                    for r_i, ctx in enumerate(run_ctx):
                        freqs_c = ctx["freqs_c"]
                        abs_fc = ctx["abs_fc"]
                        n_pad = int(ctx["n_pad"])
                        pad = int(ctx["pad"])
                        n_seg = int(ctx["n_seg"])
                        pw_i = np.interp(freqs_c, fw_s, pw_eff, left=p_fl, right=p_fl)
                        rat = pw_i / max(p_fl, 1e-18)
                        h_nb = np.zeros(n_pad, dtype=np.float64)
                        act_nb = (abs_fc <= max_narrow_df_hz) & (rat > nb_act_thr)
                        h_nb[act_nb] = 1.0 - np.sqrt(1.0 / rat[act_nb])
                        in_t = (abs_fc > t0) & (abs_fc <= max_narrow_df_hz)
                        h_nb[in_t] *= 0.5 * (
                            1.0 + np.cos(math.pi * (abs_fc[in_t] - t0) / max(max_narrow_df_hz - t0, 1e-6))
                        )
                        if float(np.max(h_nb)) > 0.03:
                            z_rem_pad = np.pad(z_rem_runs[r_i], (pad, pad), mode="reflect")
                            z_sub_runs[r_i] += np.fft.ifft(np.fft.fft(z_rem_pad) * h_nb)[pad : pad + n_seg]
                            applied_k = True

        if applied_k:
            arr_k = corrs.setdefault(k, np.zeros(n_samples, dtype=np.float64))
            for r_i, ctx in enumerate(run_ctx):
                arr_k[int(ctx["rs"]) : int(ctx["re"])] += np.real(z_sub_runs[r_i] * np.conj(carriers[r_i]))

    # Rolloff-free Nyquist real harmonic (fs/2) via direct full-rate Welch on (-1)^n * seg_c
    k_nyq = n_group // 2
    if (
        n_group % 2 == 0
        and (max_pol_df_hz > 0.0 or max_narrow_df_hz > 0.0)
        and (harmonics is None or k_nyq in harmonics)
    ):
        nper_f = min(4096, max(int(ctx["n_seg"]) for ctx in run_ctx))
        pool_nyq = [i for i, ctx in enumerate(run_ctx) if int(ctx["n_seg"]) >= nper_f]
        if pool_nyq and nper_f >= 512:
            nyq_runs = [(-1.0) ** ctx["n_abs"] for ctx in run_ctx]
            zn_runs = [ctx["seg_c"] * nyq_runs[i] for i, ctx in enumerate(run_ctx)]
            fw_n = np.empty(0, dtype=np.float64)
            pw_n_list: list[NDArray[np.float64]] = []
            w_nyq_list: list[float] = []
            for r_i in pool_nyq:
                zn = zn_runs[r_i]
                fw_nr, pw_nr = signal.welch(
                    zn, fs=sfreq_hz, nperseg=nper_f, return_onesided=True, detrend=False
                )
                fw_n = fw_nr
                pw_n_list.append(pw_nr)
                w_nyq_list.append(float(len(zn)))
            pw_n = np.average(np.vstack(pw_n_list), axis=0, weights=np.asarray(w_nyq_list, dtype=np.float64))
            total_nyq = sum(len(zn_runs[i]) for i in pool_nyq)
            se_n = 1.0 / math.sqrt(max(2.0, 1.9 * float(total_nyq) / float(nper_f)))
            pw_sm = ndimage.gaussian_filter1d(pw_n, sigma=2.0, mode="nearest")
            pw_eff = np.minimum(pw_sm, pw_n / 0.70)
            ref_m = (fw_n >= 10.0) & (fw_n <= 22.0)
            if not np.any(ref_m):
                ref_m = (fw_n >= 5.0) & (fw_n <= 0.12 * sfreq_hz)
            if np.any(ref_m):
                p_fl = float(np.median(pw_sm[ref_m]))
                nyq_hi = min(max(max_pol_df_hz, max_narrow_df_hz), 10.0)
                trig_nyq = False
                if p_fl > 1e-18:
                    for lo, hi in ((0.0, 1.5), (0.5, 3.5), (2.0, 6.0), (5.0, min(9.5, nyq_hi))):
                        if hi <= lo + 0.2:
                            continue
                        mb = (fw_n >= lo) & (fw_n <= hi)
                        if int(mb.sum()) >= 3:
                            se_b = se_n / math.sqrt(max(1.0, float(mb.sum()) / 1.5))
                            if float(np.mean(pw_n[mb]) / p_fl) >= 1.0 + sens * max(0.18, 4.2 * se_b):
                                trig_nyq = True
                if not trig_nyq and max_narrow_df_hz > 0.0 and p_fl > 1e-18:
                    bw_m = fw_n <= max_narrow_df_hz
                    if np.any(bw_m) and float(np.max(pw_eff[bw_m]) / p_fl) >= 1.0 + sens * max(
                        0.55, 5.5 * se_n / 1.65
                    ):
                        trig_nyq = True
                if trig_nyq and p_fl > 1e-18:
                    act_thr = 1.0 + sens * max(0.10, 1.3 * se_n)
                    t0 = 0.80 * nyq_hi
                    for r_i, ctx in enumerate(run_ctx):
                        freqs_r = ctx["freqs_r"]
                        pad = int(ctx["pad"])
                        n_pad = int(ctx["n_pad"])
                        n_seg = int(ctx["n_seg"])
                        pw_i = np.interp(freqs_r, fw_n, pw_eff, left=p_fl, right=p_fl)
                        rat = pw_i / p_fl
                        h_nb = np.zeros(len(freqs_r), dtype=np.float64)
                        act_nb = (freqs_r <= nyq_hi) & (rat > act_thr)
                        h_nb[act_nb] = 1.0 - np.sqrt(1.0 / rat[act_nb])
                        in_t = (freqs_r > t0) & (freqs_r <= nyq_hi)
                        h_nb[in_t] *= 0.5 * (
                            1.0 + np.cos(math.pi * (freqs_r[in_t] - t0) / max(nyq_hi - t0, 1e-6))
                        )
                        if float(np.max(h_nb)) > 0.03:
                            zn_pad = np.pad(zn_runs[r_i], (pad, pad), mode="reflect")
                            zn_sub = np.fft.irfft(np.fft.rfft(zn_pad) * h_nb, n=n_pad)[pad : pad + n_seg]
                            arr_nyq = corrs.setdefault(k_nyq, np.zeros(n_samples, dtype=np.float64))
                            arr_nyq[int(ctx["rs"]) : int(ctx["re"])] += zn_sub * nyq_runs[r_i]

    return corrs


def _apply_polarized_carrier_sideband_floor_match(
    y_uv: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    sos_hp10: NDArray[np.float64],
    n_group: int,
    sfreq_hz: float,
    max_pol_df_hz: float = 10.0,
    max_narrow_df_hz: float = 0.60,
    sideband_sensitivity: float = 1.0,
) -> tuple[NDArray[np.float64], bool]:
    """Sum per-harmonic carrier-sideband & narrowband corrections on a single signal."""
    corrs = _polarized_carrier_sideband_corrections(
        y_uv,
        valid_mask,
        sos_hp10=sos_hp10,
        n_group=n_group,
        sfreq_hz=sfreq_hz,
        max_pol_df_hz=max_pol_df_hz,
        max_narrow_df_hz=max_narrow_df_hz,
        sideband_sensitivity=sideband_sensitivity,
    )
    if not corrs:
        return y_uv, False
    out = y_uv.copy()
    for corr_k in corrs.values():
        out[valid_mask] -= corr_k[valid_mask]
    return out, True


def _build_quality_baseline(
    grid_data_uv: NDArray[np.float64],
    est_valid_mask: NDArray[np.bool_],
    sfreq_hz: float,
    n_group: int,
    active_chs: Sequence[int],
    same_ref_pairs: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    """Precompute original-signal dips and 1-15 Hz PSD baselines for auto-tune scoring."""
    traces: list[tuple[str, tuple[int, ...], NDArray[np.float64], NDArray[np.float64]]] = []
    # Cache harmonic & 1-15 Hz masks from first Welch call
    orig_dips: list[float] = []
    orig_low_dbs: list[NDArray[np.float64]] = []
    harm_masks: list[NDArray[np.bool_]] = []
    comb_pairs: list[tuple[NDArray[np.bool_], NDArray[np.bool_]]] = []
    low_mask = np.zeros(0, dtype=np.bool_)

    raw_traces: list[tuple[tuple[int, ...], NDArray[np.float64]]] = [((ci,), grid_data_uv[ci]) for ci in active_chs]
    for ci, cj in same_ref_pairs:
        raw_traces.append(((ci, cj), grid_data_uv[ci] - grid_data_uv[cj]))

    freqs = np.empty(0, dtype=np.float64)
    for key, sig in raw_traces:
        f, db = _welch_valid_segments(sig, est_valid_mask, sfreq_hz)
        if freqs.size == 0:
            freqs = f
            df = float(f[1] - f[0]) if f.size > 1 else 1.0
            for k in range(1, n_group // 2 + 1):
                fc = float(k) * sfreq_hz / float(n_group)
                if k == n_group // 2 and n_group % 2 == 0:
                    m_k = (f >= fc - 0.6) & (f < f[-1] - 1e-6)
                elif fc < f[-1] - 0.5:
                    m_k = np.abs(f - fc) <= 1.0
                else:
                    continue
                if np.any(m_k):
                    harm_masks.append(m_k)
            if df <= 0.25:
                df_c = sfreq_hz / float(SUPERFRAME_GROUPS * n_group)
                tol_in = max(0.12, 1.1 * df)
                for m_i in range(1, 125):
                    if m_i % SUPERFRAME_GROUPS == 0:
                        continue
                    fc = float(m_i) * df_c
                    if fc < 15.0 or fc > sfreq_hz / 2.0 - 2.0:
                        continue
                    in_m = np.abs(f - fc) <= tol_in
                    bg_m = (np.abs(f - fc) >= 0.30) & (np.abs(f - fc) <= 0.70)
                    if np.any(in_m) and np.any(bg_m):
                        comb_pairs.append((in_m, bg_m))
            low_mask = (f >= 1.0) & (f <= 15.0)

        prom = db - ndimage.median_filter(db, size=41)
        d_vals = [float(prom[m_k].min()) for m_k in harm_masks]
        orig_dips.append(min(d_vals) if d_vals else 0.0)
        orig_low_dbs.append(db[low_mask].copy() if np.any(low_mask) else np.empty(0, dtype=np.float64))
        traces.append(("bp" if len(key) == 2 else "mono", key, f, db))

    return {
        "traces": [(kind, key) for kind, key, _, _ in traces],
        "harm_masks": harm_masks,
        "comb_pairs": comb_pairs,
        "low_mask": low_mask,
        "orig_dips": orig_dips,
        "orig_low_dbs": orig_low_dbs,
    }


def _evaluate_repair_quality(
    repaired_uv: NDArray[np.float64],
    est_valid_mask: NDArray[np.bool_],
    sfreq_hz: float,
    baseline: dict[str, Any],
) -> dict[str, Any]:
    """Score residual clock peaks, anti-dip penalties, mod-250 comb, and 1-15 Hz preservation."""
    harm_masks: list[NDArray[np.bool_]] = baseline["harm_masks"]
    comb_pairs: list[tuple[NDArray[np.bool_], NDArray[np.bool_]]] = baseline["comb_pairs"]
    low_mask: NDArray[np.bool_] = baseline["low_mask"]
    orig_dips: list[float] = baseline["orig_dips"]
    orig_low_dbs: list[NDArray[np.float64]] = baseline["orig_low_dbs"]

    pks: list[float] = []
    dips: list[float] = []
    dip_pens: list[float] = []
    combs: list[float] = []
    low_shifts: list[float] = []

    for idx, (_kind, key) in enumerate(baseline["traces"]):
        sig = repaired_uv[key[0]] if len(key) == 1 else (repaired_uv[key[0]] - repaired_uv[key[1]])
        _, db = _welch_valid_segments(sig, est_valid_mask, sfreq_hz)
        prom = db - ndimage.median_filter(db, size=41)
        pk_i = max((float(prom[m_k].max()) for m_k in harm_masks), default=0.0)
        dip_i = min((float(prom[m_k].min()) for m_k in harm_masks), default=0.0)
        dip_pen_i = max(0.0, (-dip_i) - max(2.8, (-orig_dips[idx]) + 0.5))
        if comb_pairs:
            comb_vals = [float(db[im].max() - np.median(db[bm])) for im, bm in comb_pairs]
            comb_i = float(np.mean(comb_vals))
        else:
            comb_i = 0.0
        low_i = float(np.mean(np.abs(db[low_mask] - orig_low_dbs[idx]))) if orig_low_dbs[idx].size > 0 else 0.0

        pks.append(pk_i)
        dips.append(dip_i)
        dip_pens.append(dip_pen_i)
        combs.append(comb_i)
        low_shifts.append(low_i)

    max_pk = max(pks, default=0.0)
    worst_dip = min(dips, default=0.0)
    max_dip_pen = max(dip_pens, default=0.0)
    max_comb = max(combs, default=0.0)
    max_low = max(low_shifts, default=0.0)

    peak_loss = sum(max(0.0, pk - 2.2) ** 2 for pk in pks) + 2.0 * (max(0.0, max_pk - 2.4) ** 2)
    dip_loss = 8.0 * sum(dp**2 for dp in dip_pens) + 12.0 * (max_dip_pen**2)
    comb_loss = 1.5 * (max(0.0, max_comb - 1.2) ** 2)
    phys_loss = 2.0 * (max(0.0, max_low - 0.5) ** 2)
    loss = float(peak_loss + dip_loss + comb_loss + phys_loss)

    return {
        "loss": round(loss, 6),
        "max_clock_peak_db": round(float(max_pk), 3),
        "worst_dip_db": round(float(worst_dip), 3),
        "max_dip_penalty_db": round(float(max_dip_pen), 3),
        "max_comb_excess_db": round(float(max_comb), 3),
        "max_lowfreq_shift_db": round(float(max_low), 3),
        "is_clean": bool(max_pk <= 2.90 and max_dip_pen <= 0.15 and max_comb <= 1.4),
    }


def repair_sceneray_signals(
    grid_data_uv: NDArray[np.float64],
    valid_sample_mask: NDArray[np.bool_],
    sfreq_hz: float,
    channel_names: Sequence[str],
    *,
    n_blocks: int = 5,
    sigma_g: float = 0.60,
    ar_order: int = 40,
    drift_sigma_s: float = 12.0,
    max_pol_df_hz: float = 10.0,
    max_narrow_df_hz: float = 0.60,
    sideband_sensitivity: float = 1.0,
    auto_tune: bool = False,
    skip_initial_s: float = 0.0,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Repair hardware packet-clock, comb, switching, drift, and 2 s spike artifacts."""
    n_ch, n_samples = grid_data_uv.shape
    n_group = 2 * n_blocks
    n_pkts = n_samples // n_blocks
    warmup = max(ar_order + 20, 60)

    n_skip = min(max(0, int(round(skip_initial_s * sfreq_hz))), max(0, n_samples - 200))
    est_valid_mask = valid_sample_mask.copy()
    if n_skip > 0:
        est_valid_mask[:n_skip] = False
    startup = n_skip + (
        0 if n_skip >= 250 else min(250 - n_skip, max(0, (n_samples - n_skip) // 20))
    )

    # Stage 0: Clean unmistakable FM-drifting non-clock harmonics (>= 55 Hz) before Stage 1 switching
    work_grid, nonclock_cleaned = _apply_drifting_nonclock_harmonic_cleaner(
        grid_data_uv,
        est_valid_mask,
        sfreq_hz=sfreq_hz,
        n_group=n_group,
    )

    # Pre-filters (estimation only; never applied to output signal)
    sos_hp05 = signal.butter(2, 0.5, btype="highpass", fs=sfreq_hz, output="sos")
    sos_hp10 = signal.butter(2, min(10.0, 0.25 * sfreq_hz), btype="highpass", fs=sfreq_hz, output="sos")
    sos_hp35 = signal.butter(4, min(35.0, 0.4 * sfreq_hz), btype="highpass", fs=sfreq_hz, output="sos")

    y_hp05 = np.vstack([_filtfilt_segments(sos_hp05, work_grid[ci], est_valid_mask) for ci in range(n_ch)])
    hp35 = np.vstack([_filtfilt_segments(sos_hp35, work_grid[ci], est_valid_mask) for ci in range(n_ch)])

    # Stage 1: Per-channel diagnosis (mod-250 special cells & switching detection)
    special_cells_by_ch: list[list[tuple[int, int]]] = []
    strong_special_by_ch: list[set[int]] = []
    bg_mad_by_ch: list[float] = []
    sw_active_by_ch: list[bool] = []
    active_slots_by_ch: list[list[int]] = []
    z_init_by_ch: list[NDArray[np.int8]] = []
    locked_special_by_ch: list[set[int]] = []

    for ci in range(n_ch):
        valid_vals = work_grid[ci, est_valid_mask]
        if valid_vals.size < 200 or float(np.std(valid_vals)) < 1e-6:
            special_cells_by_ch.append([])
            strong_special_by_ch.append(set())
            bg_mad_by_ch.append(0.0)
            sw_active_by_ch.append(False)
            active_slots_by_ch.append([])
            z_init_by_ch.append(np.zeros(n_pkts, dtype=np.int8))
            locked_special_by_ch.append(set())
            continue
        sp_cells, strong_sp, bg_mad = _detect_special_groups(
            hp35[ci], est_valid_mask, n_group=n_group, startup=startup
        )
        is_sw, act_slots, z_init, locked_sp = _detect_channel_switching(
            hp35[ci],
            est_valid_mask,
            n_blocks=n_blocks,
            sfreq_hz=sfreq_hz,
            strong_special_groups=strong_sp,
            bg_mad=bg_mad,
            startup=startup,
        )
        locked_sp_final = locked_sp if is_sw else strong_sp
        if is_sw and locked_sp_final:
            sp_set = set(sp_cells)
            for g_lock in locked_sp_final:
                for act_s in act_slots:
                    sp_set.add((g_lock, act_s))
            sp_cells = sorted(sp_set)
        special_cells_by_ch.append(sp_cells)
        strong_special_by_ch.append(strong_sp)
        bg_mad_by_ch.append(bg_mad)
        sw_active_by_ch.append(is_sw)
        active_slots_by_ch.append(act_slots)
        z_init_by_ch.append(z_init)
        locked_special_by_ch.append(locked_sp_final)

    # Stage 1b: Recruit weaker channels strongly correlated with an already-detected switching seed
    seed_sw_channels = [ci for ci in range(n_ch) if sw_active_by_ch[ci]]
    if seed_sw_channels:
        n_groups_rec = n_samples // n_group
        m_rec = n_groups_rec * n_group
        vm_g_rec = est_valid_mask[:m_rec].reshape(n_groups_rec, n_group).all(axis=1)
        g25_rec = np.arange(n_groups_rec) % SUPERFRAME_GROUPS
        sig_dt_rec = max(5.0, 5.0 * sfreq_hz / float(n_group))
        for cj in range(n_ch):
            if sw_active_by_ch[cj] or bg_mad_by_ch[cj] <= 0.0:
                continue
            hp_gj = hp35[cj, :m_rec].reshape(n_groups_rec, n_group)
            ord_j = (
                vm_g_rec
                & (np.arange(n_groups_rec) * n_group >= startup)
                & (~np.isin(g25_rec, list(strong_special_by_ch[cj])))
            )
            ord_idx_j = np.flatnonzero(ord_j)
            if len(ord_idx_j) < 50:
                continue
            hp_cj = hp_gj - np.median(hp_gj, axis=1, keepdims=True)
            res_oj = hp_cj[ord_idx_j] - np.median(hp_cj[ord_idx_j], axis=0, keepdims=True)
            res_dt_j = res_oj - ndimage.gaussian_filter1d(
                np.clip(res_oj, -4.0 * bg_mad_by_ch[cj], 4.0 * bg_mad_by_ch[cj]),
                sigma=sig_dt_rec,
                axis=0,
            )
            best_seed_z: NDArray[np.int8] | None = None
            best_slots: list[int] = []
            best_score = 0.0
            for ci in seed_sw_channels:
                z_cand = z_init_by_ch[ci]
                raw_diffs = np.zeros(n_group, dtype=np.float64)
                raw_ses = np.full(n_group, np.inf, dtype=np.float64)
                for slot in range(n_group):
                    half = slot // n_blocks
                    pkt_st = z_cand[half : 2 * n_groups_rec : 2][ord_idx_j]
                    m_hi = pkt_st == 1
                    m_lo = pkt_st == 0
                    if int(m_hi.sum()) < 15 or int(m_lo.sum()) < 15:
                        continue
                    raw_diffs[slot] = float(np.median(res_dt_j[m_hi, slot]) - np.median(res_dt_j[m_lo, slot]))
                    raw_ses[slot] = 1.2533 * bg_mad_by_ch[cj] * math.sqrt(1.0 / m_hi.sum() + 1.0 / m_lo.sum())
                dc = raw_diffs - float(np.median(raw_diffs))
                rec_slots = [
                    slot
                    for slot in range(n_group)
                    if abs(float(dc[slot])) >= max(0.5, 0.25 * bg_mad_by_ch[cj])
                    and (abs(float(dc[slot])) / max(float(raw_ses[slot]), 1e-6)) >= 10.0
                ]
                if rec_slots:
                    sc = float(np.max(np.abs(dc[rec_slots])))
                    if sc > best_score:
                        best_score = sc
                        best_slots = sorted(rec_slots)
                        best_seed_z = z_cand.copy()
            if best_seed_z is not None and best_slots:
                sw_active_by_ch[cj] = True
                active_slots_by_ch[cj] = best_slots
                z_init_by_ch[cj] = best_seed_z
                if locked_special_by_ch[cj]:
                    sp_set = set(special_cells_by_ch[cj])
                    for g_lock in locked_special_by_ch[cj]:
                        for act_s in best_slots:
                            sp_set.add((g_lock, act_s))
                    special_cells_by_ch[cj] = sorted(sp_set)

    # Stage 2: Group strongly coupled switching channels for joint multivariate LLR
    sw_channels = [ci for ci in range(n_ch) if sw_active_by_ch[ci]]
    coupled_clusters: list[list[int]] = []
    visited: set[int] = set()
    pkt_valid = (
        est_valid_mask[: n_pkts * n_blocks].reshape(n_pkts, n_blocks).all(axis=1)
        & (np.arange(n_pkts) * n_blocks >= startup)
    )
    for ci in sw_channels:
        if ci in visited:
            continue
        cluster = [ci]
        visited.add(ci)
        z_ref = z_init_by_ch[ci].astype(np.float64)
        for cj in sw_channels:
            if cj in visited:
                continue
            z_other = z_init_by_ch[cj].astype(np.float64)
            if int(pkt_valid.sum()) > 50:
                corr = float(np.corrcoef(z_ref[pkt_valid], z_other[pkt_valid])[0, 1])
                if math.isfinite(corr) and abs(corr) > 0.65:
                    if corr < 0.0:
                        z_init_by_ch[cj] = (1 - z_init_by_ch[cj]).astype(np.int8)
                    cluster.append(cj)
                    visited.add(cj)
        coupled_clusters.append(cluster)

    # Stage 3: AR(40)-GLS + joint/single packet-level LLR + backward warmup LLR
    o_gls_all = np.zeros_like(grid_data_uv)
    o_static_no_sp_all = np.zeros_like(grid_data_uv)
    o_sw_all = np.zeros_like(grid_data_uv)
    channel_reports: list[dict[str, Any]] = [{} for _ in range(n_ch)]
    z_final_by_ch: list[NDArray[np.int8]] = [z_init_by_ch[ci].copy() for ci in range(n_ch)]
    w_final_by_ch: list[NDArray[np.float64] | None] = [None] * n_ch
    locked_final_by_ch: list[set[int]] = [set(locked_special_by_ch[ci]) for ci in range(n_ch)]

    for ci in range(n_ch):
        if sw_active_by_ch[ci]:
            continue
        if bg_mad_by_ch[ci] <= 0.0:
            channel_reports[ci] = {"channel": channel_names[ci], "skipped": True}
            continue
        X_c, meta_c = _build_channel_design(
            n_samples,
            n_blocks,
            z_final_by_ch[ci],
            [],
            special_cells_by_ch[ci],
            locked_final_by_ch[ci],
            [],
        )
        X_t = _filtfilt_segments(sos_hp05, X_c, est_valid_mask)
        beta, se_beta, w_c, _, _ = _fit_gls_ar_single(
            y_hp05[ci], X_t, est_valid_mask, ar_order=ar_order, warmup=warmup, startup=startup
        )
        if special_cells_by_ch[ci]:
            sp_start = meta_c["b_end"]
            pruned_sp = [
                cell
                for k_i, cell in enumerate(special_cells_by_ch[ci])
                if abs(float(beta[sp_start + k_i])) >= max(1.5, 4.5 * float(se_beta[sp_start + k_i]))
            ]
            if len(pruned_sp) != len(special_cells_by_ch[ci]):
                special_cells_by_ch[ci] = pruned_sp
                X_c, _ = _build_channel_design(
                    n_samples,
                    n_blocks,
                    z_final_by_ch[ci],
                    [],
                    special_cells_by_ch[ci],
                    locked_final_by_ch[ci],
                    [],
                )
                X_t = _filtfilt_segments(sos_hp05, X_c, est_valid_mask)
                beta, _, w_c, _, _ = _fit_gls_ar_single(
                    y_hp05[ci], X_t, est_valid_mask, ar_order=ar_order, warmup=warmup, startup=startup
                )
        w_final_by_ch[ci] = w_c
        o_gls_all[ci] = X_c @ beta
        o_static_no_sp_all[ci] = X_c[:, : n_group - 1] @ beta[: n_group - 1]
        channel_reports[ci] = {
            "channel": channel_names[ci],
            "switching": False,
            "special_cells": len(special_cells_by_ch[ci]),
            "step_changepoints": 0,
        }

    for cluster in coupled_clusters:
        o_g, o_st, o_sw, w_d, lock_d, fl_d, z_p = _run_switching_cluster_pass(
            y_hp05,
            est_valid_mask,
            sos_hp05,
            n_samples,
            n_blocks,
            ar_order,
            warmup,
            startup,
            cluster,
            z_init_by_ch,
            active_slots_by_ch,
            special_cells_by_ch,
            locked_special_by_ch,
            include_static=True,
        )
        for ci in cluster:
            o_gls_all[ci] = o_g[ci]
            o_static_no_sp_all[ci] = o_st[ci]
            o_sw_all[ci] = o_sw[ci]
            w_final_by_ch[ci] = w_d[ci]
            locked_final_by_ch[ci] = lock_d[ci]
            z_final_by_ch[ci] = z_p.copy()
            channel_reports[ci] = {
                "channel": channel_names[ci],
                "switching": True,
                "coupled_with": [channel_names[cj] for cj in cluster],
                "active_slots": active_slots_by_ch[ci],
                "special_cells": len(special_cells_by_ch[ci]),
                "step_changepoints": 0,
                "llr_flips": fl_d[ci],
            }

    # Frozen Stage 3 snapshots so Stage 4 parameter sweeps stay deterministic & leak-free
    for ci, f_hz in nonclock_cleaned.items():
        if channel_reports[ci]:
            channel_reports[ci]["nonclock_harmonic_cleaned_hz"] = f_hz
    o_gls_base = o_gls_all.copy()
    o_static_base = o_static_no_sp_all.copy()
    o_sw_base = o_sw_all.copy()
    reports_base = [dict(r) for r in channel_reports]
    n_groups_all = n_samples // n_group
    m_all = n_groups_all * n_group
    vm_g_all = (
        est_valid_mask[:m_all].reshape(n_groups_all, n_group).all(axis=1)
        if n_groups_all > 0
        else np.zeros(0, dtype=np.bool_)
    )
    g25_all = np.arange(n_groups_all) % SUPERFRAME_GROUPS
    same_ref_pairs: list[tuple[int, int]] = []
    if n_ch >= 2:
        for ci in range(0, n_ch - 1, 2):
            cj = ci + 1
            if bg_mad_by_ch[ci] <= 0.0 or bg_mad_by_ch[cj] <= 0.0:
                continue
            parts_i = channel_names[ci].split("_")
            parts_j = channel_names[cj].split("_")
            if len(parts_i) == 2 and len(parts_j) == 2 and parts_i[1] == parts_j[1]:
                same_ref_pairs.append((ci, cj))

    stage4abc_cache: dict[tuple[float, float], tuple[NDArray[np.float64], list[dict[str, Any]]]] = {}

    def _band_coh(
        xi_f: NDArray[np.complex128],
        xj_f: NDArray[np.complex128],
        comp_v: NDArray[np.float64],
    ) -> float:
        w_f = np.abs(np.fft.rfft(comp_v)) ** 2
        cross_ij = float(np.sum(w_f * np.real(xi_f * np.conj(xj_f))))
        denom_ij = math.sqrt(
            max(
                float(np.sum(w_f * (np.abs(xi_f) ** 2))) * float(np.sum(w_f * (np.abs(xj_f) ** 2))),
                1e-18,
            )
        )
        return cross_ij / denom_ij

    def _run_stage4abc(
        sigma_g_v: float,
        drift_sigma_v: float,
    ) -> tuple[NDArray[np.float64], list[dict[str, Any]]]:
        key = (round(float(sigma_g_v), 4), round(float(drift_sigma_v), 4))
        if key in stage4abc_cache:
            arr_c, rep_c = stage4abc_cache[key]
            return arr_c.copy(), [dict(r) for r in rep_c]

        o_gls_loc = o_gls_base.copy()
        o_static_loc = o_static_base.copy()
        o_sw_loc = o_sw_base.copy()
        ch_rep = [dict(r) for r in reports_base]

        # Stage 4a: Adaptive slow gain g(t), superframe drop-outs, and post-g(t) step refit
        stage4_arr = work_grid.copy()
        for ci in range(n_ch):
            if bg_mad_by_ch[ci] <= 0.0:
                continue

            def _apply_ac_gain(
                o_vec: NDArray[np.float64],
                o_sw_vec: NDArray[np.float64] | None = None,
            ) -> tuple[NDArray[np.float64], NDArray[np.float64], bool]:
                n_groups = n_samples // n_group
                m = n_groups * n_group
                o_mean = np.zeros(n_samples, dtype=np.float64)
                o_ac = np.zeros(n_samples, dtype=np.float64)
                if n_groups > 0:
                    o_g = o_vec[:m].reshape(n_groups, n_group)
                    gm = o_g.mean(axis=1, keepdims=True)
                    o_mean[:m] = np.repeat(gm[:, 0], n_group)
                    o_ac[:m] = (o_g - gm).ravel()
                if m < n_samples:
                    o_mean[m:] = o_vec[m:]
                y_after_mean = work_grid[ci] - o_mean
                g_ac, applied = _estimate_zero_mean_gain(
                    y_after_mean,
                    o_ac,
                    est_valid_mask,
                    sos_hp10=sos_hp10,
                    n_group=n_group,
                    sfreq_hz=sfreq_hz,
                    sigma_g=sigma_g_v,
                )
                y_out = y_after_mean - g_ac * o_ac
                if o_sw_vec is not None and n_groups > 0:
                    o_sw_ac = np.zeros(n_samples, dtype=np.float64)
                    sw_g = (g_ac[:m] * o_sw_vec[:m]).reshape(n_groups, n_group)
                    o_sw_ac[:m] = (sw_g - sw_g.mean(axis=1, keepdims=True)).ravel()
                    dg_sw, sw_g_applied = _estimate_zero_mean_gain(
                        y_out,
                        o_sw_ac,
                        est_valid_mask,
                        sos_hp10=sos_hp10,
                        n_group=n_group,
                        sfreq_hz=sfreq_hz,
                        sigma_g=sigma_g_v,
                        baseline_gain=0.0,
                    )
                    if sw_g_applied:
                        y_out = y_out - dg_sw * o_sw_ac
                        applied = True
                return y_out, g_ac, applied

            y_stage4, g_ac_ch, gain_applied = _apply_ac_gain(
                o_gls_loc[ci],
                o_sw_loc[ci] if sw_active_by_ch[ci] else None,
            )

            sp_groups = {g_val for g_val, _ in special_cells_by_ch[ci]} | locked_final_by_ch[ci]
            if sp_groups:
                y_stage4, sf_drop_applied = _repair_superframe_carrier_dropouts(
                    y_stage4,
                    o_static_loc[ci],
                    g_ac_ch,
                    est_valid_mask,
                    sos_hp10=sos_hp10,
                    n_blocks=n_blocks,
                    sp_groups=sp_groups,
                    bg_mad=bg_mad_by_ch[ci],
                )
            else:
                sf_drop_applied = False

            r_hp_post_g = _filtfilt_segments(sos_hp35, y_stage4, est_valid_mask)
            steps = _detect_step_changepoints(
                r_hp_post_g,
                est_valid_mask,
                n_group=n_group,
                sfreq_hz=sfreq_hz,
                locked_special_groups=locked_final_by_ch[ci],
                bg_mad=bg_mad_by_ch[ci],
                startup=startup,
            )
            if steps:
                X_step, meta_step = _build_channel_design(
                    n_samples,
                    n_blocks,
                    z_final_by_ch[ci],
                    active_slots_by_ch[ci] if sw_active_by_ch[ci] else [],
                    special_cells_by_ch[ci],
                    locked_final_by_ch[ci],
                    steps,
                )
                X_t_step = _filtfilt_segments(sos_hp05, X_step, est_valid_mask)
                beta_s, _, _, _, _ = _fit_gls_ar_single(
                    y_hp05[ci],
                    X_t_step,
                    est_valid_mask,
                    ar_order=ar_order,
                    warmup=warmup,
                    startup=startup,
                    n_inner=2,
                    w_init=w_final_by_ch[ci],
                )
                o_gls_loc[ci] = X_step @ beta_s
                o_static_loc[ci] = X_step[:, : n_group - 1] @ beta_s[: n_group - 1]
                if sw_active_by_ch[ci]:
                    b_s = meta_step["b_start"]
                    o_sw_sym_s = np.zeros(n_samples, dtype=np.float64)
                    idx_s = np.arange(n_samples, dtype=np.int64)
                    slot_s = idx_s % n_group
                    pkt_s = np.minimum(idx_s // n_blocks, len(z_final_by_ch[ci]) - 1)
                    g25_s = (idx_s // n_group) % SUPERFRAME_GROUPS
                    non_lock_s = (
                        ~np.isin(g25_s, list(locked_final_by_ch[ci]))
                        if locked_final_by_ch[ci]
                        else np.ones(n_samples, dtype=np.bool_)
                    )
                    z_pm_s = np.where(z_final_by_ch[ci][pkt_s] == 1, 1.0, -1.0)
                    for k_i, slot_val in enumerate(active_slots_by_ch[ci]):
                        m_sl = non_lock_s & (slot_s == slot_val)
                        o_sw_sym_s[m_sl] = 0.5 * float(beta_s[b_s + k_i]) * z_pm_s[m_sl]
                    o_sw_loc[ci] = o_sw_sym_s
                y_stage4, g_ac_ch, gain_applied = _apply_ac_gain(
                    o_gls_loc[ci],
                    o_sw_loc[ci] if sw_active_by_ch[ci] else None,
                )
                if sf_drop_applied and sp_groups:
                    y_stage4, sf_drop_applied = _repair_superframe_carrier_dropouts(
                        y_stage4,
                        o_static_loc[ci],
                        g_ac_ch,
                        est_valid_mask,
                        sos_hp10=sos_hp10,
                        n_blocks=n_blocks,
                        sp_groups=sp_groups,
                        bg_mad=bg_mad_by_ch[ci],
                    )
                ch_rep[ci]["step_changepoints"] = len(steps)

            stage4_arr[ci, est_valid_mask] = y_stage4[est_valid_mask]
            ch_rep[ci]["slow_gain_applied"] = gain_applied
            ch_rep[ci]["superframe_dropout_applied"] = sf_drop_applied

        # Stage 4b: Up to 2 gated residual strict-bimodal AR(ar_order)-whitened PCA switching passes
        for _pass_idx in range(2):
            y_hp05_p = np.vstack(
                [_filtfilt_segments(sos_hp05, stage4_arr[ci], est_valid_mask) for ci in range(n_ch)]
            )
            sw2_active = [False] * n_ch
            sw2_slots: list[list[int]] = [[] for _ in range(n_ch)]
            sw2_z_init = [np.zeros(n_pkts, dtype=np.int8) for _ in range(n_ch)]
            sw2_locked = [set(locked_final_by_ch[ci]) for ci in range(n_ch)]
            e_by_ch: list[NDArray[np.float64]] = []
            bmad_by_ch: list[float] = []
            for ci in range(n_ch):
                if bg_mad_by_ch[ci] <= 0.0:
                    e_by_ch.append(np.zeros((n_groups_all, n_group), dtype=np.float64))
                    bmad_by_ch.append(0.0)
                    continue
                is_w, act_w, z_w, e_c, bm_c = _detect_whitened_pca_switching(
                    y_hp05_p[ci],
                    est_valid_mask,
                    n_blocks=n_blocks,
                    ar_order=ar_order,
                    warmup=warmup,
                    startup=startup,
                    locked_special_groups=locked_final_by_ch[ci],
                )
                e_by_ch.append(e_c)
                bmad_by_ch.append(bm_c)
                if is_w:
                    sw2_active[ci] = True
                    sw2_slots[ci] = act_w
                    sw2_z_init[ci] = z_w

            seeds2 = [ci for ci in range(n_ch) if sw2_active[ci]]
            if not seeds2:
                break

            # Cross-channel recruitment on whitened packet innovations
            for cj in range(n_ch):
                if sw2_active[cj] or bmad_by_ch[cj] <= 0.0:
                    continue
                ord_j = (
                    vm_g_all
                    & (np.arange(n_groups_all) * n_group >= startup)
                    & (~np.isin(g25_all, list(locked_final_by_ch[cj])))
                )
                if int(ord_j.sum()) < 80:
                    continue
                ej = e_by_ch[cj][ord_j]
                best_z2: NDArray[np.int8] | None = None
                best_sl2: list[int] = []
                best_sc2 = 0
                for ci in seeds2:
                    zc = sw2_z_init[ci]
                    rec_sl = []
                    for s in range(n_group):
                        st = zc[(s // n_blocks) : 2 * n_groups_all : 2][ord_j]
                        m1 = st == 1
                        m0 = st == 0
                        if int(m1.sum()) < 15 or int(m0.sum()) < 15:
                            continue
                        diff = abs(float(np.median(ej[m1, s]) - np.median(ej[m0, s])))
                        se = 1.2533 * bmad_by_ch[cj] * math.sqrt(1.0 / m1.sum() + 1.0 / m0.sum())
                        if diff >= max(0.5, 0.25 * bmad_by_ch[cj]) and diff / max(se, 1e-6) >= 8.0:
                            rec_sl.append(s)
                    if len(rec_sl) > best_sc2:
                        best_sc2 = len(rec_sl)
                        best_sl2 = sorted(rec_sl)
                        best_z2 = zc.copy()
                if best_z2 is not None and best_sl2:
                    sw2_active[cj] = True
                    sw2_slots[cj] = best_sl2
                    sw2_z_init[cj] = best_z2

            sw2_chs = [ci for ci in range(n_ch) if sw2_active[ci]]
            cl2_list: list[list[int]] = []
            vis2: set[int] = set()
            for ci in sw2_chs:
                if ci in vis2:
                    continue
                cl2 = [ci]
                vis2.add(ci)
                z_r = sw2_z_init[ci].astype(np.float64)
                for cj in sw2_chs:
                    if cj in vis2:
                        continue
                    if int(pkt_valid.sum()) > 50:
                        corr = float(np.corrcoef(z_r[pkt_valid], sw2_z_init[cj][pkt_valid].astype(np.float64))[0, 1])
                        if math.isfinite(corr) and abs(corr) > 0.45:
                            if corr < 0.0:
                                sw2_z_init[cj] = (1 - sw2_z_init[cj]).astype(np.int8)
                            cl2.append(cj)
                            vis2.add(cj)
                cl2_list.append(cl2)

            for cl2 in cl2_list:
                o_g2, _, _, _, _, _, _ = _run_switching_cluster_pass(
                    y_hp05_p,
                    est_valid_mask,
                    sos_hp05,
                    n_samples,
                    n_blocks,
                    ar_order,
                    warmup,
                    startup,
                    cl2,
                    sw2_z_init,
                    sw2_slots,
                    [[] for _ in range(n_ch)],
                    sw2_locked,
                    include_static=False,
                )
                for ci in cl2:
                    o2 = o_g2[ci].copy()
                    if n_groups_all > 0:
                        og = o2[:m_all].reshape(n_groups_all, n_group)
                        og = og - og.mean(axis=1, keepdims=True)
                        o2[:m_all] = og.ravel()
                    stage4_arr[ci, est_valid_mask] -= o2[est_valid_mask]
                    ch_rep[ci]["switching"] = True
                    ch_rep[ci]["residual_switching_passes"] = int(ch_rep[ci].get("residual_switching_passes", 0)) + 1

        # Stage 4c: Residual slot-anisotropy & super-frame burst floor-match, slow-DC regression,
        # slow harmonic drift, residual mod-250 comb refiner, startup settling
        post_4c = work_grid.copy()
        for ci in range(n_ch):
            if bg_mad_by_ch[ci] <= 0.0:
                continue
            y_stage4 = stage4_arr[ci].copy()
            sp_groups = {g_val for g_val, _ in special_cells_by_ch[ci]} | locked_final_by_ch[ci]
            y_stage4, aniso_applied = _apply_whitened_slot_anisotropy_floor_match(
                y_stage4,
                est_valid_mask,
                sos_hp05=sos_hp05,
                n_blocks=n_blocks,
                ar_order=ar_order,
                warmup=warmup,
                startup=startup,
                locked_special_groups=sp_groups,
                sfreq_hz=sfreq_hz,
            )
            y_stage4, sf_burst_applied = _apply_superframe_burst_floor_match(
                y_stage4,
                est_valid_mask,
                sos_hp05=sos_hp05,
                n_blocks=n_blocks,
                ar_order=ar_order,
                warmup=warmup,
                startup=startup,
            )
            y_stage4, dc_reg_applied = _apply_slow_dc_phase_regression(
                y_stage4,
                work_grid[ci],
                est_valid_mask,
                sos_hp10=sos_hp10,
                n_group=n_group,
                sfreq_hz=sfreq_hz,
                special_groups=sp_groups,
            )
            y_stage4, comb2_cells = _apply_residual_superframe_comb(
                y_stage4,
                est_valid_mask,
                sos_hp05=sos_hp05,
                n_group=n_group,
                sfreq_hz=sfreq_hz,
                bg_mad=bg_mad_by_ch[ci],
            )
            y_stage4, drift_applied = _apply_slow_slot_drift(
                y_stage4,
                est_valid_mask,
                sos_hp10=sos_hp10,
                n_group=n_group,
                sfreq_hz=sfreq_hz,
                special_groups=sp_groups,
                sigma_drift=drift_sigma_v,
            )
            y_stage4, startup_applied = _apply_startup_settling_cleaner(
                y_stage4,
                est_valid_mask,
                sos_hp10=sos_hp10,
                n_group=n_group,
                sfreq_hz=sfreq_hz,
                special_groups=sp_groups,
            )
            post_4c[ci, est_valid_mask] = y_stage4[est_valid_mask]
            ch_rep[ci]["aniso_applied"] = aniso_applied or sf_burst_applied
            ch_rep[ci]["pol_sb_applied"] = False
            ch_rep[ci]["slow_dc_phase_reg_applied"] = dc_reg_applied
            ch_rep[ci]["slow_slot_drift_applied"] = drift_applied
            ch_rep[ci]["special_cells"] = int(ch_rep[ci].get("special_cells", 0)) + comb2_cells
            ch_rep[ci]["startup_settling_applied"] = startup_applied

        # Post-monopolar Stage 4c bipolar differential aniso guard for anti-phase slot-locked jitter
        sos_g48 = signal.butter(6, min(48.0, 0.31 * sfreq_hz), btype="highpass", fs=sfreq_hz, output="sos")
        for ci, cj in same_ref_pairs:
            if bg_mad_by_ch[ci] <= 0.0 or bg_mad_by_ch[cj] <= 0.0:
                continue
            sp_ci = {g_val for g_val, _ in special_cells_by_ch[ci]} | locked_final_by_ch[ci]
            sp_cj = {g_val for g_val, _ in special_cells_by_ch[cj]} | locked_final_by_ch[cj]
            diff_raw = post_4c[ci] - post_4c[cj]
            y_diff, diff_aniso = _apply_whitened_slot_anisotropy_floor_match(
                diff_raw,
                est_valid_mask,
                sos_hp05=sos_hp05,
                n_blocks=n_blocks,
                ar_order=ar_order,
                warmup=warmup,
                startup=startup,
                locked_special_groups=sp_ci | sp_cj,
                sfreq_hz=sfreq_hz,
            )
            if not diff_aniso:
                continue
            corr_d = (diff_raw - y_diff)[est_valid_mask]
            if float(np.dot(corr_d, corr_d)) <= 1e-12:
                continue
            h_i = _filtfilt_segments(sos_g48, post_4c[ci], est_valid_mask)[est_valid_mask]
            h_j = _filtfilt_segments(sos_g48, post_4c[cj], est_valid_mask)[est_valid_mask]
            xi_f = np.asarray(np.fft.rfft(h_i), dtype=np.complex128)
            xj_f = np.asarray(np.fft.rfft(h_j), dtype=np.complex128)
            if _band_coh(xi_f, xj_f, corr_d) >= -0.10:
                continue
            denom_d = float(np.dot(h_i - h_j, corr_d))
            if denom_d <= 1e-12:
                continue
            w_a = float(np.clip(np.dot(h_i, corr_d) / denom_d, 0.15, 0.85))
            post_4c[ci, est_valid_mask] -= w_a * corr_d
            post_4c[cj, est_valid_mask] += (1.0 - w_a) * corr_d
            ch_rep[ci]["aniso_applied"] = True
            ch_rep[cj]["aniso_applied"] = True

        stage4abc_cache[key] = (post_4c, ch_rep)
        return post_4c.copy(), [dict(r) for r in ch_rep]

    def _excess_snr_pair_weight(
        f_arr: NDArray[np.float64],
        db_i: NDArray[np.float64],
        db_j: NDArray[np.float64],
        k_h: int,
    ) -> tuple[float | None, float]:
        fc = float(k_h) * sfreq_hz / float(n_group)
        if k_h == n_group // 2 and n_group % 2 == 0:
            in_m = (f_arr >= fc - 6.0) & (f_arr <= fc - 0.1)
            bg_m = (f_arr >= fc - 22.0) & (f_arr <= fc - 10.0)
        else:
            hw = 2.5 if k_h == 1 else 4.0
            in_m = np.abs(f_arr - fc) <= hw
            bg_m = (np.abs(f_arr - fc) >= 7.0) & (np.abs(f_arr - fc) <= 13.0)
        if not (np.any(in_m) and np.any(bg_m)):
            return None, 0.0
        ex_i = max(
            0.0,
            float(np.mean(10.0 ** (db_i[in_m] / 10.0)) / max(float(np.median(10.0 ** (db_i[bg_m] / 10.0))), 1e-30))
            - 1.0,
        )
        ex_j = max(
            0.0,
            float(np.mean(10.0 ** (db_j[in_m] / 10.0)) / max(float(np.median(10.0 ** (db_j[bg_m] / 10.0))), 1e-30))
            - 1.0,
        )
        ex_sum = ex_i + ex_j
        if ex_sum <= 0.12:
            return None, ex_sum
        w_a = ex_i / ex_sum
        if w_a < 0.14:
            w_a = 0.0
        elif w_a > 0.86:
            w_a = 1.0
        return w_a, ex_sum

    def _run_stage4d_to_6(
        sigma_g_v: float,
        drift_sigma_v: float,
        max_pol_v: float,
        max_narrow_v: float,
        sens_v: float,
    ) -> tuple[NDArray[np.float64], list[dict[str, Any]], dict[str, Any]]:
        repaired_loc, ch_rep = _run_stage4abc(sigma_g_v, drift_sigma_v)

        # Stage 4d: Per-harmonic non-redundant Coherent Common-Mode -> Bilateral Anti-Phase Diff -> Monopolar
        # 4d-1: Remove coherent common-mode drift equally from same-ref pairs (coh > +0.35).
        for ci, cj in same_ref_pairs:
            comm_corrs = _polarized_carrier_sideband_corrections(
                0.5 * (repaired_loc[ci] + repaired_loc[cj]),
                est_valid_mask,
                sos_hp10=sos_hp10,
                n_group=n_group,
                sfreq_hz=sfreq_hz,
                max_pol_df_hz=max_pol_v,
                max_narrow_df_hz=max_narrow_v,
                sideband_sensitivity=sens_v,
            )
            if comm_corrs:
                hp_i = _filtfilt_segments(sos_hp10, repaired_loc[ci], est_valid_mask)[est_valid_mask]
                hp_j = _filtfilt_segments(sos_hp10, repaired_loc[cj], est_valid_mask)[est_valid_mask]
                xi_f = np.asarray(np.fft.rfft(hp_i), dtype=np.complex128)
                xj_f = np.asarray(np.fft.rfft(hp_j), dtype=np.complex128)
                for _k, cc in comm_corrs.items():
                    cc_v = cc[est_valid_mask]
                    if float(np.dot(cc_v, cc_v)) > 1e-12 and _band_coh(xi_f, xj_f, cc_v) > 0.35:
                        repaired_loc[ci, est_valid_mask] -= cc_v
                        repaired_loc[cj, est_valid_mask] -= cc_v
                        ch_rep[ci]["pol_sb_applied"] = True
                        ch_rep[cj]["pol_sb_applied"] = True

        # 4d-2: Compute candidate monopolar corrections per active channel
        mono_corrs: list[dict[int, NDArray[np.float64]]] = [{} for _ in range(n_ch)]
        for ci in range(n_ch):
            if bg_mad_by_ch[ci] <= 0.0:
                continue
            mono_corrs[ci] = _polarized_carrier_sideband_corrections(
                repaired_loc[ci],
                est_valid_mask,
                sos_hp10=sos_hp10,
                n_group=n_group,
                sfreq_hz=sfreq_hz,
                max_pol_df_hz=max_pol_v,
                max_narrow_df_hz=max_narrow_v,
                sideband_sensitivity=sens_v,
            )

        # 4d-3: Bilateral anti-phase differential on shared harmonics (coh < -0.25) AND
        # unclaimed harmonics hiding below monopolar threshold (coh < -0.30 & 0.15 <= w_a <= 0.85),
        # weighted by unbiased excess SNR so clean partner channels receive zero leakage.
        # 4d-3b: Post-diff coherent common-mode check (coh > +0.18).
        all_ks = set(range(1, (n_group + 1) // 2)) | ({n_group // 2} if n_group % 2 == 0 else set())
        diff_applied_by_pair: dict[tuple[int, int], set[int]] = {}
        pair_popped_ks_by_ch: dict[int, set[int]] = {}
        for ci, cj in same_ref_pairs:
            shared_ks = set(mono_corrs[ci]).intersection(mono_corrs[cj])
            unclaimed_ks = all_ks - (set(mono_corrs[ci]) | set(mono_corrs[cj]))
            cand_ks = shared_ks | unclaimed_ks
            if not cand_ks:
                continue
            diff_corrs = _polarized_carrier_sideband_corrections(
                repaired_loc[ci] - repaired_loc[cj],
                est_valid_mask,
                sos_hp10=sos_hp10,
                n_group=n_group,
                sfreq_hz=sfreq_hz,
                max_pol_df_hz=max_pol_v,
                max_narrow_df_hz=max_narrow_v,
                sideband_sensitivity=sens_v,
                harmonics=cand_ks,
            )
            diff_applied_ks: set[int] = set()
            if diff_corrs:
                hp_i = _filtfilt_segments(sos_hp10, repaired_loc[ci], est_valid_mask)[est_valid_mask]
                hp_j = _filtfilt_segments(sos_hp10, repaired_loc[cj], est_valid_mask)[est_valid_mask]
                xi_f = np.asarray(np.fft.rfft(hp_i), dtype=np.complex128)
                xj_f = np.asarray(np.fft.rfft(hp_j), dtype=np.complex128)
                f_p, db_i = _welch_valid_segments(repaired_loc[ci], est_valid_mask, sfreq_hz)
                _, db_j = _welch_valid_segments(repaired_loc[cj], est_valid_mask, sfreq_hz)
                for k_d, cd in diff_corrs.items():
                    cd_v = cd[est_valid_mask]
                    if float(np.dot(cd_v, cd_v)) <= 1e-12:
                        continue
                    coh_d = _band_coh(xi_f, xj_f, cd_v)
                    denom_d = float(np.dot(hp_i - hp_j, cd_v))
                    w_snr, _ = _excess_snr_pair_weight(f_p, db_i, db_j, k_d)
                    if w_snr is not None:
                        w_a = w_snr
                    else:
                        w_a = float(np.clip(np.dot(hp_i, cd_v) / denom_d, 0.0, 1.0)) if denom_d > 1e-12 else 0.5
                    accept_shared = (k_d in shared_ks) and (coh_d < -0.25)
                    accept_hidden = (k_d in unclaimed_ks) and (coh_d < -0.30) and (0.15 <= w_a <= 0.85)
                    if accept_shared or accept_hidden:
                        w_b = 1.0 - w_a
                        repaired_loc[ci, est_valid_mask] -= w_a * cd_v
                        repaired_loc[cj, est_valid_mask] += w_b * cd_v
                        if w_a > 0.05:
                            ch_rep[ci]["pol_sb_applied"] = True
                            mono_corrs[ci].pop(k_d, None)
                            pair_popped_ks_by_ch.setdefault(ci, set()).add(k_d)
                        if w_b > 0.05:
                            ch_rep[cj]["pol_sb_applied"] = True
                            mono_corrs[cj].pop(k_d, None)
                            pair_popped_ks_by_ch.setdefault(cj, set()).add(k_d)
                        diff_applied_ks.add(k_d)

            diff_applied_by_pair[(ci, cj)] = diff_applied_ks
            if diff_applied_ks:
                post_comm = _polarized_carrier_sideband_corrections(
                    0.5 * (repaired_loc[ci] + repaired_loc[cj]),
                    est_valid_mask,
                    sos_hp10=sos_hp10,
                    n_group=n_group,
                    sfreq_hz=sfreq_hz,
                    max_pol_df_hz=max_pol_v,
                    max_narrow_df_hz=max_narrow_v,
                    sideband_sensitivity=sens_v,
                    harmonics=diff_applied_ks,
                )
                if post_comm:
                    hp_i = _filtfilt_segments(sos_hp10, repaired_loc[ci], est_valid_mask)[est_valid_mask]
                    hp_j = _filtfilt_segments(sos_hp10, repaired_loc[cj], est_valid_mask)[est_valid_mask]
                    xi_f = np.asarray(np.fft.rfft(hp_i), dtype=np.complex128)
                    xj_f = np.asarray(np.fft.rfft(hp_j), dtype=np.complex128)
                    for _kc, cc in post_comm.items():
                        cc_v = cc[est_valid_mask]
                        if float(np.dot(cc_v, cc_v)) > 1e-12 and _band_coh(xi_f, xj_f, cc_v) > 0.18:
                            repaired_loc[ci, est_valid_mask] -= cc_v
                            repaired_loc[cj, est_valid_mask] -= cc_v
                            ch_rep[ci]["pol_sb_applied"] = True
                            ch_rep[cj]["pol_sb_applied"] = True

        # 4d-4: Apply remaining monopolar corrections (disjoint in harmonic k from 4d-3),
        # then re-check pair-modified harmonics for phase-orthogonal polarized residuals (no narrowband re-notch)
        for ci in range(n_ch):
            if mono_corrs[ci]:
                for cm in mono_corrs[ci].values():
                    repaired_loc[ci, est_valid_mask] -= cm[est_valid_mask]
                ch_rep[ci]["pol_sb_applied"] = True

        for ci, d_ks in pair_popped_ks_by_ch.items():
            re_corrs = _polarized_carrier_sideband_corrections(
                repaired_loc[ci],
                est_valid_mask,
                sos_hp10=sos_hp10,
                n_group=n_group,
                sfreq_hz=sfreq_hz,
                max_pol_df_hz=max_pol_v,
                max_narrow_df_hz=0.0,
                sideband_sensitivity=sens_v,
                harmonics=d_ks,
            )
            if re_corrs:
                for cm in re_corrs.values():
                    repaired_loc[ci, est_valid_mask] -= cm[est_valid_mask]
                ch_rep[ci]["pol_sb_applied"] = True

        # 4d-4b: Post-monopolar bipolar residual guard across all harmonics (no narrowband re-notch on prev_ks)
        for ci, cj in same_ref_pairs:
            prev_ks = diff_applied_by_pair.get((ci, cj), set())
            new_ks = all_ks - prev_ks
            post_diff: dict[int, NDArray[np.float64]] = {}
            if new_ks:
                post_diff.update(
                    _polarized_carrier_sideband_corrections(
                        repaired_loc[ci] - repaired_loc[cj],
                        est_valid_mask,
                        sos_hp10=sos_hp10,
                        n_group=n_group,
                        sfreq_hz=sfreq_hz,
                        max_pol_df_hz=max_pol_v,
                        max_narrow_df_hz=max_narrow_v,
                        sideband_sensitivity=sens_v,
                        harmonics=new_ks,
                    )
                )
            if prev_ks:
                post_diff.update(
                    _polarized_carrier_sideband_corrections(
                        repaired_loc[ci] - repaired_loc[cj],
                        est_valid_mask,
                        sos_hp10=sos_hp10,
                        n_group=n_group,
                        sfreq_hz=sfreq_hz,
                        max_pol_df_hz=max_pol_v,
                        max_narrow_df_hz=0.0,
                        sideband_sensitivity=sens_v,
                        harmonics=prev_ks,
                    )
                )
            if not post_diff:
                continue
            hp_i = _filtfilt_segments(sos_hp10, repaired_loc[ci], est_valid_mask)[est_valid_mask]
            hp_j = _filtfilt_segments(sos_hp10, repaired_loc[cj], est_valid_mask)[est_valid_mask]
            xi_f = np.asarray(np.fft.rfft(hp_i), dtype=np.complex128)
            xj_f = np.asarray(np.fft.rfft(hp_j), dtype=np.complex128)
            f_p, db_i = _welch_valid_segments(repaired_loc[ci], est_valid_mask, sfreq_hz)
            _, db_j = _welch_valid_segments(repaired_loc[cj], est_valid_mask, sfreq_hz)
            for k_p, cp in post_diff.items():
                cp_v = cp[est_valid_mask]
                if float(np.dot(cp_v, cp_v)) <= 1e-12:
                    continue
                denom_p = float(np.dot(hp_i - hp_j, cp_v))
                if denom_p <= 1e-12:
                    continue
                coh_p = _band_coh(xi_f, xj_f, cp_v)
                w_snr, ex_sum = _excess_snr_pair_weight(f_p, db_i, db_j, k_p)
                if w_snr is not None and ex_sum > 0.15:
                    w_a = w_snr
                else:
                    w_a = float(np.clip(np.dot(hp_i, cp_v) / denom_p, 0.0, 1.0))
                if k_p in prev_ks:
                    if not (coh_p < -0.15 and 0.15 <= w_a <= 0.85):
                        continue
                elif coh_p >= -0.25:
                    continue
                w_b = 1.0 - w_a
                repaired_loc[ci, est_valid_mask] -= w_a * cp_v
                repaired_loc[cj, est_valid_mask] += w_b * cp_v
                if w_a > 0.05:
                    ch_rep[ci]["pol_sb_applied"] = True
                if w_b > 0.05:
                    ch_rep[cj]["pol_sb_applied"] = True

        # Stage 5: Auto-phase ~2 s time-gated transient spike removal strictly on est_valid_mask
        repaired_s5, spike_rep = _detect_and_repair_periodic_2s_spikes(
            repaired_loc, est_valid_mask, sfreq_hz=sfreq_hz, startup=startup
        )
        repaired_loc[:, est_valid_mask] = repaired_s5[:, est_valid_mask]

        # Stage 6: Restore exact per-channel DC mean on est_valid_mask (leaving [:n_skip] untouched)
        for ci in range(n_ch):
            if not np.any(est_valid_mask):
                continue
            dc_shift = float(np.mean(grid_data_uv[ci, est_valid_mask] - repaired_loc[ci, est_valid_mask]))
            repaired_loc[ci, est_valid_mask] += dc_shift

        return repaired_loc, ch_rep, spike_rep

    best_params = (
        float(sigma_g),
        float(drift_sigma_s),
        float(max_pol_df_hz),
        float(max_narrow_df_hz),
        float(sideband_sensitivity),
    )
    repaired, channel_reports, spike_report = _run_stage4d_to_6(*best_params)

    auto_tune_info: dict[str, Any] = {
        "enabled": bool(auto_tune),
        "triggered": False,
        "evaluations": 1,
    }
    if auto_tune:
        active_chs = [ci for ci in range(n_ch) if bg_mad_by_ch[ci] > 0.0]
        q_baseline = _build_quality_baseline(
            grid_data_uv,
            est_valid_mask,
            sfreq_hz,
            n_group,
            active_chs,
            same_ref_pairs,
        )
        init_q = _evaluate_repair_quality(repaired, est_valid_mask, sfreq_hz, q_baseline)
        auto_tune_info["initial_quality"] = init_q
        auto_tune_info["final_quality"] = init_q
        auto_tune_info["selected_params"] = {
            "sigma_g_s": best_params[0],
            "drift_sigma_s": best_params[1],
            "max_pol_df_hz": best_params[2],
            "max_narrow_df_hz": best_params[3],
            "sideband_sensitivity": best_params[4],
        }
        if not init_q["is_clean"]:
            auto_tune_info["triggered"] = True
            best_q = init_q
            best_state = (repaired, channel_reports, spike_report)
            evals = 1
            visited_cands: set[tuple[float, float, float, float, float]] = {best_params}

            def _try_candidate(cand: tuple[float, float, float, float, float]) -> bool:
                nonlocal best_params, best_q, best_state, evals
                if cand in visited_cands:
                    return False
                visited_cands.add(cand)
                rep_c, ch_c, sp_c = _run_stage4d_to_6(*cand)
                q_c = _evaluate_repair_quality(rep_c, est_valid_mask, sfreq_hz, q_baseline)
                evals += 1
                if (
                    q_c["loss"] < best_q["loss"] - 1e-4
                    and q_c["max_dip_penalty_db"] <= init_q["max_dip_penalty_db"] + 0.1
                    and q_c["max_clock_peak_db"] <= max(2.85, init_q["max_clock_peak_db"] + 0.15)
                ):
                    best_params = cand
                    best_q = q_c
                    best_state = (rep_c, ch_c, sp_c)
                    return True
                return False

            init_pol = float(max_pol_df_hz)
            init_narrow = float(max_narrow_df_hz)
            init_sens = float(sideband_sensitivity)
            for s_val in (0.78, 0.88, 1.00, 1.15):
                _try_candidate((best_params[0], best_params[1], best_params[2], best_params[3], s_val))
                if best_q["loss"] <= 1e-4:
                    break
            if best_q["loss"] > 1e-4:
                for n_val in (0.40, 0.60, 0.90, 1.20):
                    _try_candidate((best_params[0], best_params[1], best_params[2], n_val, best_params[4]))
                    if best_q["loss"] <= 1e-4:
                        break
            if best_q["loss"] > 1e-4:
                for p_val in (6.0, 10.0, 12.0):
                    _try_candidate((best_params[0], best_params[1], p_val, best_params[3], best_params[4]))
                    if best_q["loss"] <= 1e-4:
                        break
            if best_q["loss"] > 1e-4 and (
                best_q["max_clock_peak_db"] > 2.5 or best_q["max_dip_penalty_db"] > 0.0
            ):
                for d_val in (4.0, 6.0, 12.0, 20.0):
                    _try_candidate((best_params[0], d_val, init_pol, init_narrow, init_sens))
                    if best_q["loss"] <= 1e-4:
                        break
                    _try_candidate((best_params[0], d_val, best_params[2], best_params[3], best_params[4]))
                    if best_q["loss"] <= 1e-4:
                        break
            if best_q["loss"] > 1e-4 and (
                best_q["max_clock_peak_db"] > 2.5 or best_q["max_dip_penalty_db"] > 0.0
            ):
                for g_val in (0.35, 0.60, 1.00):
                    _try_candidate((g_val, best_params[1], init_pol, init_narrow, init_sens))
                    if best_q["loss"] <= 1e-4:
                        break
                    _try_candidate((g_val, best_params[1], best_params[2], best_params[3], best_params[4]))
                    if best_q["loss"] <= 1e-4:
                        break

            auto_tune_info["evaluations"] = evals
            if best_q["loss"] < init_q["loss"] - 0.05:
                repaired, channel_reports, spike_report = best_state
                auto_tune_info["improved"] = True
                auto_tune_info["final_quality"] = best_q
                auto_tune_info["selected_params"] = {
                    "sigma_g_s": best_params[0],
                    "drift_sigma_s": best_params[1],
                    "max_pol_df_hz": best_params[2],
                    "max_narrow_df_hz": best_params[3],
                    "sideband_sensitivity": best_params[4],
                }
            else:
                auto_tune_info["improved"] = False
                best_params = (
                    float(sigma_g),
                    float(drift_sigma_s),
                    float(max_pol_df_hz),
                    float(max_narrow_df_hz),
                    float(sideband_sensitivity),
                )

    report = {
        "sfreq_hz": float(sfreq_hz),
        "n_channels": int(n_ch),
        "n_blocks": int(n_blocks),
        "n_hw_samples": int(n_samples),
        "n_valid_samples": int(est_valid_mask.sum()),
        "skip_initial_s": float(skip_initial_s),
        "n_skipped_initial_samples": int(n_skip),
        "sigma_g_s": best_params[0],
        "tuning_params": {
            "sigma_g_s": best_params[0],
            "ar_order": int(ar_order),
            "drift_sigma_s": best_params[1],
            "max_pol_df_hz": best_params[2],
            "max_narrow_df_hz": best_params[3],
            "sideband_sensitivity": best_params[4],
        },
        "auto_tune": auto_tune_info,
        "channels": channel_reports,
        "periodic_2s_spikes": spike_report,
    }
    return repaired, report


def _load_sceneray_csv(csv_path: Path, *, layout_override: str | None = None) -> _ParsedCsvSource:
    """Parse a raw SceneRay _uv.csv or _uv_reorg.csv into a hardware-aligned sample grid."""
    if layout_override is not None:
        suffix = layout_override
        table_header = "Time (s)" if suffix == "_uv_reorg.csv" else "Packet Index"
    else:
        detected = csv_layout(csv_path.name)
        if detected is None:
            raise ValueError(
                f"SceneRay file must end with '_uv.csv' or '_uv_reorg.csv': {csv_path.name}"
            )
        suffix, table_header = detected

    header_row, columns, sfreq_from_csv, channel_tokens = _find_header_and_meta_rows(
        csv_path, table_header
    )
    # Infer sampling rate from CSV or companion .txt sidecar (stripping .orig.csv too)
    stem_base = csv_path.name
    for known_sfx in (ORIG_SUFFIX_REORG, ORIG_SUFFIX_UV, "_uv_reorg.csv", "_uv.csv"):
        if stem_base.endswith(known_sfx):
            stem_base = stem_base.removesuffix(known_sfx)
            break
    txt_path = csv_path.with_name(stem_base + ".txt")
    sfreq_hz = sfreq_from_csv
    if sfreq_hz is None and txt_path.is_file():
        txt_meta = _read_txt_meta(txt_path)
        sfreq_hz = txt_meta.sample_frequency_hz
    if sfreq_hz is None or not math.isfinite(float(sfreq_hz)) or float(sfreq_hz) <= 0.0:
        raise ValueError(f"Sampling Rate unavailable from CSV or companion .txt for {csv_path}")
    sfreq_hz = float(sfreq_hz)

    raw_text_lines = csv_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
    meta_lines = raw_text_lines[:header_row]
    header_line = raw_text_lines[header_row]

    raw_rows: list[list[str]] = []
    with csv_path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as handle:
        reader = csv.reader(handle)
        for idx_r, row in enumerate(reader):
            if idx_r <= header_row:
                continue
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            raw_rows.append(row)

    if not raw_rows:
        raise ValueError(f"SceneRay CSV contains no data rows: {csv_path}")

    if suffix == "_uv.csv":
        df_tmp = pd.DataFrame(
            [r[: len(columns)] + [""] * max(0, len(columns) - len(r)) for r in raw_rows],
            columns=columns,
        )
        pkt_col_idx = columns.index("Packet Index")
        packet_ids = [parse_packet_integer(r[pkt_col_idx]) for r in raw_rows]
        first_pid = min(packet_ids)
        last_pid = max(packet_ids)
        n_grid_pkts = last_pid - first_pid + 1
        row_pkt_offsets = np.array([pid - first_pid for pid in packet_ids], dtype=np.int64)

        n_ch = _infer_n_channels_from_columns(df_tmp)
        ch_names = _parse_channel_names(channel_tokens, n_ch)
        cols_by_ch = _collect_channel_block_columns(df_tmp, n_ch)
        n_blocks = len(cols_by_ch[0])

        grid = np.zeros((n_ch, n_grid_pkts, n_blocks), dtype=np.float64)
        valid_pkt = np.zeros(n_grid_pkts, dtype=np.bool_)
        seen_offsets: set[int] = set()
        unique_row_indices: list[int] = []
        unique_packet_ids: list[str] = []

        for r_i, off in enumerate(row_pkt_offsets):
            off_int = int(off)
            if off_int in seen_offsets:
                continue
            seen_offsets.add(off_int)
            unique_row_indices.append(r_i)
            unique_packet_ids.append(raw_rows[r_i][pkt_col_idx].strip())
            valid_pkt[off_int] = True
            row = raw_rows[r_i]
            for ch_i, col_indices in enumerate(cols_by_ch):
                for b_i, c_idx in enumerate(col_indices):
                    grid[ch_i, off_int, b_i] = float(row[c_idx])

        # Sort unique rows by ascending packet offset so _uv_reorg.csv is always monotonic
        order_u = sorted(range(len(unique_row_indices)), key=lambda k: int(row_pkt_offsets[unique_row_indices[k]]))
        unique_row_indices = [unique_row_indices[k] for k in order_u]
        unique_packet_ids = [unique_packet_ids[k] for k in order_u]

        # Build exact per-slot tag strings matching brainsense._build_tag_code_series
        df_unique = df_tmp.iloc[unique_row_indices].reset_index(drop=True)
        tag_ts = _build_tag_code_series(df_unique, n_blocks=n_blocks, sfreq_hz=sfreq_hz)
        tag_grid = tag_ts.reshape(len(unique_row_indices), n_blocks)
        unique_tag_codes_per_slot: list[list[str]] = []
        tag_col_idx = columns.index("Tag Code") if "Tag Code" in columns else -1
        for u_i, r_i in enumerate(unique_row_indices):
            raw_tag = raw_rows[r_i][tag_col_idx].strip() if tag_col_idx >= 0 else ""
            row_tags = []
            for b_i in range(n_blocks):
                code = int(tag_grid[u_i, b_i])
                row_tags.append(raw_tag if code != 0 and raw_tag else (f"{code}" if code != 0 else ""))
            unique_tag_codes_per_slot.append(row_tags)

        return _ParsedCsvSource(
            path=csv_path,
            layout=suffix,
            sfreq_hz=sfreq_hz,
            meta_lines=meta_lines,
            header_line=header_line,
            columns=columns,
            raw_rows=raw_rows,
            channel_names=ch_names,
            n_blocks=n_blocks,
            grid_data_uv=grid.reshape(n_ch, n_grid_pkts * n_blocks),
            valid_sample_mask=np.repeat(valid_pkt, n_blocks),
            row_pkt_offsets=row_pkt_offsets,
            cols_by_ch=cols_by_ch,
            row_hw_positions=None,
            reorg_ch_cols=None,
            unique_row_indices=np.array(unique_row_indices, dtype=np.int64),
            unique_packet_ids=unique_packet_ids,
            unique_tag_codes_per_slot=unique_tag_codes_per_slot,
        )

    # _uv_reorg.csv (sample-row layout)
    df_reorg = pd.DataFrame(
        [r[: len(columns)] + [""] * max(0, len(columns) - len(r)) for r in raw_rows],
        columns=columns,
    )
    sig_cols = [c for c in columns if c.startswith("CH")]
    ordered_cols = [f"CH{i}" for i in range(1, len(sig_cols) + 1)]
    if not ordered_cols or set(sig_cols) != set(ordered_cols):
        raise ValueError(f"Expected columns CH1..CHn in {csv_path}, got {sig_cols}")
    ch_names = _parse_channel_names(channel_tokens, len(ordered_cols))
    reorg_ch_cols = [columns.index(c) for c in ordered_cols]

    steps = _sample_row_steps(df_reorg, sfreq_hz, "unknown")
    positions = np.r_[0, np.cumsum(steps)].astype(np.int64)

    # Infer hardware packet width (n_blocks) from Packet Index run lengths when available
    n_blocks = 5
    if "Packet Index" in df_reorg and df_reorg["Packet Index"].notna().all():
        ids = df_reorg["Packet Index"].map(lambda v: Decimal(str(v).strip())).to_numpy()
        starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        sizes, counts = np.unique(np.diff(np.r_[starts, len(df_reorg)]), return_counts=True)
        if sizes.size:
            n_blocks = int(sizes[counts == counts.max()][-1])

    n_hw = int(positions[-1]) + 1
    n_hw_pad = int(math.ceil(n_hw / n_blocks) * n_blocks)
    n_ch = len(ordered_cols)
    grid_2d = np.zeros((n_ch, n_hw_pad), dtype=np.float64)
    valid_mask = np.zeros(n_hw_pad, dtype=np.bool_)
    for r_i, pos in enumerate(positions):
        row = raw_rows[r_i]
        valid_mask[pos] = True
        for ch_i, c_idx in enumerate(reorg_ch_cols):
            grid_2d[ch_i, pos] = float(row[c_idx])

    return _ParsedCsvSource(
        path=csv_path,
        layout=suffix,
        sfreq_hz=sfreq_hz,
        meta_lines=meta_lines,
        header_line=header_line,
        columns=columns,
        raw_rows=raw_rows,
        channel_names=ch_names,
        n_blocks=n_blocks,
        grid_data_uv=grid_2d,
        valid_sample_mask=valid_mask,
        row_pkt_offsets=None,
        cols_by_ch=None,
        row_hw_positions=positions,
        reorg_ch_cols=reorg_ch_cols,
        unique_row_indices=None,
        unique_packet_ids=None,
        unique_tag_codes_per_slot=None,
    )


def _write_repaired_uv_csv(
    source: _ParsedCsvSource,
    repaired_grid: NDArray[np.float64],
    dest_path: Path,
) -> None:
    """Atomically write repaired packet-row *_uv.csv preserving header & non-signal fields."""
    assert source.row_pkt_offsets is not None and source.cols_by_ch is not None
    n_blocks = source.n_blocks
    n_grid_pkts = repaired_grid.shape[1] // n_blocks
    cube = repaired_grid.reshape(repaired_grid.shape[0], n_grid_pkts, n_blocks)

    buf = io.StringIO()
    for line in source.meta_lines:
        buf.write(line + "\n")
    buf.write(source.header_line + "\n")

    for r_i, row in enumerate(source.raw_rows):
        off = int(source.row_pkt_offsets[r_i])
        out_row = list(row)
        for ch_i, col_indices in enumerate(source.cols_by_ch):
            for b_i, c_idx in enumerate(col_indices):
                out_row[c_idx] = " " + _format_uv(cube[ch_i, off, b_i])
        buf.write(",".join(out_row) + "\n")

    payload = buf.getvalue().encode("utf-8")
    with atomic_binary_file(dest_path, create_mode=0o666) as stream:
        if stream.write(payload) != len(payload):
            raise OSError(f"Incomplete CSV write: {dest_path}")


def _write_repaired_reorg_from_uv(
    source: _ParsedCsvSource,
    repaired_grid: NDArray[np.float64],
    dest_path: Path,
    existing_reorg: _ParsedCsvSource | None = None,
) -> None:
    """Atomically write equivalent sample-row *_uv_reorg.csv from repaired _uv.csv data."""
    assert (
        source.row_pkt_offsets is not None
        and source.unique_row_indices is not None
        and source.unique_packet_ids is not None
        and source.unique_tag_codes_per_slot is not None
    )
    n_ch = repaired_grid.shape[0]
    n_blocks = source.n_blocks
    n_grid_pkts = repaired_grid.shape[1] // n_blocks
    cube = repaired_grid.reshape(n_ch, n_grid_pkts, n_blocks)

    expected_rows = len(source.unique_row_indices) * n_blocks
    use_existing_meta = (
        existing_reorg is not None
        and len(existing_reorg.raw_rows) == expected_rows
        and "Time (s)" in existing_reorg.columns
        and "Packet Index" in existing_reorg.columns
    )

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    if use_existing_meta and existing_reorg is not None:
        for line in existing_reorg.meta_lines:
            buf.write(line + "\n")
        buf.write(existing_reorg.header_line + "\n")
        assert existing_reorg.reorg_ch_cols is not None
        row_cursor = 0
        for u_i, r_i in enumerate(source.unique_row_indices):
            off = int(source.row_pkt_offsets[int(r_i)])
            for b_i in range(n_blocks):
                out_row = list(existing_reorg.raw_rows[row_cursor])
                for ch_i, c_idx in enumerate(existing_reorg.reorg_ch_cols):
                    out_row[c_idx] = _format_uv(cube[ch_i, off, b_i])
                writer.writerow(out_row)
                row_cursor += 1
    else:
        for line in source.meta_lines:
            buf.write(line + "\n")
        header = ["Time (s)", "Packet Index", "Tag Code", *[f"CH{i}" for i in range(1, n_ch + 1)]]
        writer.writerow(header)
        for u_i, r_i in enumerate(source.unique_row_indices):
            off = int(source.row_pkt_offsets[int(r_i)])
            pid_str = source.unique_packet_ids[u_i]
            row_tags = source.unique_tag_codes_per_slot[u_i]
            for b_i in range(n_blocks):
                sample_idx = off * n_blocks + b_i
                t_s = sample_idx / source.sfreq_hz
                vals = [_format_uv(cube[ch_i, off, b_i]) for ch_i in range(n_ch)]
                writer.writerow([f"{t_s:.6f}", pid_str, row_tags[b_i], *vals])

    payload = buf.getvalue().encode("utf-8")
    with atomic_binary_file(dest_path, create_mode=0o666) as stream:
        if stream.write(payload) != len(payload):
            raise OSError(f"Incomplete CSV write: {dest_path}")


def _write_repaired_reorg_standalone(
    source: _ParsedCsvSource,
    repaired_grid: NDArray[np.float64],
    dest_path: Path,
) -> None:
    """Atomically write repaired standalone *_uv_reorg.csv preserving non-signal columns."""
    assert source.row_hw_positions is not None and source.reorg_ch_cols is not None
    buf = io.StringIO()
    for line in source.meta_lines:
        buf.write(line + "\n")
    buf.write(source.header_line + "\n")
    writer = csv.writer(buf, lineterminator="\n")
    for r_i, pos in enumerate(source.row_hw_positions):
        out_row = list(source.raw_rows[r_i])
        for ch_i, c_idx in enumerate(source.reorg_ch_cols):
            out_row[c_idx] = _format_uv(repaired_grid[ch_i, int(pos)])
        writer.writerow(out_row)

    payload = buf.getvalue().encode("utf-8")
    with atomic_binary_file(dest_path, create_mode=0o666) as stream:
        if stream.write(payload) != len(payload):
            raise OSError(f"Incomplete CSV write: {dest_path}")


def _welch_valid_segments(
    sig_uv: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    sfreq_hz: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute weighted Welch PSD (dB re 1 uV^2/Hz) across contiguous valid runs."""
    runs = _contiguous_runs(valid_mask)
    longest = max((e - s for s, e in runs), default=0)
    nperseg = min(4096, longest)
    if nperseg < 64:
        nperseg = min(4096, len(sig_uv))
        f, p = signal.welch(sig_uv, fs=sfreq_hz, window="hann", nperseg=nperseg, noverlap=nperseg // 2)
        return np.asarray(f, dtype=np.float64), np.asarray(10.0 * np.log10(p + 1e-30), dtype=np.float64)

    psds: list[NDArray[np.float64]] = []
    weights: list[float] = []
    freqs = np.empty(0, dtype=np.float64)
    for start, stop in runs:
        seg_len = stop - start
        if seg_len < nperseg:
            continue
        f_s, p_s = signal.welch(
            sig_uv[start:stop],
            fs=sfreq_hz,
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
        )
        freqs = np.asarray(f_s, dtype=np.float64)
        psds.append(np.asarray(p_s, dtype=np.float64))
        weights.append(float(seg_len))
    p_avg = np.average(np.vstack(psds), axis=0, weights=weights)
    return freqs, np.asarray(10.0 * np.log10(p_avg + 1e-30), dtype=np.float64)


def _save_repair_psd_qc_plot(
    orig_grid: NDArray[np.float64],
    repaired_grid: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    sfreq_hz: float,
    channel_names: Sequence[str],
    sig_report: dict[str, Any],
    dest_path: Path,
    *,
    stem: str,
) -> None:
    """Atomically write per-channel before/after PSD comparison PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_ch = orig_grid.shape[0]
    bipolar_pairs: list[tuple[str, NDArray[np.float64], NDArray[np.float64]]] = []
    if n_ch >= 2 and n_ch % 2 == 0:
        for idx in range(0, n_ch, 2):
            c_a = channel_names[idx]
            c_b = channel_names[idx + 1]
            # Derive clean pair label (e.g. 4_7 & 5_7 -> 4_5; fallback CHa-CHb)
            parts_a = c_a.split("_")
            parts_b = c_b.split("_")
            if len(parts_a) == 2 and len(parts_b) == 2 and parts_a[1] == parts_b[1]:
                pair_lbl = f"Bipolar {parts_a[0]}_{parts_b[0]} ({c_a} - {c_b})"
            else:
                pair_lbl = f"Bipolar {c_a} - {c_b}"
            bipolar_pairs.append(
                (pair_lbl, orig_grid[idx] - orig_grid[idx + 1], repaired_grid[idx] - repaired_grid[idx + 1])
            )

    n_cols = min(4, max(1, n_ch))
    n_mono_rows = int(math.ceil(n_ch / float(n_cols)))
    n_bp_rows = int(math.ceil(len(bipolar_pairs) / float(n_cols))) if bipolar_pairs else 0
    n_rows = n_mono_rows + n_bp_rows

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.4 * n_cols, 3.3 * n_rows + 0.8),
        dpi=150,
        squeeze=False,
    )

    mains = np.arange(1, 5, dtype=np.float64) * sfreq_hz / float(2 * sig_report["n_blocks"])
    ch_reports = sig_report.get("channels", [])

    def _plot_panel(
        ax: Any,
        orig_s: NDArray[np.float64],
        rep_s: NDArray[np.float64],
        title: str,
        subtitle: str,
    ) -> None:
        f, db_o = _welch_valid_segments(orig_s, valid_mask, sfreq_hz)
        _, db_r = _welch_valid_segments(rep_s, valid_mask, sfreq_hz)
        prom_o = db_o - ndimage.median_filter(db_o, size=41)
        prom_r = db_r - ndimage.median_filter(db_r, size=41)
        m_hi = f >= 0.5
        ax.plot(f[m_hi], db_o[m_hi], lw=0.85, color="#d95f02", alpha=0.65, label="Before")
        ax.plot(f[m_hi], db_r[m_hi], lw=1.0, color="#1b9e77", alpha=0.92, label="After")
        for fc in mains:
            if fc < f[-1]:
                ax.axvline(fc, color="#777777", ls=":", lw=0.6, alpha=0.5)
        ax.set_xlim(0.5, float(f[-1]))
        lo_y = float(np.percentile(db_r[m_hi], 2)) - 6.0
        hi_y = max(float(np.percentile(db_o[m_hi], 99.5)), float(np.percentile(db_r[m_hi], 99.5))) + 5.0
        if math.isfinite(lo_y) and math.isfinite(hi_y) and hi_y > lo_y + 5.0:
            ax.set_ylim(lo_y, hi_y)
        # Compact max-harmonic prominence annotation
        in_band = [fc for fc in mains if fc < f[-1] - 1.0]
        if in_band:
            pk_o = max(float(prom_o[np.abs(f - fc) <= 1.0].max()) for fc in in_band)
            pk_r = max(float(prom_r[np.abs(f - fc) <= 1.0].max()) for fc in in_band)
            note = f"max clock: {pk_o:+.1f} -> {pk_r:+.1f} dB"
        else:
            note = ""
        full_title = f"{title}\n{subtitle}" if subtitle else title
        ax.set_title(full_title, fontsize=8.5, pad=4)
        if note:
            ax.text(
                0.98,
                0.96,
                note,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.2,
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.78, "edgecolor": "#cccccc"},
            )
        ax.grid(True, alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=7.5)

    for ci in range(n_ch):
        r_i, c_i = divmod(ci, n_cols)
        cr = ch_reports[ci] if ci < len(ch_reports) else {}
        tags: list[str] = ["mod10"]
        if cr.get("special_cells", 0) > 0:
            tags.append(f"comb({cr['special_cells']})")
        if cr.get("switching"):
            n_res_sw = int(cr.get("residual_switching_passes", 0))
            tags.append(f"sw+{n_res_sw}" if n_res_sw > 0 else "sw")
        if cr.get("aniso_applied"):
            tags.append("aniso")
        if cr.get("step_changepoints", 0) > 0:
            tags.append(f"step({cr['step_changepoints']})")
        if cr.get("slow_gain_applied"):
            tags.append("g(t)")
        if cr.get("superframe_dropout_applied"):
            tags.append("sf-drop")
        if cr.get("slow_dc_phase_reg_applied"):
            tags.append("dc-reg")
        if cr.get("slow_slot_drift_applied"):
            tags.append("drift")
        if cr.get("pol_sb_applied"):
            tags.append("pol-sb")
        if cr.get("startup_settling_applied"):
            tags.append("start")
        _plot_panel(
            axes[r_i, c_i],
            orig_grid[ci],
            repaired_grid[ci],
            f"CH{ci + 1} ({channel_names[ci]})",
            " + ".join(tags),
        )
        if ci == 0:
            axes[r_i, c_i].legend(fontsize=7.5, loc="lower left")

    for empty_i in range(n_ch, n_mono_rows * n_cols):
        r_i, c_i = divmod(empty_i, n_cols)
        axes[r_i, c_i].axis("off")

    for bp_i, (lbl, orig_bp, rep_bp) in enumerate(bipolar_pairs):
        r_i = n_mono_rows + bp_i // n_cols
        c_i = bp_i % n_cols
        _plot_panel(axes[r_i, c_i], orig_bp, rep_bp, lbl, "derived bipolar pair")

    for empty_i in range(len(bipolar_pairs), n_bp_rows * n_cols):
        r_i = n_mono_rows + empty_i // n_cols
        c_i = empty_i % n_cols
        axes[r_i, c_i].axis("off")

    for c_i in range(n_cols):
        axes[-1, c_i].set_xlabel("Frequency (Hz)", fontsize=8)
    for r_i in range(n_rows):
        axes[r_i, 0].set_ylabel("PSD (dB re 1 uV^2/Hz)", fontsize=8)

    sp2s = sig_report.get("periodic_2s_spikes", {})
    sp_txt = (
        f"2s-gated spikes: {sp2s.get('interpolated_samples', 0)} pts (T={sp2s.get('period_s', 0.0):.4f} s)"
        if sp2s.get("detected")
        else "2s-gated spikes: none"
    )
    dur_s = float(sig_report.get("n_valid_samples", 0)) / max(sfreq_hz, 1e-6)
    skip_s = float(sig_report.get("skip_initial_s", 0.0))
    skip_txt = f", skip={skip_s:.1f}s" if skip_s > 0.0 else ""
    fig.suptitle(
        f"SceneRay CSV Repair PSD QC — {stem}  |  fs={sfreq_hz:.2f} Hz, valid={dur_s:.1f} s{skip_txt}  |  {sp_txt}",
        fontsize=10.5,
        y=0.992,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))

    img_buf = io.BytesIO()
    fig.savefig(img_buf, format="png", dpi=150)
    plt.close(fig)
    payload = img_buf.getvalue()
    with atomic_binary_file(dest_path, create_mode=0o666) as stream:
        if stream.write(payload) != len(payload):
            raise OSError(f"Incomplete QC PNG write: {dest_path}")


def _stem_base_for_file(path: Path) -> tuple[str, str]:
    name = path.name
    if name.endswith("_uv_reorg.csv"):
        return name.removesuffix("_uv_reorg.csv"), "_uv_reorg.csv"
    if name.endswith("_uv.csv"):
        return name.removesuffix("_uv.csv"), "_uv.csv"
    raise ValueError(f"Unsupported SceneRay CSV filename: {name}")


def discover_sceneray_recording_groups(
    *,
    input_path: Path | None = None,
    input_root: Path | None = None,
) -> list[dict[str, Path | None]]:
    """Group matching *_uv.csv and *_uv_reorg.csv files by (directory, stem)."""
    if (input_path is None) == (input_root is None):
        raise ValueError("Specify exactly one of --input or --input-root.")

    candidates: list[Path] = []
    if input_path is not None:
        resolved = input_path.expanduser().resolve()
        if not resolved.is_file():
            raise ValueError(f"Input file not found: {resolved}")
        if csv_layout(resolved.name) is None:
            raise ValueError(
                f"Input file must end with '_uv.csv' or '_uv_reorg.csv': {resolved.name}"
            )
        candidates.append(resolved)
        # Also detect paired sibling file in the same directory
        stem, layout = _stem_base_for_file(resolved)
        sibling = resolved.with_name(
            f"{stem}_uv_reorg.csv" if layout == "_uv.csv" else f"{stem}_uv.csv"
        )
        if sibling.is_file():
            candidates.append(sibling)
    else:
        assert input_root is not None
        root = input_root.expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Input directory not found: {root}")
        for path in sorted(root.rglob("*.csv")):
            name = path.name
            if name.startswith("._") or name.endswith(ORIG_SUFFIX_UV) or name.endswith(ORIG_SUFFIX_REORG):
                continue
            if csv_layout(name) is not None:
                candidates.append(path)

    groups: dict[tuple[Path, str], dict[str, Path | None]] = {}
    for path in candidates:
        stem, layout = _stem_base_for_file(path)
        key = (path.parent, stem)
        entry = groups.setdefault(key, {"dir": path.parent, "uv": None, "reorg": None})
        if layout == "_uv.csv":
            entry["uv"] = path
        else:
            entry["reorg"] = path
    return [groups[k] for k in sorted(groups)]


def repair_recording_group(
    group: dict[str, Path | None],
    *,
    sigma_g: float = 0.60,
    ar_order: int = 40,
    drift_sigma_s: float = 12.0,
    max_pol_df_hz: float = 10.0,
    max_narrow_df_hz: float = 0.60,
    sideband_sensitivity: float = 1.0,
    auto_tune: bool = False,
    skip_initial_s: float = 0.0,
    reprocess_from_orig: bool = False,
    dry_run: bool = False,
    qc_plot: bool = False,
) -> dict[str, Any]:
    """Repair one SceneRay recording (paired _uv.csv and/or _uv_reorg.csv)."""
    uv_path = group["uv"]
    reorg_path = group["reorg"]
    if uv_path is not None:
        stem, _ = _stem_base_for_file(uv_path)
        parent = uv_path.parent
    elif reorg_path is not None:
        stem, _ = _stem_base_for_file(reorg_path)
        parent = reorg_path.parent
    else:
        raise ValueError("Empty recording group.")

    uv_target = parent / f"{stem}_uv.csv"
    reorg_target = parent / f"{stem}_uv_reorg.csv"
    uv_orig = parent / f"{stem}{ORIG_SUFFIX_UV}"
    reorg_orig = parent / f"{stem}{ORIG_SUFFIX_REORG}"
    qc_target = parent / f"{stem}_repair_psd_qc.png"

    has_existing_orig = uv_orig.exists() or reorg_orig.exists()
    if has_existing_orig and not reprocess_from_orig:
        return {
            "stem": stem,
            "directory": str(parent),
            "status": "skipped_existing_backup",
            "uv_orig": str(uv_orig) if uv_orig.exists() else None,
            "reorg_orig": str(reorg_orig) if reorg_orig.exists() else None,
        }

    # Determine primary read source (always read from pristine backup when reprocessing)
    if uv_path is not None or uv_orig.exists():
        read_uv_path = uv_orig if (reprocess_from_orig and uv_orig.exists()) else uv_target
        source = _load_sceneray_csv(read_uv_path, layout_override="_uv.csv")
        existing_reorg_src: _ParsedCsvSource | None = None
        read_reorg_path = (
            reorg_orig
            if (reprocess_from_orig and reorg_orig.exists())
            else (reorg_target if reorg_target.is_file() else None)
        )
        if read_reorg_path is not None and read_reorg_path.is_file():
            existing_reorg_src = _load_sceneray_csv(read_reorg_path, layout_override="_uv_reorg.csv")

        repaired_grid, sig_report = repair_sceneray_signals(
            source.grid_data_uv,
            source.valid_sample_mask,
            source.sfreq_hz,
            source.channel_names,
            n_blocks=source.n_blocks,
            sigma_g=sigma_g,
            ar_order=ar_order,
            drift_sigma_s=drift_sigma_s,
            max_pol_df_hz=max_pol_df_hz,
            max_narrow_df_hz=max_narrow_df_hz,
            sideband_sensitivity=sideband_sensitivity,
            auto_tune=auto_tune,
            skip_initial_s=skip_initial_s,
        )

        if not dry_run:
            if not uv_orig.exists() and uv_target.is_file():
                uv_target.rename(uv_orig)
            if not reorg_orig.exists() and reorg_target.is_file():
                reorg_target.rename(reorg_orig)
            _write_repaired_uv_csv(source, repaired_grid, uv_target)
            _write_repaired_reorg_from_uv(
                source, repaired_grid, reorg_target, existing_reorg=existing_reorg_src
            )
            if qc_plot:
                qc_valid_mask = source.valid_sample_mask.copy()
                n_skip_qc = int(sig_report.get("n_skipped_initial_samples", 0))
                if n_skip_qc > 0:
                    qc_valid_mask[:n_skip_qc] = False
                _save_repair_psd_qc_plot(
                    source.grid_data_uv,
                    repaired_grid,
                    qc_valid_mask,
                    source.sfreq_hz,
                    source.channel_names,
                    sig_report,
                    qc_target,
                    stem=stem,
                )

        return {
            "stem": stem,
            "directory": str(parent),
            "status": "dry_run" if dry_run else "repaired",
            "mode": "uv_and_reorg",
            "uv_output": str(uv_target),
            "reorg_output": str(reorg_target),
            "uv_backup": str(uv_orig),
            "reorg_backup": str(reorg_orig) if reorg_orig.exists() or existing_reorg_src is not None else None,
            "qc_plot": str(qc_target) if (qc_plot and not dry_run) else None,
            "signal_report": sig_report,
        }

    # Standalone _uv_reorg.csv
    read_reorg_path = reorg_orig if (reprocess_from_orig and reorg_orig.exists()) else reorg_target
    source = _load_sceneray_csv(read_reorg_path, layout_override="_uv_reorg.csv")
    repaired_grid, sig_report = repair_sceneray_signals(
        source.grid_data_uv,
        source.valid_sample_mask,
        source.sfreq_hz,
        source.channel_names,
        n_blocks=source.n_blocks,
        sigma_g=sigma_g,
        ar_order=ar_order,
        drift_sigma_s=drift_sigma_s,
        max_pol_df_hz=max_pol_df_hz,
        max_narrow_df_hz=max_narrow_df_hz,
        sideband_sensitivity=sideband_sensitivity,
        auto_tune=auto_tune,
        skip_initial_s=skip_initial_s,
    )
    if not dry_run:
        if not reorg_orig.exists() and reorg_target.is_file():
            reorg_target.rename(reorg_orig)
        _write_repaired_reorg_standalone(source, repaired_grid, reorg_target)
        if qc_plot:
            qc_valid_mask = source.valid_sample_mask.copy()
            n_skip_qc = int(sig_report.get("n_skipped_initial_samples", 0))
            if n_skip_qc > 0:
                qc_valid_mask[:n_skip_qc] = False
            _save_repair_psd_qc_plot(
                source.grid_data_uv,
                repaired_grid,
                qc_valid_mask,
                source.sfreq_hz,
                source.channel_names,
                sig_report,
                qc_target,
                stem=stem,
            )

    return {
        "stem": stem,
        "directory": str(parent),
        "status": "dry_run" if dry_run else "repaired",
        "mode": "reorg_only",
        "reorg_output": str(reorg_target),
        "reorg_backup": str(reorg_orig),
        "qc_plot": str(qc_target) if (qc_plot and not dry_run) else None,
        "signal_report": sig_report,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="lfptp repair-sceneray-csv",
        description=(
            "Repair SceneRay hardware packet-clock, comb, two-state switching, slow "
            "drift, and periodic ~2 s transient glitches directly in source CSV files."
        ),
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Single SceneRay *_uv.csv or *_uv_reorg.csv file.",
    )
    target.add_argument(
        "--input-root",
        type=Path,
        default=None,
        help="Root directory scanned recursively for SceneRay *_uv.csv / *_uv_reorg.csv files.",
    )
    parser.add_argument(
        "--sigma-g",
        type=float,
        default=0.60,
        help="Gaussian smoothing width (seconds) for zero-mean AC slow gain g(t) (default: 0.60).",
    )
    parser.add_argument(
        "--ar-order",
        type=int,
        default=40,
        help="AR whitening order in [1, 120] used during estimation (default: 40).",
    )
    parser.add_argument(
        "--drift-sigma-s",
        type=float,
        default=12.0,
        help="Slow harmonic drift smoothing scale in seconds (>= 1.5, default: 12.0).",
    )
    parser.add_argument(
        "--narrow-df-hz",
        type=float,
        default=0.60,
        help="Exact-harmonic floor-match half-bandwidth in Hz in [0.0, 2.5] (default: 0.60).",
    )
    parser.add_argument(
        "--pol-max-df-hz",
        type=float,
        default=10.0,
        help="Maximum polarized carrier-sideband offset in Hz in [0.0, 12.0] (default: 10.0).",
    )
    parser.add_argument(
        "--sideband-sensitivity",
        type=float,
        default=1.0,
        help="Threshold multiplier in [0.5, 2.0] for sideband/narrowband cleaning (default: 1.0).",
    )
    parser.add_argument(
        "--auto-tune",
        action="store_true",
        help="Sweep Stage-4 fine-tuning parameters automatically on hard-to-recover recordings.",
    )
    parser.add_argument(
        "--skip-initial-s",
        type=float,
        default=0.0,
        help=(
            "Initial raw hardware timeline window in seconds excluded from estimation, "
            "repair, DC restoration, and QC PSD plots (default: 0.0)."
        ),
    )
    parser.add_argument(
        "--reprocess-from-orig",
        action="store_true",
        help="When *.orig.csv backups already exist, read from them and regenerate repaired CSVs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run diagnosis without renaming or writing any CSV files.",
    )
    parser.add_argument(
        "--qc-plot",
        action="store_true",
        help="Write a per-recording PSD before/after comparison PNG (<stem>_repair_psd_qc.png).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional output path for a JSON summary report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not math.isfinite(args.sigma_g) or args.sigma_g <= 0.0:
        print("Invalid input: --sigma-g must be a finite positive number.", file=sys.stderr)
        return 2
    if not (1 <= int(args.ar_order) <= 120):
        print("Invalid input: --ar-order must be an integer between 1 and 120.", file=sys.stderr)
        return 2
    if not math.isfinite(args.drift_sigma_s) or args.drift_sigma_s < 1.5:
        print("Invalid input: --drift-sigma-s must be finite and >= 1.5.", file=sys.stderr)
        return 2
    if not math.isfinite(args.narrow_df_hz) or not (0.0 <= args.narrow_df_hz <= 2.5):
        print("Invalid input: --narrow-df-hz must be finite and in [0.0, 2.5].", file=sys.stderr)
        return 2
    if not math.isfinite(args.pol_max_df_hz) or not (0.0 <= args.pol_max_df_hz <= 12.0):
        print("Invalid input: --pol-max-df-hz must be finite and in [0.0, 12.0].", file=sys.stderr)
        return 2
    if not math.isfinite(args.sideband_sensitivity) or not (0.5 <= args.sideband_sensitivity <= 2.0):
        print("Invalid input: --sideband-sensitivity must be finite and in [0.5, 2.0].", file=sys.stderr)
        return 2
    if not math.isfinite(args.skip_initial_s) or args.skip_initial_s < 0.0:
        print("Invalid input: --skip-initial-s must be a finite non-negative number.", file=sys.stderr)
        return 2

    try:
        groups = discover_sceneray_recording_groups(
            input_path=args.input,
            input_root=args.input_root,
        )
    except (OSError, ValueError) as exc:
        print(f"Invalid input: {exc}", file=sys.stderr)
        return 2

    if not groups:
        print("No SceneRay *_uv.csv or *_uv_reorg.csv files found.", file=sys.stderr)
        return 2

    records: list[dict[str, Any]] = []
    failed = 0
    try:
        for group in groups:
            try:
                rec = repair_recording_group(
                    group,
                    sigma_g=float(args.sigma_g),
                    ar_order=int(args.ar_order),
                    drift_sigma_s=float(args.drift_sigma_s),
                    max_pol_df_hz=float(args.pol_max_df_hz),
                    max_narrow_df_hz=float(args.narrow_df_hz),
                    sideband_sensitivity=float(args.sideband_sensitivity),
                    auto_tune=bool(args.auto_tune),
                    skip_initial_s=float(args.skip_initial_s),
                    reprocess_from_orig=bool(args.reprocess_from_orig),
                    dry_run=bool(args.dry_run),
                    qc_plot=bool(args.qc_plot),
                )
                records.append(rec)
                print(f"[{rec['status']}] {rec['directory']}/{rec['stem']}")
            except Exception as exc:
                failed += 1
                stem_ref = str(group.get("uv") or group.get("reorg") or group.get("dir"))
                records.append({"target": stem_ref, "status": "failed", "error": str(exc)})
                print(f"[failed] {stem_ref}: {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        print("repair-sceneray-csv interrupted.", file=sys.stderr)
        return 130

    if args.report is not None:
        write_json_atomically(
            args.report,
            {
                "sigma_g_s": float(args.sigma_g),
                "ar_order": int(args.ar_order),
                "drift_sigma_s": float(args.drift_sigma_s),
                "narrow_df_hz": float(args.narrow_df_hz),
                "pol_max_df_hz": float(args.pol_max_df_hz),
                "sideband_sensitivity": float(args.sideband_sensitivity),
                "auto_tune": bool(args.auto_tune),
                "skip_initial_s": float(args.skip_initial_s),
                "dry_run": bool(args.dry_run),
                "reprocess_from_orig": bool(args.reprocess_from_orig),
                "total_recordings": len(groups),
                "failed_recordings": failed,
                "records": records,
            },
        )
        print(f"Report written: {args.report.expanduser().resolve()}")

    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
