"""Render streamlined synthetic Build Tensor, Masking, Filter F3, and Fig. 5 overview PDFs.

Reads only already-archived CSV, NPZ, JSON, and PKL outputs under
``/Volumes/VAL/pd/summary/benchmarks/`` and exports transparent vector PDFs
strictly compliant with ``paper/pd/PLOT_PARAMETERS.md`` (<= 190 mm wide).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np
import pandas as pd

from ..viz import defaults as pub
from ..viz import visualpaper as vp
from .raw_power_benchmark import steady_windows_s
from .specparam_aperiodic import APERIODIC_ARCHIVE, CONDITIONS, paired_steady_mae

DEFAULT_BENCHMARKS_ROOT = Path("/Volumes/VAL/pd/summary/benchmarks")
DEFAULT_OVERVIEW_OUT = (
    DEFAULT_BENCHMARKS_ROOT / "build_tensor" / "synthetic_overview" / "figures"
)
DEFAULT_F3_OUT = (
    DEFAULT_BENCHMARKS_ROOT / "filter_validation" / "diagnostics" / "f3_boundary"
)

FONT = pub.FONT
DPI = pub.DPI
TOP_STRIP_BG = pub.TOP_STRIP_BG
RIGHT_STRIP_BG = pub.RIGHT_STRIP_BG
NPG_COLORS = pub.NPG_PALETTE[:6]
BAND_SHADOWS_2_95 = pub.BAND_SHADOWS_2_95
BAND_BOUNDARIES_HZ = pub.BAND_BOUNDARIES_HZ
SPARSE_FREQ_TICKS_95 = pub.SPARSE_FREQ_TICKS_95

SETTING_ORDER = (
    "morlet_0.3s",
    "morlet_5s",
    "multitaper_0.3s_p4",
    "multitaper_0.3s_p6",
    "multitaper_5s_p4",
    "multitaper_5s_p6",
)
SETTING_SHORT_LABELS = ("M 0.3", "M 5.0", "MT 0.3/4", "MT 0.3/6", "MT 5/4", "MT 5/6")

TEN_METRICS = (
    ("raw_power", "Raw Power (dB)"),
    ("specparam_fixed", "Periodic (dB)"),
    ("coherence", "Coherence"),
    ("imcoh_abs", "|ImCoh|"),
    ("plv", "PLV"),
    ("ciplv", "ciPLV*"),
    ("pli", "PLI*"),
    ("wpli", "wPLI"),
    ("psi", "PSI"),
    ("trgc", "TRGC"),
)

_rc_style = pub.rc_style
_style_1d_axis = pub.style_1d_axis
_add_opaque_top_strip = pub.add_opaque_top_strip
_add_opaque_right_strip = pub.add_opaque_right_strip
_place_global_axis_labels_edge_gap = pub.place_global_axis_labels_edge_gap
_place_per_axis_ylabel_edge_gap = pub.place_per_axis_ylabel_edge_gap
_place_per_axis_xlabel_edge_gap = pub.place_per_axis_xlabel_edge_gap
_style_legend = pub.style_legend
_place_bottom_legend = pub.place_bottom_legend
_save_pdf = pub.save_pdf


def _apply_log_freq_95(
    ax: plt.Axes,
    *,
    show_band_shadows: bool = True,
    ticks: Sequence[int] = SPARSE_FREQ_TICKS_95,
    show_xticklabels: bool = True,
) -> None:
    pub.apply_log_freq_axis(
        ax,
        axis="x",
        xlim=(2.0, 95.0),
        ticks=ticks,
        show_xticklabels=show_xticklabels,
        show_band_shadows=show_band_shadows,
        band_shadows=BAND_SHADOWS_2_95,
        boundaries_hz=BAND_BOUNDARIES_HZ,
    )


def _draw_standard_boxplots(
    ax: plt.Axes,
    groups: Sequence[np.ndarray],
    *,
    colors: Sequence[str] = NPG_COLORS,
    seed: int = 20261206,
    box_w: float = 0.54,
    cap_w: float = 0.26,
    jitter_half: float = 0.16,
    point_size: float = 4.0,
) -> None:
    """Draw PLOT_PARAMETERS Section 2.1 Tukey boxplots with median, mean & dots."""
    rng = np.random.default_rng(seed)
    for idx, vals in enumerate(groups):
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue
        col = colors[idx % len(colors)]
        q1, med, q3 = np.percentile(arr, [25.0, 50.0, 75.0])
        iqr = q3 - q1
        low_candidates = arr[arr >= q1 - 1.5 * iqr]
        high_candidates = arr[arr <= q3 + 1.5 * iqr]
        whis_lo = float(np.min(low_candidates)) if low_candidates.size else float(q1)
        whis_hi = float(np.max(high_candidates)) if high_candidates.size else float(q3)
        mean_val = float(np.mean(arr))

        # Box fill (zorder=1) and outline (zorder=3)
        ax.add_patch(
            Rectangle(
                (idx - box_w / 2.0, q1),
                box_w,
                max(q3 - q1, 0.0),
                facecolor=to_rgba(col, 0.30),
                edgecolor="#333333",
                linewidth=0.60,
                zorder=1,
            )
        )
        # Whiskers & caps (zorder=3)
        ax.plot([idx, idx], [whis_lo, q1], color="#333333", lw=0.60, zorder=3)
        ax.plot([idx, idx], [q3, whis_hi], color="#333333", lw=0.60, zorder=3)
        ax.plot(
            [idx - cap_w / 2.0, idx + cap_w / 2.0],
            [whis_lo, whis_lo],
            color="#333333",
            lw=0.60,
            zorder=3,
        )
        ax.plot(
            [idx - cap_w / 2.0, idx + cap_w / 2.0],
            [whis_hi, whis_hi],
            color="#333333",
            lw=0.60,
            zorder=3,
        )
        # Overlaid jittered points (zorder=4)
        jitter = rng.uniform(-jitter_half, jitter_half, size=arr.size)
        ax.scatter(
            np.full(arr.size, idx, dtype=float) + jitter,
            arr,
            s=point_size,
            facecolor=col,
            edgecolor="#222222",
            linewidth=0.35,
            alpha=0.90,
            zorder=4,
            clip_on=False,
        )
        # Median 100% width 0.70 pt (zorder=5)
        ax.plot(
            [idx - box_w / 2.0, idx + box_w / 2.0],
            [med, med],
            color="#111111",
            lw=0.70,
            solid_capstyle="butt",
            zorder=5,
        )
        # Mean 75% centered width 1.00 pt (zorder=6)
        mean_half = 0.5 * 0.75 * box_w
        ax.plot(
            [idx - mean_half, idx + mean_half],
            [mean_val, mean_val],
            color="#111111",
            lw=1.00,
            solid_capstyle="butt",
            zorder=6,
        )
    ax.set_xlim(-0.55, len(groups) - 0.45)


# ---------------------------------------------------------------------------
# Data loaders (read-only from archived benchmark tables / NPZ / JSON)
# ---------------------------------------------------------------------------

def _setting_id_from_cols(method: str, res: float, bw: object) -> str:
    m = str(method).strip().lower()
    r = float(res)
    r_str = "0.3s" if abs(r - 0.3) < 1e-6 else "5s"
    if m == "morlet":
        return f"morlet_{r_str}"
    p = int(round(float(bw)))
    return f"multitaper_{r_str}_p{p}"


def _canonical_comp(raw: str) -> str:
    s = str(raw).replace("−", "-").strip().lower()
    if "truth" in s or "reference" in s or "ref" in s:
        if "lfp-tensorpipe" in s:
            return "tp_truth"
        return "ref_truth"
    return "tp_ref"


def _load_all10_seed_mae(bt_root: Path) -> pd.DataFrame:
    """Return tidy DataFrame(metric, setting, comp, seed, mae) for 10 metrics."""
    rows: list[pd.DataFrame] = []

    # 1. Raw Power
    df_rp = pd.read_csv(bt_root / "raw_power" / "data" / "spectral_s1_seed_mae.csv")
    df_rp["setting"] = [
        _setting_id_from_cols(m, r, b)
        for m, r, b in zip(df_rp["method"], df_rp["resolution_s"], df_rp["bandwidth_product"])
    ]
    df_rp["comp"] = df_rp["comparison"].map(_canonical_comp)
    df_rp["metric"] = "raw_power"
    rows.append(df_rp[["metric", "setting", "comp", "seed", "mae_db"]].rename(columns={"mae_db": "mae"}))

    # 2. SpecParam fixed (baseline, No smoothing)
    df_sp = pd.read_csv(bt_root / "specparam" / "data" / "spectral_s3_seed_mae.csv")
    df_sp = df_sp[
        (df_sp["experiment"] == "baseline")
        & (df_sp["mode"] == "fixed")
        & (df_sp["smoothing"] == "No smoothing")
    ].copy()
    df_sp["setting"] = [
        _setting_id_from_cols(m, r, b)
        for m, r, b in zip(df_sp["method"], df_sp["resolution_s"], df_sp["bandwidth_product"])
    ]
    df_sp["comp"] = df_sp["comparison"].map(_canonical_comp)
    df_sp["metric"] = "specparam_fixed"
    rows.append(df_sp[["metric", "setting", "comp", "seed", "mae_db"]].rename(columns={"mae_db": "mae"}))

    # 3–10. Connectivity metrics
    conn_files = {
        "coherence": bt_root / "connectivity" / "coherence" / "data" / "coherence_seed_mae.csv",
        "imcoh_abs": bt_root / "connectivity" / "imcoh_abs" / "data" / "seed_mae.csv",
        "plv": bt_root / "connectivity" / "plv" / "data" / "seed_mae.csv",
        "ciplv": bt_root / "connectivity" / "ciplv" / "data" / "seed_mae.csv",
        "pli": bt_root / "connectivity" / "pli" / "data" / "seed_mae.csv",
        "wpli": bt_root / "connectivity" / "wpli" / "data" / "seed_mae.csv",
        "psi": bt_root / "connectivity" / "psi" / "data" / "psi_seed_mae.csv",
        "trgc": bt_root / "connectivity" / "trgc" / "data" / "trgc_seed_mae.csv",
    }
    for metric, path in conn_files.items():
        df = pd.read_csv(path)
        df["comp"] = df["comparison"].map(_canonical_comp)
        df["metric"] = metric
        rows.append(df[["metric", "setting", "comp", "seed", "mae"]])

    return pd.concat(rows, ignore_index=True)


def _load_all10_freq_mae(bt_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (freq_df for 9 spectral/conn metrics, psi_band_df for PSI)."""
    rows: list[pd.DataFrame] = []

    # Raw Power
    df_rp = pd.read_csv(bt_root / "raw_power" / "data" / "spectral_s1_seed_frequency_mae.csv")
    df_rp["setting"] = [
        _setting_id_from_cols(m, r, b)
        for m, r, b in zip(df_rp["method"], df_rp["resolution_s"], df_rp["bandwidth_product"])
    ]
    df_rp["comp"] = df_rp["comparison"].map(_canonical_comp)
    df_rp["metric"] = "raw_power"
    rows.append(
        df_rp.groupby(["metric", "setting", "comp", "seed", "frequency_hz"], as_index=False)["mae_db"]
        .mean()
        .rename(columns={"mae_db": "mae"})
    )

    # SpecParam fixed
    df_sp = pd.read_csv(bt_root / "specparam" / "data" / "spectral_s3_seed_frequency_mae.csv")
    df_sp = df_sp[
        (df_sp["experiment"] == "baseline")
        & (df_sp["mode"] == "fixed")
        & (df_sp["smoothing"] == "No smoothing")
    ].copy()
    df_sp["setting"] = [
        _setting_id_from_cols(m, r, b)
        for m, r, b in zip(df_sp["method"], df_sp["resolution_s"], df_sp["bandwidth_product"])
    ]
    df_sp["comp"] = df_sp["comparison"].map(_canonical_comp)
    df_sp["metric"] = "specparam_fixed"
    rows.append(
        df_sp.groupby(["metric", "setting", "comp", "seed", "frequency_hz"], as_index=False)["mae_db"]
        .mean()
        .rename(columns={"mae_db": "mae"})
    )

    conn_freq_files = {
        "coherence": bt_root / "connectivity" / "coherence" / "data" / "coherence_seed_frequency_mae.csv",
        "imcoh_abs": bt_root / "connectivity" / "imcoh_abs" / "data" / "frequency_mae.csv",
        "plv": bt_root / "connectivity" / "plv" / "data" / "frequency_mae.csv",
        "ciplv": bt_root / "connectivity" / "ciplv" / "data" / "frequency_mae.csv",
        "pli": bt_root / "connectivity" / "pli" / "data" / "frequency_mae.csv",
        "wpli": bt_root / "connectivity" / "wpli" / "data" / "frequency_mae.csv",
        "trgc": bt_root / "connectivity" / "trgc" / "data" / "trgc_seed_frequency_mae.csv",
    }
    for metric, path in conn_freq_files.items():
        df = pd.read_csv(path)
        df["comp"] = df["comparison"].map(_canonical_comp)
        df["metric"] = metric
        rows.append(
            df.groupby(["metric", "setting", "comp", "seed", "frequency_hz"], as_index=False)["mae"].mean()
        )

    df_psi = pd.read_csv(bt_root / "connectivity" / "psi" / "data" / "psi_seed_band_mae.csv")
    df_psi["comp"] = df_psi["comparison"].map(_canonical_comp)
    df_psi_agg = df_psi.groupby(["setting", "comp", "seed", "band"], as_index=False)["mae"].mean()
    return pd.concat(rows, ignore_index=True), df_psi_agg


def _load_steady_curves(
    bt_root: Path, setting_id: str
) -> dict[str, dict[str, object]]:
    """Load Before/After steady-state truth, TP, and Ref curves for all 10 metrics."""
    out: dict[str, dict[str, object]] = {}

    # 1. Raw Power
    with np.load(bt_root / "raw_power" / "data" / "spectral_s1_tfr.npz") as d:
        freqs = d["frequencies_hz"]
        times = d["times_s"]
        transition = d["transition_s"]
        sids = [
            _setting_id_from_cols(m, r, b)
            for m, r, b in zip(d["methods"], d["resolutions_s"], d["bandwidth_products"])
        ]
        idx = sids.index(setting_id)
        windows = steady_windows_s(times[[0, -1]], transition)
        tp_full = d["lfp_tensorpipe_psd"][idx]
        ft_full = d["fieldtrip_psd"][idx]
        tr_full = d["truth_psd"]
        valid_t = np.isfinite(tp_full).all(axis=0)
        steady_tr, steady_tp, steady_ft = [], [], []
        for _, lo, hi in windows:
            mask = valid_t & (times >= lo) & (times <= hi)
            steady_tr.append(10.0 * np.log10(np.nanmean(tr_full[:, mask], axis=1) * 1e12))
            steady_tp.append(10.0 * np.log10(np.nanmean(tp_full[:, mask], axis=1) * 1e12))
            steady_ft.append(10.0 * np.log10(np.nanmean(ft_full[:, mask], axis=1) * 1e12))
        out["raw_power"] = {
            "kind": "curve",
            "freqs": freqs,
            "truth": np.asarray(steady_tr),
            "tp": np.asarray(steady_tp),
            "ref": np.asarray(steady_ft),
            "ylim": (-33.0, 20.0),
            "yticks": (-20.0, 0.0, 20.0),
        }

    # 2. SpecParam fixed
    with np.load(bt_root / "specparam" / "data" / "spectral_s3_tfr.npz") as d:
        freqs = d["frequencies_hz"]
        modes = [str(m) for m in d["modes"]]
        sids = [
            _setting_id_from_cols(m, r, b)
            for m, r, b in zip(d["methods"], d["resolutions_s"], d["bandwidth_products"])
        ]
        m_idx = modes.index("fixed")
        s_idx = sids.index(setting_id)
        arr = d["steady_spectra_db"][m_idx, s_idx]  # (3 sources, 2 states, 187)
        out["specparam_fixed"] = {
            "kind": "curve",
            "freqs": freqs,
            "truth": arr[0],
            "tp": arr[1],
            "ref": arr[2],
            "ylim": (-2.0, 14.0),
            "yticks": (0.0, 6.0, 12.0),
        }

    # 3. Coherence
    with np.load(bt_root / "connectivity" / "coherence" / "data" / "coherence_surfaces.npz") as d:
        sids = [str(s) for s in d["setting_ids"]]
        idx = sids.index(setting_id)
        out["coherence"] = {
            "kind": "curve",
            "freqs": d["frequencies_hz"],
            "truth": d["plateau_truth"],
            "tp": d["steady"][idx, :, 0, :],
            "ref": d["steady"][idx, :, 1, :],
            "ylim": (0.0, 1.0),
            "yticks": (0.0, 0.5, 1.0),
        }

    # 4–8. Remaining undirected metrics
    for metric in ("imcoh_abs", "plv", "ciplv", "pli", "wpli"):
        with np.load(bt_root / "connectivity" / metric / "data" / "surfaces.npz") as d:
            sids = [str(s) for s in d["setting_ids"]]
            idx = sids.index(setting_id)
            # steady shape: (6 settings, 2 states [Before, After], 2 tools, 2 cond [0=Coupled], 94 freqs)
            tp_st = d["steady"][idx, :, 0, 0, :]
            ref_st = d["steady"][idx, :, 1, 0, :]
            ymax = 1.0 if (
                metric in ("plv", "wpli", "ciplv")
                or float(np.nanmax([np.nanmax(tp_st), np.nanmax(ref_st)])) > 0.72
            ) else 0.75
            yticks = (0.0, 0.5, 1.0) if ymax == 1.0 else (0.0, 0.35, 0.7)
            out[metric] = {
                "kind": "curve",
                "freqs": d["frequencies_hz"],
                "truth": d["plateau_truth"],
                "tp": tp_st,
                "ref": ref_st,
                "ylim": (0.0, ymax),
                "yticks": yticks,
            }

    # 9. PSI (band-based: Before/After across low-β & high-β)
    with np.load(bt_root / "connectivity" / "psi" / "data" / "psi_surfaces.npz") as d:
        sids = [str(s) for s in d["setting_ids"]]
        idx = sids.index(setting_id)
        df_psi_b = pd.read_csv(bt_root / "connectivity" / "psi" / "data" / "psi_seed_bands.csv")
        df_psi_b = df_psi_b[df_psi_b["setting"] == setting_id].copy()
        out["psi"] = {
            "kind": "psi_bands",
            "truth": d["plateau_truth"],  # (2 states, 2 bands)
            "steady_df": df_psi_b,
        }

    # 10. TRGC
    with np.load(bt_root / "connectivity" / "trgc" / "data" / "trgc_surfaces.npz") as d:
        sids = [str(s) for s in d["setting_ids"]]
        idx = sids.index(setting_id)
        out["trgc"] = {
            "kind": "curve",
            "freqs": d["frequencies_hz"],
            "truth": d["plateau_truth"],
            "tp": d["steady"][idx, :, 0, :],
            "ref": d["steady"][idx, :, 1, :],
            "ylim": (-0.12, 0.24),
            "yticks": (-0.1, 0.0, 0.1, 0.2),
        }

    return out


# ---------------------------------------------------------------------------
# Supp. Fig. S5: 10-Metric Synthetic MAE Overview (3 compact PDFs)
# ---------------------------------------------------------------------------

def render_supp_s5_mae_canonical(
    df_mae: pd.DataFrame, setting_id: str, kernel_label: str, out_path: Path
) -> Path:
    """2×5 homogeneous boxplot grid for one canonical setting (<= 175 mm wide)."""
    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=5,
            boxsize_mm=(21.5, 25.0),
            panel_gap_mm=(11.5, 11.5),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)
        sub_set = df_mae[df_mae["setting"] == setting_id]

        for idx, (mkey, mlabel) in enumerate(TEN_METRICS):
            r, c = divmod(idx, 5)
            ax = axes[r, c]
            _style_1d_axis(ax)
            sub = sub_set[sub_set["metric"] == mkey]
            groups = [
                sub[sub["comp"] == comp]["mae"].to_numpy(dtype=float)
                for comp in ("tp_truth", "ref_truth", "tp_ref")
            ]
            _draw_standard_boxplots(ax, groups, colors=NPG_COLORS[:3], seed=20261206 + idx)
            all_vals = np.concatenate([g[np.isfinite(g)] for g in groups if g.size])
            ymax = float(np.max(all_vals)) if all_vals.size else 1.0
            top = max(ymax * 1.18, 0.05)
            ax.set_ylim(-0.04 * top, top)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.set_xticks([0, 1, 2])
            if r == 1:
                ax.set_xticklabels(["TP\n−GT", "Ref\n−GT", "TP\n−Ref"], rotation=0, ha="center", va="top")
            else:
                ax.set_xticklabels([])
            _add_opaque_top_strip(fig, ax, mlabel)

        # Compact inside legend in first panel with headroom if needed
        handles = [
            Patch(facecolor=to_rgba(NPG_COLORS[0], 0.30), edgecolor="#333333", lw=0.60, label="LFP-TensorPipe − truth"),
            Patch(facecolor=to_rgba(NPG_COLORS[1], 0.30), edgecolor="#333333", lw=0.60, label="FieldTrip / Brainstorm* − truth"),
            Patch(facecolor=to_rgba(NPG_COLORS[2], 0.30), edgecolor="#333333", lw=0.60, label="LFP-TensorPipe − Ref"),
        ]
        # Place clean single-row legend centered below bottom x-ticks without cluttering boxes
        fig.canvas.draw()
        _place_global_axis_labels_edge_gap(
            fig,
            axes,
            y_label=f"Full-TFR seed MAE ({kernel_label})",
        )
        renderer = fig.canvas.get_renderer()
        fig_h_px = float(fig.bbox.height)
        bottom_px = min(
            t.get_window_extent(renderer).y0
            for ax in axes[-1, :]
            for t in ax.get_xticklabels()
            if t.get_text().strip()
        )
        leg_y = (bottom_px - 3.0 * (fig.dpi / 25.4)) / fig_h_px
        cx = 0.5 * (
            min(ax.get_position().x0 for ax in axes.ravel())
            + max(ax.get_position().x1 for ax in axes.ravel())
        )
        leg = fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(cx, leg_y),
            ncol=3,
            fontsize=7.0,
            frameon=True,
            handlelength=1.2,
            handletextpad=0.4,
            borderpad=0.35,
            columnspacing=1.0,
        )
        _style_legend(leg)
        return _save_pdf(fig, out_path)


def render_supp_s5_all6_settings(df_mae: pd.DataFrame, out_path: Path) -> Path:
    """2×5 discrete-X median±IQR lineplot across all 6 kernel settings."""
    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=5,
            boxsize_mm=(23.5, 20.0),
            panel_gap_mm=(11.0, 11.0),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)
        xs = np.arange(len(SETTING_ORDER), dtype=float)
        dodges = (-0.08, 0.0, 0.08)
        comps = ("tp_truth", "ref_truth", "tp_ref")
        linestyles = ("-", "--", "-")

        for idx, (mkey, mlabel) in enumerate(TEN_METRICS):
            r, c = divmod(idx, 5)
            ax = axes[r, c]
            _style_1d_axis(ax)
            sub = df_mae[df_mae["metric"] == mkey]
            ymax = 0.0
            for ci, (comp, col, ls, dg) in enumerate(
                zip(comps, NPG_COLORS[:3], linestyles, dodges, strict=True)
            ):
                meds, lo_err, hi_err = [], [], []
                for sid in SETTING_ORDER:
                    vals = sub[(sub["setting"] == sid) & (sub["comp"] == comp)]["mae"].to_numpy(dtype=float)
                    vals = vals[np.isfinite(vals)]
                    if vals.size:
                        q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
                        meds.append(q50)
                        lo_err.append(q50 - q25)
                        hi_err.append(q75 - q50)
                        ymax = max(ymax, q75)
                    else:
                        meds.append(np.nan)
                        lo_err.append(0.0)
                        hi_err.append(0.0)
                ax.errorbar(
                    xs + dg,
                    meds,
                    yerr=[lo_err, hi_err],
                    color=col,
                    linestyle=ls,
                    linewidth=1.00,
                    marker="o",
                    markersize=2.6,
                    markeredgecolor="#222222",
                    markeredgewidth=0.35,
                    elinewidth=0.60,
                    capsize=1.8,
                    zorder=3 + ci,
                )
            top = max(ymax * 1.18, 0.05)
            ax.set_ylim(-0.04 * top, top)
            ax.set_xlim(-0.45, len(SETTING_ORDER) - 0.55)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.set_xticks(xs)
            if r == 1:
                ax.set_xticklabels(SETTING_SHORT_LABELS, rotation=90, ha="center", va="top")
            else:
                ax.set_xticklabels([])
            _add_opaque_top_strip(fig, ax, mlabel)

        _place_global_axis_labels_edge_gap(
            fig,
            axes,
            x_label="Spectral kernel setting",
            y_label="Seed MAE (median ± IQR)",
        )
        handles = [
            Line2D([], [], color=NPG_COLORS[0], ls="-", lw=1.00, marker="o", markersize=2.6, markeredgecolor="#222222", markeredgewidth=0.35, label="LFP-TensorPipe − truth"),
            Line2D([], [], color=NPG_COLORS[1], ls="--", lw=1.00, marker="o", markersize=2.6, markeredgecolor="#222222", markeredgewidth=0.35, label="FieldTrip / Brainstorm* − truth"),
            Line2D([], [], color=NPG_COLORS[2], ls="-", lw=1.00, marker="o", markersize=2.6, markeredgecolor="#222222", markeredgewidth=0.35, label="LFP-TensorPipe − Ref"),
        ]
        renderer = fig.canvas.get_renderer()
        fig_h_px = float(fig.bbox.height)
        bottom_px = min(
            t.get_window_extent(renderer).y0
            for t in fig.texts
            if "Spectral kernel setting" in t.get_text()
        )
        leg_y = (bottom_px - 2.5 * (fig.dpi / 25.4)) / fig_h_px
        cx = 0.5 * (
            min(ax.get_position().x0 for ax in axes.ravel())
            + max(ax.get_position().x1 for ax in axes.ravel())
        )
        leg = fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(cx, leg_y),
            ncol=3,
            fontsize=7.0,
            frameon=True,
            handlelength=1.4,
            handletextpad=0.4,
            borderpad=0.35,
            columnspacing=1.0,
        )
        _style_legend(leg)
        return _save_pdf(fig, out_path)


# ---------------------------------------------------------------------------
# Supp. Fig. S6: 10-Metric Steady-State Before/After & Frequency MAE
# ---------------------------------------------------------------------------

def _draw_steady_cell(
    ax: plt.Axes,
    mkey: str,
    info: dict[str, object],
    st_i: int,
    *,
    show_x: bool,
    psi_ylim: tuple[float, float] = (-0.35, 0.35),
    psi_yticks: Sequence[float] = (-0.3, 0.0, 0.3),
) -> None:
    """Draw one Before/After steady-state curve or PSI band boxplot cell."""
    _style_1d_axis(ax)
    if info["kind"] == "curve":
        freqs = info["freqs"]
        _apply_log_freq_95(ax, show_band_shadows=True, show_xticklabels=show_x)
        ax.plot(freqs, info["truth"][st_i], color=NPG_COLORS[0], ls=":", lw=1.00, zorder=3)
        ax.plot(freqs, info["tp"][st_i], color=NPG_COLORS[1], ls="-", lw=1.00, zorder=4)
        ax.plot(freqs, info["ref"][st_i], color=NPG_COLORS[2], ls="--", lw=1.00, zorder=5)
        if mkey == "trgc":
            ax.axhline(0.0, color="#404040", ls=":", lw=0.60, alpha=0.60, zorder=2)
        ax.set_ylim(*info["ylim"])
        ax.set_yticks(info["yticks"])
    else:
        # PSI discrete low-β / high-β steady summary (Before / After)
        df_p = info["steady_df"]
        st_name = "Before" if st_i == 0 else "After"
        sub_st = df_p[df_p["state"] == st_name]
        bands = ("beta_low", "beta_high")
        truth_b = info["truth"][st_i]
        ax.axhline(0.0, color="#404040", ls=":", lw=0.60, alpha=0.60, zorder=1)
        groups, gcols, xticks_pos = [], [], []
        for bi, bkey in enumerate(bands):
            x0 = bi * 2.4
            ax.plot(
                [x0 - 0.35, x0 + 1.35],
                [truth_b[bi], truth_b[bi]],
                color=NPG_COLORS[0],
                ls=":",
                lw=1.00,
                zorder=6,
            )
            for ti, tname in enumerate(("LFP-TensorPipe", "FieldTrip")):
                vals = sub_st[(sub_st["band"] == bkey) & (sub_st["tool"] == tname)]["psi"].to_numpy(dtype=float)
                groups.append(vals)
                gcols.append(NPG_COLORS[1 + ti])
                xticks_pos.append(x0 + ti * 0.9)
        rng = np.random.default_rng(20261206 + st_i)
        for xp, vals, col in zip(xticks_pos, groups, gcols, strict=True):
            vals = vals[np.isfinite(vals)]
            if not vals.size:
                continue
            q1, med, q3 = np.percentile(vals, [25.0, 50.0, 75.0])
            iqr = q3 - q1
            lo_c = vals[vals >= q1 - 1.5 * iqr]
            hi_c = vals[vals <= q3 + 1.5 * iqr]
            wlo = float(np.min(lo_c)) if lo_c.size else q1
            whi = float(np.max(hi_c)) if hi_c.size else q3
            ax.add_patch(
                Rectangle(
                    (xp - 0.27, q1),
                    0.54,
                    max(q3 - q1, 0.0),
                    facecolor=to_rgba(col, 0.30),
                    edgecolor="#333333",
                    lw=0.60,
                    zorder=2,
                )
            )
            ax.plot([xp, xp], [wlo, q1], color="#333333", lw=0.60, zorder=3)
            ax.plot([xp, xp], [q3, whi], color="#333333", lw=0.60, zorder=3)
            ax.plot([xp - 0.27, xp + 0.27], [med, med], color="#111111", lw=0.70, zorder=5)
            ax.scatter(
                xp + rng.uniform(-0.12, 0.12, size=vals.size),
                vals,
                s=2.5,
                facecolor=col,
                edgecolor="#222222",
                lw=0.25,
                alpha=0.85,
                zorder=4,
            )
        ax.set_xlim(-0.55, 3.85)
        ax.set_ylim(*psi_ylim)
        ax.set_yticks(psi_yticks)
        ax.set_xticks([0.45, 2.85])
        ax.set_xticklabels(["low-β", "high-β"] if show_x else [])


def render_supp_s5_steady_mt5s_p6_remaining6(bt_root: Path, out_path: Path) -> Path:
    """2×6 Before/After MT 5 s P=6 steady curves for the 6 metrics omitted from Main Fig. 5D."""
    steady = _load_steady_curves(bt_root, "multitaper_5s_p6")
    remaining_metrics = (
        ("specparam_fixed", "Periodic (dB)"),
        ("plv", "PLV"),
        ("ciplv", "ciPLV*"),
        ("pli", "PLI*"),
        ("wpli", "wPLI"),
        ("psi", "PSI"),
    )
    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=len(remaining_metrics),
            boxsize_mm=(19.5, 16.5),
            panel_gap_mm=(8.5, 3.8),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)
        for c, (mkey, mlabel) in enumerate(remaining_metrics):
            info = steady[mkey]
            for st_i in (0, 1):
                ax = axes[st_i, c]
                _draw_steady_cell(
                    ax,
                    mkey,
                    info,
                    st_i,
                    show_x=(st_i == 1),
                    psi_ylim=(-0.52, 0.52),
                    psi_yticks=(-0.5, 0.0, 0.5),
                )
                if st_i == 0:
                    _add_opaque_top_strip(fig, ax, mlabel)
                if c == len(remaining_metrics) - 1:
                    _add_opaque_right_strip(fig, ax, "Before" if st_i == 0 else "After")

        _place_global_axis_labels_edge_gap(
            fig,
            axes,
            x_label="Frequency (Hz) / PSI band",
            y_label="Steady-state value (MT 5 s, P=6)",
        )
        handles = [
            Line2D([], [], color=NPG_COLORS[0], ls=":", lw=1.00, label="Analytic truth"),
            Line2D([], [], color=NPG_COLORS[1], ls="-", lw=1.00, label="LFP-TensorPipe"),
            Line2D([], [], color=NPG_COLORS[2], ls="--", lw=1.00, label="FieldTrip / Brainstorm*"),
        ]
        _place_bottom_legend(
            fig,
            axes,
            handles,
            ncol=3,
            fontsize=7.0,
            anchor_text_substr="Frequency",
        )
        return _save_pdf(fig, out_path)


def render_supp_s6_steady(bt_root: Path, setting_id: str, out_path: Path) -> Path:
    """4×5 grid: Top-5 metrics (Before/After) + Bottom-5 metrics (Before/After)."""
    steady = _load_steady_curves(bt_root, setting_id)
    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=4,
            ncols=5,
            boxsize_mm=(23.5, 17.5),
            panel_gap_mm=(10.5, 4.0),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)
        # Push bottom block (rows 2–3) slightly down to leave room for its top strips
        shift_frac = 8.0 / (float(fig.get_figheight()) * 25.4)
        for r in (2, 3):
            for c in range(5):
                pos = axes[r, c].get_position()
                axes[r, c].set_position([pos.x0, pos.y0 - shift_frac, pos.width, pos.height])

        for block_idx, row_pair in enumerate(((0, 1), (2, 3))):
            block_metrics = TEN_METRICS[block_idx * 5 : (block_idx + 1) * 5]
            for c, (mkey, mlabel) in enumerate(block_metrics):
                info = steady[mkey]
                for st_i, r in enumerate(row_pair):
                    ax = axes[r, c]
                    _draw_steady_cell(ax, mkey, info, st_i, show_x=(st_i == 1))
                    if st_i == 0:
                        _add_opaque_top_strip(fig, ax, mlabel)
                    if c == 4:
                        _add_opaque_right_strip(fig, ax, "Before" if st_i == 0 else "After")

        _place_global_axis_labels_edge_gap(
            fig,
            axes,
            x_label="Frequency (Hz) / PSI band",
            y_label="Steady-state value (Morlet 0.3 s)",
        )
        # Single horizontal 7 pt shared legend below X label (avoids crowding 21 mm box)
        handles = [
            Line2D([], [], color=NPG_COLORS[0], ls=":", lw=1.00, label="Analytic truth"),
            Line2D([], [], color=NPG_COLORS[1], ls="-", lw=1.00, label="LFP-TensorPipe"),
            Line2D([], [], color=NPG_COLORS[2], ls="--", lw=1.00, label="FieldTrip / Brainstorm*"),
        ]
        _place_bottom_legend(
            fig,
            axes,
            handles,
            ncol=3,
            fontsize=7.0,
            anchor_text_substr="Frequency",
        )
        return _save_pdf(fig, out_path)


def render_supp_s6_frequency_mae(
    df_freq: pd.DataFrame, df_psi_band: pd.DataFrame, out_path: Path
) -> Path:
    """2×5 frequency-resolved MAE across Morlet 0.3 s (solid) & MT 5 s P=6 (dashed)."""
    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=5,
            boxsize_mm=(23.5, 22.0),
            panel_gap_mm=(11.0, 10.5),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)

        for idx, (mkey, mlabel) in enumerate(TEN_METRICS):
            r, c = divmod(idx, 5)
            ax = axes[r, c]
            _style_1d_axis(ax)
            show_x = r == 1
            if mkey != "psi":
                _apply_log_freq_95(ax, show_band_shadows=True, show_xticklabels=show_x)
                sub = df_freq[df_freq["metric"] == mkey]
                ymax = 0.0
                for sid, ls in (("morlet_0.3s", "-"), ("multitaper_5s_p6", "--")):
                    for comp, col in (("tp_truth", NPG_COLORS[0]), ("tp_ref", NPG_COLORS[2])):
                        s_df = sub[(sub["setting"] == sid) & (sub["comp"] == comp)]
                        grp = s_df.groupby("frequency_hz")["mae"]
                        freqs = grp.mean().index.to_numpy(dtype=float)
                        mean_v = grp.mean().to_numpy(dtype=float)
                        sem_v = grp.sem().fillna(0.0).to_numpy(dtype=float)
                        ax.fill_between(
                            freqs,
                            np.maximum(mean_v - sem_v, 0.0),
                            mean_v + sem_v,
                            color=col,
                            alpha=0.25,
                            edgecolor="none",
                            zorder=2,
                        )
                        ax.plot(freqs, mean_v, color=col, ls=ls, lw=1.00, zorder=3)
                        if mean_v.size:
                            ymax = max(ymax, float(np.nanmax(mean_v + sem_v)))
                top = max(ymax * 1.18, 0.05)
                ax.set_ylim(0.0, top)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            else:
                # PSI band MAE for low-β and high-β
                xs = np.array([0.0, 1.0])
                ymax = 0.0
                for si, (sid, ls, dg0) in enumerate((("morlet_0.3s", "-", -0.09), ("multitaper_5s_p6", "--", 0.09))):
                    for ci, (comp, col) in enumerate((("tp_truth", NPG_COLORS[0]), ("tp_ref", NPG_COLORS[2]))):
                        means, sems = [], []
                        for bkey in ("beta_low", "beta_high"):
                            vals = df_psi_band[
                                (df_psi_band["setting"] == sid)
                                & (df_psi_band["comp"] == comp)
                                & (df_psi_band["band"] == bkey)
                            ]["mae"]
                            mean, sem = vals.mean(), vals.sem()
                            means.append(mean)
                            sems.append(sem)
                            ymax = max(ymax, mean + sem)
                        ax.errorbar(
                            xs + dg0 + (ci - 0.5) * 0.06,
                            means,
                            yerr=sems,
                            color=col,
                            ls=ls,
                            lw=1.00,
                            marker="o",
                            markersize=2.8,
                            markeredgecolor="#222222",
                            markeredgewidth=0.35,
                            elinewidth=0.60,
                            capsize=1.8,
                            zorder=3 + ci,
                        )
                top = max(ymax * 1.18, 0.05)
                ax.set_xlim(-0.45, 1.45)
                ax.set_ylim(0.0, top)
                ax.set_xticks([0.0, 1.0])
                ax.set_xticklabels(["low-β", "high-β"] if show_x else [])
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            _add_opaque_top_strip(fig, ax, mlabel)

        _place_global_axis_labels_edge_gap(
            fig,
            axes,
            x_label="Frequency (Hz) / PSI band",
            y_label="Steady-state MAE (mean ± SEM)",
        )
        handles = [
            Line2D([], [], color=NPG_COLORS[0], ls="-", lw=1.00, label="TP − truth (Morlet 0.3 s)"),
            Line2D([], [], color=NPG_COLORS[0], ls="--", lw=1.00, label="TP − truth (MT 5 s, P=6)"),
            Line2D([], [], color=NPG_COLORS[2], ls="-", lw=1.00, label="TP − Ref (Morlet 0.3 s)"),
            Line2D([], [], color=NPG_COLORS[2], ls="--", lw=1.00, label="TP − Ref (MT 5 s, P=6)"),
        ]
        renderer = fig.canvas.get_renderer()
        fig_h_px = float(fig.bbox.height)
        bottom_px = min(
            t.get_window_extent(renderer).y0
            for t in fig.texts
            if "Frequency" in t.get_text()
        )
        leg_y = (bottom_px - 2.5 * (fig.dpi / 25.4)) / fig_h_px
        cx = 0.5 * (
            min(ax.get_position().x0 for ax in axes.ravel())
            + max(ax.get_position().x1 for ax in axes.ravel())
        )
        leg = fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(cx, leg_y),
            ncol=2,
            fontsize=7.0,
            frameon=True,
            handlelength=1.4,
            handletextpad=0.4,
            borderpad=0.35,
            columnspacing=1.2,
        )
        _style_legend(leg)
        return _save_pdf(fig, out_path)


# ---------------------------------------------------------------------------
# Supp. Fig. S7: SpecParam 3 Modes & Smoothing Ablation (3 standalone PDFs)
# ---------------------------------------------------------------------------

def render_supp_s7_specparam(bt_root: Path, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    sp_dir = bt_root / "specparam" / "data"

    # 1. Steady-state periodic curves across non-fixed modes (MT 5 s, P = 6; fixed shown in S5A)
    with np.load(sp_dir / "spectral_s3_tfr.npz") as d:
        freqs = d["frequencies_hz"]
        modes = [str(m) for m in d["modes"]]
        sids = [
            _setting_id_from_cols(m, r, b)
            for m, r, b in zip(d["methods"], d["resolutions_s"], d["bandwidth_products"])
        ]
        s_idx = sids.index("multitaper_5s_p6")
        arr = d["steady_spectra_db"]  # (3 modes, 6 settings, 3 sources, 2 states, 187)

    mode_titles = ("knee", "fixed_floor")
    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=len(mode_titles),
            boxsize_mm=(30.0, 22.0),
            panel_gap_mm=(4.5, 4.0),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)
        for ci, mname in enumerate(mode_titles):
            mi = modes.index(mname)
            for ri, st_name in enumerate(("Before", "After")):
                ax = axes[ri, ci]
                _style_1d_axis(ax)
                _apply_log_freq_95(ax, show_band_shadows=True, show_xticklabels=(ri == 1))
                ax.plot(freqs, arr[mi, s_idx, 0, ri], color=NPG_COLORS[0], ls=":", lw=1.00, zorder=3)
                ax.plot(freqs, arr[mi, s_idx, 1, ri], color=NPG_COLORS[1], ls="-", lw=1.00, zorder=4)
                if mname != "fixed_floor" and np.isfinite(arr[mi, s_idx, 2, ri]).any():
                    ax.plot(freqs, arr[mi, s_idx, 2, ri], color=NPG_COLORS[2], ls="--", lw=1.00, zorder=5)
                ax.set_ylim(-1.5, 15.0)
                ax.set_yticks((0.0, 6.0, 12.0))
                if ci > 0:
                    ax.set_yticklabels([])
                if ri == 0:
                    _add_opaque_top_strip(fig, ax, mname)
                if ci == len(mode_titles) - 1:
                    _add_opaque_right_strip(fig, ax, st_name)
        handles = [
            Line2D([], [], color=NPG_COLORS[0], ls=":", lw=1.00, label="Analytic truth"),
            Line2D([], [], color=NPG_COLORS[1], ls="-", lw=1.00, label="LFP-TensorPipe"),
            Line2D([], [], color=NPG_COLORS[2], ls="--", lw=1.00, label="FieldTrip"),
        ]
        _place_global_axis_labels_edge_gap(
            fig,
            axes,
            x_label="Frequency (Hz)",
            y_label="Periodic power (dB, MT 5 s P=6)",
        )
        _place_bottom_legend(
            fig,
            axes,
            handles,
            ncol=3,
            fontsize=7.0,
            gap_mm=2.0,
            anchor_text_substr="Frequency (Hz)",
        )
        paths.append(_save_pdf(fig, out_dir / "synthetic_overview_specparam_modes_periodic.pdf"))

    # 2. Aperiodic parameter MAE across modes & canonical kernels (1×4 discrete-X errorbars)
    cases = [CONDITIONS.index(("morlet", 0.3, None)), CONDITIONS.index(("multitaper", 5.0, 6.0))]
    df_ap = paired_steady_mae(sp_dir / APERIODIC_ARCHIVE, cases)
    df_ap["setting"] = [
        _setting_id_from_cols(m, r, b)
        for m, r, b in zip(df_ap["method"], df_ap["resolution_s"], df_ap["bandwidth_product"])
    ]
    df_ap["comp"] = df_ap["comparison"].map(_canonical_comp)
    ap_panels = (
        ("offset", "Offset MAE (dB)", ("fixed", "knee", "fixed_floor")),
        ("exponent", "Exponent MAE", ("fixed", "knee", "fixed_floor")),
        ("knee_frequency", "Knee freq. MAE (Hz)", ("knee",)),
        ("floor", "Floor MAE (µV²/Hz)", ("fixed_floor",)),
    )
    with plt.rc_context(_rc_style()):
        ncols = len(ap_panels)
        fig, axes, _ = vp._init_box_figure(
            nrows=1,
            ncols=ncols,
            boxsize_mm=(30.0, 25.0),
            panel_gap_mm=(13.0, 4.0),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)
        for ci, (pkey, ptitle, mlist) in enumerate(ap_panels):
            ax = axes[0, ci]
            _style_1d_axis(ax)
            sub = df_ap[df_ap["parameter"] == pkey]
            xs = np.arange(len(mlist), dtype=float)
            ymax = 0.0
            series_specs = (
                ("morlet_0.3s", "tp_truth", NPG_COLORS[0], "-", -0.14, "TP−GT (M 0.3)"),
                ("multitaper_5s_p6", "tp_truth", NPG_COLORS[1], "-", -0.05, "TP−GT (MT 5/6)"),
                ("morlet_0.3s", "tp_ref", NPG_COLORS[2], "--", 0.05, "TP−FT (M 0.3)"),
                ("multitaper_5s_p6", "tp_ref", NPG_COLORS[3], "--", 0.14, "TP−FT (MT 5/6)"),
            )
            for sid, comp, col, ls, dg, lbl in series_specs:
                ys, lo_e, hi_e = [], [], []
                for mname in mlist:
                    rows = sub[(sub["mode"] == mname) & (sub["setting"] == sid) & (sub["comp"] == comp)]
                    if not rows.empty:
                        med = rows["mae_median"].item()
                        q25 = rows["mae_q25"].item()
                        q75 = rows["mae_q75"].item()
                        ys.append(med)
                        lo_e.append(max(med - q25, 0.0))
                        hi_e.append(max(q75 - med, 0.0))
                        ymax = max(ymax, q75)
                    else:
                        ys.append(np.nan)
                        lo_e.append(0.0)
                        hi_e.append(0.0)
                if np.isfinite(ys).any():
                    ax.errorbar(
                        xs + dg,
                        ys,
                        yerr=[lo_e, hi_e],
                        color=col,
                        ls=ls,
                        lw=1.00,
                        marker="o",
                        markersize=3.0,
                        markeredgecolor="#222222",
                        markeredgewidth=0.35,
                        elinewidth=0.60,
                        capsize=2.0,
                        label=lbl if ci == 0 else None,
                    )
            top = max(ymax * 1.25, 0.1)
            ax.set_xlim(-0.45, len(mlist) - 0.55)
            ax.set_ylim(0.0, top)
            ax.set_xticks(xs)
            ax.set_xticklabels(mlist, rotation=20 if len(mlist) > 1 else 0, ha="right" if len(mlist) > 1 else "center")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            _add_opaque_top_strip(fig, ax, ptitle)
        _place_global_axis_labels_edge_gap(
            fig,
            axes,
            x_label="SpecParam aperiodic mode",
            y_label="Parameter MAE (median ± IQR)",
        )
        ap_handles = [
            Line2D([], [], color=NPG_COLORS[0], ls="-", lw=1.00, marker="o", markersize=2.8, markeredgecolor="#222222", markeredgewidth=0.35, label="TP − truth (Morlet 0.3 s)"),
            Line2D([], [], color=NPG_COLORS[1], ls="-", lw=1.00, marker="o", markersize=2.8, markeredgecolor="#222222", markeredgewidth=0.35, label="TP − truth (MT 5 s, P=6)"),
            Line2D([], [], color=NPG_COLORS[2], ls="--", lw=1.00, marker="o", markersize=2.8, markeredgecolor="#222222", markeredgewidth=0.35, label="TP − FT (Morlet 0.3 s)"),
            Line2D([], [], color=NPG_COLORS[3], ls="--", lw=1.00, marker="o", markersize=2.8, markeredgecolor="#222222", markeredgewidth=0.35, label="TP − FT (MT 5 s, P=6)"),
        ]
        renderer = fig.canvas.get_renderer()
        fig_h_px = float(fig.bbox.height)
        bottom_px = min(
            t.get_window_extent(renderer).y0
            for t in fig.texts
            if "SpecParam aperiodic mode" in t.get_text()
        )
        leg_y = (bottom_px - 2.5 * (fig.dpi / 25.4)) / fig_h_px
        cx = 0.5 * (
            min(ax.get_position().x0 for ax in axes.ravel())
            + max(ax.get_position().x1 for ax in axes.ravel())
        )
        leg = fig.legend(
            handles=ap_handles,
            loc="upper center",
            bbox_to_anchor=(cx, leg_y),
            ncol=2,
            fontsize=7.0,
            frameon=True,
            handlelength=1.4,
            handletextpad=0.35,
            borderpad=0.30,
            columnspacing=1.1,
        )
        _style_legend(leg)
        paths.append(_save_pdf(fig, out_dir / "synthetic_overview_specparam_modes_aperiodic.pdf"))

    # 3. Smoothing ablation (1×4 discrete-X lineplot across 4 smoothing policies)
    df_sm = pd.read_csv(sp_dir / "spectral_s3_smoothing_metrics.csv")
    df_sm["setting"] = [
        _setting_id_from_cols(m, r, b)
        for m, r, b in zip(df_sm["method"], df_sm["resolution_s"], df_sm["bandwidth_product"])
    ]
    smooth_order = ("No smoothing", "Frequency only", "Time only", "Frequency + time")
    smooth_short = ("None", "Freq", "Time", "Freq+Time")
    sm_settings = (
        ("morlet_0.3s", "Morlet 0.3 s", NPG_COLORS[0]),
        ("morlet_5s", "Morlet 5.0 s", NPG_COLORS[1]),
        ("multitaper_0.3s_p4", "MT 0.3 s, P=4", NPG_COLORS[2]),
        ("multitaper_5s_p4", "MT 5.0 s, P=4", NPG_COLORS[3]),
    )
    sm_panels = (
        ("steady_mae_db", "Steady MAE (dB)", 1.0),
        ("beta_mae_db", "β MAE (dB)", 1.0),
        ("dual_peak_rate", "Dual-peak rate (%)", 100.0),
        ("mean_10_90_broadening_s", "10–90% broaden. (s)", 1.0),
    )
    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=1,
            ncols=4,
            boxsize_mm=(29.0, 25.0),
            panel_gap_mm=(12.5, 4.0),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)
        xs = np.arange(len(smooth_order), dtype=float)
        for ci, (col_name, title, scale) in enumerate(sm_panels):
            ax = axes[0, ci]
            _style_1d_axis(ax)
            for sid, slbl, scol in sm_settings:
                sub = df_sm[df_sm["setting"] == sid]
                ys = [
                    float(sub[sub["smoothing"] == sm][col_name].iloc[0]) * scale
                    if not sub[sub["smoothing"] == sm].empty
                    else np.nan
                    for sm in smooth_order
                ]
                ax.plot(
                    xs,
                    ys,
                    color=scol,
                    lw=1.00,
                    marker="o",
                    markersize=3.0,
                    markeredgecolor="#222222",
                    markeredgewidth=0.35,
                )
            if col_name == "dual_peak_rate":
                ax.set_ylim(-5.0, 108.0)
                ax.set_yticks((0.0, 50.0, 100.0))
            if col_name == "mean_10_90_broadening_s":
                ax.axhline(0.0, color="#404040", ls=":", lw=0.60, alpha=0.60, zorder=1)
            ax.set_xlim(-0.45, len(smooth_order) - 0.55)
            ax.set_xticks(xs)
            ax.set_xticklabels(smooth_short, rotation=30, ha="right")
            if col_name != "dual_peak_rate":
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            _add_opaque_top_strip(fig, ax, title)
        _place_global_axis_labels_edge_gap(
            fig,
            axes,
            x_label="Pre-fit smoothing policy",
            y_label="Metric value",
        )
        sm_handles = [
            Line2D([], [], color=scol, lw=1.00, marker="o", markersize=2.8, markeredgecolor="#222222", markeredgewidth=0.35, label=slbl)
            for _, slbl, scol in sm_settings
        ]
        renderer = fig.canvas.get_renderer()
        fig_h_px = float(fig.bbox.height)
        bottom_px = min(
            t.get_window_extent(renderer).y0
            for t in fig.texts
            if "Pre-fit smoothing policy" in t.get_text()
        )
        leg_y = (bottom_px - 2.5 * (fig.dpi / 25.4)) / fig_h_px
        cx = 0.5 * (
            min(ax.get_position().x0 for ax in axes.ravel())
            + max(ax.get_position().x1 for ax in axes.ravel())
        )
        leg = fig.legend(
            handles=sm_handles,
            loc="upper center",
            bbox_to_anchor=(cx, leg_y),
            ncol=4,
            fontsize=7.0,
            frameon=True,
            handlelength=1.2,
            handletextpad=0.35,
            borderpad=0.30,
            columnspacing=0.9,
        )
        _style_legend(leg)
        paths.append(_save_pdf(fig, out_dir / "synthetic_overview_specparam_smoothing.pdf"))

    return paths


# ---------------------------------------------------------------------------
# Supp. Fig. S8: Dedicated SpecParam Pre-Fit Smoothing Suite (3 PDFs)
# ---------------------------------------------------------------------------

def render_supp_s8_specparam_smoothing(bt_root: Path, out_dir: Path) -> list[Path]:
    """Render dedicated 3-panel SpecParam pre-fit smoothing suite (Supp. Fig. S8A–C)."""
    paths: list[Path] = []
    sp_root = bt_root / "specparam"
    sp_data = sp_root / "data"
    sp_tables = sp_root / "tables"

    smooth_order = ("No smoothing", "Frequency only", "Time only", "Frequency + time")
    smooth_short = ("None", "Freq", "Time", "Freq+Time")
    smooth_ls = ("-", "--", "-.", "-")
    sm_settings = (
        ("morlet_0.3s", "Morlet 0.3 s", NPG_COLORS[0]),
        ("morlet_5s", "Morlet 5.0 s", NPG_COLORS[1]),
        ("multitaper_0.3s_p4", "MT 0.3 s, P=4", NPG_COLORS[2]),
        ("multitaper_5s_p4", "MT 5.0 s, P=4", NPG_COLORS[3]),
    )

    # Panel A: 2×4 Before/After steady periodic spectra across 4 kernels & 4 smoothing policies
    with np.load(sp_data / "spectral_s3_tfr.npz") as d_tfr:
        freqs = d_tfr["frequencies_hz"]
        tfr_sids = [
            _setting_id_from_cols(m, r, b)
            for m, r, b in zip(
                d_tfr["methods"], d_tfr["resolutions_s"], d_tfr["bandwidth_products"]
            )
        ]
    with np.load(sp_data / "spectral_s3_smoothing.npz") as d_sm:
        cases = [int(c) for c in d_sm["cases"]]
        steady_db = d_sm["steady_spectra_db"]  # (4 cases, 5 sources, 2 states, 187 freqs)
    case_sid_to_idx = {tfr_sids[c]: i for i, c in enumerate(cases)}

    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=4,
            boxsize_mm=(27.0, 20.0),
            panel_gap_mm=(4.5, 3.5),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)
        for ci, (sid, slbl, _) in enumerate(sm_settings):
            c_idx = case_sid_to_idx[sid]
            for ri, st_name in enumerate(("Before", "After")):
                ax = axes[ri, ci]
                _style_1d_axis(ax)
                _apply_log_freq_95(ax, show_band_shadows=True, show_xticklabels=(ri == 1))
                # Source 0 = Analytic truth, sources 1..4 = 4 smoothing policies
                for si, (col, ls) in enumerate(zip(NPG_COLORS[:4], smooth_ls, strict=True), start=1):
                    ax.plot(freqs, steady_db[c_idx, si, ri], color=col, ls=ls, lw=1.00, zorder=2 + si)
                ax.plot(freqs, steady_db[c_idx, 0, ri], color="#222222", ls=":", lw=1.00, zorder=8)
                ax.set_ylim(-0.8, 12.5)
                ax.set_yticks((0.0, 4.0, 8.0, 12.0))
                if ci > 0:
                    ax.set_yticklabels([])
                if ri == 0:
                    _add_opaque_top_strip(fig, ax, slbl)
                if ci == 3:
                    _add_opaque_right_strip(fig, ax, st_name)
        _place_global_axis_labels_edge_gap(
            fig,
            axes,
            x_label="Frequency (Hz)",
            y_label="Periodic power (dB)",
        )
        psd_handles = [
            Line2D([], [], color="#222222", ls=":", lw=1.00, label="Analytic truth"),
            *[
                Line2D([], [], color=col, ls=ls, lw=1.00, label=lbl)
                for lbl, col, ls in zip(smooth_order, NPG_COLORS[:4], smooth_ls, strict=True)
            ],
        ]
        _place_bottom_legend(
            fig,
            axes,
            psd_handles,
            ncol=5,
            fontsize=7.0,
            gap_mm=2.2,
            columnspacing=0.85,
            anchor_text_substr="Frequency (Hz)",
        )
        paths.append(
            _save_pdf(fig, out_dir / "synthetic_overview_specparam_smoothing_psd.pdf")
        )

    # Load 20-seed smoothing metrics table for Panels B and C
    df_seed = pd.read_csv(sp_tables / "spectral_s3_smoothing_seed_metrics.csv")
    df_seed["setting"] = [
        _setting_id_from_cols(m, r, b)
        for m, r, b in zip(
            df_seed["method"], df_seed["resolution_s"], df_seed["bandwidth_product"]
        )
    ]
    xs = np.arange(len(smooth_order), dtype=float)
    dodges = (-0.12, -0.04, 0.04, 0.12)

    def _draw_smoothing_metric_row(
        specs: Sequence[tuple[str, str, float, tuple[float, float] | None, bool]],
        *,
        boxsize_mm: tuple[float, float],
        panel_gap_mm: tuple[float, float],
        y_label: str,
        include_legend: bool,
        out_path: Path,
    ) -> Path:
        with plt.rc_context(_rc_style()):
            fig, axes, _ = vp._init_box_figure(
                nrows=1,
                ncols=len(specs),
                boxsize_mm=boxsize_mm,
                panel_gap_mm=panel_gap_mm,
                single_x_label=False,
                single_y_label=False,
                axis_label_fontsize=7.0,
                font_family=FONT,
                dpi=DPI,
                include_global_label_margins=False,
            )
            fig.patch.set_alpha(0.0)
            for ci, (col_name, title, scale, fixed_ylim, zero_ref) in enumerate(specs):
                ax = axes[0, ci]
                _style_1d_axis(ax)
                if zero_ref:
                    ax.axhline(0.0, color="#404040", ls=":", lw=0.60, alpha=0.60, zorder=1)
                ymin_obs, ymax_obs = np.inf, -np.inf
                for si, ((sid, _, scol), dg) in enumerate(
                    zip(sm_settings, dodges, strict=True)
                ):
                    sub = df_seed[df_seed["setting"] == sid]
                    meds, lo_e, hi_e = [], [], []
                    for sm in smooth_order:
                        vals = sub[sub["smoothing"] == sm][col_name].to_numpy(dtype=float) * scale
                        vals = vals[np.isfinite(vals)]
                        if vals.size:
                            q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
                            meds.append(q50)
                            lo_e.append(max(q50 - q25, 0.0))
                            hi_e.append(max(q75 - q50, 0.0))
                            ymin_obs = min(ymin_obs, q25)
                            ymax_obs = max(ymax_obs, q75)
                        else:
                            meds.append(np.nan)
                            lo_e.append(0.0)
                            hi_e.append(0.0)
                    ax.errorbar(
                        xs + dg,
                        meds,
                        yerr=[lo_e, hi_e],
                        color=scol,
                        ls="-",
                        lw=1.00,
                        marker="o",
                        markersize=2.8,
                        markeredgecolor="#222222",
                        markeredgewidth=0.35,
                        elinewidth=0.60,
                        capsize=1.8,
                        zorder=3 + si,
                    )
                if fixed_ylim is not None:
                    ax.set_ylim(*fixed_ylim)
                    if col_name == "dual_peak_rate":
                        ax.set_yticks((0.0, 50.0, 100.0))
                    elif col_name == "qc_retained_fraction":
                        ax.set_yticks((70.0, 80.0, 90.0, 100.0))
                else:
                    if zero_ref:
                        ymin_obs = min(ymin_obs, 0.0)
                        ymax_obs = max(ymax_obs, 0.0)
                    span = max(ymax_obs - ymin_obs, 0.1)
                    lo = ymin_obs - 0.12 * span if zero_ref else max(0.0, ymin_obs - 0.12 * span)
                    hi = ymax_obs + 0.14 * span
                    ax.set_ylim(lo, hi)
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
                ax.set_xlim(-0.45, len(smooth_order) - 0.55)
                ax.set_xticks(xs)
                ax.set_xticklabels(smooth_short, rotation=30, ha="right")
                _add_opaque_top_strip(fig, ax, title)
            _place_global_axis_labels_edge_gap(
                fig,
                axes,
                x_label="Pre-fit smoothing policy",
                y_label=y_label,
            )
            if include_legend:
                sm_handles = [
                    Line2D(
                        [],
                        [],
                        color=scol,
                        lw=1.00,
                        marker="o",
                        markersize=2.8,
                        markeredgecolor="#222222",
                        markeredgewidth=0.35,
                        label=slbl,
                    )
                    for _, slbl, scol in sm_settings
                ]
                _place_bottom_legend(
                    fig,
                    axes,
                    sm_handles,
                    ncol=4,
                    fontsize=7.0,
                    gap_mm=2.2,
                    columnspacing=0.9,
                    anchor_text_substr="Pre-fit smoothing policy",
                )
            return _save_pdf(fig, out_path)

    # Panel B: 1×5 Mechanism & recovery metrics (20-seed median ± IQR)
    recovery_specs = (
        ("within_seed_prefit_error_sd_db", "Prefit SD (dB)", 1.0, None, False),
        ("steady_mae_db", "Steady MAE (dB)", 1.0, None, False),
        ("beta_mae_db", "β MAE (dB)", 1.0, None, False),
        ("dual_peak_rate", "Dual-peak hit (%)", 100.0, (-5.0, 108.0), False),
        ("qc_retained_fraction", "QC retained (%)", 100.0, (66.0, 104.0), False),
    )
    paths.append(
        _draw_smoothing_metric_row(
            recovery_specs,
            boxsize_mm=(23.0, 23.0),
            panel_gap_mm=(11.5, 4.0),
            y_label="Recovery metric (median ± IQR)",
            include_legend=False,
            out_path=out_dir / "synthetic_overview_specparam_smoothing_recovery.pdf",
        )
    )

    # Panel C: 1×4 Spectral shape & transition timing trade-offs (20-seed median ± IQR)
    tradeoff_specs = (
        ("mean_width_bias_hz", "Peak width bias (Hz)", 1.0, None, True),
        ("mean_valley_depth_loss_db", "Valley depth loss (dB)", 1.0, None, True),
        ("t50_bias_s", "t₅₀ bias (s)", 1.0, None, True),
        ("broadening_10_90_s", "10–90% broaden. (s)", 1.0, None, True),
    )
    paths.append(
        _draw_smoothing_metric_row(
            tradeoff_specs,
            boxsize_mm=(29.0, 23.0),
            panel_gap_mm=(12.5, 4.0),
            y_label="Shape / timing bias (median ± IQR)",
            include_legend=True,
            out_path=out_dir / "synthetic_overview_specparam_smoothing_tradeoff.pdf",
        )
    )

    return paths


# ---------------------------------------------------------------------------
# Supp. Fig. S10: Shared Masking 2×3 Heatmaps, Burst IIR & Stacked 48-Cond Summary
# ---------------------------------------------------------------------------

_MASKING_TFR_STYLES: tuple[tuple[str, str, str, float], ...] = (
    ("morlet_fwhm0p3s", "Morlet 0.3 s", "o", 13.0),
    ("morlet_fwhm5s", "Morlet 5 s", "^", 15.0),
    ("multitaper_t0_0p3s_p4", "MT 0.3 s (P=4)", "s", 11.5),
    ("multitaper_t0_5s_p4", "MT 5 s (P=4)", "D", 11.5),
)


def _fmt_sci_compact(value: float) -> str:
    """Format a small positive error value cleanly for inline plot callouts."""
    if value >= 1e-2:
        return f"{value:.3f}"
    exp = int(np.floor(np.log10(value)))
    mant = value / (10.0**exp)
    sup = str(exp).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{mant:.1f}×10{sup}"


def render_supp_s10_masking_heatmaps(bt_root: Path, out_path: Path) -> Path:
    """2×3 BAD-masking heatmap grid: Periodic power, Coherence, PSI × (Morlet 0.3 s, MT 5 s P=4)."""
    mroot = bt_root / "masking"
    row_specs = (
        ("morlet_fwhm0p3s", "Morlet 0.3 s"),
        ("multitaper_t0_5s_p4", "Multitaper 5 s, P=4"),
    )
    freq_ticks = (2, 5, 10, 20, 50, 95)
    cmap = plt.get_cmap("viridis").with_extremes(bad="#EFEFEF")

    box_w = 30.0
    box_h = 24.0
    cbar_pad = 1.5
    cbar_w = 2.5
    top_strip_h = 4.5
    top_strip_pad = 1.8
    right_strip_w = 4.5
    right_strip_pad = 2.0

    col_lefts = (11.0, 64.0, 123.5)
    right_strip_x = 171.5
    fig_w_mm = right_strip_x + right_strip_w + 1.5  # 177.5 mm

    row_bottoms = (39.0, 9.0)  # Row 0 (top), Row 1 (bottom); gap = 6.0 mm
    fig_h_mm = row_bottoms[0] + box_h + top_strip_pad + top_strip_h + 1.2  # 70.5 mm

    def _add_mm(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
        return fig.add_axes(
            [x / fig_w_mm, y / fig_h_mm, w / fig_w_mm, h / fig_h_mm],
            facecolor="none",
        )

    col_titles = ("Periodic power", "Coherence", "PSI")
    col_cbar_specs = (
        (SymLogNorm(linthresh=0.1, linscale=0.35, vmin=0.0, vmax=60.0), [0, 0.1, 1, 10, 60], "Max. spectral distortion (dB)"),
        (SymLogNorm(linthresh=0.001, linscale=0.35, vmin=0.0, vmax=1.0), [0, 0.001, 0.01, 0.1, 1], "Max. absolute change"),
        (SymLogNorm(linthresh=0.001, linscale=0.35, vmin=0.0, vmax=2.4), [0, 0.001, 0.01, 0.1, 2.4], "Max. absolute PSI change"),
    )

    with plt.rc_context(_rc_style()):
        fig = plt.figure(figsize=(fig_w_mm / 25.4, fig_h_mm / 25.4), dpi=DPI)
        fig.patch.set_alpha(0.0)
        axes = np.empty((2, 3), dtype=object)
        meshes = [None, None, None]

        for ri, (cond, _) in enumerate(row_specs):
            is_short = cond == "morlet_fwhm0p3s"
            y0 = row_bottoms[ri]

            # Col 0: SpecParam Periodic power
            ax0 = _add_mm(fig, col_lefts[0], y0, box_w, box_h)
            axes[ri, 0] = ax0
            sd = mroot / "specparam" / "data" / cond
            b0 = pd.read_csv(sd / "boundary_by_frequency.csv")
            b0 = b0.loc[b0["component"] == "periodic"]
            with np.load(sd / "phase_leakage.npz") as z:
                times0, freqs0 = z["time_s"], z["frequency_hz"]
                mat0 = np.fmax.reduce(z["off_abs_delta_db"][:, 0], axis=0)
            lim0, ticks0 = ((57.0, 64.0), (58, 60, 62, 64)) if is_short else ((48.0, 73.0), (50, 55, 60, 65, 70))
            sel0 = (times0 >= lim0[0] - 0.05) & (times0 <= lim0[1] + 0.05)
            m0 = ax0.pcolormesh(times0[sel0], freqs0, mat0[:, sel0], shading="auto", cmap=cmap, norm=col_cbar_specs[0][0], rasterized=True)
            meshes[0] = m0
            ax0.set_yscale("log")
            ax0.set_xlim(*lim0)
            ax0.set_ylim(2.0, 95.0)
            ax0.set_xticks(ticks0)
            ax0.set_yticks(freq_ticks, labels=[str(f) for f in freq_ticks])
            ax0.xaxis.set_minor_locator(NullLocator())
            ax0.yaxis.set_minor_locator(NullLocator())
            ax0.axvspan(60.0, 61.0, color="#D9DDDE", lw=0, zorder=3)
            if is_short:
                ax0.text(60.5, 14.0, "BAD", ha="center", va="center", fontsize=6.0, color="#343B42", zorder=4)
            for side in ("left", "right"):
                ax0.axvline(float(b0[f"{side}_mask_edge_s"].iloc[0]), color="white", ls="--", lw=0.60, zorder=5)

            # Col 1: Coherence
            ax1 = _add_mm(fig, col_lefts[1], y0, box_w, box_h)
            axes[ri, 1] = ax1
            cd = mroot / "connectivity" / "data" / "coherence" / cond
            b1 = pd.read_csv(cd / "boundary_by_frequency.csv")
            with np.load(cd / "phase_leakage.npz") as z:
                times1, freqs1 = z["time_s"], z["frequency_hz"]
                mat1 = z["off_max_abs_delta"]
            lim1, ticks1 = ((57.0, 64.0), (58, 60, 62, 64)) if is_short else ((37.0, 84.0), (40, 50, 60, 70, 80))
            sel1 = (times1 >= lim1[0] - 0.05) & (times1 <= lim1[1] + 0.05)
            m1 = ax1.pcolormesh(times1[sel1], freqs1, mat1[:, sel1], shading="auto", cmap=cmap, norm=col_cbar_specs[1][0], rasterized=True)
            meshes[1] = m1
            ax1.set_yscale("log")
            ax1.set_xlim(*lim1)
            ax1.set_ylim(2.0, 95.0)
            ax1.set_xticks(ticks1)
            ax1.set_yticks(freq_ticks, labels=[str(f) for f in freq_ticks])
            ax1.xaxis.set_minor_locator(NullLocator())
            ax1.yaxis.set_minor_locator(NullLocator())
            ax1.axvspan(60.0, 61.0, color="#D9DDDE", lw=0, zorder=3)
            if is_short:
                ax1.text(60.5, 14.0, "BAD", ha="center", va="center", fontsize=6.0, color="#343B42", zorder=4)
            f_edges1 = m1.get_coordinates()[:, 0, 1]
            for side in ("left", "right"):
                ax1.stairs(b1[f"{side}_mask_edge_s"].to_numpy(), f_edges1, orientation="horizontal", baseline=None, fill=False, color="white", ls="--", lw=0.60, zorder=5)

            # Col 2: PSI
            ax2 = _add_mm(fig, col_lefts[2], y0, box_w, box_h)
            axes[ri, 2] = ax2
            pd_dir = mroot / "connectivity" / "data" / "psi" / cond
            b2 = pd.read_csv(pd_dir / "boundary_by_band.csv")
            with np.load(pd_dir / "phase_leakage.npz") as z:
                times2 = z["time_s"]
                mat2 = np.fmax.reduce(z["off_abs_delta"], axis=0)
            lim2, ticks2 = ((57.0, 64.0), (58, 60, 62, 64)) if is_short else ((37.0, 84.0), (40, 50, 60, 70, 80))
            sel2 = (times2 >= lim2[0] - 0.05) & (times2 <= lim2[1] + 0.05)
            m2 = ax2.pcolormesh(times2[sel2], np.array([0.0, 1.0]), mat2[:, sel2], shading="auto", cmap=cmap, norm=col_cbar_specs[2][0], rasterized=True)
            meshes[2] = m2
            ax2.set_xlim(*lim2)
            ax2.set_ylim(-0.5, 1.5)
            ax2.set_xticks(ticks2)
            ax2.set_yticks([0.0, 1.0], labels=["Low β", "High β"])
            ax2.xaxis.set_minor_locator(NullLocator())
            ax2.yaxis.set_minor_locator(NullLocator())
            ax2.axvspan(60.0, 61.0, color="#D9DDDE", lw=0, zorder=3)
            if is_short:
                ax2.text(60.5, 0.5, "BAD", ha="center", va="center", fontsize=6.0, color="#343B42", zorder=4)
            b_edges2 = m2.get_coordinates()[:, 0, 1]
            for side in ("left", "right"):
                ax2.stairs(b2[f"{side}_mask_edge_s"].to_numpy(), b_edges2, orientation="horizontal", baseline=None, fill=False, color="white", ls="--", lw=0.60, zorder=5)

            for ax in (ax0, ax1, ax2):
                ax.tick_params(direction="out", width=0.60, length=2.5, pad=1.0, labelsize=6.0, colors="#000000")
                for sp in ax.spines.values():
                    sp.set_linewidth(0.60)
                    sp.set_color("#000000")

        # Shared top strips (row 0), shared column colorbars, and bottom Time (s) labels
        cbar_y0 = row_bottoms[1]
        cbar_h = (row_bottoms[0] + box_h) - row_bottoms[1]
        for ci, title in enumerate(col_titles):
            _add_opaque_top_strip(fig, axes[0, ci], title, height_mm=top_strip_h, pad_mm=top_strip_pad)
            cax = _add_mm(fig, col_lefts[ci] + box_w + cbar_pad, cbar_y0, cbar_w, cbar_h)
            cb = fig.colorbar(meshes[ci], cax=cax)
            cticks = col_cbar_specs[ci][1]
            cb.set_ticks(cticks)
            cb.set_ticklabels([f"{v:g}" for v in cticks])
            cb.ax.yaxis.set_minor_locator(NullLocator())
            cb.ax.tick_params(direction="out", width=0.60, length=2.5, pad=1.0, labelsize=6.0, colors="#000000")
            for sp in cb.ax.spines.values():
                sp.set_linewidth(0.60)
                sp.set_color("#000000")
            cb.set_label(col_cbar_specs[ci][2], fontsize=7.0, fontfamily=FONT, color="#000000", labelpad=2.5)
            _place_per_axis_xlabel_edge_gap(fig, axes[1, ci], "Time (s)", gap_mm=1.5, fontsize=7.0)

        # Shared y-labels centered vertically across Row 0 and Row 1 for Col 0 and Col 2
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        px_per_mm = float(fig.dpi) / 25.4
        fig_w_px = float(fig.bbox.width)
        fig_h_px = float(fig.bbox.height)
        mid_y_frac = ((row_bottoms[1] + row_bottoms[0] + box_h) / 2.0) / fig_h_mm

        for ci, ylabel in ((0, "Frequency (Hz)"), (2, "Band")):
            bbs = [
                bb
                for ri in (0, 1)
                for bb in pub.visible_inbounds_tick_bboxes(axes[ri, ci], "y", renderer)
            ]
            x_px = min(bb.x0 for bb in bbs) - 1.5 * px_per_mm
            fig.text(
                x_px / fig_w_px,
                mid_y_frac,
                ylabel,
                ha="right",
                va="center",
                rotation=90,
                fontsize=7.0,
                color="#000000",
                fontfamily=FONT,
            )

        # Right facet strips aligned to Row 0 and Row 1
        for ri, (_, rlabel) in enumerate(row_specs):
            sax = _add_mm(fig, right_strip_x, row_bottoms[ri], right_strip_w, box_h)
            sax.set_xticks([])
            sax.set_yticks([])
            for sp in sax.spines.values():
                sp.set_visible(False)
            sax.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, transform=sax.transAxes, facecolor=RIGHT_STRIP_BG, edgecolor="none", zorder=0))
            sax.text(
                0.5,
                0.5,
                rlabel,
                transform=sax.transAxes,
                ha="center",
                va="center",
                rotation=270,
                fontsize=7.0,
                fontweight="bold",
                color="#000000",
                fontfamily=FONT,
                zorder=2,
            )

        return _save_pdf(fig, out_path)


def render_supp_s10_masking_burst_iir(bt_root: Path, out_path: Path) -> Path:
    """Stacked 2×1 Burst (Hilbert IIR) BAD leakage & Edge guard panels in × P75 thr. units."""
    broot = bt_root / "masking" / "burst" / "data"
    folder = broot / "hilbert-iir"
    boundary = pd.read_csv(folder / "boundaries.csv").set_index("mode").loc["isolated"]
    edges = (float(boundary["left_mask_edge_s"]), float(boundary["right_mask_edge_s"]))

    # Match global y-tick maxima across all 4 burst kernels for cross-kernel consistency.
    max_edge, max_leak = 0.0, 0.0
    for mkey in ("hilbert-iir", "hilbert-fir", "morlet", "multitaper"):
        mf = broot / mkey
        with np.load(mf / "edge_guard.npz") as z:
            max_edge = max(max_edge, float(np.nanmax(np.fmax.reduce(z["edge_error_p75"], axis=(0, 1)))))
        with np.load(mf / "phase_leakage.npz") as z:
            t_all = z["time_s"]
            sel = (t_all >= 59.0) & (t_all <= 62.0)
            lk = np.fmax.reduce(
                np.abs(z["contaminated_pre_guard_envelope"][..., sel] - z["clean_pre_guard_envelope"][:, None, ..., sel])
                / z["thresholds_v"][:, None, None, None],
                axis=(0, 1),
            )
            lk[:, (t_all[sel] >= 60.0) & (t_all[sel] < 61.0)] = np.nan
            max_leak = max(max_leak, float(np.nanmax(lk)))

    locator = MaxNLocator(nbins=4, min_n_ticks=3)
    leak_ticks = locator.tick_values(0.0, max_leak / 0.72)
    edge_ticks = locator.tick_values(0.0, 1.04 * max_edge)

    with np.load(folder / "phase_leakage.npz") as z:
        times_lk = z["time_s"]
        sel = (times_lk >= 59.0) & (times_lk <= 62.0)
        times_lk = times_lk[sel]
        leakage = np.fmax.reduce(
            np.abs(z["contaminated_pre_guard_envelope"][..., sel] - z["clean_pre_guard_envelope"][:, None, ..., sel])
            / z["thresholds_v"][:, None, None, None],
            axis=(0, 1),
        )
        leakage[:, (times_lk >= 60.0) & (times_lk < 61.0)] = np.nan
    with np.load(folder / "edge_guard.npz") as z:
        times_ed = z["time_s"]
        edge_err = np.fmax.reduce(z["edge_error_p75"], axis=(0, 1))

    # Geometry matched strictly to render_supp_s9_masking_summary (82.5 mm spine-to-top-strip).
    box_w = 31.5
    box_h = 33.5
    top_strip_h = 4.5
    top_strip_pad = 1.5
    inter_gap = 3.5
    left_margin = 14.5
    right_margin = 1.5
    bottom_margin = 9.0
    top_margin = 1.0

    y_bot = bottom_margin
    y_top = y_bot + box_h + top_strip_pad + top_strip_h + inter_gap
    fig_w_mm = left_margin + box_w + right_margin  # 47.5 mm
    fig_h_mm = y_top + box_h + top_strip_pad + top_strip_h + top_margin  # 92.5 mm

    def _add_mm(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
        return fig.add_axes(
            [x / fig_w_mm, y / fig_h_mm, w / fig_w_mm, h / fig_h_mm],
            facecolor="none",
        )

    with plt.rc_context(_rc_style()):
        fig = plt.figure(figsize=(fig_w_mm / 25.4, fig_h_mm / 25.4), dpi=DPI)
        fig.patch.set_alpha(0.0)

        ax_top = _add_mm(fig, left_margin, y_top, box_w, box_h)
        ax_bot = _add_mm(fig, left_margin, y_bot, box_w, box_h)

        for ax, times, traces, ticks, title, ylabel, show_x in (
            (
                ax_top,
                times_lk,
                ((leakage[0], "OFF", NPG_COLORS[0], "-"), (leakage[1], "Mask + isolation", NPG_COLORS[1], "--")),
                leak_ticks,
                "BAD leakage (Hilbert IIR)",
                "Max. envelope diff.\n(× P75 thr.)",
                False,
            ),
            (
                ax_bot,
                times_ed,
                ((edge_err, None, NPG_COLORS[0], "-"),),
                edge_ticks,
                "Edge guard (Hilbert IIR)",
                "Max. envelope error\n(× P75 thr.)",
                True,
            ),
        ):
            _style_1d_axis(ax)
            for start, stop in ((edges[0], 60.0), (61.0, edges[1])):
                ax.axvspan(start, stop, color="#EAF1F2", lw=0, zorder=0)
            ax.axvspan(60.0, 61.0, color="#D9DDDE", lw=0, zorder=0)
            for edge in edges:
                ax.axvline(edge, color="#5E6970", ls="--", lw=0.60, zorder=1)
            ax.text(60.5, 0.12, "BAD", transform=ax.get_xaxis_transform(), ha="center", va="center", color="#343B42", fontsize=6.0)
            for vals, lbl, col, ls in traces:
                ax.plot(times, vals, color=col, ls=ls, lw=1.0, label=lbl, zorder=3)
            ax.set_xlim(59.0, 62.0)
            ax.set_ylim(-0.04 * ticks[-1], ticks[-1])
            ax.set_xticks([59, 60, 61, 62])
            if not show_x:
                ax.set_xticklabels([])
            ax.set_yticks(ticks, labels=[f"{v:g}" for v in ticks])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
            _add_opaque_top_strip(fig, ax, title, height_mm=top_strip_h, pad_mm=top_strip_pad)
            _place_per_axis_ylabel_edge_gap(fig, ax, ylabel, gap_mm=1.5, fontsize=7.0)

        leg = ax_top.legend(
            loc="upper left",
            fontsize=6.0,
            frameon=True,
            handlelength=1.2,
            handletextpad=0.35,
            borderpad=0.25,
            labelspacing=0.20,
        )
        _style_legend(leg)
        _place_per_axis_xlabel_edge_gap(fig, ax_bot, "Time (s)", gap_mm=1.5, fontsize=7.0)
        return _save_pdf(fig, out_path)


def _collect_masking_summary(bt_root: Path) -> pd.DataFrame:
    mroot = bt_root / "masking"
    rows: list[dict[str, object]] = []
    conds = ("morlet_fwhm0p3s", "morlet_fwhm5s", "multitaper_t0_0p3s_p4", "multitaper_t0_5s_p4")

    # Raw Power (dB)
    for c in conds:
        s = json.loads((mroot / "raw_power" / "data" / c / "summary.json").read_text())
        margin_peaks = [float(s["off_left_margin_peak_l_db"]), float(s["off_right_margin_peak_l_db"])]
        if not np.isfinite(margin_peaks).all():
            raise ValueError(f"Missing finite raw-power OFF margin peak for {c}")
        rows.append(
            {
                "group": "db",
                "metric": "Raw Power",
                "condition": c,
                "off_peak": max(margin_peaks),
                "on_peak": float(s["on_retained_peak_l_db"]),
                "mismatch": int(s["contaminated_mask_mismatches_vs_expected"]),
            }
        )

    # SpecParam (dB: prefit, periodic, aperiodic)
    for c in conds:
        s = json.loads((mroot / "specparam" / "data" / c / "summary.json").read_text())
        for sub_key, label in (("periodic", "SpecParam (periodic)"), ("aperiodic", "SpecParam (aperiodic)")):
            rows.append(
                {
                    "group": "db",
                    "metric": label,
                    "condition": c,
                    "off_peak": float(s["outputs"][sub_key]["off_outside_bad_peak_db"]),
                    "on_peak": float(s["outputs"][sub_key]["on_retained_peak_db"]),
                    "mismatch": int(s["mask_mismatches_vs_expected"]),
                }
            )
        rows.append(
            {
                "group": "db",
                "metric": "SpecParam (pre-fit)",
                "condition": c,
                "off_peak": float(s["off_prefit_peak_abs_delta_db"]),
                "on_peak": float(s["on_prefit_peak_abs_delta_db"]),
                "mismatch": int(s["mask_mismatches_vs_expected"]),
            }
        )

    # Connectivity (8 metrics × 4 conditions)
    conn_labels = (
        ("coherence", "Coherence"),
        ("imcoh_abs", "|ImCoh|"),
        ("plv", "PLV"),
        ("ciplv", "ciPLV"),
        ("pli", "PLI"),
        ("wpli", "wPLI"),
        ("psi", "PSI"),
        ("trgc", "TRGC"),
    )
    for mkey, mlabel in conn_labels:
        for c in conds:
            s = json.loads((mroot / "connectivity" / "data" / mkey / c / "summary.json").read_text())
            off_key = "off_margin_peak" if "off_margin_peak" in s else "off_outside_bad_peak"
            mismatch = s.get("annotation_mask_mismatch_cells", s.get("mask_mismatches_vs_expected"))
            rows.append(
                {
                    "group": "native",
                    "metric": mlabel,
                    "condition": c,
                    "off_peak": float(s[off_key]),
                    "on_peak": float(s["on_retained_peak"]),
                    "mismatch": int(mismatch) if mismatch is not None else None,
                }
            )

    # Burst (4 kernels)
    for bkey, blabel in (
        ("hilbert-iir", "Burst (Hilbert IIR)"),
        ("hilbert-fir", "Burst (Hilbert FIR)"),
        ("morlet", "Burst (Morlet)"),
        ("multitaper", "Burst (Multitaper)"),
    ):
        s = json.loads((mroot / "burst" / "data" / bkey / "summary.json").read_text())
        rows.append(
            {
                "group": "native",
                "metric": blabel,
                "condition": bkey,
                "off_peak": float(s["modes"]["off"]["max_bad_outside_bad_p75"]),
                "on_peak": float(s["modes"]["isolated"]["max_bad_outside_bad_p75"]),
                "mismatch": None,
            }
        )

    summary = pd.DataFrame(rows)
    invalid = ~np.isfinite(summary[["off_peak", "on_peak"]]).all(axis=1)
    if invalid.any():
        missing = summary.loc[invalid, ["metric", "condition"]].to_dict("records")
        raise ValueError(f"Missing finite OFF/ON mask measurements for {missing}")
    return summary


def render_supp_s9_masking_summary(bt_root: Path, out_path: Path) -> Path:
    """Stacked 2×1 log-scale OFF vs ON max distortion summary across all 48 conditions."""
    df = _collect_masking_summary(bt_root)
    floor_val = 1e-13
    tol = 1e-6

    tfr_style_map = {
        cond: (label, marker, size)
        for cond, label, marker, size in _MASKING_TFR_STYLES
    }
    burst_marker, burst_size = "*", 26.0

    # Exact geometry matched to render_supp_s10_masking_burst_iir (82.5 mm spine-to-top-strip).
    left_margin = 24.5
    box_w = 97.5
    right_margin = 2.5
    legend_h = 13.5
    bottom_axis_h = 9.0
    bot_box_h = 48.0   # 12 rows -> 4.00 mm / row
    top_box_h = 19.0   # 4 rows  -> 4.75 mm / row
    top_strip_h = 4.5
    top_strip_pad = 1.5
    inter_gap = 3.5
    top_margin = 1.0

    y_bot = legend_h + bottom_axis_h
    y_top = y_bot + bot_box_h + top_strip_pad + top_strip_h + inter_gap
    fig_w_mm = left_margin + box_w + right_margin  # 124.5 mm
    fig_h_mm = y_top + top_box_h + top_strip_pad + top_strip_h + top_margin  # 106.0 mm

    def _add_mm(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
        return fig.add_axes(
            [x / fig_w_mm, y / fig_h_mm, w / fig_w_mm, h / fig_h_mm],
            facecolor="none",
        )

    spec_df = df[df["group"] == "db"]
    max_spec_on = float(spec_df["on_peak"].max())

    with plt.rc_context(_rc_style()):
        fig = plt.figure(figsize=(fig_w_mm / 25.4, fig_h_mm / 25.4), dpi=DPI)
        fig.patch.set_alpha(0.0)

        ax_top = _add_mm(fig, left_margin, y_top, box_w, top_box_h)
        ax_bot = _add_mm(fig, left_margin, y_bot, box_w, bot_box_h)

        panel_specs = (
            (ax_top, "db", "Spectral metrics (dB)", False),
            (ax_bot, "native", "Connectivity & Burst (native / × P75 thr.)", True),
        )
        for ax, gkey, title, show_x in panel_specs:
            _style_1d_axis(ax)
            sub = df[df["group"] == gkey]
            metrics = list(dict.fromkeys(sub["metric"]))
            ys = np.arange(len(metrics), dtype=float)[::-1]

            ax.axvline(tol, color="#404040", ls="--", lw=0.60, alpha=0.65, zorder=1)
            if gkey == "db":
                ax.axvline(max_spec_on, color=NPG_COLORS[3], ls="-.", lw=0.70, alpha=0.85, zorder=1)
            else:
                # Subtle divider separating 8 Connectivity metrics from 4 Burst kernels.
                burst_start = next((i for i, m in enumerate(metrics) if m.startswith("Burst")), None)
                if burst_start is not None:
                    y_div = 0.5 * (ys[burst_start - 1] + ys[burst_start])
                    ax.axhline(y_div, color="#666666", ls=":", lw=0.50, alpha=0.55, zorder=1)

            for yi, mname in zip(ys, metrics, strict=True):
                msub = sub[sub["metric"] == mname].reset_index(drop=True)
                offs = np.maximum(msub["off_peak"].to_numpy(dtype=float), floor_val)
                ons = np.maximum(msub["on_peak"].to_numpy(dtype=float), floor_val)
                ax.plot(
                    [float(np.median(ons)), float(np.median(offs))],
                    [yi, yi],
                    color="#777777",
                    lw=0.60,
                    alpha=0.65,
                    zorder=2,
                )
                n_pts = len(msub)
                offsets = np.linspace(-0.20, 0.20, n_pts) if n_pts > 1 else np.array([0.0])
                for pi, row in msub.iterrows():
                    cond = str(row["condition"])
                    if cond in tfr_style_map:
                        _, marker, msize = tfr_style_map[cond]
                    else:
                        marker, msize = burst_marker, burst_size
                    y_pt = yi + float(offsets[pi])
                    ax.scatter(
                        [offs[pi]],
                        [y_pt],
                        s=msize,
                        marker=marker,
                        facecolor=NPG_COLORS[0],
                        edgecolor="#222222",
                        lw=0.35,
                        alpha=0.92,
                        zorder=4,
                    )
                    ax.scatter(
                        [ons[pi]],
                        [y_pt],
                        s=msize,
                        marker=marker,
                        facecolor=NPG_COLORS[2],
                        edgecolor="#222222",
                        lw=0.35,
                        alpha=0.92,
                        zorder=5,
                    )

                if gkey == "db":
                    row_max_on = float(msub["on_peak"].max())
                    if mname == "SpecParam (periodic)":
                        ax.text(
                            max_spec_on * 1.45,
                            yi + 0.06,
                            f"Max ON\n{row_max_on:.3f} dB",
                            ha="left",
                            va="center",
                            fontsize=5.4,
                            color=NPG_COLORS[3],
                            fontweight="bold",
                            fontfamily=FONT,
                            linespacing=1.25,
                            zorder=6,
                        )
                    elif mname == "SpecParam (aperiodic)":
                        ax.text(
                            row_max_on * 1.15,
                            yi - 0.24,
                            _fmt_sci_compact(row_max_on),
                            ha="center",
                            va="top",
                            fontsize=5.2,
                            color="#00695C",
                            fontfamily=FONT,
                            zorder=6,
                        )
                    else:
                        ax.text(
                            row_max_on * 1.65,
                            yi + 0.14,
                            _fmt_sci_compact(row_max_on),
                            ha="left",
                            va="bottom",
                            fontsize=5.2,
                            color="#00695C",
                            fontfamily=FONT,
                            zorder=6,
                        )

            ax.set_xscale("log")
            ax.set_xlim(3e-14, 5e2)
            ax.set_xticks([1e-13, 1e-9, 1e-6, 1e-3, 1e0, 1e2])
            if show_x:
                ax.set_xticklabels(["0 / ≤10⁻¹³", "10⁻⁹", "10⁻⁶", "10⁻³", "1", "10²"])
            else:
                ax.set_xticklabels([])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_yticks(ys)
            ax.set_yticklabels(metrics)
            ax.set_ylim(-0.55, len(metrics) - 0.45)
            _add_opaque_top_strip(fig, ax, title, height_mm=top_strip_h, pad_mm=top_strip_pad)

        _place_per_axis_xlabel_edge_gap(
            fig,
            ax_bot,
            "Max. distortion outside BAD (dB; a.u. / × P75 thr.)",
            gap_mm=1.5,
            fontsize=7.0,
        )

        # Unified framed 2-row bottom legend (two centered rows inside one shared frame).
        h_off = Line2D([], [], marker="o", ls="none", markersize=3.8, markerfacecolor=NPG_COLORS[0], markeredgecolor="#222222", markeredgewidth=0.35, label="Mask OFF")
        h_on = Line2D([], [], marker="o", ls="none", markersize=3.8, markerfacecolor=NPG_COLORS[2], markeredgecolor="#222222", markeredgewidth=0.35, label="Mask ON")
        h_tol = Line2D([], [], color="#404040", ls="--", lw=0.65, label="Tolerance (10⁻⁶)")
        h_max = Line2D([], [], color=NPG_COLORS[3], ls="-.", lw=0.75, label=f"Max ON ({max_spec_on:.3f} dB)")

        shape_handles = [
            Line2D([], [], marker=marker, ls="none", markersize=3.8, markerfacecolor="#888888", markeredgecolor="#222222", markeredgewidth=0.35, label=label)
            for _, label, marker, _ in _MASKING_TFR_STYLES
        ]
        shape_handles.append(
            Line2D([], [], marker=burst_marker, ls="none", markersize=5.2, markerfacecolor="#888888", markeredgecolor="#222222", markeredgewidth=0.35, label="Burst (per row)")
        )

        leg_cx = (left_margin + 0.5 * box_w) / fig_w_mm
        leg_row1 = fig.legend(
            handles=[h_off, h_on, h_tol, h_max],
            loc="lower center",
            bbox_to_anchor=(leg_cx, 5.8 / fig_h_mm),
            ncol=4,
            fontsize=5.8,
            frameon=False,
            handlelength=1.2,
            handletextpad=0.35,
            borderpad=0.15,
            columnspacing=1.0,
        )
        leg_row2 = fig.legend(
            handles=shape_handles,
            loc="lower center",
            bbox_to_anchor=(leg_cx, 1.4 / fig_h_mm),
            ncol=5,
            fontsize=5.8,
            frameon=False,
            handlelength=1.1,
            handletextpad=0.30,
            borderpad=0.15,
            columnspacing=0.80,
        )
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bb1 = leg_row1.get_window_extent(renderer)
        bb2 = leg_row2.get_window_extent(renderer)
        pad_px = 1.2 * float(fig.dpi) / 25.4
        x0 = (min(bb1.x0, bb2.x0) - pad_px) / float(fig.bbox.width)
        y0 = (min(bb1.y0, bb2.y0) - pad_px) / float(fig.bbox.height)
        x1 = (max(bb1.x1, bb2.x1) + pad_px) / float(fig.bbox.width)
        y1 = (max(bb1.y1, bb2.y1) + pad_px) / float(fig.bbox.height)
        fig.patches.append(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                transform=fig.transFigure,
                facecolor="white",
                edgecolor="#CCCCCC",
                linewidth=0.60,
                alpha=0.92,
                zorder=1,
            )
        )
        leg_row1.set_zorder(2)
        leg_row2.set_zorder(2)
        return _save_pdf(fig, out_path)


# ---------------------------------------------------------------------------
# Filter F3 (Supp. Fig. S3B pure FIR-notch 1×3 & Fig. 5A pure bandpass 1×2)
# ---------------------------------------------------------------------------

def _compute_f3_traces(
    benchmarks_root: Path,
    scenario: str,
    *,
    band: bool,
    notch: bool,
    horizon_s: float,
    ft_filename: str,
    ft_prefix: str,
) -> tuple[
    dict[str, tuple[np.ndarray, np.ndarray]],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, float],
]:
    """Compute F3 leakage and clean-segmentation traces for a single filter kernel."""
    from scipy.io import loadmat
    from lfptensorpipe.ground_truth.filter import F3_SIGNAL
    from .filter_band_boundary import f3_measurements, run_filter
    from .filter_io import annotations_for, input_data

    froot = benchmarks_root / "filter_validation"
    manifest = pd.read_csv(froot / "manifest" / "external_inputs.csv")
    case = (
        manifest[
            (manifest["stage"] == "f3")
            & (manifest["scenario"] == scenario)
            & (manifest["scope"] == "global")
        ]
        .iloc[0]
        .to_dict()
    )
    d = input_data(froot, case)
    fs = 500.0
    ann = annotations_for(scenario, "global", F3_SIGNAL)
    picks = np.arange(d["x"].shape[0])
    trace_len = round(horizon_s * fs)

    leak_traces: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    clean_cache: dict[str, tuple[np.ndarray, object, float]] = {}
    for mode in ("continuous", "isolated", "isolated_marked"):
        cw_raw, rep = run_filter(
            d["s"],
            fs,
            band=band,
            notch=notch,
            annotations=ann,
            isolate=(mode != "continuous"),
            mark=(mode == "isolated_marked"),
        )
        xw_raw, _ = run_filter(
            d["x"],
            fs,
            band=band,
            notch=notch,
            annotations=ann,
            isolate=(mode != "continuous"),
            mark=(mode == "isolated_marked"),
        )
        cw = cw_raw.get_data()
        clean_cache[mode] = (cw, cw_raw.annotations, float(rep["support_radius_sec"]))
        _, tr = f3_measurements(
            xw_raw.get_data() - cw,
            dict(mode=mode),
            picks,
            fs,
            trace_len,
            F3_SIGNAL,
        )
        leak_traces[mode] = (
            tr["distance_s"],
            np.abs(tr["signed_difference_uv"]).mean(axis=(0, 1)),
        )

    ext = loadmat(froot / "external" / ft_filename, squeeze_me=True, struct_as_record=False)
    ft_delta = np.atleast_2d(ext[f"{ft_prefix}_x"]) - np.atleast_2d(ext[f"{ft_prefix}_s"])
    _, tr_ft = f3_measurements(
        ft_delta,
        dict(mode="fieldtrip"),
        picks,
        fs,
        trace_len,
        F3_SIGNAL,
    )
    ft_trace = (
        tr_ft["distance_s"],
        np.abs(tr_ft["signed_difference_uv"]).mean(axis=(0, 1)),
    )

    cw_mk, edges_mk, edge_radius_s = clean_cache["isolated_marked"]
    _, tr_seg = f3_measurements(
        cw_mk - clean_cache["continuous"][0],
        dict(mode="segmentation"),
        picks,
        fs,
        trace_len,
        F3_SIGNAL,
        edges_mk,
    )
    seg_dist = tr_seg["distance_s"]
    seg_y = np.abs(tr_seg["signed_difference_uv"]).mean(axis=(0, 1))
    return leak_traces, ft_trace, (seg_dist, seg_y, edge_radius_s)


def _plot_f3_leakage_axis(
    ax: plt.Axes,
    leak_traces: dict[str, tuple[np.ndarray, np.ndarray]],
    ft_trace: tuple[np.ndarray, np.ndarray],
    *,
    horizon_s: float,
    xticks: Sequence[float],
    show_legend: bool,
    envelope_samples: int | None = None,
) -> None:
    _style_1d_axis(ax)
    mode_map = (
        ("continuous", NPG_COLORS[0], "-", "Continuous FIR"),
        ("isolated", NPG_COLORS[1], "-", "Isolated FIR"),
        ("isolated_marked", NPG_COLORS[2], ":", "Isolated + EDGE"),
    )
    for mkey, col, ls, lbl in mode_map:
        dist, y = leak_traces[mkey]
        if envelope_samples is not None and mkey == "continuous":
            roll = pd.Series(y).rolling(envelope_samples, center=True, min_periods=1)
            y_lo = roll.min().to_numpy()
            y = roll.max().to_numpy()
            ax.fill_between(dist, y_lo, y, facecolor=col, alpha=0.18, edgecolor="none", zorder=2)
        ax.plot(
            dist,
            y,
            color=col,
            ls=ls,
            lw=1.00,
            label=lbl,
            zorder=4 if mkey != "continuous" else 3,
        )
    ft_y = ft_trace[1]
    if envelope_samples is not None:
        ft_y = (
            pd.Series(ft_y)
            .rolling(envelope_samples, center=True, min_periods=1)
            .max()
            .to_numpy()
        )
    ax.plot(
        ft_trace[0],
        ft_y,
        color="#333333",
        ls="--",
        lw=0.80,
        label="FieldTrip FIR",
        zorder=5,
    )
    ax.set_xlim(0.0, horizon_s)
    ax.set_xticks(xticks)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    if show_legend:
        leg = ax.legend(
            loc="upper right",
            fontsize=7.0,
            frameon=True,
            handlelength=1.0,
            handletextpad=0.32,
            borderpad=0.22,
            labelspacing=0.16,
        )
        _style_legend(leg)


def _plot_f3_seg_axis(
    ax: plt.Axes,
    seg_dist: np.ndarray,
    seg_y: np.ndarray,
    edge_radius_s: float,
    *,
    horizon_s: float,
    xticks: Sequence[float],
    label_dx: float,
    envelope_samples: int | None = None,
) -> None:
    _style_1d_axis(ax)
    ax.axvspan(0.0, edge_radius_s, facecolor="#B3B3B3", alpha=0.22, edgecolor="none", zorder=0)
    ax.axvline(edge_radius_s, color="#404040", ls="--", lw=0.60, alpha=0.60, zorder=1)
    y_plot = seg_y
    if envelope_samples is not None:
        roll = pd.Series(seg_y).rolling(envelope_samples, center=True, min_periods=1)
        y_lo = roll.min().to_numpy()
        y_plot = roll.max().to_numpy()
        ax.fill_between(
            seg_dist, y_lo, y_plot, facecolor=NPG_COLORS[1], alpha=0.22, edgecolor="none", zorder=2
        )
    ax.plot(seg_dist, y_plot, color=NPG_COLORS[1], lw=1.00, zorder=3)
    ax.set_xlim(0.0, horizon_s)
    ax.set_xticks(xticks)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.text(
        edge_radius_s - label_dx,
        0.94,
        f"EDGE {edge_radius_s:.2f} s",
        transform=ax.get_xaxis_transform(),
        ha="right",
        va="top",
        fontsize=6.0,
        color="#222222",
        fontfamily=FONT,
    )


def render_filter_f3_full(benchmarks_root: Path, full_out: Path) -> Path:
    """Render Supp. Fig. S3B compact 1×3 pure FIR-notch (50/100/150 Hz, EDGE = 3.30 s) isolation."""
    horizon_s = 3.5
    xticks = (0.0, 1.0, 2.0, 3.0)
    step_leak, step_ft, seg_tuple = _compute_f3_traces(
        benchmarks_root,
        "step",
        band=False,
        notch=True,
        horizon_s=horizon_s,
        ft_filename="f3_global_step_notch.mat",
        ft_prefix="firws_notch",
    )
    spike_leak, spike_ft, _ = _compute_f3_traces(
        benchmarks_root,
        "spike",
        band=False,
        notch=True,
        horizon_s=horizon_s,
        ft_filename="f3_global_spike_notch.mat",
        ft_prefix="firws_notch",
    )
    seg_dist, seg_y, edge_radius_s = seg_tuple

    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=1,
            ncols=3,
            boxsize_mm=(32.0, 25.0),
            panel_gap_mm=(12.5, 4.0),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)

        _plot_f3_leakage_axis(
            axes[0, 0],
            step_leak,
            step_ft,
            horizon_s=horizon_s,
            xticks=xticks,
            show_legend=True,
            envelope_samples=10,
        )
        _add_opaque_top_strip(fig, axes[0, 0], "BAD step leakage")

        _plot_f3_leakage_axis(
            axes[0, 1],
            spike_leak,
            spike_ft,
            horizon_s=horizon_s,
            xticks=xticks,
            show_legend=False,
            envelope_samples=10,
        )
        _add_opaque_top_strip(fig, axes[0, 1], "BAD spike leakage")

        _plot_f3_seg_axis(
            axes[0, 2],
            seg_dist,
            seg_y,
            edge_radius_s,
            horizon_s=horizon_s,
            xticks=xticks,
            label_dx=0.10,
            envelope_samples=10,
        )
        _add_opaque_top_strip(fig, axes[0, 2], "Clean seg. (EDGE)")

        _place_global_axis_labels_edge_gap(
            fig,
            axes,
            x_label="Distance from BAD boundary (s)",
            y_label="Abs. leakage (µV)",
        )
        _place_per_axis_ylabel_edge_gap(fig, axes[0, 2], "Abs. change (µV)")
        return _save_pdf(fig, full_out)


def render_filter_f3(benchmarks_root: Path, full_out: Path, compact_out: Path) -> list[Path]:
    return [
        render_filter_f3_full(benchmarks_root, full_out),
        render_fig5_filter_f3_bandpass_compact(benchmarks_root, compact_out),
    ]


def render_fig5_filter_f3_bandpass_compact(
    benchmarks_root: Path, compact_out: Path
) -> Path:
    """Render Fig. 5A compact 1×2 bandpass-only FIR (1–200 Hz, EDGE = 1.65 s) isolation."""
    horizon_s = 2.0
    xticks = (0.0, 1.0, 2.0)
    leak_traces, ft_trace, (seg_dist, seg_y, edge_radius_s) = _compute_f3_traces(
        benchmarks_root,
        "step",
        band=True,
        notch=False,
        horizon_s=horizon_s,
        ft_filename="f3_global_step_bandpass.mat",
        ft_prefix="firws_bp",
    )

    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=1,
            ncols=2,
            boxsize_mm=(30.0, 25.0),
            panel_gap_mm=(12.5, 4.0),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)

        _plot_f3_leakage_axis(
            axes[0, 0], leak_traces, ft_trace, horizon_s=horizon_s, xticks=xticks, show_legend=True
        )
        _add_opaque_top_strip(fig, axes[0, 0], "BAD step leakage")

        _plot_f3_seg_axis(
            axes[0, 1],
            seg_dist,
            seg_y,
            edge_radius_s,
            horizon_s=horizon_s,
            xticks=xticks,
            label_dx=0.06,
        )
        _add_opaque_top_strip(fig, axes[0, 1], "Clean seg. (EDGE)")

        _place_global_axis_labels_edge_gap(
            fig,
            axes,
            x_label="Distance from BAD boundary (s)",
            y_label="Abs. leakage (µV)",
        )
        _place_per_axis_ylabel_edge_gap(fig, axes[0, 1], "Abs. change (µV)")
        return _save_pdf(fig, compact_out)


def render_fig5_fir_notch_compact(
    benchmarks_root: Path, out_path: Path
) -> Path:
    """Render Main Fig. 5B compact 1×2 pure FIR-notch (1 Hz width) time-domain & PSD panel."""
    from lfptensorpipe.preproc.filter import finalize_reviewed_lfp_filter
    from .filter_f2 import spectrum
    from .filter_io import raw_for

    example_path = (
        benchmarks_root
        / "filter_validation"
        / "diagnostics"
        / "f2_line_noise"
        / "line_noise_example.npz"
    )
    with np.load(example_path) as data:
        inp = np.asarray(data["input"], dtype=float)
        clean = np.asarray(data["clean_lfp"], dtype=float)
        sfreq = float(data["sfreq"])
        start, stop = tuple(int(v) for v in data["window_samples"])
        targets_hz = tuple(float(v) for v in data["targets_hz"])

    raw = raw_for(inp[None, :], sfreq)
    filtered_raw, _ = finalize_reviewed_lfp_filter(
        raw,
        reviewed_annotations=raw.annotations,
        reviewed_bads=[],
        l_freq=None,
        h_freq=None,
        notches=targets_hz,
        notch_widths=1.0,
        isolate_bad_boundaries=False,
        mark_filter_edges=False,
        notch_model=None,
        n_jobs=1,
    )
    fir_notch = filtered_raw.get_data()[0]

    signals = np.stack([inp, clean, fir_notch])
    time_ms = np.arange(stop - start) * (1000.0 / sfreq)
    time_uv = signals[:, start:stop] * 1e6

    full_freq = np.fft.rfftfreq(signals.shape[-1], d=1.0 / sfreq)
    display = (full_freq >= 1.0) & (full_freq <= 200.0)
    freqs = full_freq[display]
    psd_db = 10.0 * np.log10(spectrum(signals, sfreq)[:, display] * 1e12)
    harmonic_idx = np.asarray([int(np.argmin(np.abs(freqs - f0))) for f0 in targets_hz])

    curve_specs = (
        ("Input", 0, NPG_COLORS[0], "-", 0.60, None),
        (
            "Clean",
            1,
            NPG_COLORS[1],
            ":",
            0.60,
            dict(marker="o", markersize=4.5, markerfacecolor="none", markeredgewidth=0.45),
        ),
        (
            "FIR notch",
            2,
            NPG_COLORS[2],
            "-",
            0.85,
            dict(marker="s", markersize=3.0, markerfacecolor="none", markeredgewidth=0.45),
        ),
    )

    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=1,
            ncols=2,
            boxsize_mm=(30.0, 25.0),
            panel_gap_mm=(12.5, 4.0),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)

        # Left: Time domain (0–100 ms)
        ax_t = axes[0, 0]
        _style_1d_axis(ax_t)
        for lbl, idx, col, ls, lw, _ in curve_specs:
            ax_t.plot(time_ms, time_uv[idx], color=col, ls=ls, lw=lw, label=lbl, zorder=2 + idx)
        ax_t.set_xlim(0.0, 100.0)
        ax_t.set_xticks((0.0, 50.0, 100.0))
        ax_t.set_ylim(-20.0, 20.0)
        ax_t.set_yticks((-20.0, -10.0, 0.0, 10.0, 20.0))
        _add_opaque_top_strip(fig, ax_t, "Time domain")
        _place_per_axis_xlabel_edge_gap(fig, ax_t, "Time in window (ms)")
        _place_per_axis_ylabel_edge_gap(fig, ax_t, "Amplitude (µV)")

        # Right: PSD (1–200 Hz) showing 50/100/150 Hz attenuation and notch troughs
        ax_p = axes[0, 1]
        _style_1d_axis(ax_p)
        for lbl, idx, col, ls, lw, mkw in curve_specs:
            ax_p.plot(freqs, psd_db[idx], color=col, ls=ls, lw=lw, label=lbl, zorder=2 + idx)
            if mkw is not None:
                ax_p.plot(
                    freqs[harmonic_idx],
                    psd_db[idx, harmonic_idx],
                    linestyle="none",
                    color=col,
                    zorder=6 + idx,
                    **mkw,
                )
        ax_p.set_xlim(1.0, 200.0)
        ax_p.set_xticks((1.0, 50.0, 100.0, 150.0, 200.0))
        ax_p.set_ylim(-50.0, 20.0)
        ax_p.set_yticks((-40.0, -20.0, 0.0, 20.0))
        _add_opaque_top_strip(fig, ax_p, "PSD")
        _place_per_axis_xlabel_edge_gap(fig, ax_p, "Frequency (Hz)")
        _place_per_axis_ylabel_edge_gap(fig, ax_p, "PSD (dB)")

        handles = [
            Line2D(
                [],
                [],
                color=col,
                ls=ls,
                lw=lw,
                label=lbl,
                **(mkw or {}),
            )
            for lbl, _, col, ls, lw, mkw in curve_specs
        ]
        _place_bottom_legend(
            fig,
            axes,
            handles,
            ncol=3,
            fontsize=7.0,
            gap_mm=2.0,
            columnspacing=0.9,
            anchor_text_substr="Frequency (Hz)",
        )
        return _save_pdf(fig, out_path)


# ---------------------------------------------------------------------------
# Main Fig. 5 Compact 1:1 Panels (Multitaper 5 s, P = 6 representative curves)
# ---------------------------------------------------------------------------

def render_fig5_representative_curves(bt_root: Path, out_path: Path) -> Path:
    """Render Fig. 5D 2×4 Multitaper 5 s, P = 6 steady curves (Raw Power, Coh, |ImCoh|, TRGC)."""
    steady = _load_steady_curves(bt_root, "multitaper_5s_p6")
    rep_metrics = (
        ("raw_power", "Raw Power (dB)"),
        ("coherence", "Coherence"),
        ("imcoh_abs", "|ImCoh|"),
        ("trgc", "TRGC"),
    )
    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=4,
            boxsize_mm=(20.2, 13.5),
            panel_gap_mm=(7.8, 3.0),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)
        for ci, (mkey, mlabel) in enumerate(rep_metrics):
            info = steady[mkey]
            freqs = info["freqs"]
            for ri, st_name in enumerate(("Before", "After")):
                ax = axes[ri, ci]
                _style_1d_axis(ax)
                _apply_log_freq_95(ax, show_band_shadows=True, show_xticklabels=(ri == 1))
                ax.plot(freqs, info["truth"][ri], color=NPG_COLORS[0], ls=":", lw=1.00, zorder=3)
                ax.plot(freqs, info["tp"][ri], color=NPG_COLORS[1], ls="-", lw=1.00, zorder=4)
                ax.plot(freqs, info["ref"][ri], color=NPG_COLORS[2], ls="--", lw=1.00, zorder=5)
                if mkey == "trgc":
                    ax.axhline(0.0, color="#404040", ls=":", lw=0.60, alpha=0.60, zorder=2)
                ax.set_ylim(*info["ylim"])
                ax.set_yticks(info["yticks"])
                if ri == 0:
                    _add_opaque_top_strip(fig, ax, mlabel)
                if ci == 3:
                    _add_opaque_right_strip(fig, ax, st_name)
        handles = [
            Line2D([], [], color=NPG_COLORS[0], ls=":", lw=1.00, label="Analytic truth"),
            Line2D([], [], color=NPG_COLORS[1], ls="-", lw=1.00, label="LFP-TensorPipe"),
            Line2D([], [], color=NPG_COLORS[2], ls="--", lw=1.00, label="FieldTrip"),
        ]
        _place_global_axis_labels_edge_gap(
            fig,
            axes,
            x_label="Frequency (Hz)",
            y_label="Steady value (MT 5 s, P=6)",
        )
        _place_bottom_legend(
            fig,
            axes,
            handles,
            ncol=3,
            fontsize=7.0,
            gap_mm=2.0,
            anchor_text_substr="Frequency (Hz)",
        )
        return _save_pdf(fig, out_path)


def render_fig5_panels(bt_root: Path, df_mae: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    paths.append(
        render_fig5_representative_curves(bt_root, out_dir / "fig5_representative_curves.pdf")
    )

    # 2. fig5_burst_compact.pdf (2×2 homogeneous boxplots: Hilbert IIR & Morlet × F1 & Occupancy bias, ~56 × 52 mm)
    df_burst = pd.read_csv(bt_root / "burst" / "data" / "seed_scores.csv")
    df_occ = pd.read_csv(bt_root / "burst" / "data" / "paired_occupancy.csv")
    # Identify actual method and comparison labels
    burst_methods = [m for m in ("hilbert-iir", "morlet") if m in set(df_burst["method"])]
    if len(burst_methods) < 2:
        burst_methods = sorted(df_burst["method"].unique())[:2]
    b_method_labels = {
        "hilbert-iir": "Hilbert IIR",
        "hilbert-fir": "Hilbert FIR",
        "morlet": "Morlet",
        "multitaper": "Multitaper",
    }
    comp_keys = sorted(df_burst["comparison"].unique())
    # Preserve A, B, C order if present
    if set(("A", "B", "C")).issubset(set(comp_keys)):
        comp_keys = ["A", "B", "C"]
    else:
        comp_keys = comp_keys[:3]

    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=2,
            boxsize_mm=(18.0, 14.0),
            panel_gap_mm=(9.5, 3.0),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)
        for ri, bm in enumerate(burst_methods):
            sub_m = df_burst[df_burst["method"] == bm]
            # Col 0: Event F1
            ax0 = axes[ri, 0]
            _style_1d_axis(ax0)
            f1_groups = [sub_m[sub_m["comparison"] == ck]["f1"].to_numpy(dtype=float) for ck in comp_keys]
            _draw_standard_boxplots(ax0, f1_groups, colors=NPG_COLORS[:3], seed=20261206 + ri, point_size=3.0)
            ax0.set_ylim(0.0, 1.05)
            ax0.set_yticks((0.0, 0.5, 1.0))
            ax0.set_xticks([0, 1, 2])
            ax0.set_xticklabels(["A", "B", "C"] if ri == 1 else [])
            if ri == 0:
                _add_opaque_top_strip(fig, ax0, "Event F1")

            # Col 1: Occupancy bias (pp)
            ax1 = axes[ri, 1]
            _style_1d_axis(ax1)
            ax1.axhline(0.0, color="#404040", ls=":", lw=0.60, alpha=0.60, zorder=1)
            occ_col = "occupancy_error_pp" if "occupancy_error_pp" in sub_m.columns else None
            if occ_col is not None:
                occ_groups = [sub_m[sub_m["comparison"] == ck][occ_col].to_numpy(dtype=float) for ck in comp_keys]
            else:
                occ_groups = [
                    (sub_m[sub_m["comparison"] == ck]["detected_occupancy_pct"] - sub_m[sub_m["comparison"] == ck]["gt_occupancy_pct"]).to_numpy(dtype=float)
                    for ck in comp_keys
                ]
            _draw_standard_boxplots(ax1, occ_groups, colors=NPG_COLORS[:3], seed=20261216 + ri, point_size=3.0)
            ax1.set_ylim(-10.0, 32.0)
            ax1.set_yticks((0.0, 12.0, 24.0))
            ax1.set_xticks([0, 1, 2])
            ax1.set_xticklabels(["A", "B", "C"] if ri == 1 else [])
            sub_o = df_occ[df_occ["method"] == bm]
            if not sub_o.empty:
                b_minus_a = float(np.median(sub_o["fixed_p75_change_pp"]))
                c_minus_a = float(np.median(sub_o["recalculated_p75_change_pp"]))
                ax1.text(
                    0.04,
                    0.94,
                    f"B−A +{b_minus_a:.1f}\nC−A +{c_minus_a:.1f}",
                    transform=ax1.transAxes,
                    ha="left",
                    va="top",
                    fontsize=6.0,
                    color="#000000",
                    fontfamily=FONT,
                )
            if ri == 0:
                _add_opaque_top_strip(fig, ax1, "Occ. bias (pp)")
            _add_opaque_right_strip(fig, ax1, b_method_labels.get(bm, bm))

        _place_global_axis_labels_edge_gap(fig, axes, x_label="Burst policy", y_label="Burst metric")
        paths.append(_save_pdf(fig, out_dir / "fig5_burst_compact.pdf"))

    # 3. fig5_all10_mae_strip.pdf (2×5 ultra-compact 10-metric Morlet 0.3 s MAE summary: ~128 × 46 mm)
    sub_m03 = df_mae[df_mae["setting"] == "morlet_0.3s"]
    with plt.rc_context(_rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=5,
            boxsize_mm=(15.0, 12.0),
            panel_gap_mm=(7.5, 6.2),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)
        short_titles = (
            ("raw_power", "Raw Power"),
            ("specparam_fixed", "Periodic"),
            ("coherence", "Coherence"),
            ("imcoh_abs", "|ImCoh|"),
            ("plv", "PLV"),
            ("ciplv", "ciPLV*"),
            ("pli", "PLI*"),
            ("wpli", "wPLI"),
            ("psi", "PSI"),
            ("trgc", "TRGC"),
        )
        for idx, (mkey, mlabel) in enumerate(short_titles):
            r, c = divmod(idx, 5)
            ax = axes[r, c]
            _style_1d_axis(ax)
            sub = sub_m03[sub_m03["metric"] == mkey]
            groups = [
                sub[sub["comp"] == comp]["mae"].to_numpy(dtype=float)
                for comp in ("tp_truth", "ref_truth", "tp_ref")
            ]
            _draw_standard_boxplots(ax, groups, colors=NPG_COLORS[:3], seed=20261206 + idx, point_size=2.5)
            all_vals = np.concatenate([g[np.isfinite(g)] for g in groups if g.size])
            top = max(float(np.max(all_vals)) * 1.18, 0.05) if all_vals.size else 1.0
            ax.set_ylim(-0.04 * top, top)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
            ax.set_xticks([0, 1, 2])
            if r == 1:
                ax.set_xticklabels(["TP", "Ref", "Δ"], fontsize=6.0)
            else:
                ax.set_xticklabels([])
            _add_opaque_top_strip(fig, ax, mlabel, height_mm=3.8, pad_mm=1.4)
        _place_global_axis_labels_edge_gap(fig, axes, y_label="TFR MAE (Morlet 0.3 s)")
        fig5_handles = [
            Patch(facecolor=to_rgba(NPG_COLORS[0], 0.30), edgecolor="#333333", lw=0.60, label="TP: TP − truth"),
            Patch(facecolor=to_rgba(NPG_COLORS[1], 0.30), edgecolor="#333333", lw=0.60, label="Ref: FT / BS* − truth"),
            Patch(facecolor=to_rgba(NPG_COLORS[2], 0.30), edgecolor="#333333", lw=0.60, label="Δ: TP − Ref"),
        ]
        renderer = fig.canvas.get_renderer()
        fig_h_px = float(fig.bbox.height)
        bottom_px = min(
            t.get_window_extent(renderer).y0
            for ax in axes[-1, :]
            for t in ax.get_xticklabels()
            if t.get_text().strip()
        )
        leg_y = (bottom_px - 2.2 * (fig.dpi / 25.4)) / fig_h_px
        cx = 0.5 * (
            min(ax.get_position().x0 for ax in axes.ravel())
            + max(ax.get_position().x1 for ax in axes.ravel())
        )
        leg = fig.legend(
            handles=fig5_handles,
            loc="upper center",
            bbox_to_anchor=(cx, leg_y),
            ncol=3,
            fontsize=7.0,
            frameon=True,
            handlelength=1.1,
            handletextpad=0.35,
            borderpad=0.28,
            columnspacing=0.9,
        )
        _style_legend(leg)
        paths.append(_save_pdf(fig, out_dir / "fig5_all10_mae_strip.pdf"))

    return paths


def render_masking_examples(bt_root: Path, out_dir: Path) -> list[Path]:
    """Render the heatmaps and Hilbert traces placed in Figure S18A–B."""
    return [
        render_supp_s10_masking_heatmaps(bt_root, out_dir / "synthetic_overview_masking_heatmaps.pdf"),
        render_supp_s10_masking_burst_iir(bt_root, out_dir / "synthetic_overview_masking_burst_iir.pdf"),
    ]


def render_all(
    benchmarks_root: Path = DEFAULT_BENCHMARKS_ROOT,
    overview_out: Path | None = None,
    f3_out: Path | None = None,
) -> list[Path]:
    bt_root = benchmarks_root / "build_tensor"
    out_dir = overview_out or (bt_root / "synthetic_overview" / "figures")
    f3_dir = f3_out or (benchmarks_root / "filter_validation" / "diagnostics" / "f3_boundary")
    out_dir.mkdir(parents=True, exist_ok=True)
    f3_dir.mkdir(parents=True, exist_ok=True)

    df_mae = _load_all10_seed_mae(bt_root)
    df_freq, df_psi_band = _load_all10_freq_mae(bt_root)

    produced: list[Path] = []
    # Supp. Fig. S5
    produced.append(
        render_supp_s5_mae_canonical(
            df_mae, "morlet_0.3s", "Morlet 0.3 s", out_dir / "synthetic_overview_mae_morlet_0p3s.pdf"
        )
    )
    produced.append(
        render_supp_s5_mae_canonical(
            df_mae, "multitaper_5s_p6", "Multitaper 5 s, P=6", out_dir / "synthetic_overview_mae_multitaper_5s_p6.pdf"
        )
    )
    produced.append(
        render_supp_s5_all6_settings(df_mae, out_dir / "synthetic_overview_mae_all6_settings.pdf")
    )
    # Supp. Fig. S5 / S6
    produced.append(
        render_supp_s5_steady_mt5s_p6_remaining6(
            bt_root, out_dir / "synthetic_overview_steady_mt5s_p6_remaining6.pdf"
        )
    )
    produced.append(
        render_supp_s6_steady(bt_root, "morlet_0.3s", out_dir / "synthetic_overview_steady_morlet_0p3s.pdf")
    )
    produced.append(
        render_supp_s6_frequency_mae(df_freq, df_psi_band, out_dir / "synthetic_overview_frequency_mae_canonical.pdf")
    )
    # Supp. Fig. S7
    produced.extend(render_supp_s7_specparam(bt_root, out_dir))
    # Supp. Fig. S8 (SpecParam pre-fit smoothing)
    produced.extend(render_supp_s8_specparam_smoothing(bt_root, out_dir))
    # Supp. Fig. S9 / S10 (Shared BAD/EDGE Masking overview)
    produced.extend(render_masking_examples(bt_root, out_dir))
    produced.append(
        render_supp_s9_masking_summary(bt_root, out_dir / "synthetic_overview_masking_summary.pdf")
    )
    # Filter F3 (Supp. Fig. S3 & Fig. 5A) and FIR notch (Fig. 5B)
    produced.extend(
        render_filter_f3(
            benchmarks_root,
            f3_dir / "filter_f3_boundary_isolation.pdf",
            out_dir / "fig5_filter_f3_compact.pdf",
        )
    )
    produced.append(
        render_fig5_fir_notch_compact(benchmarks_root, out_dir / "fig5_fir_notch_compact.pdf")
    )
    # Main Fig. 5 compact panels
    produced.extend(render_fig5_panels(bt_root, df_mae, out_dir))
    return produced


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks-root", type=Path, default=DEFAULT_BENCHMARKS_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--f3-output-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = render_all(
        benchmarks_root=args.benchmarks_root,
        overview_out=args.output_dir,
        f3_out=args.f3_output_dir,
    )
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
