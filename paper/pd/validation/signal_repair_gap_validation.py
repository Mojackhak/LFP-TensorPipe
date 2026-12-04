"""Compute and render Signal Repair gap-interpolation validation figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator
import mne
import numpy as np
import pandas as pd

from lfptensorpipe.ground_truth.ecg import generate_b3_base_lfp
from lfptensorpipe.lfp.tfr.grid import grid
from lfptensorpipe.preproc.signal_repair import repair_signal

from ..viz import visualpaper as vp
from .spectral_viz import DPI, FREQUENCY_TICKS, TOP_STRIP_STYLE


ARCHIVE_ROOT = Path("/Volumes/VAL/pd/summary/benchmarks/signal_repair_validation")
DATA_FILENAME = "gap_validation.npz"
METRICS_FILENAME = "gap_summary_metrics.csv"

SEED = 42
SFREQ = 500.0
DURATION_S = 60
N_SAMPLES = int(SFREQ * DURATION_S)
CENTER_SAMPLE = N_SAMPLES // 2
T0_S = CENTER_SAMPLE / SFREQ

REPLICATES = tuple(range(40, 60))
CHANNELS = tuple(f"ch{i:02d}" for i in range(1, 9))
EXAMPLE_REPLICATE = 40
EXAMPLE_CHANNEL = "ch01"
RMS_SCALE = 8.0 / 20.0  # Calibrate 1-100 Hz in-band RMS from 20 uV to 8 uV.

GAP_SAMPLES = (6, 45, 125)
GAP_LABELS = tuple(
    f"{count} samples ({int(round(1000.0 * count / SFREQ))} ms)"
    for count in GAP_SAMPLES
)
METHODS = (
    ("linear", "Linear"),
    ("pchip", "PCHIP"),
    ("empirical_residual", "Empirical residual"),
    ("ar_conditional", "AR conditional"),
)
METHOD_KEYS = tuple(key for key, _ in METHODS)
METHOD_LABELS = tuple(label for _, label in METHODS)

FREQUENCIES_HZ = np.arange(2.0, 96.0, 1.0)
TFR_FWHM_S = 0.3
TFR_HOP_S = 0.025
TFR_MIN_CYCLES = 3.0
TFR_HALF_WINDOW_S = 1.5
TFR_PLOT_HALF_WINDOW_S = 0.5
WAVEFORM_HALF_WINDOW_MS = 250.0
WAVEFORM_PLOT_HALF_WINDOW_MS = 180.0

BANDS = (
    ("low_beta", "Low beta (13–20 Hz)", 13.0, 20.0),
    ("high_beta", "High beta (20–35 Hz)", 20.0, 35.0),
)
BAND_COLORS = {
    "Low beta (13–20 Hz)": "#E64B35",
    "High beta (20–35 Hz)": "#4DBBD5",
}


def gap_bounds(gap_samples: int) -> tuple[int, int]:
    """Return centered [start, stop) sample indices for one dropped packet span."""
    start = CENTER_SAMPLE - gap_samples // 2
    return start, start + gap_samples


def _make_raw(data_v: np.ndarray, *, gap: tuple[int, int] | None = None) -> mne.io.BaseRaw:
    info = mne.create_info(list(CHANNELS), SFREQ, ch_types="dbs")
    raw = mne.io.RawArray(data_v.copy(), info, verbose="ERROR")
    if gap is not None:
        start, stop = gap
        raw.set_annotations(
            mne.Annotations(
                onset=[start / SFREQ],
                duration=[(stop - start) / SFREQ],
                description=["BAD_gap"],
            )
        )
    return raw


def _compute_morlet_window(raw: mne.io.BaseRaw) -> tuple[np.ndarray, np.ndarray]:
    """Return relative time axis (s) and Morlet power (n_ch, n_freq, n_time) in window."""
    power, meta = grid(
        raw,
        method="morlet",
        freqs=FREQUENCIES_HZ,
        time_resolution_s=TFR_FWHM_S,
        min_cycles=TFR_MIN_CYCLES,
        hop_s=TFR_HOP_S,
        average=False,
        n_jobs=1,
    )
    times_s = np.asarray(meta["axes"]["time"], dtype=float)
    freqs_hz = np.asarray(meta["axes"]["freq"], dtype=float)
    np.testing.assert_array_equal(freqs_hz, FREQUENCIES_HZ)
    rel_times_s = times_s - T0_S
    keep = np.abs(rel_times_s) <= TFR_HALF_WINDOW_S + 0.02
    window_power = np.asarray(power[0, :, :, keep], dtype=float)
    # Indexing a boolean mask on the last axis moves it to axis 0 in NumPy advanced indexing.
    if window_power.shape[0] == int(keep.sum()):
        window_power = np.moveaxis(window_power, 0, -1)
    if not np.all(np.isfinite(window_power) & (window_power > 0.0)):
        raise ValueError("Non-finite or non-positive Morlet power encountered.")
    return rel_times_s[keep], window_power


def compute(output_root: Path) -> dict[str, object]:
    """Run all 20 replicates x 3 gap lengths x 4 interpolation methods and save archives."""
    data_dir = output_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    wf_half = int(round(WAVEFORM_HALF_WINDOW_MS * SFREQ / 1000.0))
    wf_slice = slice(CENTER_SAMPLE - wf_half, CENTER_SAMPLE + wf_half + 1)
    wf_rel_ms = (np.arange(wf_slice.start, wf_slice.stop) - CENTER_SAMPLE) * (1000.0 / SFREQ)

    band_masks = [
        (FREQUENCIES_HZ >= low_hz) & (FREQUENCIES_HZ <= high_hz)
        for _, _, low_hz, high_hz in BANDS
    ]

    rel_times_s: np.ndarray | None = None
    tfr_diff_sum: np.ndarray | None = None
    tfr_mae_sum: np.ndarray | None = None
    example_tfr_diff_db: np.ndarray | None = None
    beta_signed_rep: np.ndarray | None = None
    beta_abs_rep: np.ndarray | None = None

    example_clean_uv = np.empty(wf_rel_ms.size, dtype=float)
    example_interp_uv = np.empty((len(GAP_SAMPLES), len(METHODS), wf_rel_ms.size), dtype=float)
    example_ch_idx = CHANNELS.index(EXAMPLE_CHANNEL)

    metric_rows: list[dict[str, object]] = []

    for rep_idx, replicate in enumerate(REPLICATES):
        clean_v = generate_b3_base_lfp(SEED, replicate, CHANNELS, SFREQ, N_SAMPLES) * RMS_SCALE
        clean_raw = _make_raw(clean_v)
        rep_times_s, clean_power = _compute_morlet_window(clean_raw)
        if rel_times_s is None:
            rel_times_s = rep_times_s
            n_t = rel_times_s.size
            n_f = FREQUENCIES_HZ.size
            tfr_diff_sum = np.zeros((len(GAP_SAMPLES), len(METHODS), n_f, n_t), dtype=float)
            tfr_mae_sum = np.zeros((len(GAP_SAMPLES), len(METHODS), n_f, n_t), dtype=float)
            example_tfr_diff_db = np.zeros((len(GAP_SAMPLES), len(METHODS), n_f, n_t), dtype=float)
            beta_signed_rep = np.zeros(
                (len(REPLICATES), len(GAP_SAMPLES), len(METHODS), len(BANDS), n_t),
                dtype=float,
            )
            beta_abs_rep = np.zeros_like(beta_signed_rep)
        else:
            np.testing.assert_allclose(rep_times_s, rel_times_s, rtol=0.0, atol=1e-12)

        center_col = int(np.argmin(np.abs(rel_times_s)))
        core_time_mask = np.abs(rel_times_s) <= 0.5
        clean_band_powers = [
            clean_power[:, mask, :].mean(axis=1) for mask in band_masks
        ]
        if replicate == EXAMPLE_REPLICATE:
            example_clean_uv[:] = clean_v[example_ch_idx, wf_slice] * 1e6

        for gap_idx, gap_samples in enumerate(GAP_SAMPLES):
            start, stop = gap_bounds(gap_samples)
            corrupted_v = clean_v.copy()
            corrupted_v[:, start:stop] = 0.0
            corrupted_raw = _make_raw(corrupted_v, gap=(start, stop))

            for method_idx, (method_key, method_label) in enumerate(METHODS):
                params = {
                    "gaps": {
                        "enabled": True,
                        "method": method_key,
                        "per_channel": True,
                        "max_samples": int(gap_samples),
                        "context_samples": 2,
                    },
                    "peaks": {"enabled": False},
                }
                repaired_raw, report = repair_signal(
                    corrupted_raw,
                    params,
                    record_key=f"gap_val_rep{replicate:02d}_n{gap_samples}",
                )
                gap_summary = report["summary"]["gaps"]
                if (
                    gap_summary["repaired_intervals"] != len(CHANNELS)
                    or gap_summary["repaired_samples"] != len(CHANNELS) * gap_samples
                    or gap_summary["skipped_intervals"] != 0
                ):
                    raise RuntimeError(
                        f"Unexpected repair summary for rep={replicate}, gap={gap_samples}, "
                        f"method={method_key}: {gap_summary}"
                    )
                for interval in report["intervals"]:
                    if interval["start_sample"] != start or interval["stop_sample"] != stop:
                        raise RuntimeError(
                            f"Repaired bounds mismatch: {interval} vs ({start}, {stop})"
                        )

                repaired_v = repaired_raw.get_data()
                # Confirm untouched samples outside [start, stop) are preserved exactly.
                np.testing.assert_array_equal(repaired_v[:, :start], clean_v[:, :start])
                np.testing.assert_array_equal(repaired_v[:, stop:], clean_v[:, stop:])

                in_gap_err_uv = (repaired_v[:, start:stop] - clean_v[:, start:stop]) * 1e6
                in_gap_rmse_uv = float(np.sqrt(np.mean(in_gap_err_uv**2, axis=1)).mean())

                _, repaired_power = _compute_morlet_window(repaired_raw)
                diff_db = 10.0 * np.log10(repaired_power / clean_power)
                abs_diff_db = np.abs(diff_db)

                tfr_diff_sum[gap_idx, method_idx] += diff_db.mean(axis=0)
                tfr_mae_sum[gap_idx, method_idx] += abs_diff_db.mean(axis=0)

                if replicate == EXAMPLE_REPLICATE:
                    example_interp_uv[gap_idx, method_idx] = (
                        repaired_v[example_ch_idx, wf_slice] * 1e6
                    )
                    example_tfr_diff_db[gap_idx, method_idx] = diff_db[example_ch_idx]

                row: dict[str, object] = {
                    "replicate": replicate,
                    "gap_samples": gap_samples,
                    "gap_ms": 1000.0 * gap_samples / SFREQ,
                    "method_key": method_key,
                    "method": method_label,
                    "in_gap_rmse_uv": in_gap_rmse_uv,
                    "tfr_core_mae_db": float(abs_diff_db[:, :, core_time_mask].mean()),
                    "tfr_peak_abs_db": float(abs_diff_db.max(axis=(1, 2)).mean()),
                }
                for band_idx, (band_key, _, _, _) in enumerate(BANDS):
                    interp_band = repaired_power[:, band_masks[band_idx], :].mean(axis=1)
                    band_signed = 10.0 * np.log10(interp_band / clean_band_powers[band_idx])
                    band_abs = np.abs(band_signed)
                    signed_rep = band_signed.mean(axis=0)
                    abs_rep = band_abs.mean(axis=0)
                    beta_signed_rep[rep_idx, gap_idx, method_idx, band_idx] = signed_rep
                    beta_abs_rep[rep_idx, gap_idx, method_idx, band_idx] = abs_rep
                    row[f"{band_key}_t0_signed_db"] = float(signed_rep[center_col])
                    row[f"{band_key}_t0_abs_db"] = float(abs_rep[center_col])
                    row[f"{band_key}_min_signed_db"] = float(signed_rep.min())
                    row[f"{band_key}_max_abs_db"] = float(abs_rep.max())
                metric_rows.append(row)

        print(f"Completed replicate {replicate} ({rep_idx + 1}/{len(REPLICATES)})", flush=True)

    assert rel_times_s is not None
    assert tfr_diff_sum is not None
    assert tfr_mae_sum is not None
    assert example_tfr_diff_db is not None
    assert beta_signed_rep is not None
    assert beta_abs_rep is not None

    tfr_diff_mean = tfr_diff_sum / len(REPLICATES)
    tfr_mae_mean = tfr_mae_sum / len(REPLICATES)

    gap_bounds_ms = np.array(
        [[(start - CENTER_SAMPLE) * (1000.0 / SFREQ), (stop - CENTER_SAMPLE) * (1000.0 / SFREQ)]
         for start, stop in (gap_bounds(n) for n in GAP_SAMPLES)],
        dtype=float,
    )
    gap_bounds_s = gap_bounds_ms / 1000.0

    archive_path = data_dir / DATA_FILENAME
    np.savez_compressed(
        archive_path,
        sfreq=np.array(SFREQ, dtype=float),
        replicates=np.asarray(REPLICATES, dtype=int),
        channels=np.asarray(CHANNELS),
        gap_samples=np.asarray(GAP_SAMPLES, dtype=int),
        gap_labels=np.asarray(GAP_LABELS),
        gap_bounds_ms=gap_bounds_ms,
        gap_bounds_s=gap_bounds_s,
        method_keys=np.asarray(METHOD_KEYS),
        method_labels=np.asarray(METHOD_LABELS),
        frequencies_hz=FREQUENCIES_HZ,
        tfr_rel_times_s=rel_times_s,
        wf_rel_ms=wf_rel_ms,
        example_clean_uv=example_clean_uv,
        example_interp_uv=example_interp_uv,
        example_tfr_diff_db=example_tfr_diff_db,
        tfr_diff_mean_db=tfr_diff_mean,
        tfr_mae_mean_db=tfr_mae_mean,
        band_keys=np.asarray([key for key, *_ in BANDS]),
        band_labels=np.asarray([label for _, label, *_ in BANDS]),
        beta_signed_rep_db=beta_signed_rep,
        beta_abs_rep_db=beta_abs_rep,
    )

    metrics_df = pd.DataFrame(metric_rows)
    metrics_path = data_dir / METRICS_FILENAME
    metrics_df.to_csv(metrics_path, index=False)

    summary = {
        "archive": str(archive_path),
        "metrics": str(metrics_path),
        "replicates": len(REPLICATES),
        "channels": len(CHANNELS),
        "tfr_time_points": int(rel_times_s.size),
        "tfr_time_range_s": [float(rel_times_s[0]), float(rel_times_s[-1])],
    }
    (data_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _style_axes(axes, *, spine_width: float = 0.60) -> None:
    for ax in axes:
        ax.tick_params(width=spine_width, labelsize=6)
        for spine in ax.spines.values():
            spine.set_linewidth(spine_width)


def _draw_gap_boundaries(
    axes,
    n_panels: int,
    bounds: np.ndarray,
    *,
    color: str = "#666666",
    linewidth: float = 0.60,
    linestyle: str = "--",
    alpha: float = 0.85,
    zorder: float = 4.0,
) -> None:
    for idx, ax in enumerate(axes):
        left, right = bounds[idx % n_panels]
        ax.axvline(
            left, color=color, lw=linewidth, ls=linestyle, alpha=alpha, zorder=zorder
        )
        ax.axvline(
            right, color=color, lw=linewidth, ls=linestyle, alpha=alpha, zorder=zorder
        )


def _place_box_legend(ax, handles: list[Line2D], *, loc: str) -> None:
    legend = ax.legend(
        handles=handles,
        loc=loc,
        fontsize=5.5,
        frameon=True,
        framealpha=0.92,
        handlelength=1.4,
        handletextpad=0.40,
        labelspacing=0.25,
        borderpad=0.28,
        borderaxespad=0.30,
    )
    legend.set_zorder(10.0)
    frame = legend.get_frame()
    frame.set_facecolor("white")
    frame.set_edgecolor("#CCCCCC")
    frame.set_linewidth(0.60)


def _save_pdf(fig, destination: Path) -> Path:
    try:
        fig.savefig(destination, dpi=DPI, bbox_inches="tight", pad_inches=0.04)
    finally:
        plt.close(fig)
    return destination


def _render_waveform_overlay(data, figures_dir: Path) -> Path:
    wf_rel_ms = data["wf_rel_ms"]
    keep = np.abs(wf_rel_ms) <= WAVEFORM_PLOT_HALF_WINDOW_MS
    wf_rel_ms = wf_rel_ms[keep]
    clean_uv = data["example_clean_uv"][keep]
    interp_uv = data["example_interp_uv"][:, :, keep]
    gap_labels = list(data["gap_labels"])
    method_labels = list(data["method_labels"])
    gap_bounds_ms = data["gap_bounds_ms"]

    rows = []
    for g_idx, gap_label in enumerate(gap_labels):
        for m_idx, method_label in enumerate(method_labels):
            rows.append(
                {
                    "Panel": gap_label,
                    "Facet": method_label,
                    "Trace": "Clean LFP",
                    "Value": pd.Series(clean_uv, index=wf_rel_ms),
                }
            )
            rows.append(
                {
                    "Panel": gap_label,
                    "Facet": method_label,
                    "Trace": "Interpolated",
                    "Value": pd.Series(interp_uv[g_idx, m_idx], index=wf_rel_ms),
                }
            )

    all_vals = np.concatenate([clean_uv.ravel(), interp_uv.ravel()])
    y_min = 10.0 * np.floor((all_vals.min() - 2.0) / 10.0)
    y_max = 10.0 * np.ceil((all_vals.max() + 2.0) / 10.0)
    y_ticks = np.arange(y_min, y_max + 1.0, 10.0)
    if y_ticks.size > 7:
        y_ticks = np.arange(y_min, y_max + 1.0, 20.0)

    fig = vp.plot_triple_interaction_series(
        pd.DataFrame(rows),
        value_col="Value",
        x_var="Trace",
        panel_var="Panel",
        facet_var="Facet",
        x_levels=["Interpolated", "Clean LFP"],
        panel_levels=gap_labels,
        facet_levels=method_labels,
        x_label="Time from gap center (ms)",
        y_label="Amplitude (µV)",
        x_limits=(-WAVEFORM_PLOT_HALF_WINDOW_MS, WAVEFORM_PLOT_HALF_WINDOW_MS),
        y_limits=(y_min, y_max),
        y_ticks=y_ticks,
        font_family="Arial Unicode MS",
        line_palette={"Interpolated": "#0E6AAF", "Clean LFP": "#0CA228"},
        line_width=0.95,
        line_alpha=1.0,
        show_ribbon=False,
        grid=False,
        dpi=DPI,
        show_top_right_axes=False,
        axis_label_fontsize=7,
        tick_label_fontsize=6,
        label_right_bg_color="#E3DCCF",
        strip_right_width_mm=4.5,
        legend_loc="none",
        boxsize=(30.0, 20.0),
        panel_gap=(3.0, 3.0),
        x_label_offset_mm=5.0,
        y_label_offset_mm=7.5,
        transparent=True,
        n_grid=None,
        **TOP_STRIP_STYLE,
    )
    n_panels = len(gap_labels)
    data_axes = fig.axes[: n_panels * len(method_labels)]
    _style_axes(data_axes)
    for ax in data_axes:
        ax.set_xticks([-150, -75, 0, 75, 150])
        for line in ax.get_lines():
            if line.get_label() == "Clean LFP":
                line.set_linestyle("--")
                line.set_zorder(3.5)
            else:
                line.set_zorder(3.0)
    _draw_gap_boundaries(data_axes, n_panels, gap_bounds_ms, color="#666666")
    handles = [
        Line2D([], [], color="#0CA228", ls="--", lw=0.95, label="Clean LFP"),
        Line2D([], [], color="#0E6AAF", ls="-", lw=0.95, label="Interpolated"),
        Line2D([], [], color="#666666", ls="--", lw=0.60, label="Gap start / end"),
    ]
    _place_box_legend(data_axes[0], handles, loc="lower left")
    return _save_pdf(fig, figures_dir / "gap_waveform_example.pdf")


def _render_waveform_diff(data, figures_dir: Path) -> Path:
    wf_rel_ms = data["wf_rel_ms"]
    keep = np.abs(wf_rel_ms) <= WAVEFORM_PLOT_HALF_WINDOW_MS
    wf_rel_ms = wf_rel_ms[keep]
    clean_uv = data["example_clean_uv"][keep]
    diff_uv = data["example_interp_uv"][:, :, keep] - clean_uv[None, None, :]
    gap_labels = list(data["gap_labels"])
    method_labels = list(data["method_labels"])
    gap_bounds_ms = data["gap_bounds_ms"]

    rows = [
        {
            "Panel": gap_label,
            "Facet": method_label,
            "Trace": "Interpolated − Clean",
            "Value": pd.Series(diff_uv[g_idx, m_idx], index=wf_rel_ms),
        }
        for g_idx, gap_label in enumerate(gap_labels)
        for m_idx, method_label in enumerate(method_labels)
    ]
    vmax = float(5.0 * np.ceil(max(np.abs(diff_uv).max(), 5.0) / 5.0))
    step = 10.0 if vmax >= 20.0 else 5.0
    vmax = float(step * np.ceil(vmax / step))
    y_ticks = np.arange(-vmax, vmax + 0.1, step)

    fig = vp.plot_triple_interaction_series(
        pd.DataFrame(rows),
        value_col="Value",
        x_var="Trace",
        panel_var="Panel",
        facet_var="Facet",
        x_levels=["Interpolated − Clean"],
        panel_levels=gap_labels,
        facet_levels=method_labels,
        x_label="Time from gap center (ms)",
        y_label="Amplitude difference (µV)",
        x_limits=(-WAVEFORM_PLOT_HALF_WINDOW_MS, WAVEFORM_PLOT_HALF_WINDOW_MS),
        y_limits=(-vmax, vmax),
        y_ticks=y_ticks,
        font_family="Arial Unicode MS",
        line_palette={"Interpolated − Clean": "#0E6AAF"},
        line_width=0.95,
        line_alpha=1.0,
        show_ribbon=False,
        grid=False,
        dpi=DPI,
        show_top_right_axes=False,
        axis_label_fontsize=7,
        tick_label_fontsize=6,
        label_right_bg_color="#E3DCCF",
        strip_right_width_mm=4.5,
        legend_loc="none",
        boxsize=(30.0, 20.0),
        panel_gap=(3.0, 3.0),
        x_label_offset_mm=5.0,
        y_label_offset_mm=7.5,
        transparent=True,
        n_grid=None,
        **TOP_STRIP_STYLE,
    )
    n_panels = len(gap_labels)
    data_axes = fig.axes[: n_panels * len(method_labels)]
    _style_axes(data_axes)
    for ax in data_axes:
        ax.set_xticks([-150, -75, 0, 75, 150])
        ax.axhline(0.0, color="#404040", lw=0.55, ls=":", alpha=0.60, zorder=1.0)
    _draw_gap_boundaries(data_axes, n_panels, gap_bounds_ms, color="#666666")
    handles = [
        Line2D([], [], color="#0E6AAF", ls="-", lw=0.95, label="Interpolated − Clean"),
        Line2D([], [], color="#666666", ls="--", lw=0.60, label="Gap start / end"),
    ]
    _place_box_legend(data_axes[0], handles, loc="lower left")
    return _save_pdf(fig, figures_dir / "gap_waveform_diff_example.pdf")


def _render_tfr_heatmap(
    surface: np.ndarray,
    freqs_hz: np.ndarray,
    rel_times_s: np.ndarray,
    gap_labels: list[str],
    method_labels: list[str],
    gap_bounds_s: np.ndarray,
    *,
    destination: Path,
    cmap: str,
    symmetric: bool,
    colorbar_label: str,
    vline_color: str,
    robust_percentile: float | None = None,
) -> Path:
    keep = np.abs(rel_times_s) <= TFR_PLOT_HALF_WINDOW_S + 0.03
    rel_times_s = rel_times_s[keep]
    surface = surface[:, :, :, keep]
    rows = [
        {
            "Panel": gap_label,
            "Facet": method_label,
            "Value": pd.DataFrame(surface[g_idx, m_idx], index=freqs_hz, columns=rel_times_s),
        }
        for g_idx, gap_label in enumerate(gap_labels)
        for m_idx, method_label in enumerate(method_labels)
    ]

    if symmetric:
        raw_max = (
            float(np.percentile(np.abs(surface), robust_percentile))
            if robust_percentile is not None
            else float(np.abs(surface).max())
        )
        step = 4.0 if raw_max > 12.0 else 2.0
        vmax = max(step, float(step * np.ceil(raw_max / step)))
        vmin = -vmax
        color_ticks = np.linspace(vmin, vmax, 5)
    else:
        raw_max = float(surface.max())
        step = 4.0 if raw_max > 8.0 else 2.0
        vmax = max(step, float(step * np.ceil(raw_max / step)))
        vmin = 0.0
        color_ticks = np.linspace(0.0, vmax, 5)

    fig = vp.plot_triple_interaction_df(
        pd.DataFrame(rows),
        panel_var="Panel",
        facet_var="Facet",
        panel_levels=gap_labels,
        facet_levels=method_labels,
        value_col="Value",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        vmode="manual",
        x_label="Time from gap center (s)",
        y_label="Frequency (Hz)",
        x_limits=(-TFR_PLOT_HALF_WINDOW_S, TFR_PLOT_HALF_WINDOW_S),
        y_limits=(float(freqs_hz[0]), float(freqs_hz[-1])),
        y_log=True,
        font_family="Arial Unicode MS",
        axis_label_fontsize=7,
        tick_label_fontsize=6,
        boxsize=(30.0, 22.0),
        panel_gap=(3.0, 3.0),
        label_right_bg_color="#E3DCCF",
        strip_right_width_mm=4.5,
        x_label_offset_mm=5.0,
        y_label_offset_mm=7.0,
        colorbar_label=colorbar_label,
        colorbar_width_mm=3.0,
        colorbar_pad_mm=2.0,
        cbar_label_offset_mm=8.0,
        dpi=DPI,
        transparent=True,
        **TOP_STRIP_STYLE,
    )
    n_panels = len(gap_labels)
    data_axes = [ax for ax in fig.axes[:-1] if ax.collections]
    for ax in data_axes:
        ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
        ax.set_yticks(FREQUENCY_TICKS, labels=[str(tick) for tick in FREQUENCY_TICKS])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlim(-TFR_PLOT_HALF_WINDOW_S, TFR_PLOT_HALF_WINDOW_S)
        ax.set_ylim(float(freqs_hz[0]), float(freqs_hz[-1]))
        for layer in ax.collections:
            layer.set_rasterized(True)
    _draw_gap_boundaries(
        data_axes,
        n_panels,
        gap_bounds_s,
        color=vline_color,
        linewidth=0.55,
        linestyle="--",
        alpha=0.85,
        zorder=5.0,
    )
    colorbar = fig.axes[-1]
    colorbar.set_yticks(color_ticks)
    colorbar.yaxis.label.set_fontsize(7)
    _style_axes(fig.axes)
    return _save_pdf(fig, destination)


def _render_beta_curves(
    beta_rep_db: np.ndarray,
    rel_times_s: np.ndarray,
    gap_labels: list[str],
    method_labels: list[str],
    band_labels: list[str],
    gap_bounds_s: np.ndarray,
    *,
    destination: Path,
    y_label: str,
    signed: bool,
) -> Path:
    keep = np.abs(rel_times_s) <= TFR_PLOT_HALF_WINDOW_S + 0.03
    rel_times_s = rel_times_s[keep]
    beta_rep_db = beta_rep_db[:, :, :, :, keep]
    n_reps = beta_rep_db.shape[0]
    rows = []
    for rep_idx in range(n_reps):
        for g_idx, gap_label in enumerate(gap_labels):
            for m_idx, method_label in enumerate(method_labels):
                for b_idx, band_label in enumerate(band_labels):
                    rows.append(
                        {
                            "Panel": gap_label,
                            "Facet": method_label,
                            "Band": band_label,
                            "Value": pd.Series(
                                beta_rep_db[rep_idx, g_idx, m_idx, b_idx],
                                index=rel_times_s,
                            ),
                        }
                    )

    mean_vals = beta_rep_db.mean(axis=0)
    sem_vals = beta_rep_db.std(axis=0, ddof=1) / np.sqrt(n_reps)
    upper = float((mean_vals + sem_vals).max())
    lower = float((mean_vals - sem_vals).min())
    if signed:
        pad = max(0.25, 0.12 * (upper - lower))
        y_min = float(np.floor((lower - pad) * 2.0) / 2.0)
        y_max = float(np.ceil((upper + pad) * 2.0) / 2.0)
        if y_max < 0.5:
            y_max = 0.5
    else:
        y_min = 0.0
        pad = max(0.2, 0.12 * upper)
        y_max = float(np.ceil((upper + pad) * 2.0) / 2.0)

    fig = vp.plot_triple_interaction_series(
        pd.DataFrame(rows),
        value_col="Value",
        x_var="Band",
        panel_var="Panel",
        facet_var="Facet",
        x_levels=band_labels,
        panel_levels=gap_labels,
        facet_levels=method_labels,
        x_label="Time from gap center (s)",
        y_label=y_label,
        x_limits=(-TFR_PLOT_HALF_WINDOW_S, TFR_PLOT_HALF_WINDOW_S),
        y_limits=(y_min, y_max),
        font_family="Arial Unicode MS",
        line_palette=BAND_COLORS,
        line_width=1.0,
        line_alpha=1.0,
        show_ribbon=True,
        ribbon="sem",
        ribbon_alpha=0.30,
        grid=False,
        dpi=DPI,
        show_top_right_axes=False,
        axis_label_fontsize=7,
        tick_label_fontsize=6,
        label_right_bg_color="#E3DCCF",
        strip_right_width_mm=4.5,
        legend_loc="none",
        boxsize=(30.0, 20.0),
        panel_gap=(3.0, 3.0),
        x_label_offset_mm=5.0,
        y_label_offset_mm=7.5,
        transparent=True,
        n_grid=None,
        **TOP_STRIP_STYLE,
    )
    n_panels = len(gap_labels)
    data_axes = fig.axes[: n_panels * len(method_labels)]
    _style_axes(data_axes)
    for ax in data_axes:
        ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        if signed:
            ax.axhline(0.0, color="#404040", lw=0.55, ls=":", alpha=0.60, zorder=1.0)
    _draw_gap_boundaries(data_axes, n_panels, gap_bounds_s, color="#666666")
    handles = [
        Line2D([], [], color=BAND_COLORS[label], ls="-", lw=1.0, label=label)
        for label in band_labels
    ]
    handles.append(
        Line2D([], [], color="#666666", ls="--", lw=0.60, label="Gap start / end")
    )
    _place_box_legend(data_axes[0], handles, loc="lower left" if signed else "upper left")
    return _save_pdf(fig, destination)


def render(output_root: Path) -> list[Path]:
    """Render all time-domain, Raw Power heatmap, and beta curve PDFs from archive."""
    archive_path = output_root / "data" / DATA_FILENAME
    figures_dir = output_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    with np.load(archive_path, allow_pickle=False) as data:
        freqs_hz = data["frequencies_hz"]
        rel_times_s = data["tfr_rel_times_s"]
        gap_labels = list(data["gap_labels"])
        method_labels = list(data["method_labels"])
        band_labels = list(data["band_labels"])
        gap_bounds_s = data["gap_bounds_s"]

        outputs: list[Path] = []
        with plt.rc_context({"pdf.fonttype": 42}):
            outputs.append(_render_waveform_overlay(data, figures_dir))
            outputs.append(_render_waveform_diff(data, figures_dir))
            outputs.append(
                _render_tfr_heatmap(
                    data["example_tfr_diff_db"],
                    freqs_hz,
                    rel_times_s,
                    gap_labels,
                    method_labels,
                    gap_bounds_s,
                    destination=figures_dir / "gap_raw_power_diff_example.pdf",
                    cmap="RdBu_r",
                    symmetric=True,
                    colorbar_label="Morlet power difference (dB)",
                    vline_color="#555555",
                    robust_percentile=99.5,
                )
            )
            outputs.append(
                _render_tfr_heatmap(
                    data["tfr_diff_mean_db"],
                    freqs_hz,
                    rel_times_s,
                    gap_labels,
                    method_labels,
                    gap_bounds_s,
                    destination=figures_dir / "gap_raw_power_diff_mean.pdf",
                    cmap="RdBu_r",
                    symmetric=True,
                    colorbar_label="Mean Morlet power difference (dB)",
                    vline_color="#555555",
                )
            )
            outputs.append(
                _render_tfr_heatmap(
                    data["tfr_mae_mean_db"],
                    freqs_hz,
                    rel_times_s,
                    gap_labels,
                    method_labels,
                    gap_bounds_s,
                    destination=figures_dir / "gap_raw_power_mae_mean.pdf",
                    cmap="viridis",
                    symmetric=False,
                    colorbar_label="Mean Morlet power MAE (dB)",
                    vline_color="#B8B8B8",
                )
            )
            outputs.append(
                _render_beta_curves(
                    data["beta_signed_rep_db"],
                    rel_times_s,
                    gap_labels,
                    method_labels,
                    band_labels,
                    gap_bounds_s,
                    destination=figures_dir / "gap_beta_diff_signed.pdf",
                    y_label="Beta power difference (dB, mean ± SEM)",
                    signed=True,
                )
            )
            outputs.append(
                _render_beta_curves(
                    data["beta_abs_rep_db"],
                    rel_times_s,
                    gap_labels,
                    method_labels,
                    band_labels,
                    gap_bounds_s,
                    destination=figures_dir / "gap_beta_diff_mae.pdf",
                    y_label="Beta power MAE (dB, mean ± SEM)",
                    signed=False,
                )
            )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("compute", "plot", "all"),
        default="all",
        nargs="?",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ARCHIVE_ROOT,
        help="Archive output root (default: %(default)s).",
    )
    args = parser.parse_args()
    if args.command in ("compute", "all"):
        summary = compute(args.output)
        print(json.dumps(summary, indent=2), flush=True)
    if args.command in ("plot", "all"):
        for path in render(args.output):
            print(path, flush=True)


if __name__ == "__main__":
    main()
