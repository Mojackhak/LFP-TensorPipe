"""Compute and render Signal Repair single-sample peak interpolation validation figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np
import pandas as pd

from lfptensorpipe.ground_truth.ecg import generate_b3_base_lfp
from lfptensorpipe.lfp.interp.methods import interp_linear_1d, interp_pchip_1d
from lfptensorpipe.preproc.filter import finalize_reviewed_lfp_filter

from ..viz import visualpaper as vp
from .signal_repair_gap_validation import (
    ARCHIVE_ROOT,
    BAND_COLORS,
    BANDS,
    CENTER_SAMPLE,
    CHANNELS,
    EXAMPLE_CHANNEL,
    EXAMPLE_REPLICATE,
    FREQUENCIES_HZ,
    N_SAMPLES,
    REPLICATES,
    RMS_SCALE,
    SEED,
    SFREQ,
    TFR_PLOT_HALF_WINDOW_S,
    _compute_morlet_window,
    _make_raw,
    _place_box_legend,
    _save_pdf,
    _style_axes,
)
from .spectral_viz import DPI, FREQUENCY_TICKS, TOP_STRIP_STYLE


PEAK_DATA_FILENAME = "peak_validation.npz"
PEAK_METRICS_FILENAME = "peak_summary_metrics.csv"
PEAK_SUMMARY_FILENAME = "peak_run_summary.json"

PEAK_AMPLITUDES_UV = (50, 250, 1000)
PEAK_LABELS = tuple(f"{amp} µV" for amp in PEAK_AMPLITUDES_UV)

PEAK_METHODS = (
    ("uncorrected", "Uncorrected"),
    ("linear", "Linear"),
    ("pchip", "PCHIP"),
)
PEAK_METHOD_KEYS = tuple(key for key, _ in PEAK_METHODS)
PEAK_METHOD_LABELS = tuple(label for _, label in PEAK_METHODS)

PEAK_WF_HALF_WINDOW_MS = 50.0
PCHIP_CONTEXT_SAMPLES = 2


def _interpolate_single_sample(data_v: np.ndarray, index: int, method_key: str) -> np.ndarray:
    """Apply the exact Signal Repair single-sample interpolant at `index` across channels."""
    repaired = data_v.copy()
    if method_key == "uncorrected":
        return repaired
    target = np.array([index], dtype=float)
    if method_key == "linear":
        anchors = np.array([index - 1, index + 1], dtype=float)
        repaired[:, index] = interp_linear_1d(anchors, data_v[:, [index - 1, index + 1]], target)[:, 0]
        return repaired
    if method_key == "pchip":
        idx = np.r_[index - PCHIP_CONTEXT_SAMPLES : index, index + 1 : index + 1 + PCHIP_CONTEXT_SAMPLES]
        repaired[:, index] = interp_pchip_1d(idx.astype(float), data_v[:, idx], target)[:, 0]
        return repaired
    raise ValueError(f"Unsupported peak interpolation method: {method_key}")


def _bandpass_1_200(data_v: np.ndarray) -> np.ndarray:
    raw = _make_raw(data_v)
    filtered, _ = finalize_reviewed_lfp_filter(
        raw,
        reviewed_annotations=raw.annotations,
        reviewed_bads=[],
        l_freq=1.0,
        h_freq=200.0,
        notches=None,
        notch_widths=1.0,
        isolate_bad_boundaries=False,
        mark_filter_edges=False,
        n_jobs=1,
    )
    return filtered.get_data()


def compute(output_root: Path) -> dict[str, object]:
    """Run all 20 replicates x 3 peak amplitudes x 3 methods and save archives."""
    data_dir = output_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    wf_half = int(round(PEAK_WF_HALF_WINDOW_MS * SFREQ / 1000.0))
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
    example_method_uv = np.empty(
        (len(PEAK_AMPLITUDES_UV), len(PEAK_METHODS), wf_rel_ms.size), dtype=float
    )
    example_filtered_diff_uv = np.empty_like(example_method_uv)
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
            tfr_diff_sum = np.zeros(
                (len(PEAK_AMPLITUDES_UV), len(PEAK_METHODS), n_f, n_t), dtype=float
            )
            tfr_mae_sum = np.zeros_like(tfr_diff_sum)
            example_tfr_diff_db = np.zeros_like(tfr_diff_sum)
            beta_signed_rep = np.zeros(
                (len(REPLICATES), len(PEAK_AMPLITUDES_UV), len(PEAK_METHODS), len(BANDS), n_t),
                dtype=float,
            )
            beta_abs_rep = np.zeros_like(beta_signed_rep)
        else:
            np.testing.assert_allclose(rep_times_s, rel_times_s, rtol=0.0, atol=1e-12)

        center_col = int(np.argmin(np.abs(rel_times_s)))
        core_time_mask = np.abs(rel_times_s) <= 0.5
        clean_band_powers = [clean_power[:, mask, :].mean(axis=1) for mask in band_masks]

        # Precompute amplitude-invariant interpolated traces once per replicate, then
        # verify exact equality against each amplitude-specific corrupted input below.
        repaired_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for method_key in ("linear", "pchip"):
            repaired_v = _interpolate_single_sample(clean_v, CENTER_SAMPLE, method_key)
            _, repaired_power = _compute_morlet_window(_make_raw(repaired_v))
            repaired_cache[method_key] = (repaired_v, repaired_power)

        clean_filtered_example: np.ndarray | None = None
        filtered_cache_example: dict[str, np.ndarray] = {}
        if replicate == EXAMPLE_REPLICATE:
            example_clean_uv[:] = clean_v[example_ch_idx, wf_slice] * 1e6
            clean_filtered_example = _bandpass_1_200(clean_v)[example_ch_idx, wf_slice] * 1e6
            for method_key in ("linear", "pchip"):
                filtered_cache_example[method_key] = (
                    _bandpass_1_200(repaired_cache[method_key][0])[example_ch_idx, wf_slice] * 1e6
                )

        for amp_idx, amp_uv in enumerate(PEAK_AMPLITUDES_UV):
            corrupted_v = clean_v.copy()
            corrupted_v[:, CENTER_SAMPLE] += amp_uv * 1e-6

            for method_idx, (method_key, method_label) in enumerate(PEAK_METHODS):
                if method_key == "uncorrected":
                    method_v = corrupted_v
                    _, method_power = _compute_morlet_window(_make_raw(method_v))
                else:
                    direct_v = _interpolate_single_sample(corrupted_v, CENTER_SAMPLE, method_key)
                    method_v, method_power = repaired_cache[method_key]
                    np.testing.assert_array_equal(direct_v, method_v)

                np.testing.assert_array_equal(method_v[:, :CENTER_SAMPLE], clean_v[:, :CENTER_SAMPLE])
                np.testing.assert_array_equal(
                    method_v[:, CENTER_SAMPLE + 1 :], clean_v[:, CENTER_SAMPLE + 1 :]
                )

                point_abs_err_uv = float(
                    np.mean(np.abs(method_v[:, CENTER_SAMPLE] - clean_v[:, CENTER_SAMPLE]) * 1e6)
                )
                diff_db = 10.0 * np.log10(method_power / clean_power)
                abs_diff_db = np.abs(diff_db)

                tfr_diff_sum[amp_idx, method_idx] += diff_db.mean(axis=0)
                tfr_mae_sum[amp_idx, method_idx] += abs_diff_db.mean(axis=0)

                if replicate == EXAMPLE_REPLICATE:
                    assert clean_filtered_example is not None
                    example_method_uv[amp_idx, method_idx] = method_v[example_ch_idx, wf_slice] * 1e6
                    example_tfr_diff_db[amp_idx, method_idx] = diff_db[example_ch_idx]
                    if method_key == "uncorrected":
                        filt_uv = _bandpass_1_200(method_v)[example_ch_idx, wf_slice] * 1e6
                    else:
                        filt_uv = filtered_cache_example[method_key]
                    example_filtered_diff_uv[amp_idx, method_idx] = filt_uv - clean_filtered_example

                row: dict[str, object] = {
                    "replicate": replicate,
                    "peak_amplitude_uv": amp_uv,
                    "method_key": method_key,
                    "method": method_label,
                    "point_abs_err_uv": point_abs_err_uv,
                    "tfr_core_mae_db": float(abs_diff_db[:, :, core_time_mask].mean()),
                    "tfr_peak_abs_db": float(abs_diff_db.max(axis=(1, 2)).mean()),
                }
                for band_idx, (band_key, _, _, _) in enumerate(BANDS):
                    method_band = method_power[:, band_masks[band_idx], :].mean(axis=1)
                    band_signed = 10.0 * np.log10(method_band / clean_band_powers[band_idx])
                    band_abs = np.abs(band_signed)
                    signed_rep = band_signed.mean(axis=0)
                    abs_rep = band_abs.mean(axis=0)
                    beta_signed_rep[rep_idx, amp_idx, method_idx, band_idx] = signed_rep
                    beta_abs_rep[rep_idx, amp_idx, method_idx, band_idx] = abs_rep
                    row[f"{band_key}_t0_signed_db"] = float(signed_rep[center_col])
                    row[f"{band_key}_t0_abs_db"] = float(abs_rep[center_col])
                    row[f"{band_key}_max_signed_db"] = float(signed_rep.max())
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

    archive_path = data_dir / PEAK_DATA_FILENAME
    np.savez_compressed(
        archive_path,
        sfreq=np.array(SFREQ, dtype=float),
        replicates=np.asarray(REPLICATES, dtype=int),
        channels=np.asarray(CHANNELS),
        peak_amplitudes_uv=np.asarray(PEAK_AMPLITUDES_UV, dtype=int),
        peak_labels=np.asarray(PEAK_LABELS),
        method_keys=np.asarray(PEAK_METHOD_KEYS),
        method_labels=np.asarray(PEAK_METHOD_LABELS),
        frequencies_hz=FREQUENCIES_HZ,
        tfr_rel_times_s=rel_times_s,
        wf_rel_ms=wf_rel_ms,
        example_clean_uv=example_clean_uv,
        example_method_uv=example_method_uv,
        example_filtered_diff_uv=example_filtered_diff_uv,
        example_tfr_diff_db=example_tfr_diff_db,
        tfr_diff_mean_db=tfr_diff_mean,
        tfr_mae_mean_db=tfr_mae_mean,
        band_keys=np.asarray([key for key, *_ in BANDS]),
        band_labels=np.asarray([label for _, label, *_ in BANDS]),
        beta_signed_rep_db=beta_signed_rep,
        beta_abs_rep_db=beta_abs_rep,
    )

    metrics_df = pd.DataFrame(metric_rows)
    metrics_path = data_dir / PEAK_METRICS_FILENAME
    metrics_df.to_csv(metrics_path, index=False)

    summary = {
        "archive": str(archive_path),
        "metrics": str(metrics_path),
        "replicates": len(REPLICATES),
        "channels": len(CHANNELS),
        "tfr_time_points": int(rel_times_s.size),
        "tfr_time_range_s": [float(rel_times_s[0]), float(rel_times_s[-1])],
    }
    (data_dir / PEAK_SUMMARY_FILENAME).write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _draw_peak_center_line(
    axes,
    *,
    color: str = "#666666",
    linewidth: float = 0.60,
    linestyle: str = "--",
    alpha: float = 0.85,
    zorder: float = 4.0,
) -> None:
    for ax in axes:
        ax.axvline(0.0, color=color, lw=linewidth, ls=linestyle, alpha=alpha, zorder=zorder)


def _set_row_y_limits(
    data_axes,
    n_panels: int,
    row_limits: list[tuple[float, float, np.ndarray]],
) -> None:
    for row_idx, (ymin, ymax, ticks) in enumerate(row_limits):
        for col_idx in range(n_panels):
            ax = data_axes[row_idx * n_panels + col_idx]
            ax.set_ylim(ymin, ymax)
            ax.set_yticks(ticks)
            if col_idx > 0:
                ax.tick_params(axis="y", labelleft=False)


def _render_waveform_overlay(data, figures_dir: Path) -> Path:
    wf_rel_ms = data["wf_rel_ms"]
    clean_uv = data["example_clean_uv"]
    method_uv = data["example_method_uv"]
    peak_labels = list(data["peak_labels"])
    method_labels = list(data["method_labels"])

    rows = []
    for p_idx, peak_label in enumerate(peak_labels):
        for m_idx, method_label in enumerate(method_labels):
            rows.append(
                {
                    "Panel": peak_label,
                    "Facet": method_label,
                    "Trace": "Method",
                    "Value": pd.Series(method_uv[p_idx, m_idx], index=wf_rel_ms),
                }
            )
            rows.append(
                {
                    "Panel": peak_label,
                    "Facet": method_label,
                    "Trace": "Clean LFP",
                    "Value": pd.Series(clean_uv, index=wf_rel_ms),
                }
            )

    repaired_vals = np.concatenate([clean_uv.ravel(), method_uv[:, 1:, :].ravel()])
    rep_min = float(10.0 * np.floor((repaired_vals.min() - 2.0) / 10.0))
    rep_max = float(10.0 * np.ceil((repaired_vals.max() + 2.0) / 10.0))
    rep_ticks = np.arange(rep_min, rep_max + 0.1, 10.0)
    uncorr_max = float(200.0 * np.ceil((method_uv[:, 0, :].max() + 40.0) / 200.0))
    row_limits = [
        (-120.0, uncorr_max, np.array([0.0, 500.0, 1000.0])),
        (rep_min, rep_max, rep_ticks),
        (rep_min, rep_max, rep_ticks),
    ]

    fig = vp.plot_triple_interaction_series(
        pd.DataFrame(rows),
        value_col="Value",
        x_var="Trace",
        panel_var="Panel",
        facet_var="Facet",
        x_levels=["Method", "Clean LFP"],
        panel_levels=peak_labels,
        facet_levels=method_labels,
        x_label="Time from peak sample (ms)",
        y_label="Amplitude (µV)",
        x_limits=(-PEAK_WF_HALF_WINDOW_MS, PEAK_WF_HALF_WINDOW_MS),
        y_limits=None,
        sharey="row",
        font_family="Arial Unicode MS",
        line_palette={"Method": "#0E6AAF", "Clean LFP": "#0CA228"},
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
        boxsize=(30.0, 22.0),
        panel_gap=(3.0, 3.0),
        x_label_offset_mm=5.0,
        y_label_offset_mm=8.5,
        transparent=True,
        n_grid=None,
        **TOP_STRIP_STYLE,
    )
    n_panels = len(peak_labels)
    data_axes = fig.axes[: n_panels * len(method_labels)]
    _style_axes(data_axes)
    _set_row_y_limits(data_axes, n_panels, row_limits)
    for ax in data_axes:
        ax.set_xticks([-40, -20, 0, 20, 40])
        for line in ax.get_lines():
            if line.get_label() == "Clean LFP":
                line.set_linestyle("--")
                line.set_zorder(3.5)
            else:
                line.set_zorder(3.0)
    _draw_peak_center_line(data_axes, color="#666666")
    handles = [
        Line2D([], [], color="#0CA228", ls="--", lw=0.95, label="Clean LFP"),
        Line2D([], [], color="#0E6AAF", ls="-", lw=0.95, label="Output"),
        Line2D([], [], color="#666666", ls="--", lw=0.60, label="Peak sample"),
    ]
    _place_box_legend(data_axes[0], handles, loc="upper left")
    return _save_pdf(fig, figures_dir / "peak_waveform_example.pdf")


def _render_waveform_residual(
    residual_uv: np.ndarray,
    wf_rel_ms: np.ndarray,
    peak_labels: list[str],
    method_labels: list[str],
    *,
    destination: Path,
    y_label: str,
    trace_label: str,
    symmetric_uncorr: bool,
) -> Path:
    rows = [
        {
            "Panel": peak_label,
            "Facet": method_label,
            "Trace": trace_label,
            "Value": pd.Series(residual_uv[p_idx, m_idx], index=wf_rel_ms),
        }
        for p_idx, peak_label in enumerate(peak_labels)
        for m_idx, method_label in enumerate(method_labels)
    ]

    uncorr_vals = residual_uv[:, 0, :]
    if symmetric_uncorr:
        u_max = float(200.0 * np.ceil(max(np.abs(uncorr_vals).max(), 200.0) / 200.0))
        u_ticks = np.linspace(-u_max, u_max, 5)
        u_lim = (-u_max, u_max)
    else:
        u_max = float(200.0 * np.ceil((uncorr_vals.max() + 40.0) / 200.0))
        u_lim = (-120.0, u_max)
        u_ticks = np.array([0.0, 500.0, 1000.0])

    rep_abs = float(np.abs(residual_uv[:, 1:, :]).max())
    r_step = 5.0 if rep_abs > 5.0 else 2.0
    r_max = max(r_step * 2.0, float(r_step * np.ceil((rep_abs + 0.5) / r_step)))
    r_ticks = np.linspace(-r_max, r_max, 5)
    row_limits = [
        (*u_lim, u_ticks),
        (-r_max, r_max, r_ticks),
        (-r_max, r_max, r_ticks),
    ]

    fig = vp.plot_triple_interaction_series(
        pd.DataFrame(rows),
        value_col="Value",
        x_var="Trace",
        panel_var="Panel",
        facet_var="Facet",
        x_levels=[trace_label],
        panel_levels=peak_labels,
        facet_levels=method_labels,
        x_label="Time from peak sample (ms)",
        y_label=y_label,
        x_limits=(-PEAK_WF_HALF_WINDOW_MS, PEAK_WF_HALF_WINDOW_MS),
        y_limits=None,
        sharey="row",
        font_family="Arial Unicode MS",
        line_palette={trace_label: "#0E6AAF"},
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
        boxsize=(30.0, 22.0),
        panel_gap=(3.0, 3.0),
        x_label_offset_mm=5.0,
        y_label_offset_mm=8.5,
        transparent=True,
        n_grid=None,
        **TOP_STRIP_STYLE,
    )
    n_panels = len(peak_labels)
    data_axes = fig.axes[: n_panels * len(method_labels)]
    _style_axes(data_axes)
    _set_row_y_limits(data_axes, n_panels, row_limits)
    for ax in data_axes:
        ax.set_xticks([-40, -20, 0, 20, 40])
        ax.axhline(0.0, color="#404040", lw=0.55, ls=":", alpha=0.60, zorder=1.0)
    _draw_peak_center_line(data_axes, color="#666666")
    handles = [
        Line2D([], [], color="#0E6AAF", ls="-", lw=0.95, label=trace_label),
        Line2D([], [], color="#666666", ls="--", lw=0.60, label="Peak sample"),
    ]
    _place_box_legend(data_axes[0], handles, loc="upper left")
    return _save_pdf(fig, destination)


def _render_tfr_heatmap(
    surface: np.ndarray,
    freqs_hz: np.ndarray,
    rel_times_s: np.ndarray,
    peak_labels: list[str],
    method_labels: list[str],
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
            "Panel": peak_label,
            "Facet": method_label,
            "Value": pd.DataFrame(surface[p_idx, m_idx], index=freqs_hz, columns=rel_times_s),
        }
        for p_idx, peak_label in enumerate(peak_labels)
        for m_idx, method_label in enumerate(method_labels)
    ]

    if symmetric:
        raw_max = (
            float(np.percentile(np.abs(surface), robust_percentile))
            if robust_percentile is not None
            else float(np.abs(surface).max())
        )
        step = 10.0 if raw_max > 24.0 else (4.0 if raw_max > 12.0 else 2.0)
        vmax = max(step, float(step * np.ceil(raw_max / step)))
        vmin = -vmax
        color_ticks = np.linspace(vmin, vmax, 5)
    else:
        raw_max = float(surface.max())
        step = 10.0 if raw_max > 24.0 else (4.0 if raw_max > 8.0 else 2.0)
        vmax = max(step, float(step * np.ceil(raw_max / step)))
        vmin = 0.0
        color_ticks = np.linspace(0.0, vmax, 5)

    fig = vp.plot_triple_interaction_df(
        pd.DataFrame(rows),
        panel_var="Panel",
        facet_var="Facet",
        panel_levels=peak_labels,
        facet_levels=method_labels,
        value_col="Value",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        vmode="manual",
        x_label="Time from peak sample (s)",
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
    data_axes = [ax for ax in fig.axes[:-1] if ax.collections]
    for ax in data_axes:
        ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
        ax.set_yticks(FREQUENCY_TICKS, labels=[str(tick) for tick in FREQUENCY_TICKS])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlim(-TFR_PLOT_HALF_WINDOW_S, TFR_PLOT_HALF_WINDOW_S)
        ax.set_ylim(float(freqs_hz[0]), float(freqs_hz[-1]))
        for layer in ax.collections:
            layer.set_rasterized(True)
    _draw_peak_center_line(
        data_axes, color=vline_color, linewidth=0.55, linestyle="--", alpha=0.85, zorder=5.0
    )
    colorbar = fig.axes[-1]
    colorbar.set_yticks(color_ticks)
    colorbar.yaxis.label.set_fontsize(7)
    _style_axes(fig.axes)
    return _save_pdf(fig, destination)


def _render_beta_curves(
    beta_rep_db: np.ndarray,
    rel_times_s: np.ndarray,
    peak_labels: list[str],
    method_labels: list[str],
    band_labels: list[str],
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
        for p_idx, peak_label in enumerate(peak_labels):
            for m_idx, method_label in enumerate(method_labels):
                for b_idx, band_label in enumerate(band_labels):
                    rows.append(
                        {
                            "Panel": peak_label,
                            "Facet": method_label,
                            "Band": band_label,
                            "Value": pd.Series(
                                beta_rep_db[rep_idx, p_idx, m_idx, b_idx],
                                index=rel_times_s,
                            ),
                        }
                    )

    mean_vals = beta_rep_db.mean(axis=0)
    sem_vals = beta_rep_db.std(axis=0, ddof=1) / np.sqrt(n_reps)
    upper = float((mean_vals + sem_vals).max())
    lower = float((mean_vals - sem_vals).min())
    if signed:
        pad = max(0.5, 0.12 * (upper - lower))
        y_min = min(-1.0, float(np.floor((lower - pad))))
        y_max = float(np.ceil(upper + pad))
    else:
        y_min = 0.0
        pad = max(0.5, 0.12 * upper)
        y_max = float(np.ceil(upper + pad))

    fig = vp.plot_triple_interaction_series(
        pd.DataFrame(rows),
        value_col="Value",
        x_var="Band",
        panel_var="Panel",
        facet_var="Facet",
        x_levels=band_labels,
        panel_levels=peak_labels,
        facet_levels=method_labels,
        x_label="Time from peak sample (s)",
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
        boxsize=(30.0, 22.0),
        panel_gap=(3.0, 3.0),
        x_label_offset_mm=5.0,
        y_label_offset_mm=7.5,
        transparent=True,
        n_grid=None,
        **TOP_STRIP_STYLE,
    )
    n_panels = len(peak_labels)
    data_axes = fig.axes[: n_panels * len(method_labels)]
    _style_axes(data_axes)
    for ax in data_axes:
        ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        if signed:
            ax.axhline(0.0, color="#404040", lw=0.55, ls=":", alpha=0.60, zorder=1.0)
    _draw_peak_center_line(data_axes, color="#666666")
    handles = [
        Line2D([], [], color=BAND_COLORS[label], ls="-", lw=1.0, label=label)
        for label in band_labels
    ]
    handles.append(
        Line2D([], [], color="#666666", ls="--", lw=0.60, label="Peak sample")
    )
    _place_box_legend(data_axes[0], handles, loc="upper left")
    return _save_pdf(fig, destination)


def render(output_root: Path) -> list[Path]:
    """Render all peak time-domain, ringing, Raw Power heatmap, and beta curve PDFs."""
    archive_path = output_root / "data" / PEAK_DATA_FILENAME
    figures_dir = output_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    with np.load(archive_path, allow_pickle=False) as data:
        freqs_hz = data["frequencies_hz"]
        rel_times_s = data["tfr_rel_times_s"]
        wf_rel_ms = data["wf_rel_ms"]
        peak_labels = list(data["peak_labels"])
        method_labels = list(data["method_labels"])
        band_labels = list(data["band_labels"])

        raw_diff_uv = data["example_method_uv"] - data["example_clean_uv"][None, None, :]
        outputs: list[Path] = []
        with plt.rc_context({"pdf.fonttype": 42}):
            outputs.append(_render_waveform_overlay(data, figures_dir))
            outputs.append(
                _render_waveform_residual(
                    raw_diff_uv,
                    wf_rel_ms,
                    peak_labels,
                    method_labels,
                    destination=figures_dir / "peak_waveform_diff_example.pdf",
                    y_label="Amplitude difference (µV)",
                    trace_label="Output − Clean",
                    symmetric_uncorr=False,
                )
            )
            outputs.append(
                _render_waveform_residual(
                    data["example_filtered_diff_uv"],
                    wf_rel_ms,
                    peak_labels,
                    method_labels,
                    destination=figures_dir / "peak_filtered_ringing_example.pdf",
                    y_label="Filtered difference (µV)",
                    trace_label="Filtered − Clean filtered",
                    symmetric_uncorr=True,
                )
            )
            outputs.append(
                _render_tfr_heatmap(
                    data["example_tfr_diff_db"],
                    freqs_hz,
                    rel_times_s,
                    peak_labels,
                    method_labels,
                    destination=figures_dir / "peak_raw_power_diff_example.pdf",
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
                    peak_labels,
                    method_labels,
                    destination=figures_dir / "peak_raw_power_diff_mean.pdf",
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
                    peak_labels,
                    method_labels,
                    destination=figures_dir / "peak_raw_power_mae_mean.pdf",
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
                    peak_labels,
                    method_labels,
                    band_labels,
                    destination=figures_dir / "peak_beta_diff_signed.pdf",
                    y_label="Beta power difference (dB, mean ± SEM)",
                    signed=True,
                )
            )
            outputs.append(
                _render_beta_curves(
                    data["beta_abs_rep_db"],
                    rel_times_s,
                    peak_labels,
                    method_labels,
                    band_labels,
                    destination=figures_dir / "peak_beta_diff_mae.pdf",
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
