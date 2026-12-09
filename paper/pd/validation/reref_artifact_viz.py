"""Render standalone within-vendor SceneRay IPG-case ECG/EMG panels for Supp. Fig. S23.

Reads preprocessed ``preproc/{filter,finish}/raw.fif`` waveforms directly from the
clinical re-referencing derivatives and exports three independent transparent vector
PDFs strictly compliant with ``paper/pd/PLOT_PARAMETERS.md``:
- ``fig0a_case_ecg_examples.pdf`` (Supp. Fig. S23A: 2x2 ECG cancellation vs residual)
- ``fig0b_case_emg_waveforms.pdf`` (Supp. Fig. S23B: 2x2 EMG burst waveforms)
- ``fig0c_case_emg_spectrograms.pdf`` (Supp. Fig. S23C: 2x2 1-200 Hz spectrograms)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import mne
import numpy as np
from scipy.signal import spectrogram

from ..viz import defaults as pub
from ..viz import visualpaper as vp

DEFAULT_DERIVATIVES_ROOT = Path("/Volumes/VAL/pd/derivatives/lfptensorpipe")
DEFAULT_FIGURES_DIR = Path("/Volumes/VAL/pd/summary/benchmarks/rereference/figures")

FONT = pub.FONT
DPI = pub.DPI
TRACE_COLORS = pub.NPG_PALETTE[:4]

ORIG_CHANNELS: tuple[str, ...] = ("1_C", "2_C", "3_C", "12_C")
BIP_CHANNELS: tuple[str, ...] = ("1_2", "2_3", "2_4", "10_12")

PANEL_WIDTH_MM = 68.0
COL_GAP_MM = 15.0
ROW_GAP_MM = 4.5
EMG_SHADE_COLOR = "#F39B7F30"


def _load_slice_uv(
    derivatives_root: Path,
    subject: str,
    record: str,
    stage: str,
    channels: Sequence[str] | None,
    t_start: float,
    t_end: float,
) -> tuple[np.ndarray, np.ndarray, float, list[str]]:
    """Load demeaned microvolt waveforms over ``[t_start, t_end]``."""
    fif_path = derivatives_root / subject / record / "preproc" / stage / "raw.fif"
    raw = mne.io.read_raw_fif(str(fif_path), preload=True, verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    if channels is not None:
        raw.pick(list(channels))
        raw.reorder_channels(list(channels))
    mask = (raw.times >= t_start) & (raw.times <= t_end)
    times = raw.times[mask].copy()
    data_uv = raw.get_data()[:, mask] * 1e6
    data_uv = data_uv - np.mean(data_uv, axis=1, keepdims=True)
    ch_names = list(raw.ch_names)
    raw.close()
    return times, data_uv, sfreq, ch_names


def _draw_stacked_traces(
    ax: plt.Axes,
    times: np.ndarray,
    data_uv: np.ndarray,
    ch_names: Sequence[str],
    *,
    spacing_uv: float,
    t_lim: tuple[float, float],
    x_ticks: Sequence[float],
    show_xticklabels: bool,
    show_yticklabels: bool,
    y_pad_top: float = 0.62,
    y_pad_bottom: float = 0.72,
    highlight_span: tuple[float, float] | None = None,
) -> None:
    """Plot 4 vertically stacked traces with channel y-ticks and optional highlight span."""
    n_ch = len(ch_names)
    offsets = -np.arange(n_ch, dtype=float) * spacing_uv

    if highlight_span is not None:
        h0, h1 = highlight_span
        ax.axvspan(h0, h1, facecolor=EMG_SHADE_COLOR, edgecolor="none", zorder=0)
        for edge in (h0, h1):
            ax.axvline(
                edge,
                color="#404040",
                linestyle=":",
                linewidth=0.60,
                alpha=0.60,
                zorder=1,
            )

    for idx in range(n_ch):
        ax.plot(
            times,
            data_uv[idx] + offsets[idx],
            color=TRACE_COLORS[idx % len(TRACE_COLORS)],
            linewidth=0.55,
            zorder=3,
        )

    ax.set_xlim(*t_lim)
    ax.set_ylim(offsets[-1] - y_pad_bottom * spacing_uv, offsets[0] + y_pad_top * spacing_uv)
    ax.set_xticks(list(x_ticks))
    ax.set_xticklabels([f"{int(v)}" for v in x_ticks] if show_xticklabels else [])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(offsets)
    ax.set_yticklabels(list(ch_names) if show_yticklabels else [])
    ax.yaxis.set_minor_locator(NullLocator())
    pub.style_1d_axis(ax)


def _add_scale_bar_outside_right(
    fig: plt.Figure,
    ax: plt.Axes,
    *,
    height_uv: float,
    label: str,
    pad_mm: float = 1.6,
) -> None:
    """Draw a data-unit vertical scale bar just outside the right spine of ``ax``."""
    fig_w_mm = float(fig.get_figwidth()) * 25.4
    pos = ax.get_position()
    y0_data, y1_data = ax.get_ylim()
    bar_frac_h = height_uv / max(y1_data - y0_data, 1e-9)
    # Place vertically centered in the lower half of the axis for balanced sightline.
    y_center = pos.y0 + 0.50 * pos.height
    bar_y0 = y_center - 0.5 * bar_frac_h * pos.height
    bar_y1 = y_center + 0.5 * bar_frac_h * pos.height
    bar_x = pos.x1 + pad_mm / fig_w_mm

    bar_ax = fig.add_axes([bar_x, bar_y0, 4.2 / fig_w_mm, bar_y1 - bar_y0])
    bar_ax.set_xlim(0.0, 1.0)
    bar_ax.set_ylim(0.0, 1.0)
    bar_ax.axis("off")
    bar_ax.patch.set_alpha(0.0)
    bar_ax.plot([0.12, 0.12], [0.0, 1.0], color="#000000", linewidth=0.90, solid_capstyle="butt")
    bar_ax.text(
        0.34,
        0.5,
        label,
        ha="left",
        va="center",
        rotation=90,
        fontsize=6.0,
        color="#000000",
        fontfamily=FONT,
    )


def render_fig0a_case_ecg_examples(
    derivatives_root: Path, out_path: Path
) -> Path:
    """Render Supp. Fig. S23A: 2x2 within-vendor SceneRay ECG cancellation vs residual."""
    t_lim = (20.0, 30.0)
    x_ticks = (20, 22, 24, 26, 28, 30)
    specs = (
        (
            "ECG cancelled",
            ("sub-Sceneray1", "r4_case_orig", "filter", ORIG_CHANNELS),
            ("sub-Sceneray1", "r4_case_bip", "finish", BIP_CHANNELS),
        ),
        (
            "ECG residual",
            ("sub-Sceneray2", "r3_case_orig", "filter", ORIG_CHANNELS),
            ("sub-Sceneray2", "r3_case_bip", "filter", BIP_CHANNELS),
        ),
    )

    with plt.rc_context(pub.rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=2,
            boxsize_mm=(PANEL_WIDTH_MM, 26.0),
            panel_gap_mm=(COL_GAP_MM, ROW_GAP_MM),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)

        col_titles = ("Case Orig", "Case→Bip")
        col_spacings = (410.0, 118.0)

        for r_i, (row_label, orig_spec, bip_spec) in enumerate(specs):
            for c_i, (rec_spec, spacing_uv) in enumerate(
                zip((orig_spec, bip_spec), col_spacings, strict=True)
            ):
                sub, rec, stage, chs = rec_spec
                times, data_uv, _, ch_names = _load_slice_uv(
                    derivatives_root, sub, rec, stage, chs, t_lim[0], t_lim[1]
                )
                ax = axes[r_i, c_i]
                _draw_stacked_traces(
                    ax,
                    times,
                    data_uv,
                    ch_names,
                    spacing_uv=spacing_uv,
                    t_lim=t_lim,
                    x_ticks=x_ticks,
                    show_xticklabels=(r_i == 1),
                    show_yticklabels=True,
                    y_pad_top=0.65,
                    y_pad_bottom=0.96 if (r_i == 1 and c_i == 0) else 0.70,
                )
                if r_i == 0:
                    pub.add_opaque_top_strip(fig, ax, col_titles[c_i])
            pub.add_opaque_right_strip(fig, axes[r_i, 1], row_label)

        # Data-unit scale bars: Col 0 in the 15 mm gutter; Col 1 cleanly right of the right strip.
        _add_scale_bar_outside_right(fig, axes[0, 0], height_uv=200.0, label="200 µV", pad_mm=1.4)
        _add_scale_bar_outside_right(fig, axes[0, 1], height_uv=50.0, label="50 µV", pad_mm=8.0)

        pub.place_global_axis_labels_edge_gap(fig, axes, x_label="Time (s)", y_label=None)
        return pub.save_pdf(fig, out_path)


def render_fig0b_case_emg_waveforms(
    derivatives_root: Path, out_path: Path
) -> Path:
    """Render Supp. Fig. S23B: 2x2 within-vendor SceneRay EMG burst waveforms."""
    col_specs = (
        ("Isolated EMG burst", "sub-Sceneray1", "r4_case", (7.0, 15.0), (9.0, 13.0), (7, 9, 11, 13, 15)),
        ("Multi-burst EMG", "sub-Sceneray3", "r4_case", (29.0, 40.0), (31.0, 38.0), (29, 31, 33, 35, 37, 39)),
    )
    row_specs = (
        ("Case Orig", "_orig", "filter", ORIG_CHANNELS, 260.0, 100.0, "100 µV", 0.85, 0.68),
        ("Case→Bip", "_bip", "finish", BIP_CHANNELS, 82.0, 50.0, "50 µV", 0.72, 0.78),
    )

    with plt.rc_context(pub.rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=2,
            boxsize_mm=(PANEL_WIDTH_MM, 24.0),
            panel_gap_mm=(COL_GAP_MM, ROW_GAP_MM),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)

        for r_i, (row_label, suffix, stage, chs, spacing_uv, bar_uv, bar_lbl, y_top, y_bot) in enumerate(row_specs):
            for c_i, (col_title, sub, rec_base, t_lim, span, x_ticks) in enumerate(col_specs):
                times, data_uv, _, ch_names = _load_slice_uv(
                    derivatives_root, sub, f"{rec_base}{suffix}", stage, chs, t_lim[0], t_lim[1]
                )
                ax = axes[r_i, c_i]
                _draw_stacked_traces(
                    ax,
                    times,
                    data_uv,
                    ch_names,
                    spacing_uv=spacing_uv,
                    t_lim=t_lim,
                    x_ticks=x_ticks,
                    show_xticklabels=(r_i == 1),
                    show_yticklabels=(c_i == 0),
                    y_pad_top=y_top,
                    y_pad_bottom=y_bot,
                    highlight_span=span,
                )
                if r_i == 0:
                    pub.add_opaque_top_strip(fig, ax, col_title)
            # Both columns share identical per-row amplitude scaling; place scale bar in 15 mm gutter.
            _add_scale_bar_outside_right(fig, axes[r_i, 0], height_uv=bar_uv, label=bar_lbl, pad_mm=2.2)
            pub.add_opaque_right_strip(fig, axes[r_i, 1], row_label)

        pub.place_global_axis_labels_edge_gap(fig, axes, x_label="Time (s)", y_label=None)
        return pub.save_pdf(fig, out_path)


def _compute_mean_spectrogram_db(
    derivatives_root: Path,
    subject: str,
    record: str,
    stage: str,
    t_lim: tuple[float, float],
    *,
    pad_s: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute channel-mean spectrogram (dB re 1 uV^2/Hz) clipped cleanly to ``t_lim``."""
    t0, t1 = t_lim
    times, data_uv, sfreq, _ = _load_slice_uv(
        derivatives_root, subject, record, stage, None, max(0.0, t0 - pad_s), t1 + pad_s
    )
    t_origin = float(times[0])
    nfft = max(int(round(sfreq)), 256)
    s_list = []
    freqs = None
    t_sp = None
    for idx in range(data_uv.shape[0]):
        f_hz, t_rel, sxx = spectrogram(
            data_uv[idx],
            fs=sfreq,
            window="hann",
            nperseg=256,
            noverlap=240,
            nfft=nfft,
            scaling="density",
        )
        freqs = f_hz
        t_sp = t_rel + t_origin
        s_list.append(sxx)
    assert freqs is not None and t_sp is not None
    s_mean = np.mean(s_list, axis=0)
    s_db = 10.0 * np.log10(np.maximum(s_mean, 1e-12))
    f_mask = (freqs >= 0.5) & (freqs <= 200.5)
    t_mask = (t_sp >= t0 - 0.15) & (t_sp <= t1 + 0.15)
    return t_sp[t_mask], freqs[f_mask], s_db[np.ix_(f_mask, t_mask)]


def render_fig0c_case_emg_spectrograms(
    derivatives_root: Path, out_path: Path
) -> Path:
    """Render Supp. Fig. S23C: 2x2 1-200 Hz channel-mean spectrograms beneath S16B."""
    col_specs = (
        ("sub-Sceneray1", "r4_case", (7.0, 15.0), (9.0, 13.0), (7, 9, 11, 13, 15)),
        ("sub-Sceneray3", "r4_case", (29.0, 40.0), (31.0, 38.0), (29, 31, 33, 35, 37, 39)),
    )
    row_specs = (
        ("Case Orig", "_orig", "filter"),
        ("Case→Bip", "_bip", "finish"),
    )

    grids: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    all_vals = []
    for r_i, (_, suffix, stage) in enumerate(row_specs):
        for c_i, (sub, rec_base, t_lim, _, _) in enumerate(col_specs):
            t_sp, freqs, s_db = _compute_mean_spectrogram_db(
                derivatives_root, sub, f"{rec_base}{suffix}", stage, t_lim
            )
            grids[(r_i, c_i)] = (t_sp, freqs, s_db)
            all_vals.append(s_db.ravel())

    concat = np.concatenate(all_vals)
    vmin = float(np.floor(np.percentile(concat, 2.0)))
    vmax = float(np.ceil(np.percentile(concat, 98.5)))

    with plt.rc_context(pub.rc_style()):
        fig, axes, _ = vp._init_box_figure(
            nrows=2,
            ncols=2,
            boxsize_mm=(PANEL_WIDTH_MM, 20.0),
            panel_gap_mm=(COL_GAP_MM, ROW_GAP_MM),
            single_x_label=False,
            single_y_label=False,
            axis_label_fontsize=7.0,
            font_family=FONT,
            dpi=DPI,
            include_global_label_margins=False,
        )
        fig.patch.set_alpha(0.0)

        mesh_ref = None
        for r_i, (row_label, _, _) in enumerate(row_specs):
            for c_i, (_, _, t_lim, span, x_ticks) in enumerate(col_specs):
                t_sp, freqs, s_db = grids[(r_i, c_i)]
                ax = axes[r_i, c_i]
                mesh = ax.pcolormesh(
                    t_sp,
                    freqs,
                    s_db,
                    cmap="viridis",
                    vmin=vmin,
                    vmax=vmax,
                    shading="gouraud",
                )
                mesh.set_rasterized(True)
                mesh_ref = mesh
                for edge in span:
                    ax.axvline(
                        edge,
                        color="#FFFFFF",
                        linestyle=":",
                        linewidth=0.60,
                        alpha=0.60,
                        zorder=4,
                    )
                ax.set_xlim(*t_lim)
                ax.set_ylim(1.0, 200.0)
                ax.set_xticks(list(x_ticks))
                ax.set_xticklabels([f"{int(v)}" for v in x_ticks] if r_i == 1 else [])
                ax.xaxis.set_minor_locator(NullLocator())
                ax.set_yticks([1, 50, 100, 150, 200])
                ax.set_yticklabels(["1", "50", "100", "150", "200"] if c_i == 0 else [])
                ax.yaxis.set_minor_locator(NullLocator())
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_linewidth(0.60)
                    sp.set_color("#000000")
                ax.tick_params(
                    direction="out",
                    width=0.60,
                    length=2.5,
                    pad=1.0,
                    labelsize=6.0,
                    colors="#000000",
                )
                ax.grid(False)
            pub.add_opaque_right_strip(fig, axes[r_i, 1], row_label)

        # Shared colorbar right of the right facet strip (pad = 2.0 mm, width = 3.0 mm).
        assert mesh_ref is not None
        fig_w_mm = float(fig.get_figwidth()) * 25.4
        strip_right_x1 = axes[0, 1].get_position().x1 + (2.0 + 4.5) / fig_w_mm
        cbar_x0 = strip_right_x1 + 2.0 / fig_w_mm
        cbar_w = 3.0 / fig_w_mm
        cbar_y0 = axes[1, 1].get_position().y0
        cbar_y1 = axes[0, 1].get_position().y1
        cax = fig.add_axes([cbar_x0, cbar_y0, cbar_w, cbar_y1 - cbar_y0])
        cbar = fig.colorbar(mesh_ref, cax=cax)
        cbar.solids.set_rasterized(True)
        for sp in cbar.ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.60)
            sp.set_color("#000000")
        cbar.ax.tick_params(
            direction="out",
            width=0.60,
            length=2.5,
            pad=1.0,
            labelsize=6.0,
            colors="#000000",
        )
        pub.place_colorbar_label_edge_gap(fig, cbar, "PSD (dB re 1 µV²/Hz)")
        pub.place_global_axis_labels_edge_gap(
            fig, axes, x_label="Time (s)", y_label="Frequency (Hz)"
        )
        return pub.save_pdf(fig, out_path)


def render_all(
    derivatives_root: Path = DEFAULT_DERIVATIVES_ROOT,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
) -> list[Path]:
    """Render all three standalone PDFs for Supp. Fig. S23."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    return [
        render_fig0a_case_ecg_examples(
            derivatives_root, figures_dir / "fig0a_case_ecg_examples.pdf"
        ),
        render_fig0b_case_emg_waveforms(
            derivatives_root, figures_dir / "fig0b_case_emg_waveforms.pdf"
        ),
        render_fig0c_case_emg_spectrograms(
            derivatives_root, figures_dir / "fig0c_case_emg_spectrograms.pdf"
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render within-vendor SceneRay IPG-case ECG/EMG panels for Supp. Fig. S23."
    )
    parser.add_argument(
        "--derivatives-root",
        type=Path,
        default=DEFAULT_DERIVATIVES_ROOT,
        help="Root directory containing sub-Sceneray*/r*_case_*/preproc/ derivatives.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Destination directory for exported transparent vector PDFs.",
    )
    args = parser.parse_args()
    paths = render_all(args.derivatives_root, args.figures_dir)
    for path in paths:
        print(f"Rendered {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
