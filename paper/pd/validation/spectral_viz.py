"""Render PD Raw Power truth, estimated power, differences, and steady-state PSD overlays."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullLocator

from ..viz import visualpaper as vp
from .spectral_paths import RAW_POWER_ARCHIVE, RAW_POWER_TFR_FILENAME


COMPARISONS = (
    "LFP-TensorPipe − truth",
    "FieldTrip − truth",
    "LFP-TensorPipe−FieldTrip",
)
DPI = 600
FREQUENCY_TICKS = (2, 5, 10, 20, 50, 95)
TOP_STRIP_STYLE = {
    "label_fontsize": 7,
    "label_top_bg_color": "#D7E3E0",
    "label_fontweight": "bold",
    "strip_top_height_mm": 4.5,
    "strip_pad_mm": 2.0,
}


def _save_pdf(fig, destination, *, top_label=None):
    try:
        if top_label is not None:
            vp._add_strips_mm(
                fig, np.array([[fig.axes[0]]]), col_labels=[top_label], **TOP_STRIP_STYLE
            )
        fig.savefig(destination, dpi=DPI, bbox_inches="tight")
    finally:
        plt.close(fig)


def _mark_transition(axis, time_s):
    axis.axvline(time_s, color="#444444", lw=0.45, ls=":", alpha=0.8)


def _write_heatmap_pdf(
    fig, destination, times, frequencies, color_ticks, *,
    top_label=None, time_ticks=(15, 30, 45), transition_center_s=None,
):
    for ax in fig.axes[:-1]:
        if ax.collections:
            if transition_center_s is not None:
                _mark_transition(ax, transition_center_s)
            ax.set_xticks(time_ticks)
            ax.set_yticks(FREQUENCY_TICKS, labels=[str(tick) for tick in FREQUENCY_TICKS])
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xlim(times[[0, -1]])
            ax.set_ylim(frequencies[[0, -1]])
    colorbar = fig.axes[-1]
    colorbar.set_yticks(color_ticks)
    colorbar.yaxis.label.set_fontsize(7)
    for ax in fig.axes:
        ax.tick_params(width=0.60, labelsize=6)
        for spine in ax.spines.values():
            spine.set_linewidth(0.60)
        for layer in ax.collections:
            layer.set_rasterized(True)
    _save_pdf(fig, destination, top_label=top_label)


def _legend_above(ax, *, ncol):
    """Place a shared legend above the figure with matching spectral styling."""
    legend = ax.figure.legend(
        *ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0),
        ncol=ncol, fontsize=6, framealpha=0.90, handlelength=1.3,
        handletextpad=0.35, borderpad=0.35,
    )
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("#CCCCCC")
    legend.get_frame().set_linewidth(0.60)


def _write_truth_psd(
    destination, frequencies, truth_db, truth_limits, truth_ticks,
    *, y_label="PSD (dB re 1 µV²/Hz)", legend_loc="lower left",
):
    labels = ("Before", "After")
    series = [
        pd.Series(truth_db[:, time_index], index=frequencies)
        for time_index in (0, -1)
    ]
    fig = vp.plot_double_interaction_series(
        pd.DataFrame({"State": labels, "Panel": "Truth", "Value": series}),
        value_col="Value",
        x_var="State",
        panel_var="Panel",
        x_levels=list(labels),
        x_label="Frequency (Hz)",
        y_label=y_label,
        x_limits=tuple(frequencies[[0, -1]]),
        y_limits=truth_limits,
        y_ticks=truth_ticks,
        x_log=True,
        font_family="Arial Unicode MS",
        line_palette=["#E64B35", "#4DBBD5"],
        line_width=1.0,
        line_alpha=1.0,
        show_ribbon=False,
        grid=False,
        dpi=DPI,
        show_top_right_axes=False,
        axis_label_fontsize=7,
        tick_label_fontsize=6,
        legend_loc="none",
        boxsize=(30.0, 25.0),
        x_label_offset_mm=5.0,
        y_label_offset_mm=7.0,
        transparent=True,
        n_grid=None,
    )
    ax = fig.axes[0]
    ax.set_xticks(FREQUENCY_TICKS, labels=[str(tick) for tick in FREQUENCY_TICKS])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(width=0.60)
    for spine in ax.spines.values():
        spine.set_linewidth(0.60)
    if legend_loc == "outside_top":
        _legend_above(ax, ncol=2)
    else:
        legend_frame = ax.legend(loc=legend_loc, fontsize=6, framealpha=0.90).get_frame()
        legend_frame.set_facecolor("white")
        legend_frame.set_edgecolor("#CCCCCC")
        legend_frame.set_linewidth(0.60)
    _save_pdf(fig, destination)


def _setting_label(method, duration, product):
    if method == "morlet":
        return f"FWHM = {duration:.1f} s"
    return f"T₀ = {duration:.1f} s, P = {product:g}"


def _render_steady_psds(output, frequencies, native_surfaces, conditions, windows):
    sources = ("Analytic truth", "LFP-TensorPipe", "FieldTrip")
    rows = []
    for (method, duration, product), (times, powers) in zip(
        conditions, native_surfaces, strict=True
    ):
        for (_, start, end), state in zip(windows, ("Before", "After"), strict=True):
            mask = (times >= start) & (times <= end)
            if not mask.any():
                raise ValueError(f"The Raw Power archive must contain samples in {state}.")
            for source, power in zip(sources, powers, strict=True):
                curve = 10 * np.log10(power[..., mask].mean(axis=-1) * 1e12)
                rows.append(
                    {
                        "Method": method,
                        "State": state,
                        "Setting": _setting_label(method, duration, product),
                        "Source": source,
                        "Value": pd.Series(curve, index=frequencies),
                    }
                )

    table = pd.DataFrame(rows)
    values = np.stack(table["Value"].tolist())
    lower_tick = 10 * np.floor(values.min() / 10) - 10
    upper_tick = 10 * np.ceil(values.max() / 10)
    y_ticks = np.arange(lower_tick, upper_tick + 1, 10)
    y_limits = (lower_tick, upper_tick)
    line_styles = {"FieldTrip": "--", "Analytic truth": ":"}
    paths = []
    with plt.rc_context({"pdf.fonttype": 42}):
        for method in ("morlet", "multitaper"):
            frame = table.loc[table["Method"] == method]
            facets = frame["Setting"].drop_duplicates().tolist()
            fig = vp.plot_triple_interaction_series(
                frame,
                value_col="Value",
                x_var="Source",
                panel_var="State",
                facet_var="Setting",
                x_levels=list(sources),
                panel_levels=["Before", "After"],
                facet_levels=facets,
                x_label="Frequency (Hz)",
                y_label="PSD (dB relative to 1 µV²/Hz)",
                x_limits=tuple(frequencies[[0, -1]]),
                y_limits=y_limits,
                y_ticks=y_ticks,
                x_log=True,
                font_family="Arial Unicode MS",
                line_palette=["#E64B35", "#4DBBD5", "#00A087"],
                line_width=1.0,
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
                boxsize=(30, 25),
                panel_gap=(3, 3),
                x_label_offset_mm=5.0,
                y_label_offset_mm=7.0,
                transparent=True,
                n_grid=None,
                **TOP_STRIP_STYLE,
            )
            axes = fig.axes[:2 * len(facets)]
            for ax in axes:
                ax.set_yticks(y_ticks)
                ax.tick_params(width=0.60)
                for spine in ax.spines.values():
                    spine.set_linewidth(0.60)
                for line in ax.get_lines():
                    line.set_linestyle(line_styles.get(line.get_label(), "-"))
            for ax in axes[-2:]:
                ax.set_xticks(FREQUENCY_TICKS, labels=[str(tick) for tick in FREQUENCY_TICKS])
                ax.xaxis.set_minor_locator(NullLocator())
            legend = axes[0].legend(loc="lower left", fontsize=6, framealpha=0.90)
            legend.get_frame().set_facecolor("white")
            legend.get_frame().set_edgecolor("#CCCCCC")
            legend.get_frame().set_linewidth(0.60)
            destination = output / f"spectral_psd_{method}_steady.pdf"
            _save_pdf(fig, destination)
            paths.append(destination)
    return paths


def render(
    archive_path: Path,
    *,
    output: Path | None = None,
    steady_psd: bool = False,
    estimated_tfr: bool = False,
) -> list[Path]:
    if steady_psd and estimated_tfr:
        raise ValueError("Select one Raw Power plot family.")
    with np.load(archive_path) as data:
        times = data["times_s"]
        transition = data["transition_s"]
        frequencies = data["frequencies_hz"]
        truth = data["truth_psd"]
        lfp_tensorpipe = data["lfp_tensorpipe_psd"]
        fieldtrip = data["fieldtrip_psd"]
        methods = data["methods"]
        resolutions = data["resolutions_s"]
        products = data["bandwidth_products"]

    shape = (frequencies.size, times.size)
    if truth.shape != shape or any(
        estimate.shape != (methods.size, *shape)
        for estimate in (lfp_tensorpipe, fieldtrip)
    ):
        raise ValueError("Raw Power surfaces must share a frequency and time grid.")
    if not np.all(np.isfinite(truth) & (truth > 0)):
        raise ValueError("Raw Power truth must be finite and positive on the plotted grid.")

    native_surfaces = []
    for ltp, ft in zip(lfp_tensorpipe, fieldtrip, strict=True):
        sampled = ~np.isnan(ltp[0])
        if not sampled.any() or not all(np.isnan(power[:, ~sampled]).all() for power in (ltp, ft)):
            raise ValueError("Raw Power estimates must use the same sampled time grid within each setting.")
        powers = (truth[:, sampled], ltp[:, sampled], ft[:, sampled])
        if not all(np.all(np.isfinite(power) & (power > 0)) for power in powers[1:]):
            raise ValueError("Raw Power estimates must be finite and positive at sampled time points.")
        native_surfaces.append((times[sampled], powers))

    output = archive_path.parent if output is None else output
    output.mkdir(parents=True, exist_ok=True)
    if steady_psd:
        from .raw_power_benchmark import steady_windows_s

        conditions = list(zip(methods, resolutions, products, strict=True))
        windows = steady_windows_s(times[[0, -1]], transition)
        return _render_steady_psds(output, frequencies, native_surfaces, conditions, windows)

    if estimated_tfr:
        panel_labels = ("LFP-TensorPipe", "FieldTrip")
        plot_values = [
            10 * np.log10(np.stack((ltp, ft)) * 1e12)
            for _, (_, ltp, ft) in native_surfaces
        ]
        vmin = 10 * np.floor(min(setting.min() for setting in plot_values) / 10)
        vmax = 10 * np.ceil(max(setting.max() for setting in plot_values) / 10)
        color_ticks = np.arange(vmin, vmax + 1, 10)
        cmap = "viridis"
        suffix = "_power"
    else:
        panel_labels = COMPARISONS
        plot_values = [
            10 * np.log10(np.stack((ltp / reference, ft / reference, ltp / ft)))
            for _, (reference, ltp, ft) in native_surfaces
        ]
        vmax = float(np.ceil(max(np.abs(setting).max() for setting in plot_values)))
        vmin = -vmax
        color_ticks = np.linspace(vmin, vmax, 5)
        cmap = "RdBu_r"
        suffix = ""

    transition_center_s = float(transition.mean())
    time_ticks = np.array([0.5, 1.0, 1.5]) * transition_center_s
    layout = {
        "x_label": "Time (s)",
        "y_label": "Frequency (Hz)",
        "x_limits": tuple(times[[0, -1]]),
        "y_limits": tuple(frequencies[[0, -1]]),
        "y_log": True,
        "font_family": "Arial Unicode MS",
        "axis_label_fontsize": 7,
        "tick_label_fontsize": 6,
        "boxsize": (30.0, 25.0),
        "x_label_offset_mm": 5.0,
        "y_label_offset_mm": 7.0,
        "colorbar_width_mm": 3.0,
        "colorbar_pad_mm": 2.0,
        "cbar_label_offset_mm": 8.0,
        "dpi": DPI,
        "transparent": True,
        "vmode": "manual",
    }
    outputs = []
    with plt.rc_context({"pdf.fonttype": 42}):
        if not estimated_tfr:
            truth_db = 10 * np.log10(truth * 1e12)
            truth_limits = (
                float(10 * np.floor(truth_db.min() / 10)),
                float(10 * np.ceil(truth_db.max() / 10)),
            )
            truth_frame = pd.DataFrame(truth_db, index=frequencies, columns=times)
            fig = vp.plot_single_effect_df(
                pd.DataFrame({"Value": [truth_frame]}),
                cmap="viridis",
                vmin=truth_limits[0],
                vmax=truth_limits[1],
                colorbar_label="PSD (dB re 1 µV²/Hz)",
                **layout,
            )
            destination = output / "spectral_tfr_truth.pdf"
            truth_ticks = np.arange(truth_limits[0], truth_limits[1] + 1, 10)
            _write_heatmap_pdf(
                fig, destination, times, frequencies, truth_ticks,
                top_label="Analytic truth", time_ticks=time_ticks,
                transition_center_s=transition_center_s,
            )
            outputs.append(destination)

            destination = output / "spectral_psd_truth.pdf"
            _write_truth_psd(destination, frequencies, truth_db, truth_limits, truth_ticks)
            outputs.append(destination)

        for method in ("morlet", "multitaper"):
            rows, facets = [], []
            for index in np.flatnonzero(methods == method):
                facet = _setting_label(method, resolutions[index], products[index])
                facets.append(facet)
                native_times, _ = native_surfaces[index]
                for label, values in zip(panel_labels, plot_values[index], strict=True):
                    rows.append(
                        {
                            "Panel": label,
                            "Setting": facet,
                            "Value": pd.DataFrame(values, index=frequencies, columns=native_times),
                        }
                    )
            fig = vp.plot_triple_interaction_df(
                pd.DataFrame(rows),
                panel_var="Panel",
                facet_var="Setting",
                panel_levels=list(panel_labels),
                facet_levels=facets,
                value_col="Value",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                panel_gap=(3.0, 3.0),
                label_right_bg_color="#E3DCCF",
                strip_right_width_mm=4.5,
                colorbar_label=(
                    f"{method.title()} PSD (dB relative to 1 µV²/Hz)"
                    if estimated_tfr
                    else f"{method.title()} power difference (dB)"
                ),
                **TOP_STRIP_STYLE,
                **layout,
            )
            destination = output / f"spectral_tfr_{method}{suffix}.pdf"
            _write_heatmap_pdf(
                fig, destination, times, frequencies, color_ticks,
                time_ticks=time_ticks, transition_center_s=transition_center_s,
            )
            outputs.append(destination)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_archive = RAW_POWER_ARCHIVE / "data" / RAW_POWER_TFR_FILENAME
    parser.add_argument(
        "archive", nargs="?", type=Path, default=default_archive,
        help="Calibrated TFR archive (default: %(default)s)",
    )
    parser.add_argument(
        "--output", type=Path,
        help="PDF directory (default: Raw Power figures or beside a custom archive)",
    )
    plot_mode = parser.add_mutually_exclusive_group()
    plot_mode.add_argument(
        "--steady-psd", action="store_true", help="Render the Before/After PSD overlays."
    )
    plot_mode.add_argument(
        "--estimated-tfr", action="store_true", help="Render the two estimators' calibrated TFRs."
    )
    args = parser.parse_args()
    output = args.output
    if output is None and args.archive == default_archive:
        output = RAW_POWER_ARCHIVE / "figures"
    for path in render(
        args.archive,
        output=output,
        steady_psd=args.steady_psd,
        estimated_tfr=args.estimated_tfr,
    ):
        print(path)


if __name__ == "__main__":
    main()
