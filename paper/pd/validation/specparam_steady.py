"""Render the SpecParam steady spectra and frequency-resolved MAE figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np
import pandas as pd

from ..viz import visualpaper as vp
from .spectral_paths import SPECPARAM_ARCHIVE
from .specparam_benchmark import COMPARISONS, CONDITIONS, SMOOTHING
from .specparam_score import GROUP_COLUMNS, SMOOTHING_ARCHIVE, SOURCES
from .spectral_stats import NPG_COLORS
from .spectral_viz import DPI, FREQUENCY_TICKS, TOP_STRIP_STYLE, _save_pdf, _setting_label


STATE_LABELS = {"A": "Before", "B": "After"}
GROUP_KEYS = [*GROUP_COLUMNS, "comparison", "frequency_hz"]
SMOOTHING_COLORS = (*NPG_COLORS, "#3C5488")
SMOOTHING_STYLES = dict(zip(SMOOTHING, ("-", "--", "-.", "-"), strict=True))


def _draw_curves(frame, output, frequencies, y_limits, *, frequency_mae, smoothing_only):
    """Draw one figure per aperiodic model and TFR estimator using the Raw Power layout."""
    paths = []
    with plt.rc_context({"pdf.fonttype": 42}):
        for (experiment, mode, method), group in frame.groupby(["experiment", "mode", "method"], sort=False):
            ablation = experiment == "smoothing"
            if smoothing_only and not ablation:
                continue
            facets = [
                _setting_label(estimator, duration, product)
                for estimator, duration, product in CONDITIONS if estimator == method
            ]
            if ablation:
                settings = set(group["setting"])
                facets = [setting for setting in facets if setting in settings]
            if frequency_mae:
                lines = COMPARISONS[:1] if mode == "fixed_floor" else COMPARISONS
                panels = [method]
                y_label = "Steady-state periodic MAE (dB)"
            else:
                lines = SOURCES[:2] if mode == "fixed_floor" else SOURCES
                panels = list(STATE_LABELS.values())
                y_label = "Periodic power (dB above aperiodic)"
            palette = NPG_COLORS
            if ablation:
                lines = SMOOTHING if frequency_mae else (SOURCES[0], *SMOOTHING)
                palette = dict(zip(SMOOTHING, SMOOTHING_COLORS, strict=True))
                palette[SOURCES[0]] = "#404040"
                if not frequency_mae:
                    y_label = f"Periodic power (dB)\n{method.title()} · {mode}"
            arguments = dict(
                value_col="value", x_var="line", panel_var="panel",
                x_levels=list(lines), panel_levels=panels,
                x_label="Frequency (Hz)", y_label=y_label, x_log=True,
                x_limits=tuple(frequencies[[0, -1]]), y_limits=y_limits,
                font_family="Arial Unicode MS", line_palette=palette,
                line_width=1.0, line_alpha=1.0, show_ribbon=frequency_mae,
                ribbon="sem", ribbon_alpha=0.18 if ablation else 0.30, grid=False, dpi=DPI,
                show_top_right_axes=False, axis_label_fontsize=7, tick_label_fontsize=6,
                legend_loc="none",
                boxsize=(30.0, 25.0), panel_gap=(3.0, 3.0), x_label_offset_mm=5.0,
                y_label_offset_mm=7.0, transparent=True,
                n_grid=len(frequencies) if frequency_mae else None, **TOP_STRIP_STYLE,
            )
            fig = vp.plot_triple_interaction_series(
                group, facet_var="facet", facet_levels=facets,
                label_right_bg_color="#E3DCCF", strip_right_width_mm=4.5, **arguments,
            )
            axes = fig.axes[:len(facets) * len(panels)]
            if ablation and not frequency_mae:
                next(text for text in fig.texts if text.get_text() == y_label).set_multialignment("center")
            for ax in axes:
                ax.tick_params(width=0.60)
                for spine in ax.spines.values():
                    spine.set_linewidth(0.60)
                for line in ax.get_lines():
                    label = line.get_label()
                    if label in ("FieldTrip", COMPARISONS[1]):
                        line.set_linestyle("--")
                    elif label == "Analytic truth":
                        line.set_linestyle(":")
                    elif ablation:
                        line.set_linestyle(SMOOTHING_STYLES[label])
            for ax in axes[-len(panels):]:
                ax.set_xticks(FREQUENCY_TICKS, labels=[str(tick) for tick in FREQUENCY_TICKS])
                ax.xaxis.set_minor_locator(NullLocator())
            axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            handles, labels = axes[0].get_legend_handles_labels()
            labels = [
                "Cross-tool difference" if label == COMPARISONS[2] else label.replace(" - ", " − ")
                for label in labels
            ]
            legend_options = dict(
                fontsize=6, framealpha=0.90, handlelength=1.2, handletextpad=0.35,
                labelspacing=0.20, borderpad=0.25,
            )
            if ablation:
                right = max(axis.get_position().x1 for axis in fig.axes)
                midpoint = (axes[0].get_position().y1 + axes[-1].get_position().y0) / 2
                legend_gap = 2. / (25.4 * fig.get_figwidth())
                legend = axes[-1].legend(handles, labels, loc="center left",
                                         bbox_to_anchor=(right + legend_gap, midpoint),
                                         bbox_transform=fig.transFigure, **legend_options)
            else:
                legend = axes[0].legend(handles, labels, loc="upper right" if frequency_mae else "lower left",
                                        **legend_options)
            legend.get_frame().set_edgecolor("#CCCCCC")
            legend.get_frame().set_linewidth(0.60)
            stem = f"spectral_periodic_{'smoothing' if ablation else mode}"
            if frequency_mae:
                path = output / f"{stem}_{method}_frequency_mae.pdf"
                _save_pdf(fig, path, top_label=f"{method.title()} · {mode}")
            else:
                path = output / f"{stem}_psd_{method}_steady.pdf"
                _save_pdf(fig, path)
            paths.append(path)
    return paths


def render_frequency(archive: Path, output: Path, *, smoothing_only=False) -> list[Path]:
    table = pd.read_csv(archive)
    states = table.pivot(index=[*GROUP_KEYS, "seed"], columns="state", values="mae_db")
    paired = states[list(STATE_LABELS)].mean(axis=1, skipna=False).rename("mae_db").reset_index()
    frequencies = np.sort(paired["frequency_hz"].unique())
    summary = paired.groupby(GROUP_KEYS, dropna=False)["mae_db"].agg(["mean", "sem"])
    upper = float(np.ceil(1.65 * (summary["mean"] + summary["sem"].fillna(0)).max()))
    rows = []
    for (experiment, mode, method, duration, product, smoothing, comparison, _), part in paired.groupby(
        [*GROUP_KEYS[:-1], "seed"], sort=False, dropna=False,
    ):
        setting = _setting_label(method, duration, product)
        rows.append({
            "experiment": experiment, "mode": mode, "method": method, "panel": method,
            "line": smoothing if experiment == "smoothing" else comparison,
            "setting": setting, "facet": setting,
            "value": part.set_index("frequency_hz")["mae_db"],
        })
    output.mkdir(parents=True, exist_ok=True)
    return _draw_curves(pd.DataFrame(rows), output, frequencies, (0, upper),
                        frequency_mae=True, smoothing_only=smoothing_only)


def render_spectra(archive: Path, output: Path, *, smoothing_only=False) -> list[Path]:
    with np.load(archive) as saved:
        frequencies = saved["frequencies_hz"]
        modes = saved["modes"]
        baseline = saved["steady_spectra_db"]
    with np.load(archive.with_name(SMOOTHING_ARCHIVE)) as saved:
        cases, ablation = saved["cases"], saved["steady_spectra_db"]
    rows = []

    def add_rows(experiment, mode, condition, sources, spectra):
        method, duration, product = condition
        setting = _setting_label(method, duration, product)
        for source, values in zip(sources, spectra[:len(sources)], strict=True):
            for panel, curve in zip(STATE_LABELS.values(), values, strict=True):
                rows.append({
                    "experiment": experiment, "mode": mode, "method": method, "panel": panel,
                    "line": source, "setting": setting, "facet": setting,
                    "value": pd.Series(curve, index=frequencies),
                })

    for mi, mode in enumerate(modes):
        sources = SOURCES[:2] if mode == "fixed_floor" else SOURCES
        for condition, spectra in zip(CONDITIONS, baseline[mi], strict=True):
            add_rows("baseline", mode, condition, sources, spectra)
    for ci, grouped in zip(cases, ablation, strict=True):
        add_rows("smoothing", "fixed", CONDITIONS[ci], (SOURCES[0], *SMOOTHING), grouped)
    frame = pd.DataFrame(rows)
    values = np.stack(frame["value"].to_list())
    # Reserve room below the curves for the legend inside the first Before panel.
    limits = (5 * np.floor(np.nanmin(values) / 5) - 10, 5 * np.ceil(np.nanmax(values) / 5))
    output.mkdir(parents=True, exist_ok=True)
    return _draw_curves(frame, output, frequencies, limits, frequency_mae=False,
                        smoothing_only=smoothing_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("mae", "spectra"))
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--output", type=Path, default=SPECPARAM_ARCHIVE / "figures",
        help="PDF directory (default: %(default)s)",
    )
    args = parser.parse_args()
    renderer = render_frequency if args.stage == "mae" else render_spectra
    for path in renderer(args.archive, args.output):
        print(path)


if __name__ == "__main__":
    main()
