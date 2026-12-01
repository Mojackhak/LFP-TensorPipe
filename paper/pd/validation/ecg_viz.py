"""Render the four B3 vector figures from archived scores; one page per figure."""

import argparse
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from pypdf import PdfReader, PdfWriter
import yaml

from paper.pd.viz import visualpaper as vp

DEFAULT = Path(__file__).resolve().parents[1] / "configs/viz/ecg_validation.yaml"
METHOD = {
    "none": "Input",
    "template": "Template",
    "svd": "SVD",
    "perceive": "Perceive",
    "clean": "Clean LFP",
}
CONFIGS = ["Default", "Wide QRS", "Wide PQRST"]
FIGURES = ("ecg_tradeoff", "ecg_traces_psd", "ecg_f1_pqrst", "ecg_contract_matrix")
UNITS = {
    "atten_db": "QRS attenuation (dB)",
    "lowbeta_mae_db": "13–20 Hz PSD error (dB)",
    "highbeta_mae_db": "20–35 Hz PSD error (dB)",
    "f1": "R-peak F1",
    "false_corrections_per_min": "Corrections / channel / min",
    "lowfreq_mae_db": "4–12 Hz PSD error (dB)",
    "p_uv": "P residual (µV RMS)",
    "t_uv": "T residual (µV RMS)",
}


def _geometry(style):
    return dict(
        boxsize=tuple(style["boxsize_mm"]),
        font_family=style["font"],
        axis_label_fontsize=7,
        tick_label_fontsize=6,
        label_fontsize=7,
        panel_gap=(8, 11),
        strip_top_height_mm=0,
        strip_right_width_mm=0,
        single_x_label=False,
        single_y_label=False,
        legend_loc="none",
        dpi=160,
        show_top_right_axes=False,
    )


def _decorate(fig, axes, title, colors, methods, note=""):
    top = axes[0].get_position().y1
    bottom = min(ax.get_position().y0 for ax in axes)
    left = axes[0].get_position().x0
    height = fig.get_size_inches()[1] * 72
    fig.text(
        left,
        top + 20 / height,
        title,
        ha="left",
        va="bottom",
        fontsize=10,
        weight="bold",
    )
    handles = [Line2D([], [], color=colors[m], lw=1.4, label=m) for m in methods]
    if handles:
        fig.legend(
            handles=handles,
            ncol=len(handles),
            loc="upper left",
            bbox_to_anchor=(left, bottom - 29 / height),
            borderaxespad=0,
            frameon=False,
            handlelength=1.4,
            columnspacing=1.2,
            fontsize=7,
        )
    if note:
        fig.text(
            left,
            bottom - (44 if handles else 26) / height,
            note,
            ha="left",
            va="top",
            fontsize=6.6,
            color="#444444",
        )


def _configuration(label):
    if label.endswith("_wide_pqrst"):
        return "Wide PQRST"
    if label.endswith("_wide_qrs"):
        return "Wide QRS"
    return "Default"


def _scalar(df, metrics, cols, levels, style, title, *, note=""):
    data = df.melt(
        id_vars=["panel", "amplitude_uv", "family", "replicate"],
        value_vars=metrics,
        var_name="metric",
        value_name="reading",
    )
    data = data.dropna(subset=["reading"]).copy()
    data["x"] = data.amplitude_uv.astype(str)
    xlevels = list(map(str, levels))
    palette = style["colors"]
    methods = [m for m in palette if m in set(data.family)]
    fig = vp.plot_triple_interaction_scalar(
        data,
        value_col="reading",
        x_var="x",
        panel_var="panel",
        facet_var="metric",
        x_levels=xlevels,
        panel_levels=cols,
        facet_levels=metrics,
        show_box=False,
        jitter_size=0,
        show_raw_mean_line=False,
        show_emm_ci=False,
        show_emm_line=False,
        show_brackets=False,
        sharex=False,
        sharey=False,
        grid=False,
        **_geometry(style),
    )
    axes = np.asarray(fig.axes[: len(metrics) * len(cols)]).reshape(
        len(metrics), len(cols)
    )
    for i, metric in enumerate(metrics):
        bounds = []
        for j, panel in enumerate(cols):
            ax = axes[i, j]
            ax.set(
                xlabel="R–S amplitude (µV)" if i == len(metrics) - 1 else "",
                ylabel=UNITS[metric] if j == 0 else "",
                title=panel if i == 0 else "",
            )
            ax.title.set_fontsize(8)
            cell = data[(data.panel == panel) & (data.metric == metric)]
            for index, m in enumerate(methods):
                g = cell[cell.family == m].groupby("x").reading
                pos = []
                med = []
                low = []
                high = []
                for k, x in enumerate(xlevels):
                    if x not in g.groups:
                        continue
                    q = g.get_group(x).quantile([0.25, 0.5, 0.75]).to_numpy()
                    pos.append(k + (index - (len(methods) - 1) / 2) * 0.095)
                    low.append(q[0])
                    med.append(q[1])
                    high.append(q[2])
                if pos:
                    ax.errorbar(
                        pos,
                        med,
                        yerr=[np.subtract(med, low), np.subtract(high, med)],
                        color=palette[m],
                        lw=0.9,
                        elinewidth=1.1,
                        marker="o",
                        ms=2.8,
                        capsize=2,
                    )
                    bounds.extend(low + high)
            ax.set_xticks(range(len(xlevels)), xlevels)
            ax.set_xlim(-0.45, len(xlevels) - 0.55)
            ax.tick_params(labelsize=6, length=2)
            ax.grid(axis="y", color="#DCE0E2", lw=0.5)
            ax.set_axisbelow(True)
        if bounds:
            bottom, top = min(0.0, min(bounds)), max(bounds)
            pad = max((top - bottom) * 0.075, 0.02)
            lim = (-0.035, 1.04) if metric == "f1" else (bottom - pad, top + pad)
            for ax in axes[i]:
                ax.set_ylim(*lim)
    _decorate(fig, axes.ravel(), title, palette, methods, note)
    return fig


def _series(traces, style, *, residual=False):
    cols = (
        CONFIGS if residual else ["E1 default", "E3 default", "Wide QRS", "Wide PQRST"]
    )
    views = ["residual"] if residual else ["wave", "psd"]
    pieces = []
    for panel in cols:
        stage = "E1" if panel == "E1 default" else "E3"
        config = panel if panel in CONFIGS else "Default"
        subset = traces[(traces.scenario == stage) & traces.view.isin(views)].copy()
        select = subset.method.isin(["clean", "none", "perceive"]) | subset.method.map(
            _configuration
        ).eq(config)
        subset = subset.loc[select].copy()
        subset["panel"] = panel
        subset["family"] = [METHOD[m.split("_")[0]] for m in subset.method]
        pieces.append(subset)
    data = pd.concat(pieces, ignore_index=True)
    colors = style["colors"]
    fig = vp.plot_triple_interaction_series(
        data,
        value_col="value",
        x_var="family",
        panel_var="panel",
        facet_var="view",
        x_levels=list(colors),
        panel_levels=cols,
        facet_levels=views,
        line_palette=colors,
        line_width=0.85,
        show_ribbon=False,
        n_grid=None,
        sharex=False,
        sharey="row",
        grid=False,
        **_geometry(style),
    )
    axes = np.asarray(fig.axes[: len(cols) * len(views)]).reshape(len(views), len(cols))
    for i, view in enumerate(views):
        for j, panel in enumerate(cols):
            ax = axes[i, j]
            for line in ax.lines:
                name = line.get_label()
                if name == "Clean LFP":
                    line.set_linestyle((0, (2, 2)))
                    line.set_zorder(5)
                if name == "Input":
                    line.set_linestyle((0, (5, 2)))
                    line.set_zorder(2)
            ax.set_title(panel if i == 0 else "", fontsize=8)
            if view == "psd":
                ax.set_xlabel("Frequency (Hz)")
                ax.set_xlim(1, 45)
                ax.set_ylabel("PSD (dB re 1 µV²/Hz)" if j == 0 else "")
            else:
                ax.set_xlabel("Time from R (ms)", fontsize=7)
                ax.set_ylabel(
                    ("Residual (µV)" if residual else "LFP (µV)") if j == 0 else ""
                )
                ax.axvline(0, color="#666666", lw=0.6, ls=":")
                if panel != "E1 default":
                    ax.axvspan(-210, -110, color="#9D83BD", alpha=0.15, zorder=0)
                    ax.axvspan(180, 360, color="#DBC377", alpha=0.25, zorder=0)
            ax.tick_params(labelsize=6, length=2)
    title = (
        "R-aligned mean recovery error"
        if residual
        else "Matched waveforms and spectra at 250 µV"
    )
    _decorate(
        fig,
        axes.ravel(),
        title,
        colors,
        list(colors),
        "Shading: P window (violet) and T window (gold).",
    )
    return fig


def _negative_control(negative, style):
    metrics = ["false_corrections_per_min", "lowbeta_mae_db", "highbeta_mae_db"]
    methods = ["Template", "SVD", "Perceive"]
    data = negative.melt(
        id_vars=["family"], value_vars=metrics, var_name="metric", value_name="reading"
    )
    data["row"] = "Control"
    colors = style["colors"]
    fig = vp.plot_triple_interaction_scalar(
        data,
        value_col="reading",
        x_var="family",
        panel_var="metric",
        facet_var="row",
        x_levels=methods,
        panel_levels=metrics,
        facet_levels=["Control"],
        jitter_palette=colors,
        fill_palette=colors,
        jitter_alpha=0.35,
        jitter_size=3,
        show_raw_mean_line=False,
        show_emm_line=False,
        show_emm_ci=False,
        show_brackets=False,
        median_linewidth=0.9,
        box_edge_width=0.65,
        whisker_linewidth=0.65,
        cap_linewidth=0.65,
        sharex=False,
        sharey=False,
        grid=False,
        **_geometry(style),
    )
    axes = fig.axes[:3]
    for ax, metric, title in zip(
        axes, metrics, ["False corrections", "Low beta", "High beta"]
    ):
        ax.set_title(title, fontsize=8)
        ax.set(xlabel="Method", ylabel=UNITS[metric])
        ax.xaxis.label.set_size(7)
        ax.yaxis.label.set_size(7)
        ax.set_xticks(range(3), ["Tpl", "SVD", "Perc"])
        if metric != "false_corrections_per_min":
            ax.axhline(
                negative.attrs["beta_limit_db"], color="#735155", lw=0.8, ls="--"
            )
            ax.set_ylim(
                -0.035,
                max(0.55, data.loc[data.metric == metric, "reading"].max() * 1.07),
            )
    _decorate(
        fig,
        axes,
        "Negative control on clean LFP",
        colors,
        methods,
        "Dashed lines: beta PSD error limit. Boxes: replicate medians and IQR.",
    )
    return fig


def _combine(figures, destination):
    """Stack vector panels without rescaling their physical plot dimensions."""
    buffers = []
    pages = []
    for fig in figures:
        buf = BytesIO()
        fig.savefig(
            buf,
            format="pdf",
            bbox_inches="tight",
            pad_inches=0.06,
            metadata={"CreationDate": None, "ModDate": None},
        )
        plt.close(fig)
        buf.seek(0)
        buffers.append(buf)
        pages.append(PdfReader(buf).pages[0])
    width = max(float(p.mediabox.width) for p in pages)
    height = sum(float(p.mediabox.height) for p in pages) + 8 * (len(pages) - 1)
    writer = PdfWriter()
    canvas = writer.add_blank_page(width=width, height=height)
    y = height
    for page in pages:
        y -= float(page.mediabox.height)
        canvas.merge_translated_page(page, 0, y)
        y -= 8
    with destination.open("xb") as out:
        writer.write(out)


def render(root, dest, cfg):
    seeds = pd.read_csv(root / "ecg_seed_medians.csv")
    seeds["family"] = [METHOD[m.split("_")[0]] for m in seeds.method]
    seeds["config"] = seeds.method.map(_configuration)
    cols = ["E1 negative R", "E1 positive R", "E2 drift"]
    seeds["panel"] = np.select(
        [
            (seeds.scenario == "E1") & (seeds.polarity == -1),
            (seeds.scenario == "E1") & (seeds.polarity == 1),
            seeds.scenario == "E2",
        ],
        cols,
        default="E3 full",
    )
    data = seeds[(seeds.amplitude_uv > 0) & seeds.scenario.isin(["E1", "E2"])]
    dest.mkdir(parents=True, exist_ok=True)
    targets = [dest / (n + ".pdf") for n in FIGURES]
    for path in targets:
        if path.exists():
            raise FileExistsError(path)
    trade = _scalar(
        data,
        ["atten_db", "lowbeta_mae_db", "highbeta_mae_db"],
        cols,
        [80, 250, 500],
        cfg,
        "ECG attenuation and beta-band fidelity",
        note="Points and bars: median and IQR across 20 paired replicates.",
    )
    _combine([trade], targets[0])
    traces = pd.read_pickle(root / "ecg_representative_traces.pkl")
    _combine([_series(traces, cfg), _series(traces, cfg, residual=True)], targets[1])
    detect = seeds[
        (seeds.amplitude_uv > 0)
        & (seeds.config == "Default")
        & seeds.scenario.isin(["E1", "E2", "E3"])
        & (seeds.method != "none")
    ]
    negative = seeds[(seeds.amplitude_uv == 0) & (seeds.method != "none")].copy()
    negative.attrs["beta_limit_db"] = float(
        pd.read_csv(root / "ecg_e1_negative_control.csv").limit_db.iloc[0]
    )
    full = seeds[seeds.scenario == "E3"].copy()
    full["panel"] = full.config
    figures = [
        _scalar(
            detect,
            ["f1"],
            cols + ["E3 full"],
            [80, 250, 500],
            cfg,
            "R-peak detection at nonzero amplitudes",
        ),
        _negative_control(negative, cfg),
        _scalar(
            full,
            ["lowfreq_mae_db", "p_uv", "t_uv"],
            CONFIGS,
            [250, 500],
            cfg,
            "Full PQRST recovery",
            note="Points and bars: median and IQR across paired replicates.",
        ),
    ]
    _combine(figures, targets[2])
    matrix = pd.read_csv(root / "ecg_e4_matrix.csv")
    matrix["family"] = matrix.method.map(METHOD)
    matrix["mask"] = matrix.scope.map({"global": "Global", "ch01": "Channel 1"})
    matrix["label"] = matrix.n_pass.astype(str) + "/" + matrix.n_pairs.astype(str)
    matrix.loc[matrix.zero_correction_pairs > 0, "label"] += "*"
    matrix["check_name"] = matrix["check"].map(
        {
            "preservation": "Inside BAD",
            "isolation": "Outside BAD",
            "cleaning": "Valid beats",
        }
    )
    geometry = _geometry(cfg)
    for key in ("show_top_right_axes", "legend_loc", "strip_top_height_mm"):
        geometry.pop(key)
    figure = vp.plot_faceted_matrix_grid(
        matrix,
        x_var="mask",
        y_var="family",
        value_col="pass_gate",
        annot_col="label",
        panel_var="check_name",
        panel_levels=["Inside BAD", "Outside BAD", "Valid beats"],
        y_levels=["Template", "SVD", "Perceive"],
        x_levels=["Global", "Channel 1"],
        cmap=ListedColormap(["#E6B599", "#CBE4D7"]),
        vmin=0,
        vmax=1,
        annot_fontsize=8,
        strip_top_height_mm=4.5,
        x_label="Annotation scope",
        y_label="Method",
        **geometry,
    )
    axes = figure.axes[:3]
    for ax in axes:
        ax.set_xlabel("")
        ax.set_ylabel("")
    zero = int(matrix.zero_correction_pairs.sum())
    _decorate(
        figure,
        axes,
        "BAD masking: passing replicate pairs",
        cfg["colors"],
        [],
        f"* {zero} replicate pairs had a channel with zero corrections."
        if zero
        else "",
    )
    _combine([figure], targets[3])
    return targets


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--output-root", type=Path)
    p.add_argument("--figure-dir", type=Path)
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    root = a.output_root or Path(cfg["output_root"])
    for path in render(root, a.figure_dir or root / "figures", cfg):
        print(path)


if __name__ == "__main__":
    main()
