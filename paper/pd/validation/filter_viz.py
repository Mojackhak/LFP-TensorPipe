"""Render the five ground-truth Filter figures as vector PDF files."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import t
import yaml

from paper.pd.viz import visualpaper as vp
from .sync_config import guard_planned_outputs
from .filter_io import write_manifest

BLUE = "#27618c"
ORANGE = "#bd5b26"
GREEN = "#29775d"
BLACK = "#24292d"
PALE = "#dae6ec"
MODEL_LABELS = {
    "sinusoidal_regression": "Sine regression",
    "mne_spectrum_fit": "MNE spectrum fit",
    "cleanline": "CleanLine",
    "removepli": "removePLI",
}
GROUPS = [
    (
        "Reference methods",
        ["none", "fir_1", "fir_2", "ft_bs", "ft_dft_zero", "ft_dft_neighbour", "mat_cleanline"],
        ["Input", "FIR 1 Hz", "FIR 2 Hz", "FT BS", "FT DFT zero", "FT DFT neigh.", "MAT cleanLine"],
    ),
    (
        "Regression / MNE",
        [
            "sinusoidal_regression_off",
            "sinusoidal_regression_on",
            "mne_spectrum_fit_off",
            "mne_spectrum_fit_on",
        ],
        ["Sine OFF", "Sine ON", "MNE OFF", "MNE ON"],
    ),
    (
        "CleanLine / removePLI",
        ["cleanline_off", "cleanline_on", "removepli_off", "removepli_on"],
        ["CL OFF", "CL ON", "PLI OFF", "PLI ON"],
    ),
]
SCENARIOS = {
    "stationary_10": "Stationary, +10 dB",
    "stationary_20": "Stationary, +20 dB",
    "stationary_30": "Stationary, +30 dB",
    "linear_drift": "Linear frequency drift",
    "random_walk": "Random frequency drift",
    "am": "Amplitude modulation",
    "intermittent": "Intermittent interference",
    "zero_line": "No injected interference",
    "peak_lower_no_line": "Lower physiological peaks, no lines",
    "peak_lower_with_line": "Lower physiological peaks, +20 dB lines",
    "peak_upper_no_line": "Upper physiological peaks, no lines",
    "peak_upper_with_line": "Upper physiological peaks, +20 dB lines",
}


def layout(nrows, ncols, box, gap=(12.0, 13.0)):
    fig, axes, _ = vp._init_box_figure(
        nrows=nrows,
        ncols=ncols,
        boxsize_mm=box,
        panel_gap_mm=gap,
        single_x_label=False,
        single_y_label=False,
        axis_label_fontsize=7,
        font_family="Arial",
        dpi=120,
        include_global_label_margins=True,
    )
    for ax in axes.flat:
        ax.tick_params(labelsize=6, length=2, width=0.55, pad=2)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_linewidth(0.55)
        ax.xaxis.get_offset_text().set_fontsize(5)
        ax.yaxis.get_offset_text().set_fontsize(5)
        ax.xaxis.label.set_size(7)
        ax.yaxis.label.set_size(7)
    return fig, axes


def finish(pdf, fig, axes, title, legend=()):
    left = min(a.get_position().x0 for a in axes.flat)
    top = max(a.get_position().y1 for a in axes.flat)
    headroom = 0.14 * max(ax.get_title().count("\n") for ax in axes[0]) if legend else 0
    fig.text(
        left,
        top + (0.37 + headroom) / fig.get_figheight(),
        title,
        ha="left",
        va="bottom",
        fontsize=10,
        weight="bold",
        color=BLACK,
    )
    if legend:
        handles = [
            Line2D([], [], color=color, linestyle=ls, lw=1.2, label=name)
            for name, color, ls in legend
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, top + (0.13 + headroom) / fig.get_figheight()),
            ncol=min(5, len(legend)),
            frameon=False,
            fontsize=6,
            handlelength=1.6,
            columnspacing=1.1,
        )
    pdf.savefig(fig, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def title(ax, label):
    ax.set_title(label, fontsize=7, pad=3)


def notch_tradeoff(root, pdf, box):
    rep = pd.read_csv(root / "filter_f2_line_noise_replicates.csv")
    pairs = pd.read_csv(root / "filter_f2_paired_seeds.csv")
    tests = pd.read_csv(root / "filter_f2_paired_contrasts.csv")
    metrics = [
        ("subtraction_rmse_uv", "RMSE (µV)"),
        ("attenuation_db", "Attenuation (dB)"),
        ("over_subtraction_db", "Over-subtraction (dB)"),
        ("low_beta_error_db", "Low beta error (dB)"),
        ("high_beta_error_db", "High beta error (dB)"),
    ]
    cols = [k for k, _ in metrics]
    seed = rep.groupby(["duration", "scenario", "method", "replicate"], as_index=False)[cols].mean()
    for scenario, scenario_name in SCENARIOS.items():
        ds = sorted(pairs.loc[pairs.scenario == scenario, "duration"].unique())
        fig, axes = layout(len(ds), 4, box)
        for row, dur in enumerate(ds):
            for col, (model, name) in enumerate(MODEL_LABELS.items()):
                ax = axes[row, col]
                d = pairs[
                    (pairs.scenario == scenario) & (pairs.duration == dur) & (pairs.model == model)
                ]
                stat = tests[
                    (tests.scenario == scenario) & (tests.duration == dur) & (tests.model == model)
                ].iloc[0]
                ax.axhline(0, color="#5f6770", lw=0.6)
                ax.axhspan(stat.ci_low_uv, stat.ci_high_uv, color=PALE)
                ax.axhline(stat.mean_diff_uv, color=BLUE, lw=1)
                ax.scatter(
                    d.replicate + 1, d.difference_uv, s=7, color=BLACK, alpha=0.7, linewidths=0
                )
                ax.set_xlim(0, 21)
                ax.set_xticks([1, 10, 20])
                if row == len(ds) - 1:
                    ax.set_xlabel("Replicate")
                if col == 0:
                    ax.set_ylabel(f"{dur} s   ON − OFF (µV)")
                annotation = f"Holm p = {stat.p_holm:.2g}" if stat.primary else "Descriptive"
                title(ax, name + "\n" + annotation)
        finish(
            pdf,
            fig,
            axes,
            "ON − OFF subtraction RMSE  ·  " + scenario_name + "  ·  mean and 95% CI",
        )
        for dur in ds:
            sub = seed[(seed.duration == dur) & (seed.scenario == scenario)]
            fig, axes = layout(len(metrics), 3, box, gap=(13.0, 7.0))
            for ri, (column, label) in enumerate(metrics):
                low, high = np.inf, -np.inf
                for ci, (group, names, ticks) in enumerate(GROUPS):
                    ax = axes[ri, ci]
                    if ri == 0:
                        title(ax, group)
                    for j, name in enumerate(names):
                        v = sub.loc[sub.method == name, column].dropna().to_numpy()
                        if not len(v):
                            continue
                        avg = v.mean()
                        half = t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
                        ax.errorbar(
                            j,
                            avg,
                            yerr=half,
                            color=GREEN if name.endswith("_on") else BLUE,
                            marker="o",
                            ms=3,
                            capsize=2,
                            elinewidth=0.65,
                            lw=0,
                        )
                        low, high = min(low, avg - half), max(high, avg + half)
                    if ci == 0:
                        ax.set_ylabel(label)
                    ax.axhline(0, color="#9ea6a9", lw=0.45, zorder=0)
                    ax.set_xlim(-0.55, len(names) - 0.45)
                    ax.set_xticks(
                        range(len(names)),
                        ticks if ri == len(metrics) - 1 else [""] * len(names),
                        rotation=60,
                        ha="right",
                        fontsize=6,
                    )
                if not np.isfinite(low):
                    for ax in axes[ri]:
                        ax.text(
                            0.5,
                            0.5,
                            "Not applicable",
                            ha="center",
                            va="center",
                            fontsize=7,
                            transform=ax.transAxes,
                        )
                        ax.set_yticks([])
                else:
                    low, high = min(0, low), max(0, high)
                    margin = max((high - low) * 0.10, 1e-6)
                    for ax in axes[ri]:
                        ax.set_ylim(low - margin, high + margin)
            finish(
                pdf, fig, axes, f"{scenario_name}  ·  {dur} s  ·  method means and 95% intervals"
            )


def subtraction_waveforms(root, pdf, box):
    traces = pd.read_pickle(root / "filter_f2_traces.pkl")
    fig, axes = layout(2, 4, box)
    for j, (model, label) in enumerate(MODEL_LABELS.items()):
        off, on = traces[model + "_off"], traces[model + "_on"]
        ms = off["time_s"] * 1000
        for record, color, ls in ((off, ORANGE, "--"), (on, BLUE, "-")):
            axes[0, j].plot(ms, record["removed"] * 1e6, color=color, ls=ls, lw=0.85)
            axes[1, j].plot(
                ms, (record["removed"] - record["truth"]) * 1e6, color=color, ls=ls, lw=0.85
            )
        axes[0, j].plot(ms, off["truth"] * 1e6, color=BLACK, ls=":", lw=1)
        axes[1, j].axhline(0, color="#666666", lw=0.5)
        axes[1, j].set_xlabel("Time (ms)")
        title(axes[0, j], label)
    axes[0, 0].set_ylabel("Removed waveform (µV)")
    axes[1, 0].set_ylabel("Error vs injected (µV)")
    finish(
        pdf,
        fig,
        axes,
        "Removed interference  ·  stationary +20 dB  ·  60 s",
        [("Injected", BLACK, ":"), ("OFF", ORANGE, "--"), ("ON", BLUE, "-")],
    )


def bandpass_response(root, pdf, box):
    curves = pd.read_pickle(root / "filter_f1_response.pkl")
    ref = next(r for r in curves if r["kind"] == "theory")
    methods = ["TensorPipe", "FieldTrip FIR", "FieldTrip Butterworth"]
    fig, axes = layout(3, 3, box, gap=(13, 11))
    for j, name in enumerate(methods):
        imp = next(r for r in curves if r["kind"] == "impulse" and r["method"] == name)
        white = [r for r in curves if r["kind"] == "white" and r["method"] == name]
        w = white[0]["frequency"]
        h = np.mean([r["response"] for r in white], axis=0)
        for f, H, color, ls in (
            (ref["frequency"], ref["response"], BLACK, ":"),
            (w, h, ORANGE, "--"),
            (imp["frequency"], imp["response"], BLUE, "-"),
        ):
            gain = 20 * np.log10(np.maximum(abs(H), 1e-6))
            axes[0, j].plot(f, gain, color=color, ls=ls, lw=0.75)
            band = (f >= 1) & (f <= 200)
            axes[1, j].plot(f[band], gain[band], color=color, ls=ls, lw=0.7)
            axes[2, j].plot(f[band], np.angle(H[band], deg=True), color=color, ls=ls, lw=0.7)
        title(axes[0, j], name)
        axes[0, j].set_ylim(-85, 5)
        axes[0, j].set_xlim(0, 250)
        axes[2, j].set_xlabel("Frequency (Hz)")
    axes[0, 0].set_ylabel("Gain (dB)")
    axes[1, 0].set_ylabel("Passband gain (dB)")
    axes[2, 0].set_ylabel("Passband phase (°)")
    finish(
        pdf,
        fig,
        axes,
        "Band-pass response  ·  500 Hz",
        [
            ("MNE theory", BLACK, ":"),
            ("Centered impulse", BLUE, "-"),
            ("White noise", ORANGE, "--"),
        ],
    )


def boundary_leakage(root, pdf, box):
    traces = pd.read_pickle(root / "filter_f3_traces.pkl")
    table = pd.DataFrame(traces)
    colors = {"continuous": ORANGE, "isolated": BLUE, "isolated_marked": GREEN}
    for scope in ("global", "ch01"):
        for method in table[table.method != "FieldTrip FIR"].method.unique():
            selected = table[(table.scope == scope) & (table.method == method)]
            fig, axes = layout(1, 4, box)
            for j, kind in enumerate(("spike", "step", "gap")):
                ax = axes[0, j]
                subset = selected[(selected.contrast == "leakage") & (selected.artifact == kind)]
                for _, r in subset.iterrows():
                    ax.plot(
                        r.distance_s,
                        np.abs(r.signed_difference_uv).mean(axis=(0, 1)),
                        color=colors[r["mode"]],
                        ls=":" if r["mode"] == "isolated_marked" else "-",
                        lw=0.9,
                    )
                if method == "FIR":
                    r = table[
                        (table.scope == scope)
                        & (table.method == "FieldTrip FIR")
                        & (table.artifact == kind)
                    ].iloc[0]
                    ax.plot(
                        r.distance_s,
                        np.abs(r.signed_difference_uv).mean(axis=(0, 1)),
                        color=BLACK,
                        ls="--",
                        lw=0.8,
                    )
                title(ax, "Zero fill" if kind == "gap" else kind.capitalize())
                ax.set_xlabel("Distance (s)")
            axes[0, 0].set_ylabel("Abs. leakage (µV)")
            ax = axes[0, 3]
            r = selected[selected.contrast == "segmentation"].iloc[0]
            if np.isfinite(r.edge_radius_s):
                ax.axvspan(0, r.edge_radius_s, color=PALE)
            ax.plot(
                r.distance_s, np.abs(r.signed_difference_uv).mean(axis=(0, 1)), color=BLUE, lw=0.85
            )
            title(
                ax,
                "Clean segmentation"
                + ("\nEDGE_filter shaded" if np.isfinite(r.edge_radius_s) else ""),
            )
            ax.set_ylabel("Abs. change (µV)")
            ax.set_xlabel("Distance (s)")
            legend = [("Continuous", ORANGE, "-"), ("Isolated", BLUE, "-")]
            if method in ("FIR", "sinusoidal_regression_off", "mne_spectrum_fit_off"):
                legend.append(("Isolated + marks", GREEN, ":"))
            if method == "FIR":
                legend.append(("FieldTrip FIR", BLACK, "--"))
            finish(
                pdf, fig, axes, f"BAD boundary  ·  {method.replace('_',' ')}  ·  {scope}", legend
            )


def implementation_difference(root, pdf, box):
    labels = {
        "bp_notch_continuous": "Continuous FIR",
        "isolated_no_annotations": "Isolated FIR without annotations",
        "isolated_segments": "Isolated FIR interval",
        "bad_reference_values": "Values inside BAD",
        "mne_spectrum_fit": "MNE spectrum fit",
        "cleanline_oracle": "MATLAB CleanLine",
        "removepli_oracle": "MATLAB removePLI",
    }
    tr = pd.read_pickle(root / "filter_f4_traces.pkl")
    for offset in range(0, len(tr), 3):
        batch = tr[offset : offset + 3]
        fig, axes = layout(2, len(batch), box, gap=(15.0, 13.0))
        for j, r in enumerate(batch):
            ax, bx = axes[:, j]
            ms = r["time_s"] * 1000
            ax.plot(ms, r["actual"] * 1e6, color=BLUE, lw=0.9)
            ax.plot(ms, r["reference"] * 1e6, color=ORANGE, ls="--", lw=0.8)
            bx.axhline(0, color=BLACK, lw=0.55)
            tol = r["tolerance_v"]
            if tol:
                bx.axhspan(-tol, tol, color=PALE)
            bx.plot(ms, r["actual"] - r["reference"], color=BLUE, lw=0.85)
            limit = max(tol * 1.2, r["max_abs_delta_v"] * 1.2, 1e-16)
            bx.set_ylim(-limit, limit)
            if tol or r["max_abs_delta_v"]:
                step = max(tol, r["max_abs_delta_v"])
                bx.set_yticks([-step, 0, step], [f"−{step:.0e}", "0", f"{step:.0e}"])
            else:
                bx.set_yticks([0], ["0"])
            title(
                ax,
                labels[r["check"]]
                + "\n"
                + (
                    "Original frequency grid"
                    if r["variant"] == "upstream_bin_rounded"
                    else (r["variant"].replace("/", " · ") or "Matched input")
                )
                + f" · {r['channels']} ch",
            )
            title(bx, f"Full max |Δ| = {r['max_abs_delta_v']:.2g} V")
            bx.set_xlabel("Time (ms)")
        axes[0, 0].set_ylabel("Signal (µV)")
        axes[1, 0].set_ylabel("Difference (V)")
        finish(
            pdf,
            fig,
            axes,
            "Implementation agreement",
            [("TensorPipe", BLUE, "-"), ("Original", ORANGE, "--")],
        )


RENDERERS = {
    fn.__name__: fn
    for fn in (
        notch_tradeoff,
        subtraction_waveforms,
        bandpass_response,
        boundary_leakage,
        implementation_difference,
    )
}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", required=True, type=Path)
    cli.add_argument("--dry-run", action="store_true")
    cli.add_argument("--overwrite", action="store_true")
    args = cli.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    root = Path(cfg["benchmark_root"])
    ids = cfg["figures"]
    if cfg["format"] != "pdf" or not set(ids) <= RENDERERS.keys():
        raise ValueError("Expected supported Filter plot names and PDF format")
    if args.dry_run:
        print(", ".join(ids))
        return
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    planned = [folder / (name + ".pdf") for name in ids]
    guard_planned_outputs(planned, overwrite=args.overwrite)
    receipts = []
    for name, dest in zip(ids, planned):
        with TemporaryDirectory(dir=folder) as temp:
            candidate = Path(temp) / dest.name
            with PdfPages(candidate) as pdf:
                RENDERERS[name](root, pdf, tuple(cfg["boxsize_mm"]))
                pages = pdf.get_pagecount()
            candidate.replace(dest)
        receipts.append(dict(figure=name, file=str(dest.relative_to(root)), pages=pages))
        print(f"Rendered {name}: {pages} pages", flush=True)
    manifest = root / "manifest" / "figures.csv"
    rows = pd.DataFrame(receipts)
    if manifest.is_file():
        prior = pd.read_csv(manifest)
        rows = pd.concat([prior[~prior.figure.isin(ids)], rows], ignore_index=True)
    rows = (
        rows.set_index("figure")
        .reindex([name for name in RENDERERS if name in set(rows.figure)])
        .reset_index()
    )
    write_manifest(manifest, rows.to_csv(index=False), args.overwrite)


if __name__ == "__main__":
    main()
