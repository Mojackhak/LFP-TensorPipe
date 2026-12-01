"""Replay a paired ECG heatmap example and render its time-domain and PSD figures."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
import mne
import numpy as np
import pandas as pd

from lfptensorpipe.ground_truth.ecg import (
    EcgGroundTruthCase,
    generate_b3_base_lfp,
    generate_ecg_case,
    generate_heartbeat_train,
    unit_ecg_train,
)
from lfptensorpipe.preproc.ecg_remover import raw_call_ecgremover

from .ecg_heatmap_stats import AXES, CHANNEL_FILE, CHANNELS, DURATION, SEED, SFREQ, configurations
from .ecg_score import match_events, spectral_scores, spectrum, waveform_scores


REPLICATE, CHANNEL, AMPLITUDE = 40, "ch01", 80
TEMPLATE = ("template", "2.5", "PQRST -250/+400")
SVD = ("svd", "2.5", "2")
PERCEIVE = ("perceive", "20", "0.95")
LOOSE_PERCEIVE = ("perceive", "20", "0.85")
STRICT_SVD = ("svd", "5.75", "2")
MATCH_MS, TARGET_S = 20.0, 30.0
TIME_WINDOW = (-250, 400)
PSD_MAX_HZ = 60
PSD_BAND_EDGES = (1, 4, 8, 13, 20, 35, PSD_MAX_HZ)
PSD_BAND_COLORS = ("#E5E5E540", "#CCCCCC40", "#B3B3B340", "#9A9A9A40", "#81818140", "#68686840")
PLOT_WIDTH, PLOT_HEIGHT = 30.0, 25.0
ROW_GAP = 3.0
TIME_LEFT, PSD_LEFT = 10.0, 52.0
PLOT_BOTTOM = 10.0
STRIP_SIZE, STRIP_GAP = 4.5, 2.0
TRACES = {
    "input": ("LFP + ECG", "#F2000E", "-"),
    "selected": ("Cleaned", "#0E6AAF", "-"),
    "comparison": ("Comparison", "#E87000", "-"),
    "truth": ("Clean LFP", "#0CA228", "--"),
}
GUIDE = {"color": "#404040", "linewidth": 0.60, "linestyle": ":", "alpha": 0.60}


@dataclass(frozen=True)
class CleanerRun:
    detected: np.ndarray
    corrected: np.ndarray


@dataclass(frozen=True)
class PlotRow:
    label: str
    setting: tuple[str, str, str]
    center: float
    contrast: tuple[str, str, str] | None = None

    def traces(self):
        yield "input", "input"
        yield "selected", self.setting
        if self.contrast is not None:
            yield "comparison", self.contrast
        yield "truth", "truth"


def replay(benchmark):
    archived = pd.read_csv(benchmark / CHANNEL_FILE)
    archived = archived.loc[
        archived.replicate.eq(REPLICATE) & archived.channel.eq(CHANNEL)
        & archived.scenario.eq("E1") & archived.amplitude_uv.eq(AMPLITUDE)
    ].set_index(["method", "x_index", "y_index"])

    n_samples = SFREQ * DURATION
    clean = generate_b3_base_lfp(SEED, REPLICATE, CHANNELS, SFREQ, n_samples) * (8 / 20)
    truth = generate_heartbeat_train(SEED, REPLICATE, SFREQ, DURATION)
    unit = unit_ecg_train(truth, SFREQ, n_samples)
    input_data, injection, truth, bad = generate_ecg_case(
        EcgGroundTruthCase("E1", AMPLITUDE, -1), clean, unit, truth, SFREQ
    )
    channel_index = CHANNELS.index(CHANNEL)
    truth_signal = clean[channel_index]
    signals = {"input": input_data[channel_index], "truth": truth_signal}
    spectra = {name: spectrum(trace, SFREQ, 1.0, fmax=PSD_MAX_HZ) for name, trace in signals.items()}
    raw = mne.io.RawArray(input_data, mne.create_info(CHANNELS, SFREQ, "dbs"), verbose=False)
    grid = {(method, x, y): args for method, x, y, args in configurations()}
    runs = {}

    for setting in (TEMPLATE, SVD, PERCEIVE, LOOSE_PERCEIVE, STRICT_SVD):
        method, x, y = setting
        cell = (method, AXES[method][0].index(x), AXES[method][1].index(y))
        events = {}
        cleaned, _ = raw_call_ecgremover(
            raw, method, [CHANNEL], verbose=False, _events_out=events, **grid[cell]
        )
        signal = cleaned.get_data(picks=[CHANNEL])[0]
        detected = np.asarray(events[CHANNEL]["detected"], dtype=int)
        corrected = np.asarray(events[CHANNEL]["corrected"], dtype=int)
        hits = np.count_nonzero(match_events(truth, detected, SFREQ, MATCH_MS) >= 0)
        counts = (hits, detected.size - hits, truth.size - hits, detected.size, corrected.size)
        row = archived.loc[cell]
        np.testing.assert_array_equal(
            counts, row[["tp", "fp", "fn", "detected", "corrected"]].to_numpy(int), err_msg=str(setting)
        )

        signals[setting] = signal
        spectra[setting] = spectrum(signal, SFREQ, 1.0, fmax=PSD_MAX_HZ)
        recovery, _ = waveform_scores(
            signal, truth_signal, injection, truth, np.ones(truth.size, dtype=bool),
            bad[channel_index], SFREQ, False,
        )
        beta = spectral_scores([spectra[setting]], [spectra["truth"]], [slice(0, n_samples)])
        np.testing.assert_allclose(
            [recovery["atten_db"], beta["lowbeta_mae_db"], beta["highbeta_mae_db"]],
            row[["qrs_atten_db", "lowbeta_mae_db", "highbeta_mae_db"]].to_numpy(float),
            atol=1e-10, rtol=1e-10, err_msg=str(setting),
        )
        runs[setting] = CleanerRun(detected, corrected)
        print(f"{method} {x} / {y}: TP {counts[0]}, FP {counts[1]}, FN {counts[2]}, corrections {counts[4]}")

    frequency = spectra["truth"][0]
    power_db = {name: 10 * np.log10(psd * 1e12) for name, (_, psd) in spectra.items()}
    return truth, np.arange(n_samples) / SFREQ, signals, runs, frequency, power_db


def plot_rows(truth, runs):
    center = truth[np.argmin(np.abs(truth - TARGET_S))]
    loose = runs[LOOSE_PERCEIVE].corrected
    extra = loose[match_events(truth, loose, SFREQ, MATCH_MS) < 0]
    separation = np.abs(extra[:, None] - runs[PERCEIVE].corrected)
    extra = extra[np.all(separation > MATCH_MS * SFREQ / 1000, axis=1)] / SFREQ

    selected = match_events(truth, runs[SVD].corrected, SFREQ, MATCH_MS)
    strict = match_events(truth, runs[STRICT_SVD].detected, SFREQ, MATCH_MS)
    missed = truth[np.setdiff1d(selected[selected >= 0], strict[strict >= 0])]
    false_center = extra[np.argmin(np.abs(extra - TARGET_S))]
    missed_center = missed[np.argmin(np.abs(missed - TARGET_S))]
    print(f"Window centers (s): main {center:.9f}, false correction {false_center:.9f}, missed R {missed_center:.9f}")

    main = (
        PlotRow("Template", TEMPLATE, center),
        PlotRow("SVD", SVD, center),
        PlotRow("Perceive", PERCEIVE, center),
    )
    contrasts = (
        PlotRow("False correction", PERCEIVE, false_center, LOOSE_PERCEIVE),
        PlotRow("Missed R peak", SVD, missed_center, STRICT_SVD),
    )
    return main, contrasts


def time_window(times, center):
    relative_ms = (times - center) * 1000
    within = (relative_ms >= TIME_WINDOW[0]) & (relative_ms <= TIME_WINDOW[1])
    return relative_ms, within


def rounded_limits(arrays, step):
    low = min(a.min() for a in arrays)
    high = max(a.max() for a in arrays)
    padding = (high - low) * 0.025
    return step * np.floor((low - padding) / step), step * np.ceil((high + padding) / step)


def axes_mm(fig, left, bottom, width, height):
    page_width, page_height = fig.get_size_inches() * 25.4
    return fig.add_axes((left / page_width, bottom / page_height, width / page_width, height / page_height))


def text_mm(fig, x, y, text, **style):
    width, height = fig.get_size_inches() * 25.4
    fig.text(x / width, y / height, text, ha="center", va="center", **style)


def facet_strip(fig, left, bottom, width, height, label, color, rotation=0):
    ax = axes_mm(fig, left, bottom, width, height)
    ax.set_axis_off()
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor=color, edgecolor="none"))
    text_mm(
        fig, left + width / 2, bottom + height / 2, label,
        fontsize=7, fontfamily="Arial", fontweight="bold", rotation=rotation,
    )


def draw_row(wave, psd, row, replayed):
    truth, time, signals, _, frequency, power_db = replayed
    relative_ms, window = time_window(time, row.center)
    true_ms, visible = time_window(truth, row.center)
    for r_ms in true_ms[visible]:
        wave.axvline(r_ms, **GUIDE)
    for start, stop, color in zip(PSD_BAND_EDGES, PSD_BAND_EDGES[1:], PSD_BAND_COLORS):
        psd.axvspan(start, stop, facecolor=color, edgecolor="none", zorder=0)
    for hz in PSD_BAND_EDGES[1:]:
        psd.axvline(hz, **GUIDE)

    for role, name in row.traces():
        _, color, linestyle = TRACES[role]
        wave.plot(relative_ms[window], signals[name][window] * 1e6, color=color, ls=linestyle, lw=1)
        psd.plot(frequency, power_db[name], color=color, ls=linestyle, lw=1)


def render(rows, replayed, amplitude_limits, power_limits, output, *, comparison=False):
    top = PLOT_BOTTOM + len(rows) * PLOT_HEIGHT + (len(rows) - 1) * ROW_GAP
    right = PSD_LEFT + PLOT_WIDTH + STRIP_GAP
    width = right + STRIP_SIZE + STRIP_GAP
    height = top + STRIP_GAP + STRIP_SIZE + 3
    fig = Figure(figsize=(width / 25.4, height / 25.4), dpi=600)
    FigureCanvasAgg(fig)
    for left, label in ((TIME_LEFT, "Time domain"), (PSD_LEFT, "PSD")):
        facet_strip(fig, left, top + STRIP_GAP, PLOT_WIDTH, STRIP_SIZE, label, "#D7E3E0")

    for index, row in enumerate(rows):
        bottom = top - PLOT_HEIGHT - index * (PLOT_HEIGHT + ROW_GAP)
        wave, psd = (
            axes_mm(fig, left, bottom, PLOT_WIDTH, PLOT_HEIGHT)
            for left in (TIME_LEFT, PSD_LEFT)
        )
        if index == 0:
            legend_box = psd
        draw_row(wave, psd, row, replayed)
        wave.set_xlim(TIME_WINDOW)
        wave.set_xticks((-200, 0, 200, 400))
        psd.set_xscale("log")
        psd.set_xlim(1, PSD_MAX_HZ)
        freq_ticks = (1, 2, 5, 10, 20, 40, PSD_MAX_HZ)
        psd.set_xticks(freq_ticks, labels=[str(hz) for hz in freq_ticks])
        psd.xaxis.set_minor_locator(NullLocator())
        for ax, limits, step in ((wave, amplitude_limits, 20), (psd, power_limits, 10)):
            ax.set_ylim(limits)
            ax.set_yticks(np.arange(limits[0], limits[1] + step / 2, step))
            show_x = index == len(rows) - 1
            ax.tick_params(axis="x", bottom=show_x, labelbottom=show_x)
            ax.tick_params(axis="both", length=2, width=0.60, pad=1.4, labelsize=6)
        facet_strip(fig, right, bottom, STRIP_SIZE, PLOT_HEIGHT, row.label, "#E3DCCF", -90)

    grid_center = (top + PLOT_BOTTOM) / 2
    text_mm(fig, TIME_LEFT - 7, grid_center, "Amplitude (µV)", fontsize=7, rotation=90)
    text_mm(fig, PSD_LEFT - 7, grid_center, "PSD (dB)", fontsize=7, rotation=90)
    time_label = "Time from marked event (ms)" if comparison else "Time from true R (ms)"
    text_mm(fig, TIME_LEFT + PLOT_WIDTH / 2, PLOT_BOTTOM - 5.5, time_label, fontsize=7)
    text_mm(fig, PSD_LEFT + PLOT_WIDTH / 2, PLOT_BOTTOM - 5.5, "Frequency (Hz)", fontsize=7)

    roles = ("input", "selected", "comparison", "truth") if comparison else ("input", "selected", "truth")
    handles = [
        Line2D([], [], label=TRACES[role][0], color=TRACES[role][1], ls=TRACES[role][2], lw=1)
        for role in roles
    ]
    handles.append(Line2D([], [], label="True R peak", **GUIDE))
    legend = legend_box.legend(
        handles=handles, loc="lower left", fontsize=6, frameon=True,
        facecolor="white", edgecolor="#CCCCCC", framealpha=0.90,
        borderaxespad=0.35, borderpad=0.30, labelspacing=0.18, handlelength=1.4, handletextpad=0.50,
    )
    legend.get_frame().set_linewidth(0.60)
    with output.open("xb") as stream:
        fig.savefig(
            stream, format="pdf", dpi=600, transparent=True, bbox_inches="tight", pad_inches=0.9 / 25.4,
            metadata={
                "Title": "ECG peak detection examples" if comparison else "ECG waveform and PSD examples",
                "Subject": "Seed 42, replicate 40, ch01, stationary 80 µV negative R. Full 60 s DPSS PSD, 1–60 Hz, 1 Hz bandwidth.",
            },
        )
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    replayed = replay(args.benchmark)
    truth, time, signals, runs, _, power_db = replayed
    main_rows, contrasts = plot_rows(truth, runs)
    amplitudes = []
    for row in (*main_rows, *contrasts):
        _, window = time_window(time, row.center)
        amplitudes.extend(signals[name][window] * 1e6 for _, name in row.traces())
    bounds = rounded_limits(amplitudes, 20)
    power_low, power_high = rounded_limits(list(power_db.values()), 10)
    power_limits = (min(power_low, -30), power_high)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({
        "font.family": "Arial Unicode MS", "pdf.fonttype": 42, "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.60, "axes.grid": False,
    }):
        render(main_rows, replayed, bounds, power_limits, args.output_dir / "ecg_waveforms_psd.pdf")
        render(contrasts, replayed, bounds, power_limits, args.output_dir / "ecg_detection_examples.pdf", comparison=True)


if __name__ == "__main__":
    main()
