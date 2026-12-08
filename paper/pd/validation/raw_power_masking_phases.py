"""Score and plot Raw Power leakage across 20 phases of the same broadband BAD input."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib.colors import SymLogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, NullLocator

from lfptensorpipe.app.path_resolver import PathResolver, RecordContext
from lfptensorpipe.app.preproc import service as preproc
from lfptensorpipe.app.tensor.paths import tensor_metric_tensor_path
from lfptensorpipe.app.tensor.runners.raw_power import run_raw_power_metric
from lfptensorpipe.ground_truth.common import derive_rng
from lfptensorpipe.ground_truth.spectral import band_rms
from lfptensorpipe.io.pkl_io import load_pkl

from ..viz import visualpaper as vp
from .spectral_paths import RAW_POWER_ARCHIVE, RAW_POWER_TFR_FILENAME
from .spectral_viz import FREQUENCY_TICKS, TOP_STRIP_STYLE

RAW_POWER_MASKING_ARCHIVE = Path(
    "/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/raw_power"
)
SFREQ = 500.0
DURATION = 120.0
BAD_START, BAD_STOP = 60.0, 61.0
MIN_CYCLES = 3.0
MT_P = 4.0
TOLERANCE_DB = 1e-6
SEED_ROOT = 20261130
CLEAN_SEED = 1
SEEDS = np.arange(1, 21)
CONDITIONS = {
    "morlet_fwhm0p3s": ("morlet", 0.3),
    "morlet_fwhm5s": ("morlet", 5.0),
    "multitaper_t0_0p3s_p4": ("multitaper", 0.3),
    "multitaper_t0_5s_p4": ("multitaper", 5.0),
}
CONDITION_STRIP_LABELS = {
    "morlet_fwhm0p3s": "Total power (Morlet 0.3 s)",
    "morlet_fwhm5s": "Total power (Morlet 5 s)",
    "multitaper_t0_0p3s_p4": "Total power (MT 0.3 s, P=4)",
    "multitaper_t0_5s_p4": "Total power (MT 5 s, P=4)",
}


def broadband_disturbance(n_samples, phase_seed):
    frequencies = np.fft.rfftfreq(n_samples, 1 / SFREQ)
    band = (frequencies >= 2) & (frequencies <= 95)
    rng = derive_rng(SEED_ROOT, "raw_power_masking", phase_seed, "broadband_phase")
    phases = rng.uniform(0, 2 * np.pi, band.sum())
    spectrum = np.zeros(frequencies.size, dtype=complex)
    spectrum[band] = np.exp(1j * phases)
    disturbance = np.fft.irfft(spectrum, n=n_samples)
    return disturbance * (1e-3 / np.sqrt(np.mean(disturbance**2)))


def measure_power(signal, method, window_s):
    raw = mne.io.RawArray(
        signal[None, :], mne.create_info(["ch01"], SFREQ, "dbs"), verbose=False
    )
    raw.set_annotations(mne.Annotations([BAD_START], [BAD_STOP - BAD_START], ["BAD"]))
    measurements = []
    with TemporaryDirectory() as temp, mne.use_log_level("ERROR"):
        for mask in (False, True):
            context = RecordContext(
                Path(temp), "sub-synthetic", "mask-on" if mask else "mask-off"
            )
            source = preproc.rawdata_input_fif_path(context)
            source.parent.mkdir(parents=True)
            raw.save(source, fmt="double", verbose=False)
            for operation in (
                preproc.bootstrap_raw_step_from_rawdata,
                preproc.apply_finish_step,
            ):
                ok, message = operation(context)
                if not ok:
                    raise RuntimeError(message)
            ok, message = run_raw_power_metric(
                context,
                low_freq=2.0,
                high_freq=95.0,
                step_hz=1.0,
                method=method,
                time_resolution_s=window_s,
                hop_s=0.025,
                min_cycles=MIN_CYCLES,
                max_cycles=None,
                mt_time_bandwidth_product=MT_P,
                mt_min_cycles=MIN_CYCLES,
                mask_edge_effects=mask,
                selected_channels=["ch01"],
                bands=[],
                notches=[],
                n_jobs=1,
            )
            if not ok:
                raise RuntimeError(message)
            payload = load_pkl(
                tensor_metric_tensor_path(PathResolver(context), "raw_power")
            )
            axes = payload["meta"]["axes"]
            measurements.append(
                (
                    payload["tensor"][0, 0],
                    np.asarray(axes["freq"]),
                    np.asarray(axes["time"]),
                )
            )
    (off, frequencies, times), (on, on_frequencies, on_times) = measurements
    np.testing.assert_array_equal(on_frequencies, frequencies)
    np.testing.assert_array_equal(on_times, times)
    return off, on, frequencies, times


def expected_mask(freqs, times, method, window_s):
    # Compute the independent reference on the native sample grid.
    if method == "morlet":
        cycles = np.maximum(
            MIN_CYCLES, window_s * np.pi * freqs / np.sqrt(2 * np.log(2))
        )
        radii = 5 * cycles / (2 * np.pi * freqs)
    else:
        radii = np.maximum(window_s, MIN_CYCLES / freqs) / 2
    centers = np.rint(times * SFREQ).astype(int)
    bad = (centers >= np.rint((BAD_START - radii) * SFREQ)[:, None]) & (
        centers < np.rint((BAD_STOP + radii) * SFREQ)[:, None]
    )
    last_sample_time = DURATION - 1 / SFREQ
    record_edges = (centers < np.rint(radii * SFREQ)[:, None]) | (
        centers >= np.rint((last_sample_time - radii) * SFREQ)[:, None]
    )
    return bad | record_edges


def retained_centers(times, observed_missing):
    """Find the nearest observed finite output on each side of the BAD body."""
    indices = np.arange(times.size)
    valid = ~observed_missing
    left = np.where(valid & (times < BAD_START), indices, -1).max(axis=1)
    right = np.where(valid & (times >= BAD_STOP), indices, times.size).min(axis=1)
    if (left < 0).any() or (right == times.size).any():
        raise ValueError("Each frequency needs a retained output on both sides of BAD.")
    rows = np.arange(left.size)
    if not (observed_missing[rows, left + 1] & observed_missing[rows, right - 1]).all():
        raise ValueError("The selected centers must border actual missing outputs.")
    return left, right


def s1_reference_input():
    """Rebuild the fixed S1 reference and verify its archived calibration."""
    from .raw_power_benchmark import CALIBRATION_BAND_HZ, RAMP_S, RMS_TARGET_UV, _inputs

    raw, *_, voltage_gains = _inputs()
    channel = f"seed{CLEAN_SEED:02d}"
    clean = raw.get_data(picks=[channel])[0]
    gain = float(voltage_gains[CLEAN_SEED - 1])
    np.testing.assert_equal(raw.info["sfreq"], SFREQ)
    np.testing.assert_equal(clean.size, round(DURATION * SFREQ))
    with np.load(RAW_POWER_ARCHIVE / "data" / RAW_POWER_TFR_FILENAME) as archive:
        np.testing.assert_allclose(
            gain, archive["seed_voltage_gains"][CLEAN_SEED - 1], rtol=1e-12, atol=0
        )
    rms_uv = float(1e6 * band_rms(clean, SFREQ, CALIBRATION_BAND_HZ))
    np.testing.assert_allclose(rms_uv, RMS_TARGET_UV, rtol=1e-12, atol=0)
    return clean, {
        "clean_source": "Build Tensor Raw Power S1",
        "clean_channel": channel,
        "duration_s": DURATION,
        "sample_rate_hz": SFREQ,
        "clean_transition_s": list(RAMP_S),
        "clean_rms_uv": rms_uv,
        "clean_voltage_gain": gain,
    }


def compute(output, condition, clean, reference):
    method, window_s = CONDITIONS[condition]
    data = output / "data" / condition
    data.mkdir(parents=True, exist_ok=False)
    clean_off, clean_on, freqs, times = measure_power(clean, method, window_s)

    observed = np.isnan(clean_on)
    left, right = retained_centers(times, observed)
    expected = expected_mask(freqs, times, method, window_s)
    rows = np.arange(freqs.size)
    indices = np.arange(times.size)
    central = (indices > left[:, None]) & (indices < right[:, None])
    left_margin = central & (times < BAD_START)
    right_margin = central & (times >= BAD_STOP)
    start, stop = round(BAD_START * SFREQ), round(BAD_STOP * SFREQ)
    blocks, off_values, on_values, scores = [], [], [], []
    for seed in SEEDS:
        signal = clean.copy()
        signal[start:stop] += broadband_disturbance(stop - start, int(seed))
        dirty_off, dirty_on, dirty_freqs, dirty_times = measure_power(
            signal, method, window_s
        )
        np.testing.assert_array_equal(dirty_freqs, freqs)
        np.testing.assert_array_equal(dirty_times, times)

        # A single measured outline is meaningful only when every ON run shares it.
        actual = np.isnan(dirty_on)
        np.testing.assert_array_equal(actual, observed)
        off = np.abs(10 * np.log10(dirty_off / clean_off))
        on = np.abs(10 * np.log10(dirty_on / clean_on))
        np.testing.assert_array_equal(np.isfinite(off), np.ones_like(observed))
        np.testing.assert_array_equal(np.isfinite(on), ~actual)
        block = signal[start:stop] - clean[start:stop]
        bins = np.fft.rfft(block)[freqs.astype(int)]
        density_span = 20 * np.log10(np.abs(bins).max() / np.abs(bins).min())
        scores.append(
            {
                "phase_seed": int(seed),
                "injected_rms_mv": 1e3 * np.sqrt(np.mean(block**2)),
                "injected_abs_peak_mv": 1e3 * np.max(np.abs(block)),
                "input_psd_span_db": density_span,
                "off_left_margin_peak_l_db": off[left_margin].max(),
                "off_right_margin_peak_l_db": off[right_margin].max(),
                "on_retained_peak_l_db": np.nanmax(on),
                "on_retained_cells_above_tolerance": np.count_nonzero(
                    on > TOLERANCE_DB
                ),
                "mask_mismatches_vs_expected": np.count_nonzero(actual != expected),
            }
        )
        blocks.append(block)
        off_values.append(off)
        on_values.append(on)
        if seed % 5 == 0:
            print(
                f"{condition}: scored {seed} of {len(SEEDS)} phase seeds.", flush=True
            )

    off_values, on_values = np.stack(off_values), np.stack(on_values)
    boundary = pd.DataFrame({"frequency_hz": freqs})
    for side, keep, adjacent in (("left", left, left + 1), ("right", right, right - 1)):
        values = on_values[:, rows, keep]
        boundary[f"{side}_mask_edge_s"] = (times[keep] + times[adjacent]) / 2
        boundary[f"{side}_retained_center_s"] = times[keep]
        boundary[f"{side}_max_l_db"] = values.max(axis=0)
        boundary[f"{side}_phase_seed"] = SEEDS[values.argmax(axis=0)]
    boundary.to_csv(data / "boundary_by_frequency.csv", index=False)
    seed_table = pd.DataFrame(scores)
    seed_table.to_csv(data / "phase_scores.csv", index=False)
    np.savez_compressed(
        data / "phase_leakage.npz",
        frequency_hz=freqs,
        time_s=times,
        phase_seeds=SEEDS,
        injected_block_v=np.stack(blocks),
        observed_on_missing=observed,
        off_l_db=off_values,
        on_l_db=on_values,
    )
    summary = {
        "method": method,
        "target_time_resolution_s": window_s,
        "minimum_cycles": MIN_CYCLES,
        "multitaper_p": MT_P if method == "multitaper" else None,
        "seed_root": SEED_ROOT,
        "phase_seeds": SEEDS.tolist(),
        "clean_seed": CLEAN_SEED,
        **reference,
        "bad_interval_s": [BAD_START, BAD_STOP],
        "frequency_count": int(freqs.size),
        "time_centers": int(times.size),
        "retained_cells_per_seed": int((~observed).sum()),
        "clean_mask_mismatches_vs_expected": int(
            np.count_nonzero(observed != expected)
        ),
        "contaminated_mask_mismatches_vs_expected": int(
            seed_table["mask_mismatches_vs_expected"].sum()
        ),
        "seeds_with_same_observed_mask": len(scores),
        "off_left_margin_peak_l_db": float(
            seed_table["off_left_margin_peak_l_db"].max()
        ),
        "off_right_margin_peak_l_db": float(
            seed_table["off_right_margin_peak_l_db"].max()
        ),
        "on_retained_peak_l_db": float(seed_table["on_retained_peak_l_db"].max()),
        "on_retained_cells_above_tolerance": int(
            seed_table["on_retained_cells_above_tolerance"].sum()
        ),
        "tolerance_db": TOLERANCE_DB,
    }
    for side in ("left", "right"):
        row = boundary.loc[boundary[f"{side}_max_l_db"].idxmax()]
        summary[f"{side}_boundary_peak"] = {
            "l_db": float(row[f"{side}_max_l_db"]),
            "frequency_hz": float(row["frequency_hz"]),
            "retained_center_s": float(row[f"{side}_retained_center_s"]),
            "phase_seed": int(row[f"{side}_phase_seed"]),
        }
    (data / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


def save_panel(fig, dest, *, top_label="Total power"):
    vp._add_strips_mm(
        fig, np.array([[fig.axes[0]]]), col_labels=[top_label], **TOP_STRIP_STYLE
    )
    # Keep the strip fill in transparent exports.
    strip = fig.axes[-1]
    strip.add_patch(
        Rectangle(
            (0, 0),
            1,
            1,
            transform=strip.transAxes,
            facecolor=strip.get_facecolor(),
            edgecolor="none",
            zorder=0,
        )
    )
    for axis in fig.axes:
        axis.tick_params(width=0.60, labelsize=6)
        for spine in axis.spines.values():
            spine.set_linewidth(0.60)
    fig.savefig(dest, transparent=True, dpi=600, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def render(output):
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    panels = {}
    off_peaks, boundary_peaks = [], []
    for condition in CONDITIONS:
        data = output / "data" / condition
        boundary = pd.read_csv(data / "boundary_by_frequency.csv")
        with np.load(data / "phase_leakage.npz") as arrays:
            freqs, times = arrays["frequency_hz"], arrays["time_s"]
            worst_off = arrays["off_l_db"].max(axis=0)
            missing = arrays["observed_on_missing"]
        np.testing.assert_array_equal(boundary["frequency_hz"], freqs)
        panels[condition] = freqs, times, worst_off, missing, boundary
        exterior = (times < BAD_START) | (times >= BAD_STOP)
        off_peaks.append(worst_off[:, exterior].max())
        boundary_peaks.append(
            boundary[["left_max_l_db", "right_max_l_db"]].to_numpy().max()
        )

    upper_db = 10 * np.ceil(max(off_peaks) / 10)
    boundary_peak = max(boundary_peaks)
    exponent = int(np.floor(np.log10(boundary_peak)))
    ticks = MaxNLocator(nbins=4, min_n_ticks=3).tick_values(
        0, 1.04 * boundary_peak / 10.0**exponent
    )
    for condition, panel in panels.items():
        render_condition(
            figures,
            condition,
            *panel,
            upper_db=upper_db,
            exponent=exponent,
            ticks=ticks,
        )


def render_condition(
    figures,
    condition,
    freqs,
    times,
    worst_off,
    missing,
    boundary,
    *,
    upper_db,
    exponent,
    ticks,
):
    left, right = retained_centers(times, missing)
    _, window_s = CONDITIONS[condition]
    if window_s == 0.3:
        x_limits, time_ticks = (58.4, 62.6), [59, 60, 61, 62]
    else:
        x_limits, time_ticks = (48.0, 73.0), [50, 55, 60, 65, 70]
    selected = (times >= x_limits[0] - 0.05) & (times <= x_limits[1] + 0.05)
    frame = pd.DataFrame(worst_off[:, selected], index=freqs, columns=times[selected])
    stem = f"spectral_tfr_{condition}"
    style = dict(
        font_family="Arial Unicode MS",
        axis_label_fontsize=7,
        tick_label_fontsize=6,
        boxsize=(30, 25),
        x_label_offset_mm=5,
        y_label_offset_mm=7,
        title=None,
        grid=False,
        transparent=True,
        dpi=600,
    )
    with plt.rc_context({"pdf.fonttype": 42, "font.family": style["font_family"]}):
        fig = vp.plot_single_effect_df(
            pd.DataFrame({"Value": [frame]}),
            **style,
            x_label="Time (s)",
            y_label="Frequency (Hz)",
            x_limits=x_limits,
            y_limits=(freqs[0], freqs[-1]),
            y_log=True,
            cmap="viridis",
            vmode="manual",
            vmin=0,
            vmax=upper_db,
            colorbar_label="Max. power distortion (dB)",
            colorbar_width_mm=3,
            colorbar_pad_mm=2,
            cbar_label_offset_mm=7.385,
        )
        axis, colorbar = fig.axes
        mesh = axis.collections[0]
        mesh.set_norm(SymLogNorm(linthresh=0.1, linscale=0.35, vmin=0, vmax=upper_db))
        mesh.set_rasterized(True)
        frequency_edges = mesh.get_coordinates()[:, 0, 1]
        axis.axvspan(BAD_START, BAD_STOP, color="#D9DDDE", linewidth=0, zorder=3)
        if window_s == 0.3:
            axis.text(
                (BAD_START + BAD_STOP) / 2,
                14,
                "BAD",
                color="#343B42",
                ha="center",
                va="center",
                fontsize=6,
                zorder=4,
            )
        line_style = dict(color="white", linestyle="--", linewidth=0.60)
        for kept, adjacent in ((left, left + 1), (right, right - 1)):
            tile_edges = (times[kept] + times[adjacent]) / 2
            axis.stairs(
                tile_edges,
                frequency_edges,
                orientation="horizontal",
                baseline=None,
                fill=False,
                zorder=5,
                **line_style,
            )
        axis.set_xticks(time_ticks)
        axis.set_yticks(FREQUENCY_TICKS, labels=[str(v) for v in FREQUENCY_TICKS])
        axis.yaxis.set_minor_locator(NullLocator())
        color_ticks = [0, 0.1, 1, 10, upper_db]
        colorbar.set_yticks(color_ticks, labels=[f"{v:g}" for v in color_ticks])
        colorbar.yaxis.set_minor_locator(NullLocator())
        save_panel(
            fig,
            figures / f"{stem}_mask_heatmap.pdf",
            top_label=CONDITION_STRIP_LABELS[condition],
        )

        sides = ["Left", "Right"]
        series = [
            pd.Series(
                boundary[f"{side.lower()}_max_l_db"].to_numpy() / 10.0**exponent,
                index=freqs,
            )
            for side in sides
        ]
        superscript = str(exponent).translate(
            str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
        )
        y_label = (
            f"Max. power distortion\n(10{superscript} dB)"
            if exponent
            else "Max. power distortion\n(dB)"
        )
        fig = vp.plot_double_interaction_series(
            pd.DataFrame({"Side": sides, "Panel": "Boundary", "Value": series}),
            **(style | {"y_label_offset_mm": 7.585}),
            value_col="Value",
            x_var="Side",
            panel_var="Panel",
            x_levels=sides,
            x_label="Frequency (Hz)",
            y_label=y_label,
            x_limits=(freqs[0], freqs[-1]),
            x_log=True,
            y_limits=(0, ticks[-1]),
            y_ticks=ticks,
            n_grid=None,
            line_palette=["#E64B35", "#4DBBD5"],
            line_width=1.0,
            line_alpha=1,
            show_ribbon=False,
            show_top_right_axes=False,
            legend_loc="none",
            strip_top_height_mm=0,
            strip_pad_mm=0,
        )
        axis = fig.axes[0]
        y_axis_label = next(text for text in fig.texts if text.get_text() == y_label)
        y_axis_label.set_multialignment("center")
        axis.set_xticks(FREQUENCY_TICKS, labels=[str(v) for v in FREQUENCY_TICKS])
        axis.xaxis.set_minor_locator(NullLocator())
        axis.lines[1].set_linestyle("--")
        legend = axis.legend(
            axis.lines[:2],
            ["Left edge", "Right edge"],
            loc="upper left",
            fontsize=6,
            borderaxespad=0.35,
            borderpad=0.30,
            handlelength=1.5,
            handletextpad=0.45,
            facecolor="white",
            fancybox=True,
            framealpha=0.90,
        )
        legend.get_frame().set_edgecolor("#CCCCCC")
        legend.get_frame().set_linewidth(0.60)
        save_panel(fig, figures / f"{stem}_boundary_max_curves.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score_command = commands.add_parser("compute")
    score_command.add_argument(
        "--output",
        type=Path,
        default=RAW_POWER_MASKING_ARCHIVE,
        help="Result directory (default: %(default)s).",
    )
    score_command.add_argument(
        "--condition",
        choices=tuple(CONDITIONS),
        action="append",
        help="Condition to compute. Repeat to select several conditions (default: all four).",
    )
    plot_command = commands.add_parser("plot")
    plot_command.add_argument(
        "--output",
        type=Path,
        default=RAW_POWER_MASKING_ARCHIVE,
        help="Result directory (default: %(default)s).",
    )
    args = parser.parse_args()
    if args.command == "compute":
        clean, reference = s1_reference_input()
        summaries = {
            condition: compute(args.output, condition, clean, reference)
            for condition in (args.condition or CONDITIONS)
        }
        print(json.dumps(summaries, indent=2))
    else:
        render(args.output)
