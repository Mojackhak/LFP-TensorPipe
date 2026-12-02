"""Descriptive frequency-response and runtime tables for the Filter readout."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _edge(frequencies, magnitudes, level, upper):
    """Interpolate the outside-to-inside gain crossing on either passband flank."""
    f = frequencies[::-1] if upper else frequencies
    a = magnitudes[::-1] if upper else magnitudes
    crossing = np.flatnonzero((a[:-1] <= level) & (a[1:] > level))
    if not len(crossing):
        return np.nan
    j = crossing[0]
    return f[j] + (f[j + 1] - f[j]) * (level - a[j]) / (a[j + 1] - a[j])


def transfer_metrics(curves):
    theory = next(r for r in curves if r["kind"] == "theory")
    rows = []
    for row in curves:
        f = row["frequency"]
        wave = row["response"]
        amp = np.abs(wave)
        ref = np.interp(f, theory["frequency"], theory["response"])
        pb = (f >= 1) & (f <= 200)
        low = f <= 25
        high = f >= 25
        lower = [_edge(f[low], amp[low], level, False) for level in (0.1, 0.5, 0.9)]
        upper = [_edge(f[high], amp[high], level, True) for level in (0.1, 0.5, 0.9)]
        rows.append(
            {
                "method": row["method"],
                "probe": row["kind"],
                "replicate": row.get("replicate"),
                "lower_half_amplitude_hz": lower[1],
                "upper_half_amplitude_hz": upper[1],
                "lower_10_to_90_width_hz": lower[2] - lower[0],
                "upper_90_to_10_width_hz": upper[0] - upper[2],
                "max_passband_magnitude_error_pct": 100
                * np.max(np.abs(amp[pb] / np.abs(ref[pb]) - 1)),
                "max_circular_phase_error_deg": np.max(
                    np.abs(np.angle(wave[pb] * ref[pb].conj(), deg=True))
                ),
                "gain_1_hz_db": 20 * np.log10(np.interp(1, f, amp)),
                "gain_200_hz_db": 20 * np.log10(np.interp(200, f, amp)),
            }
        )
    return pd.DataFrame(rows)


def runtime_summary(timings):
    return (
        timings.groupby(["duration", "method"])
        .seconds.agg(
            records="size",
            median_s="median",
            q25_s=lambda s: s.quantile(0.25),
            q75_s=lambda s: s.quantile(0.75),
        )
        .reset_index()
    )


def results_text(acceptance, contrasts, equiv, boundary, transfer, counts):
    primary = contrasts[contrasts.primary].copy()
    supported = primary[primary.on_superior].sort_values(["model", "duration", "scenario"])
    grouped = primary.groupby("model").on_superior.agg(["sum", "size"])
    mask = (boundary.contrast == "segmentation") & (boundary.method == "FIR")
    retained = boundary.loc[mask, "retained_fraction"].median()
    rows = [
        "# Filter validation on synthetic LFPs",
        "",
        f"The benchmark used {counts['f1']} F1, {counts['f2']} F2, {counts['f3']} F3 and {counts['f4']} F4 input cases at 500 Hz. Each F2 setting used 20 independent eight-channel inputs. The 5 s and 60 s results are reported separately.",
        "",
        "## Band-pass filtering",
        "",
        "The unit-impulse response was referenced to the center sample. The matched FieldTrip FIR used separate Hamming high- and low-pass filters. The finite-record white-noise transfer is reported independently. The transition widths below span 10% to 90% of unity amplitude. Gain at the passband edges is expressed relative to unity.",
        "",
        "| Implementation | Lower / upper half-amplitude edge (Hz) | Lower / upper transition (Hz) | Gain at 1 / 200 Hz (dB) |",
        "| --- | --- | --- | --- |",
    ]
    for r in transfer.loc[transfer.probe == "impulse"].itertuples():
        rows.append(
            f"| {r.method} | {r.lower_half_amplitude_hz:.3f} / {r.upper_half_amplitude_hz:.3f} | {r.lower_10_to_90_width_hz:.3f} / {r.upper_90_to_10_width_hz:.3f} | {r.gain_1_hz_db:.4f} / {r.gain_200_hz_db:.4f} |"
        )
    rows += [
        "",
        "## Accuracy of the removed interference",
        "",
        "The primary endpoint was the full-record RMSE between the estimated subtraction and the exact injected waveform in µV. A negative ON minus OFF difference favors ON. Channel errors were averaged within each input. The paired tests used a one-sided alternative and Holm adjustment across the complete prespecified family. The displayed confidence intervals are pointwise two-sided 95% intervals.",
        "",
        f"ON was significantly more accurate in **{len(supported)} of {len(primary)}** prespecified contrasts.",
        "",
        "| Model | Supported contrasts / tested |",
        "| --- | --- |",
    ]
    for model, r in grouped.iterrows():
        rows.append(f"| {model} | {int(r['sum'])} / {int(r['size'])} |")
    rows += [
        "",
        "| Model | Duration (s) | Condition | Mean ON − OFF (µV) | 95% CI (µV) | Holm-adjusted p |",
        "| --- | ---: | --- | ---: | --- | ---: |",
    ]
    for r in supported.itertuples():
        rows.append(
            f"| {r.model} | {r.duration} | {r.scenario} | {r.mean_diff_uv:.5g} | [{r.ci_low_uv:.5g}, {r.ci_high_uv:.5g}] | {r.p_holm:.4g} |"
        )
    rows += [
        "",
        "The simulation supports improvement in the listed model–condition pairs. "
        "The workbook contains all prespecified contrasts, including ties and conditions with larger mean error under ON.",
        "",
        "## Boundary isolation and matched implementations",
        "",
        f"The combined FIR retained {retained:.2%} of originally valid samples on annotated channels after edge marking. "
        "Leakage compares contaminated and clean inputs under the same filtering mode. The effect of segmentation compares isolated and continuous filtering of the same clean input.",
        "",
        f"F4 passed **{int(equiv.passed.sum())} of {len(equiv)}** checks. The CleanLine comparison used the original frequency-grid mode on a window-aligned input.",
        "",
        "| Check | Observed | Upper limit | Pass |",
        "| --- | ---: | ---: | --- |",
    ]
    for r in acceptance.itertuples():
        rows.append(
            f"| {r.check} | {r.observed:.6g} | {r.upper_bound:.6g} | {'Yes' if r.passed else 'No'} |"
        )
    rows += [
        "",
        "## Files and timing",
        "",
        "The [summary workbook](filter_benchmark_summary.xlsx) contains the stage results and wall-time summaries. "
        "The [paired contrast table](filter_f2_paired_contrasts.csv) and [seed differences](filter_f2_paired_seeds.csv) retain the complete inference. "
        "Runs used the unmodified FieldTrip neighbour DFT implementation. Wall times include method execution on the full eight-channel input and reflect concurrent benchmark load.",
        "",
        "The [figure manifest](manifest/figures.csv) lists the five PDF outputs. Inputs, original external outputs, and their software revisions are linked through the [input](manifest/external_inputs.csv) and [external](manifest/external_outputs.csv) manifests.",
        "",
    ]
    return "\n".join(rows)
