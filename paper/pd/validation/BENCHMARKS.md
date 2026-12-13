# Validation benchmark protocols

Detailed execution protocols, commands, and numerical benchmarks ordered by
figure and supplementary table. For the master figure/table/PDF index, public
Table S5 import replay, independent TRGC VAR(1) benchmark, multi-montage
re-referencing summary (Figures 6B–F, S24–S27), and Table S12 cross-platform
comparisons, see the [PD manuscript guide](../README.md).

## Execution environment

- Run commands from the repository root with LFP-TensorPipe installed from
  source in the `lfptp` Conda environment (`conda run -n lfptp ...`).
- Write generated outputs to fresh directories under the Git-ignored
  `build/benchmarks/`. All protocols are defined in Python and accept output
  paths on the command line (C1 and B4 write JSON protocol records alongside
  their outputs).
- All figures follow [PLOT_PARAMETERS.md](../PLOT_PARAMETERS.md); panel specs
  in [run_benchmark_viz.py](../viz/run_benchmark_viz.py) are indexed in
  [README.md](../README.md#manuscript-figure-index).
- For MATLAB time–frequency DPSS comparisons (Raw Power, SpecParam, undirected
  connectivity, PSI, clinical Build Tensor), use FieldTrip's `lfp-tensorpipe`
  branch at commit
  [`f4be6fca98b979ccb48c8f515c3960f928064056`](https://github.com/Mojackhak/fieldtrip/tree/f4be6fca98b979ccb48c8f515c3960f928064056)
  (runners set `cfg.dpsszeromean = 'yes'` and `cfg.dpsscenter = 'earlier'`).
- Synthetic benchmarks require no clinical recordings; clinical and inter-rater
  benchmarks require the corresponding authorized recordings outside the public
  repository.

## Clock synchronization (Figure S9)

[sync_config.py](sync_config.py) defines the synthetic experiment and display
settings. [sync_stats.py](sync_stats.py) generates the S1 paired-marker
recovery table (Figure S9B–C), the S2 duration-by-drift grid (Figure S9A), and
S3 checks (`--stage s1`, `--stage s2`, or `--stage paper`; supports
`--dry-run`).

```sh
conda run -n lfptp python -m paper.pd.validation.sync_stats --stage paper
conda run -n lfptp python -m paper.pd.viz.run_benchmark_viz --spec supp_s9_sync_drift
conda run -n lfptp python -m paper.pd.viz.run_benchmark_viz --spec supp_s9_sync_peaks
```

For a custom base directory, pass `--output-root "$base/sync_validation"` to
`sync_stats` and `--benchmarks-root "$base"` to `run_benchmark_viz` (or call
[sync_viz.py](sync_viz.py) directly with `--benchmark-root` and `--scope paper`).

## Signal repair validation (Figure S10)

Both standalone runners (`compute` / `plot` / `all`, `--output <dir>`) share
the 20-replicate × 8-channel Timmer–König LFP pool (`generate_b3_base_lfp`,
seed 42, replicates 40–59, 500 Hz, 8 µV RMS in 1–100 Hz) with downstream Morlet
Raw Power (`FWHM = 0.3 s`, `hop_s = 0.025 s`, 2–95 Hz):
- **Gap interpolation ([signal_repair_gap_validation.py](signal_repair_gap_validation.py), Fig. S10A–C):**
  `Linear`, `PCHIP`, `Empirical residual`, and `AR conditional` across 6, 45,
  and 125 dropped samples (12, 90, 250 ms).
- **Single-sample peak interpolation ([signal_repair_peak_validation.py](signal_repair_peak_validation.py), Fig. S10D–F):**
  `Uncorrected`, `Linear`, and `PCHIP` (`context_samples = 2`) across 50, 250,
  and 1,000 µV peaks plus 1–200 Hz FIR filtering for Gibbs ringing comparison.

## Filter ground-truth validation (Figures 5A–B and S11)

Evaluates synthetic 500 Hz LFPs across band-pass agreement (`F1`), ON/OFF
line-noise subtraction (`F2`), BAD-boundary isolation (`F3`), and MNE/MATLAB
equivalence (`F4`) on identical double-precision FIF/MAT inputs (parameters and
pinned revisions in [filter_config.py](filter_config.py)). Point
`FIELDTRIP_ROOT`, `CLEANLINE_ROOT`, and `REMOVEPLI_ROOT` to the local Git
checkouts (only `export` requires these flags):

```sh
filter_root=build/benchmarks/filter_validation
conda run -n lfptp python -m paper.pd.validation.filter_stats --stage export \
    --output-root "$filter_root" --fieldtrip-root "$FIELDTRIP_ROOT" \
    --cleanline-root "$CLEANLINE_ROOT" --removepli-root "$REMOVEPLI_ROOT" --workers 4
```

Run MATLAB from the repository root (F3 produces the combined filter check, the
isolated band-pass step for Fig. 5A, and the isolated notch step/spike
references for Fig. S11E; F1 also exports the 8 µV RMS clean `f1_08 / ch06`
reference for Fig. S11A–D):

```matlab
addpath(fullfile(pwd, 'paper', 'pd', 'validation', 'matlab'));
root = fullfile(pwd, 'build', 'benchmarks', 'filter_validation');
run_filter_references(root, "all");
```

Score all 489 cases (`--dry-run`, stages `f1`–`f4`, and resumable F2 scoring
supported) and render the F3 panels:

```sh
conda run -n lfptp python -m paper.pd.validation.filter_stats --stage all --output-root "$filter_root" --workers 4
conda run -n lfptp python -m paper.pd.viz.run_benchmark_viz --spec fig5_filter_f3_compact
conda run -n lfptp python -m paper.pd.viz.run_benchmark_viz --spec supp_s3_filter_f3
```

### Band-pass and line-noise panels (Figures 5B, S11A–D, S11G–H)

```sh
# S11A–D (F1 waveform, PSD, complex response error, sample alignment)
f1="$filter_root/diagnostics/f1_agreement"
for panel in waveform psd acceptance; do
    conda run -n lfptp python -m "paper.pd.validation.filter_figures.f1_agreement.plot_bandpass_${panel}_panels" \
        --repo . --benchmark "$filter_root" --output "$f1"
done

# Fig. 5B and S11G–H (F2 line-noise waveforms, PSD, and 20-seed statistics)
f2="$filter_root/diagnostics/f2_line_noise"
conda run -n lfptp python -m paper.pd.validation.filter_figures.f2_line_noise.plot_line_noise_panels --repo . --benchmark "$filter_root" --output "$f2"
conda run -n lfptp python -m paper.pd.viz.run_benchmark_viz --spec fig5_fir_notch_compact
conda run -n lfptp python -m paper.pd.validation.filter_figures.f2_line_noise.plot_line_noise_grid --repo . --example "$f2/line_noise_example.npz" --output "$f2/line_noise_method_waveforms_psd.pdf"
conda run -n lfptp python -m paper.pd.validation.filter_figures.f2_line_noise.plot_line_noise_statistics --repo . --benchmark "$filter_root" --output "$f2"
```

### F4 waveform equivalence (Figure S11F)

Tests 20 paired 60 s eight-channel inputs at 8 µV RMS in a separate stage
directory using the exported reference manifest:

```sh
f4=build/benchmarks/filter_validation/diagnostics/f4_equivalence
conda run -n lfptp python -m paper.pd.validation.filter_figures.f4_equivalence.run_implementation_equivalence prepare --repo . --archive "$filter_root" --stage "$f4"
```

```matlab
run_filter_references(fullfile(root, 'diagnostics', 'f4_equivalence'), "all");
```

```sh
conda run -n lfptp python -m paper.pd.validation.filter_figures.f4_equivalence.run_implementation_equivalence score --repo . --archive "$filter_root" --stage "$f4"
conda run -n lfptp python -m paper.pd.validation.filter_figures.f4_equivalence.plot_implementation_error --repo . --results "$f4/render/implementation_error_checks.csv" --output "$f4/render/implementation_error.pdf"
```

## ECG validation (Figures 5C and S12)

[ecg_heatmap_stats.py](ecg_heatmap_stats.py) and shared scoring helpers in
[ecg_score.py](ecg_score.py) generate all inputs and scores for Figure 5C and
Figure S12A–E.

### Parameter heatmaps (Figure S12A–C)

Seed 42, replicates 40–59 (eight 60 s channels at 500 Hz, 8 µV RMS in 1–100 Hz)
paired with Clean (0 µV) and Stationary QRS, Drifting QRS, and Full PQRST at 40
and 80 µV negative R–S excursion:

| Method | Horizontal axis | Vertical axis |
| --- | --- | --- |
| Template | Min R-peak height: 2.0–6.0 SD (step 0.5 SD) | Windows: QRS ±150, ±200, −250/+400; PQRST −250/+400 ms |
| SVD | Min R-peak height: 2.0–6.0 SD (step 0.5 SD) | Ranks 1–4 (fixed ±150 ms QRS window) |
| Perceive | Template crop: 10, 20, 40, 60, 80, 100, 120, 200 µV | RR pass fraction: 0.85, 0.90, 0.95, 1.00 |

Metrics (channel median within replicate, then replicate median): R-peak F1
(±20 ms, pooled over channels per replicate, averaged across replicates), QRS
attenuation (dB variance ratio over true R −100/+150 ms windows), and beta
error reduction (uncorrected minus cleaned `max(low_beta, high_beta)` 1 Hz
multitaper PSD error over [13, 20) and [20, 35] Hz).

```sh
sweep=build/benchmarks/ecg_heatmaps
conda run -n lfptp python -m paper.pd.validation.ecg_heatmap_stats score --output-root "$sweep" --workers 8
conda run -n lfptp python -m paper.pd.validation.ecg_heatmap_stats reference --output-root "$sweep" --workers 8
conda run -n lfptp python -m paper.pd.validation.ecg_heatmap_stats summarize --output-root "$sweep"
conda run -n lfptp python -m paper.pd.validation.ecg_heatmap_viz "$sweep/ecg_heatmap_values.csv" --output-dir "$sweep/figures"
```

### Waveform and PSD examples (Figures 5C and S12D–E)

[ecg_examples.py](ecg_examples.py) replays seed 42, replicate 40, `ch01`
stationary QRS (E1) at 80 µV (see
[Figure 5C input clarification](../README.md#figure-5c-input-clarification))
using Template (2.5 SD, PQRST −250/+400 ms), SVD (2.5 SD, rank 2, ±150 ms), and
Perceive (20 µV, 0.95 pass fraction), plus contrasts Perceive 0.85 (Fig. S12D)
and SVD 6 SD (Fig. S12E):

```sh
conda run -n lfptp python -m paper.pd.validation.ecg_examples \
    --benchmark build/benchmarks/ecg_heatmaps \
    --output-dir build/benchmarks/ecg_heatmaps/figures
```

## Build Tensor synthetic benchmarks (Figures 5D–F and S13–S18)

Overview aggregation rules: frequency-resolved MAE panels plot seed mean ± SEM
for all metrics including both PSI bands (Before/After equally weighted per
seed); SpecParam aperiodic panels plot seed medians and quartiles on common QC
support (floor MAE in µV²/Hz; offset MAE in dB). After generating the scores
below, draw the corresponding overview panels with
`conda run -n lfptp python -m paper.pd.viz.run_benchmark_viz --spec <spec>`
(spec names listed in [README.md](../README.md#manuscript-figure-index)).

### Raw Power benchmark

```sh
raw_power=build/benchmarks/build_tensor/raw_power
conda run -n lfptp python -m paper.pd.validation.raw_power_benchmark --fieldtrip "$FIELDTRIP_ROOT" --output "$raw_power/data"
```

### SpecParam time-resolved recovery (Figures S15–S16)

20 single-channel 120 s / 500 Hz records per mode (`fixed`, `knee`,
`fixed_floor`), crossfading over 59.5–60.5 s from State A (exponent 1.5; 16 &
25 Hz peaks) to State B (exponent 2.0; 19 & 30 Hz peaks; 8 Hz knee; 80 Hz floor
crossover; calibrated to 8 µV RMS in 1–100 Hz). Estimated over 11–109 s with
Morlet (FWHM 0.3 / 5.0 s; 24 / 250 ms hop) and Multitaper (T₀ 0.3 / 5.0 s,
P = 4 / 6; 50 ms hop), fitted 1–100 Hz at 0.5 Hz spacing (QC R² ≥ 0.6,
including 50 Hz; FieldTrip FOOOF comparator for `fixed` and `knee`), and scored
over 2–95 Hz and 12.25–107.75 s (steady windows Before 12.25–47.25 s, After
72.75–107.75 s).

```sh
archive=build/benchmarks/build_tensor/specparam
work="$archive/work"
conda run -n lfptp python -m paper.pd.validation.specparam_benchmark prepare --work "$work"
conda run -n lfptp python -m paper.pd.validation.specparam_benchmark lfp-tensorpipe --work "$work" --workers 4
conda run -n lfptp python -m paper.pd.validation.specparam_benchmark fieldtrip-estimate --work "$work" --fieldtrip "$FIELDTRIP_ROOT"
conda run -n lfptp python -m paper.pd.validation.specparam_benchmark fieldtrip-fit --work "$work" --fieldtrip "$FIELDTRIP_ROOT" --workers 4
conda run -n lfptp python -m paper.pd.validation.specparam_benchmark score --work "$work" --output "$archive/data"
```

- **Prefit smoothing ablation (Figure S16):** evaluates `fixed` mode (Morlet
  0.3 / 5.0 s and Multitaper 0.3 / 5.0 s, P = 4) across four dB-smoothing
  policies (none, frequency Gaussian σ = 1.5 bins, centered 13-column time
  median, frequency + time) on common QC support:
  ```sh
  conda run -n lfptp python -m paper.pd.validation.specparam_smoothing_seed --archive "$archive/data" --work "$work" --output "$archive/tables"
  ```
- **Aperiodic parameter recovery (Figure S15B):** scores offset (dB), exponent,
  native knee, knee frequency $k^{1/\chi}$ (truth 8 Hz; $k=0 \to 0$ Hz for
  positive exponent), and floor (µV²/Hz), excluding 59.5–60.5 s:
  ```sh
  conda run -n lfptp python -m paper.pd.validation.specparam_aperiodic score --work "$work" --output "$archive/data"
  ```

### C1 connectivity benchmark (Figures 5D–E, S13–S14)

20 paired coupled/independent 120 s / 500 Hz dual-beta records (A drives B at
16 and 25 Hz with 10 ms delay; coupling exchanges over 59.5–60.5 s). Run
Coherence first using `coherence_root=build/benchmarks/build_tensor/connectivity`
so `coherence/data/coherence_protocol.json` fixes the shared native grid. Run
each step as
`PYTHONPATH=src conda run -n lfptp python -m paper.pd.validation.<module> <action>`
(adding `--fieldtrip-root "$FIELDTRIP_ROOT"` for MATLAB steps):

| Metrics | Module | Actions in order | Output / archive flags |
| --- | --- | --- | --- |
| Coherence | `connectivity_benchmark` | `prepare`, `compute-lfp`, `compute-fieldtrip`, `score` | `--output "$coherence_root"` |
| Abs. ImCoh, PLV, wPLI | `connectivity_undirected` | `compute-lfp`, `compute-fieldtrip`, `score` | `--output "$coherence_root" --archive "$coherence_root"` |
| ciPLV, PLI | `connectivity_undirected` | reuse `compute-lfp`, `prepare-brainstorm`, MATLAB bridge below, `score-brainstorm` | `--output "$coherence_root" --archive "$coherence_root"` |
| PSI | `connectivity_psi` | `prepare`, `compute-lfp`, `compute-fieldtrip`, `score` | `--output "$coherence_root/psi" --archive "$coherence_root"` |
| TRGC | `connectivity_trgc` | `compute-lfp`, `compute-fieldtrip`, `score` | `--output "$coherence_root/trgc" --archive "$coherence_root"` |

For `ciPLV` and `PLI` (Morlet: native Brainstorm; Multitaper: FieldTrip DPSS +
Brainstorm phase statistics), run [run_fieldtrip_coherence.m](run_fieldtrip_coherence.m)
between `prepare-brainstorm` and `score-brainstorm` with `FIELDTRIP_ROOT`,
`BRAINSTORM_ROOT`, `FIELDTRIP_COMMIT`, and `BRAINSTORM_COMMIT` set:

```matlab
addpath(fullfile(pwd, 'paper', 'pd', 'validation'));
c1 = fullfile(pwd, 'build', 'benchmarks', 'build_tensor', 'connectivity');
inputs = fullfile(c1, 'coherence', 'data', 'undirected_brainstorm_inputs.mat');
options = struct('root', getenv('BRAINSTORM_ROOT'), 'output', c1, ...
    'settings', 1:6, 'record_count', 40, 'runtime', 'MATLAB', ...
    'commit', getenv('BRAINSTORM_COMMIT'));
run_fieldtrip_coherence(getenv('FIELDTRIP_ROOT'), fullfile(c1, 'coherence'), ...
    getenv('FIELDTRIP_COMMIT'), inputs, options);
```

See
[Connectivity accuracy](../README.md#interpretation-of-connectivity-benchmark-accuracy)
and [Independent TRGC VAR(1) validation](../README.md#independent-validation-of-time-reversed-granger-causality).

### Burst ground-truth validation (B4, Figure S17)

Evaluates Hilbert IIR, Hilbert FIR, Morlet, and Multitaper on 20 paired seeds
of a dual-carrier (16 & 25 Hz) packet signal in low beta (13–20 Hz; 2-cycle
minimum, protocol in [burst_benchmark.py](burst_benchmark.py); `--replicate 1`
runs a single seed; saves `data/burst_protocol.json` for Burst masking):

```sh
burst_output=build/benchmarks/build_tensor/burst
PYTHONPATH=src conda run -n lfptp python -m paper.pd.validation.burst_benchmark --output-root "$burst_output"
PYTHONPATH=src conda run -n lfptp python -m paper.pd.validation.burst_viz "$burst_output"
```

### Contamination masking benchmarks (20 phases; Figures 5F and S18)

All five suites annotate `[60, 61)` s as `BAD`, inject 20 equal-power 2–95 Hz
broadband phases at 1 mV RMS inside `BAD`, and compare Mask OFF vs. Mask ON
across four spectral conditions (Morlet FWHM 0.3 / 5 s; DPSS Multitaper T₀
0.3 / 5 s, P = 4; ≥3 cycles, 2–95 Hz, 24 ms hop, no notches) or the four Burst
estimators. SpecParam pre-fit diagnostics compare contaminated vs. clean input
power at identical frequency–time cells (OFF: outside `BAD`; ON: retained
centers).

| Suite (figures) | Script & input | Predicted per-side radius / guard | Headline ON / OFF result |
| --- | --- | --- | --- |
| Raw Power (5F, S18C) | [raw_power_masking_phases.py](raw_power_masking_phases.py) (`seed01`, [spectral_paths.py](spectral_paths.py)) | 5σ (Morlet) or half effective DPSS window | All 20 phases exact mask match; max boundary residual 1.27e-11 dB; all retained cells < 1e-6 dB (table below) |
| Connectivity (S18A, S18C) | [connectivity_masking_phases.py](connectivity_masking_phases.py) (stationary A/B, A-only BAD; 6 undirected + TRGC) | Rounded sample support | All 28 metric × condition × 20 phases exact mask match; max ON diff = **0** |
| PSI (S18A, S18C) | [connectivity_psi_masking_phases.py](connectivity_psi_masking_phases.py) (directed A→B; 14–19 & 21–34 Hz) | 1.276, 21.236, 0.300, 5.000 s | Exact mask match across 5,000 centers; max ON diff = **0** (607,920 retained cells); max OFF peak = 2.149 PSI (MT 5 s) |
| SpecParam (S18A, S18C) | [specparam_masking_phases.py](specparam_masking_phases.py) (first `fixed` waveform; 1–100 Hz fit, 13-col median) | 2.531, 10.761, 1.644, 2.644 s (TFR + 0.144 s) | Exact mask & QC agreement; max pre-fit retained diff 1.30e-11 dB; post-fit sensitivity noted below |
| Burst (S18B–C) | [burst_masking_phases.py](burst_masking_phases.py) (20 B4 seeds + 16 Hz probe × 20 phases = 400 cases) | 169, 121, 215, 135 samples (IIR, FIR, Morlet, MT) | All 3,360 runs exact mask match; ON envelopes & retained Burst states/occupancy diff = **0** (table below) |

```sh
conda run -n lfptp python -m paper.pd.validation.raw_power_masking_phases compute
conda run -n lfptp python -m paper.pd.validation.raw_power_masking_phases plot
conda run -n lfptp python -m paper.pd.validation.specparam_masking_phases compute
conda run -n lfptp python -m paper.pd.validation.burst_masking_phases compute --burst-root build/benchmarks/build_tensor/burst
connectivity=build/benchmarks/build_tensor/masking/connectivity
conda run -n lfptp python -m paper.pd.validation.connectivity_masking_phases compute --output "$connectivity"
conda run -n lfptp python -m paper.pd.validation.connectivity_psi_masking_phases compute --output "$connectivity"
conda run -n lfptp python -m paper.pd.viz.run_benchmark_viz --spec supp_s18_masking_examples
conda run -n lfptp python -m paper.pd.viz.run_benchmark_viz --spec supp_s9_masking
```

**Raw Power masking summary:**

| Condition | Retained cells / seed | Left OFF peak (dB) | Right OFF peak (dB) | Peak over retained cells (dB) | Condition ID |
| --- | ---: | ---: | ---: | ---: | --- |
| Morlet 0.3 s | 455,969 | 76.19 | 87.92 | 2.05e-10 | `morlet_fwhm0p3s` |
| Morlet 5 s | 299,766 | 86.53 | 92.91 | 7.14e-10 | `morlet_fwhm5s` |
| Multitaper 0.3 s, P = 4 | 463,449 | 60.56 | 67.14 | 3.97e-12 | `multitaper_t0_0p3s_p4` |
| Multitaper 5 s, P = 4 | 426,854 | 60.61 | 67.06 | 2.67e-12 | `multitaper_t0_5s_p4` |

**SpecParam masking summary:**

| Output | Max first-retained diff (dB) | Max over all retained cells (dB) | Retained cells > 1e-6 dB |
| --- | ---: | ---: | ---: |
| Periodic | 1.78e-7 | 0.02318 | 37,285 |
| Aperiodic | 1.68e-7 | 8.66e-4 | 22,804 |

Largest post-fit differences occurred at 30.360 s (Multitaper 5 s, seed 1;
pre-fit diff 1.24 × 10⁻¹³ dB), reflecting SpecParam optimizer sensitivity to
floating-point input perturbations far from `BAD`.

**Burst masking summary (400 matched pairs):**

| Method | Edge RMS L / R guard (P75) | Max retained-window edge RMS (P75) | OFF / ON peak BAD leakage in guard (P75) | Max retained OFF mismatch (%) |
| --- | ---: | ---: | ---: | ---: |
| Hilbert IIR | 0.400 / 0.525 | 0.0319 | 160.30 / 0 | 0.422 |
| Hilbert FIR | 0.475 / 0.613 | 0.0490 | 160.60 / 0 | 0.336 |
| Morlet | 0.284 / 0.289 | 1.04e-15 | 165.54 / 0 | 0.0017 |
| Multitaper | 0.396 / 0.455 | 7.57e-16 | 130.26 / 0 | 0.0729 |

In the worst Multitaper OFF pair, contamination merged a 50-sample
supra-threshold run into 875 samples passing the 61-sample gate, flipping 43
retained samples whose pre-guard envelopes agreed to numerical precision.

## Align Epochs (Figure S19, Tables S6–S10)

Run commands are in [Synthetic checks](../README.md#synthetic-checks);
[alignment_viz.py](alignment_viz.py) draws all five timing panels from the
checked warps and analytical targets.
[alignment_generate.py](alignment_generate.py) writes five deterministic 120 s
tensors (1 ch × 1 freq × 5,000 times, 24 ms step on a 500 Hz clock) and
reference files (`fixture_manifest.json`, `annotations.csv`,
`input_tensor.npz`, `validation.json`, `alignment_outputs.npz`) under
`build/benchmarks/alignment/<method>/data/`.
[alignment_replay.py](alignment_replay.py) tests all 39 runs at origins `0` and
`500,003` plus 3 invalid cue–response pairings (missing response label,
duplicate cues, reversed pairs). Boundaries are half-open; coordinates within
`max(1e-12, 4 * ulp)` samples of an integer read that native sample alone,
while genuinely fractional coordinates interpolate bracketing samples and
propagate NaNs from either side.

**Table S6 six-run breakdown:**

| Run | Parameter setting | Retained epochs | Validation |
| --- | --- | ---: | --- |
| Baseline | Linear time warping enabled | 9 | Pass |
| Original timing | Linear time warping disabled (Fig. S19B left; max error 3.03e-13 a.u.) | 9 | Pass |
| Min-duration perturbation | Min duration 0.600 → 0.601 s | 8 | Pass |
| Max-duration perturbation | Max duration 2.000 → 1.999 s | 8 | Pass |
| Anchor-tolerance perturbation | Tolerance 10.00 → 9.99 percentage points | 8 | Pass |
| BAD exclusion disabled | Epochs overlapping BAD permitted | 11 | Pass |

**Per-method constructions and archived outcomes:**

| Method | Construction and scored behavior | Archived result |
| --- | --- | --- |
| Line Up Key Events | Values 1, 4, 2, 5, 1 at five gait anchors; 0.600–2.000 s gate, ±10 pp tolerance, BAD exclusion, 101 points. | 17/17 decisions, 9 cycles retained, max finite error 2.602e-13 a.u. |
| Stack Trials | Ramps 1 → 5 across retained columns over 0–100% including endpoints. | 11/11 decisions, 5 epochs retained, max finite error 1.776e-15 a.u. |
| Clip Around Event | Encodes zero-based column index / 8192 across left/right windows, duration/BAD gates, padding, point onsets, record edges. | 9/9 interval decisions, 3/3 onset-only point cases, zero mask mismatches, max error 5.551e-17 a.u. |
| Stitch Trials | Plateaus 2 and 8 with one missing sample in span 2; checks union, 0.720 s seam, per-segment interpolation. | 4/4 reference masks matched, zero finite error. |
| Cue–response | Values 1, 4, 2, 5 at pre-cue/cue/response/post-response; inclusive 0.480 ± 0.240 s RT band. | 8/8 baseline & 6/6 tolerance decisions, 12/12 runs matched masks, max error 1.323e-13 a.u. |

**Interpolation fix** ([commit `f579bb2`](https://github.com/Mojackhak/LFP-TensorPipe/commit/f579bb23e4d932ce7a861b6830a05bd2e5e03560))

Before the fix, exact-index checks placed Stitch queries at `14.000000000000036` /
`15.999999999999714` and Cue–response at `2774.0000000000005`, introducing
spurious NaNs at zero-based Stitch columns 44 (baseline) and 46 (BAD exclusion
off) and Cue–response column 34. The corrected replay recovers exact values
(8, 8, and 3 a.u.) while keeping true NaNs at Stitch 45 and Cue–response 35.

**Fixed-window comparisons (Tables S8–S9):** run via
[FieldTrip/MNE comparison](../README.md#fieldtrip-and-mne-comparison-for-tables-s8-and-s9)
([alignment_fixed_windows.py](alignment_fixed_windows.py),
[run_fieldtrip_alignment.m](run_fieldtrip_alignment.m); originally MNE 1.11.0,
MATLAB R2024b, FieldTrip `f4be6fca9`; tolerance `1e-12`):

| Table | TensorPipe run | Zero-based columns | Event | MNE interval (s) | FieldTrip `cfg.trl` |
| --- | --- | --- | ---: | --- | --- |
| S8 Clip | Interior event of `point_windows` | [2840, 2855) | 2850 | [−0.240, 0.096] | [2841, 2855, −10] |
| S9 Stack | `fixed_window` | [10, 35) | 10 | [0, 0.576] | [11, 35, 0] |

## Extract Features (Table S11)

[extract_features_benchmark.py](extract_features_benchmark.py) tests 20 seeds
(42–61) across **2,320 analytical comparisons** (tolerance `1e-12`):

- **Ordinary band-by-phase Mean (160 checks, `data/beta_phase_means.csv`):**
  `(1, 1, 23, 5000)` tensor (13–35 Hz, 1 Hz step; Low beta [13, 20), High beta
  [20, 35]; Phase A [0, 60) s, Phase B [60, 120) s) with zero-integral paired
  perturbations on `L(p) = 0.5 + p/50`, `H(p) = 4.5 - p/50` (`P = 2**Y` in dB;
  `C = (Y + 2)/10` native):
  - Raw Power (dB → linear): Low beta `2, 4`, High beta `16, 8` — 80/80 passed, max error `7.11e-15 a.u.`
  - Coherence (native): Low beta `0.30, 0.40`, High beta `0.60, 0.50` — 80/80 passed, max error `0`
- **Clip and Stitch native Mean (80 scalar + 1,840 spectral checks):**
  120 s / 24 ms tensor with baselines `2 + g(f)` on [12, 18) s and `8 + g(f)`
  on [24, 36) s (`g(f) = (f - 16.5)/10`). Elapsed `[0, 18)` s → scalar `6`,
  spectrum `6 + g(f)`; `[5.976, 6)` s → scalar `2`, spectrum `2 + g(f)` (max
  error `0` scalar, `1.78e-15 a.u.` spectral).
- **Native Burst phase scalars (240 checks):** 120 s / 500 Hz Low beta tensor
  with three threshold-normalized bursts (amplitudes 2, 32, 9; durations 3, 1,
  5 s) stacked over `[10, 30)` s (20 Hz display axis). Expected `(occupancy %,
  rate /s, duration s, geom. mean amplitude)`: `[0, 10)` s → `(40, 0.2, 2, 4)`;
  `[10, 20)` s → `(50, 0.1, 5, 9)`; `[3, 7)` s → `(50, 0.5, 1, 8)` (max
  errors: `4.26e-14 pp`, `0`, `8.88e-16 s`, `4.44e-14`).

## Build Tensor runtime benchmark (Figure S20)

Summarizes study-hardware wall times (60 s, 500 Hz, 8 ch / 6 pairs, 5–45 Hz
baseline, 3 repeats; timing CSVs `single_runs.csv` and `group_runs.csv` are
outside the public dataset). Set `TIMING_DIR` to redraw all three panels via
[build_tensor_runtime_viz.py](build_tensor_runtime_viz.py):

```sh
conda run -n lfptp python -m paper.pd.validation.build_tensor_runtime_viz \
    --benchmark "$TIMING_DIR" --output build/benchmarks/build_tensor/runtime/figures
```

## Clinical cross-vendor Build Tensor benchmark (Figures 6A, S21–S23)

Compares six reviewed clinical recordings across three manufacturers (24 usable
channels; raw imports match [Table S5](../README.md#table-s5-from-the-public-recordings);
reviewed preprocessing outputs are outside the public dataset) on identical
double-precision waveforms, empty notch list, and intersected
`BAD`/`EDGE`/finite masks:

- **21 ordered connectivity pairs:** `Medtronic1` (`1_3_L -> 0_2_R`),
  `Medtronic2` (`0_2_L -> 1_3_R`), and `PINS1` (`2_4 -> 6_8`) contribute 1
  bilateral pair each; `PINS2` (`1–4` L, `5–8` R) and `Sceneray1`/`Sceneray2`
  (`0–7` L, `8–15` R) contribute 6 ipsilateral pairs each (smaller → larger
  contact index).
- **Kernels & grids:** `morlet_0p3s` (`FWHM = 0.3 s`, `min_cycles = 3.0`,
  `hop_s = 0.025 s`); `multitaper_5s_p6` (`T0 = 5.0 s`, `P = 6.0`,
  `mt_min_cycles = 3.0`, `hop_s = 0.250 s`). Raw Power & connectivity: 2–75 Hz
  (1 Hz step, 74 bins); PSI: 14–19 & 21–34 Hz; SpecParam (`fixed`, unsmoothed):
  fitted 1–80 Hz (0.5 Hz step, QC `R² ≥ 0.6`), scored 2–75 Hz (147 bins).
- **Comparators & code:** FieldTrip (`lfp-tensorpipe` branch) for Raw Power,
  SpecParam `fixed`, `Coh`, `|imCoh|`, `PLV`, `wPLI`, `PSI`, `TRGC`; Brainstorm
  for `ciPLV` and `PLI`. Implemented in
  [clinical_build_tensor_benchmark.py](clinical_build_tensor_benchmark.py),
  [run_fieldtrip_clinical.m](run_fieldtrip_clinical.m), and
  [clinical_build_tensor_viz.py](clinical_build_tensor_viz.py) (reads saved
  `clinical_channel_pair_scores.csv` and `clinical_frequency_mae.csv`). See
  [Clinical SpecParam QC agreement](../README.md#clinical-specparam-qc-agreement-convention).

## Inter-rater agreement (Figure S30)

[reviewer_agreement.py](reviewer_agreement.py) compares two authorized QC
projects (`QC_A`, `QC_B`) by recording, epoch decision, and STN model/feature
outputs. Pass `--observations` to export the matching private plot inputs
required by [reviewer_agreement_viz.py](reviewer_agreement_viz.py) for panels A
and D (keep the exported observations file private; omitting `--observations`
produces the summary report only):

```sh
qc=build/benchmarks/qc_reproducibility
conda run -n lfptp python -m paper.pd.validation.reviewer_agreement \
    --reference "$QC_A" --candidate "$QC_B" --output "$qc/agreement.json" \
    --observations "$qc/observations.json"
conda run -n lfptp python -m paper.pd.validation.reviewer_agreement_viz \
    --report "$qc/agreement.json" --observations "$qc/observations.json" \
    --output "$qc/figures"
```
