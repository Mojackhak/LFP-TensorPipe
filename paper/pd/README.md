# PD manuscript methods and reproducibility

## Code and data availability

This guide connects the paper and its supplement to the code in this
repository. Figure and table numbers follow the paper. Start with the
[source installation guide](../../docs/INSTALL.md) and run all commands from
the repository root in the `lfptp` Conda environment. The
[source versions](#code-for-the-manuscript) below identify the release to use
for reproduction and the application code used for Table S12.

| What you can check | Where to start |
| --- | --- |
| Run all public checks (Table S5, Fig. S19, Tables S6–S11, TRGC VAR(1)) | [Reproducing the public benchmarks](#reproducing-the-public-benchmarks) |
| Map every figure, exported PDF, spec, and table to source code | [Manuscript figure index](#manuscript-figure-index) and [Supplementary table index](#supplementary-table-index) |
| Audit clinical cohort settings, scripts, and methodological notes | [Cohort analysis settings](#cohort-analysis-settings) and [Methodological clarifications](#methodological-clarifications-and-clinical-summaries) |
| Run individual synthetic, clinical, and inter-rater protocols | [Validation benchmark protocols](validation/BENCHMARKS.md) and [plot parameters](PLOT_PARAMETERS.md) |

The six de-identified vendor examples under
[Medtronic](../../demo/records/Medtronic/), [PINS](../../demo/records/PINS/),
and [SceneRay](../../demo/records/Sceneray/) support the Table S5 import checks
([CSV](../../demo/records/CSV/) and [MNE](../../demo/records/MNE/) provide
additional import examples). Clinical analyses additionally used reviewed
recordings, anatomical reconstructions, epoch decisions, and fitted models that
remain outside the public dataset to protect participant privacy; exact
regeneration of patient-level outputs requires those clinical inputs.

### Code for the manuscript

Use [v0.4.0](https://github.com/Mojackhak/LFP-TensorPipe/tree/v0.4.0) for
the analysis scripts and validation tools in this guide. For Figure S31C,
the [cohort settings](specs.py) apply `atanh(C)` to coherence before
normalization and temporal alignment, as in the paper.

The application source used for the [Table S12 cross-platform comparison](#table-s12-run-comparisons)
matches [`src/lfptensorpipe` at commit `967e953`](https://github.com/Mojackhak/LFP-TensorPipe/tree/967e953c98340673ff49f9cfa988180a325dee3f/src/lfptensorpipe).

## Reproducing the public benchmarks

All checks in this section run directly from the repository root without
clinical recordings or a private study archive. Write outputs to fresh
directories under the Git-ignored `build/` directory.

### Table S5 from the public recordings

Run [import_replay.py](validation/import_replay.py) on the six public
[vendor bundles](../../demo/records/):

```sh
conda run -n lfptp python -m paper.pd.validation.import_replay \
    --sources demo/records --output build/benchmarks/import
```

The replay selects BrainSenseTimeDomain runs 4 and 3 (one-based), selects PINS1
channels 2 and 6, and applies the Table S5 bipolar montages to PINS2 and both
SceneRay recordings, reconstructing independent references from Medtronic
packet ticks/sizes, PINS text samples/loss lists/markers, and SceneRay
`*_uv.csv` alongside `*_uv_reorg.csv`.

Expected totals across the six records: **24 output channels**, **13 events**,
**0 voltage error** at FIF float32 precision, and **gap-mask IoU = 1** for
every record (two empty masks give IoU = 1). Medtronic and SceneRay events
match at the nearest sample; PINS markers allow 2 µs onset drift (at 500 Hz,
the PINS2 marker at 19.325 s falls mid-sample, so its saved 19.325001 s onset
shifts the rounded sample index by one while meeting the time tolerance).

To repeat receipt-based verification against the generated FIFs:

```sh
conda run -n lfptp python -m paper.pd.validation.import_replay \
    --sources demo/records --records build/benchmarks/import/rawdata
```

### Synthetic checks

Generate alignment fixtures, replay Figure S19 / Tables S6–S10, render the five
S19 panels, and verify Table S11 (tolerance `1e-12`, no MATLAB required):

```sh
conda run -n lfptp python -m paper.pd.validation.alignment_generate build/benchmarks/alignment
conda run -n lfptp python -m paper.pd.validation.alignment_replay --archive build/benchmarks/alignment
conda run -n lfptp python -m paper.pd.validation.alignment_viz --archive build/benchmarks/alignment --output build/benchmarks/alignment/figures
conda run -n lfptp python -m paper.pd.validation.extract_features_benchmark build/benchmarks/features
```

- **Figure S19 and Tables S6–S10:** generates the five synthetic tensors and
  checks all 39 numerical runs, 3 invalid cue–response pairings, and 2 fixed
  windows against fresh MNE-Python epochs.
- **Table S11:** generates 20 seeds (42–61) and checks all 2,320 analytical
  feature comparisons (max absolute error 4.44 × 10⁻¹⁴).

Full case specifications, analytical targets, and the historical
interpolation-mask fix live in
[BENCHMARKS.md](validation/BENCHMARKS.md#align-epochs-figure-s19-tables-s6s10).

#### FieldTrip and MNE comparison for Tables S8 and S9

With MATLAB on `PATH` and `FIELDTRIP_ROOT` pointing to the pinned FieldTrip
checkout containing `ft_redefinetrial.m`:

```sh
conda run -n lfptp python -m paper.pd.validation.alignment_replay \
    --archive build/benchmarks/alignment \
    --fieldtrip-root "$FIELDTRIP_ROOT" \
    --comparison-dir build/benchmarks/fixed-windows
```

Verifies the 15 Clip and 25 Stack samples and event-relative time axes against
`mne.Epochs` and `ft_redefinetrial` (omit `--fieldtrip-root` for MNE alone;
omit `--comparison-dir` to verify without saving).

#### Reconciliation of alignment benchmark counts

The **63 boundary cases** in Supplementary Methods S3, Figure S19, and Tables
S6–S10 comprise 60 numerical boundary cases across **39 numerical runs** (each
tested at both sample origins and counted once) plus 3 invalid cue–response
pairing checks:

| Alignment configuration | Numerical boundary cases | Numerical runs | Invalid pairing checks | Table |
| --- | ---: | ---: | ---: | --- |
| Line Up Key Events — percent anchors | 17 | 6 | — | S6 |
| Line Up Key Events — cue–response | 13 | 12 | 3 | S7 |
| Clip Around Event | 12 | 10 | — | S8 |
| Stack Trials | 11 | 7 | — | S9 |
| Stitch Trials | 7 | 4 | — | S10 |
| **Total** | **60** | **39** | **3** | |

Supplementary Methods S3 summarizes 38 runs because an earlier tally omitted
the Table S6 original-timing control (linear time warping disabled; max finite
error 3.03 × 10⁻¹³ a.u., checking Fig. S19B left). Including it yields 39 runs
while leaving all 63 boundary cases, results, and conclusions unchanged
(six-run breakdown in
[BENCHMARKS.md](validation/BENCHMARKS.md#align-epochs-figure-s19-tables-s6s10)).

### Independent validation of time-reversed Granger causality

**Original C1 caveat:** [connectivity_trgc.py](validation/connectivity_trgc.py)
computed its C1 reference by passing the theoretical cross-spectral density
(CSD) through the same state-space solver (order 19) used by TensorPipe,
whereas FieldTrip uses Wilson factorization. At 5 s, P = 6, median MAEs against
that reference (0.0417 TensorPipe vs. 0.1130 FieldTrip) reflect proximity to
that numerical reference rather than general solver superiority.

**Independent VAR(1) benchmark:** [connectivity_trgc_var.py](validation/connectivity_trgc_var.py)
evaluates four stationary bivariate VAR(1) models with independent
unit-variance innovations (uncoupled, A→B, B→A, unequal bidirectional) directly
from analytical coefficients. Solving `P = A P Aᵀ + I` gives reversed model
`B = P Aᵀ P⁻¹` and `R = P − B P Bᵀ`
([Winkler et al., eqs. 27–29](https://arxiv.org/pdf/1509.07636#page=4));
evaluating bivariate [spectral GC](https://doi.org/10.1103/PhysRevE.91.040101)
for both models gives forward minus reversed net GC (A→B positive), whose
full-frequency mean equals `log(R_BB / R_AA)` (also checking conjugate
symmetry, zero uncoupled TRGC, and channel-swap antisymmetry).

Both solvers receive identical CSDs on 0–250 Hz (1 Hz step), scored over
2–95 Hz: exact population CSDs isolate solver error, while 20 shared seeds of
120 s / 500 Hz realizations (239 one-second 50%-overlapping Hann windows) test
finite-record estimation comparing TensorPipe at order 1 (true order) and order
50 (100 ms lag) against FieldTrip Wilson factorization. On population CSDs, max
absolute TRGC error was ≤ 1.45 × 10⁻¹⁵ for both TensorPipe orders and
≤ 1.33 × 10⁻⁴ for FieldTrip (zero for uncoupled). Finite-record median per-seed
MAEs (natural log units):

| Model | TensorPipe, order 1 | TensorPipe, order 50 | FieldTrip Wilson |
| --- | ---: | ---: | ---: |
| Uncoupled | 0.000065 | 0.001834 | 0.003914 |
| A → B | 0.006568 | 0.040341 | 0.055679 |
| B → A | 0.005489 | 0.036983 | 0.056596 |
| Bidirectional | 0.008705 | 0.044934 | 0.060609 |

Order 1 matches the generating process, and the FieldTrip workflow includes
fourfold linear CSD interpolation; these results therefore do not isolate
factorization error alone or generalize to arbitrary processes or patient data.

```sh
# Python-only check (both TensorPipe orders vs. analytical truth)
PYTHONPATH=src conda run -n lfptp python -m paper.pd.validation.connectivity_trgc_var \
    --output build/benchmarks/trgc-var

# Include FieldTrip Wilson factorization (use a fresh destination)
PYTHONPATH=src conda run -n lfptp python -m paper.pd.validation.connectivity_trgc_var \
    --output build/benchmarks/trgc-wilson --fieldtrip-root "$FIELDTRIP_ROOT"
```

Outputs write `scores.csv` and `spectra.csv` (seed 0 is the population input,
excluded from finite-record medians). The MATLAB comparison used
[run_fieldtrip_trgc.m](validation/run_fieldtrip_trgc.m) with MATLAB R2024b and
FieldTrip [`f4be6fca9`](https://github.com/Mojackhak/fieldtrip/tree/f4be6fca98b979ccb48c8f515c3960f928064056)
(`LFPTP_TRGC_MEX_DIR` unset; relative reconstruction tolerance 0.001;
`connectivity/` matches C1 commit
[`7aa6af622`](https://github.com/Mojackhak/fieldtrip/tree/7aa6af622f3f95db0802c14ab07bc52b03b50dad)).

## Manuscript figure index

Synthetic benchmarks use paired noise seeds; clinical cross-tool benchmarks
pair matched channels or pairs across implementations; cohort figures use
channels or pairs nested within participants (endpoint denominators appear in
each figure legend). Run `conda run -n lfptp python -m paper.pd.viz.run_benchmark_viz --list`
to list the 32 registered benchmark PDFs in
[run_benchmark_viz.py](viz/run_benchmark_viz.py); original Illustrator plate
layouts remain outside the repository.

| Figure | Inputs, computation, and assembly | Methods, scripts, and protocol | Exported PDF(s) / spec |
| --- | --- | --- | --- |
| 1 | Main window (A) and Build Tensor, Align Epochs, and Extract Features controls (B–D). | [GUI stages](../../src/lfptensorpipe/gui/stages), [control reference](../../docs/APP_CONTROL_REFERENCE.md). | Application captures |
| 2 | Author-drawn A–G workflow with Lead-DBS anatomical inset and illustrative heatmap. | [Localization](../../src/lfptensorpipe/app/localize), [GUI stages](../../src/lfptensorpipe/gui/stages), [cohort renderer](viz/run_viz.py). | Author schematic + captures |
| 3 | Vendor-import schematic (A), import/repair captures (B–C), gap/peak repair (D), and before/after ECG browser on the same interval (E–F). | [Import](../../src/lfptensorpipe/app/dataset/source_parser.py), [signal repair](../../src/lfptensorpipe/preproc/signal_repair.py), [tutorial](../../docs/tutorial/03-preprocess-and-qc.md). | Schematic + captures |
| 4 | Raw-power boundary masking OFF vs. `Mask BAD/EDGE+Margin(f)` (A–B), aligned periodic tensor across 11 cycles, inspector QC, outlier, and 8 retained cycles (C–G), and retained alpha coherence / high-beta power traces (H–J). | [Masking](../../src/lfptensorpipe/lfp/mask), [epoch reviewer](../../src/lfptensorpipe/app/alignment/inspector_qc.py), [feature plots](../../docs/tutorial/06-extract-features.md). | Application captures |
| 5 | 1–200 Hz FIR isolation (A), 50/100/150 Hz notch attenuation (B), 80 µV stationary QRS ECG example (C; [clarification](#figure-5c-input-clarification)), Multitaper 5 s P=6 spectra (D), 20-seed MAE across 10 metrics × 6 kernels (E), and Morlet 0.3 s raw-power masking heatmap (F). | [Filter](validation/BENCHMARKS.md#filter-ground-truth-validation-figures-5ab-and-s11), [ecg_examples.py](validation/ecg_examples.py), [Build Tensor](validation/BENCHMARKS.md#build-tensor-synthetic-benchmarks-figures-5df-and-s13s18), [raw_power_masking_phases.py](validation/raw_power_masking_phases.py). | 5A: `fig5_filter_f3_compact.pdf` (`fig5_filter_f3_compact`); 5B: `fig5_fir_notch_compact.pdf` (`fig5_fir_notch_compact`); 5C: `ecg_waveforms_psd.pdf`; 5D: `fig5_representative_curves.pdf` (`fig5_panels`); 5E: `synthetic_overview_mae_all6_settings.pdf` (`supp_s5_mae_all6`); 5F: `spectral_tfr_morlet_fwhm0p3s_mask_heatmap.pdf` |
| 6 | Clinical beta/aperiodic agreement for Multitaper 5 s, P=6 (A: Pearson r, Lin's CCC, MAE) and five-montage benchmark for BAD/ECG burden, spectral shifts, contact ranking, and connectivity (B–F). | [Clinical benchmark](validation/BENCHMARKS.md#clinical-cross-vendor-build-tensor-benchmark-figures-6a-s21s23), [reref_stats.py](validation/reref_stats.py), [montage notes](#interpretation-and-limitations-of-the-multi-montage-benchmark). | 6A: `clinical_overview_beta_agreement_multitaper_5s_p6.pdf` (`clinical_overview_multitaper`); 6B–E: `fig6_reref_spectral_summary.pdf`, 6F: `fig6_reref_connectivity_summary.pdf` (`reref_fig6_main`) |
| 7 | Medication Off/On spectra and scalar contrasts (A–G, multitaper) and Stand/Walk spectra and scalar contrasts (H–N, Morlet) using band-specific robust models. | [run_viz.py](viz/run_viz.py), [run_scalar.R](stats/run_scalar.R). | `run_viz.py` sections `med`, `motor` |
| 8 | Gait cycle (A–F: anchors 0/18/50/68/100%, 50% left-hemisphere shift, normalized periodic power and wPLI with exploratory `rlmer` bars) and U-turn (G–I: four 0.5 s windows on 0–2 s axis, Pre-centered wPLI, gamma contrasts). | [preproc/core.py](preproc/core.py), [cycle_trace_export.py](preproc/cycle_trace_export.py), [interval fit](stats/run_cycle_interval_fit.R), [interval postprocess](stats/run_cycle_interval_postprocess.R), [run_viz.py](viz/run_viz.py). | `run_viz.py` sections `cycle`, `turn` |

| Supp. Fig. | Inputs, computation, and assembly | Methods, scripts, and protocol | Exported PDF(s) / spec |
| --- | --- | --- | --- |
| S1 | Vendor-import dialogs, paired-marker synchronization, clock fit, and reference reset. | [Import tutorial](../../docs/tutorial/01-setup-and-import.md), [clock fit](../../src/lfptensorpipe/io/sync/core.py). | Application captures |
| S2 | Record-information and configuration-path dialogs. | [Main window reference](../../docs/reference/01-main-window-and-dataset.md). | Application captures |
| S3 | User-label and atlas 3D localization workflows. | [Localization tutorial](../../docs/tutorial/02-localize.md), [localization source](../../src/lfptensorpipe/app/localize). | Application captures |
| S4 | Signal-repair, filter, and ECG controls in Preprocess. | [Preprocessing controls](../../docs/reference/03-preprocess-signal.md). | Application captures |
| S5 | Video/event review, before/after PSD, and time–frequency QC display (synthetic gait demo available). | [Preprocess tutorial](../../docs/tutorial/03-preprocess-and-qc.md), [gait synth](../../demo/gait_synth/generate_gait_demo.py). | Application captures |
| S6 | Raw Power and Periodic/Aperiodic panels and advanced settings. | [Build Tensor controls](../../docs/reference/04-build-tensor.md), [example configs](../../demo/configs/tensor). | Application captures |
| S7 | Percent-anchor and epoch-QC settings. | [Alignment tutorial](../../docs/tutorial/05-align-epochs.md), [inspector QC](../../src/lfptensorpipe/app/alignment/inspector_qc.py). | Application captures |
| S8 | Feature plot settings and CLI export/replay diagram. | [Feature tutorial](../../docs/tutorial/06-extract-features.md), [CLI replay](../../docs/cli/02-export-and-replay.md). | Capture + schematic |
| S9 | Drift-by-duration grid (A) and paired-marker offset vs. offset+drift spectral error on 16/25 Hz dual-beta signals (B–C). | [Sync protocol](validation/BENCHMARKS.md#clock-synchronization-figure-s9), [sync_stats.py](validation/sync_stats.py). | S9A: `validation-sync-validation_figure-drift_heatmap_main.pdf` (`supp_s9_sync_drift`); S9B–C: `validation-sync-validation_figure-dual_beta_{psd,peak_shift}.pdf` (`supp_s9_sync_peaks`) |
| S10 | Synthetic packet-gap interpolation (A–C) and single-sample peak repair / Gibbs ringing (D–F). | [Signal repair protocol](validation/BENCHMARKS.md#signal-repair-validation-figure-s10), [gap](validation/signal_repair_gap_validation.py), [peak](validation/signal_repair_peak_validation.py). | `gap_{waveform_example,raw_power_mae_mean,beta_diff_mae}.pdf`, `peak_{waveform_example,filtered_ringing_example,beta_diff_mae}.pdf` |
| S11 | Band-pass agreement vs. FieldTrip (A–D), BAD-isolated FIR notches (E), implementation checks (F), and line-noise removal (G–H). | [Filter protocol](validation/BENCHMARKS.md#filter-ground-truth-validation-figures-5ab-and-s11), [filter_config.py](validation/filter_config.py), [MATLAB runner](validation/matlab/run_filter_references.m), [filter_figures](validation/filter_figures). | A–D: `bandpass_{waveforms,psd,response_error,sample_alignment}.pdf`; E: `filter_f3_boundary_isolation.pdf` (`supp_s3_filter_f3`); F: `implementation_error.pdf`; G–H: `line_noise_method_waveforms_psd.pdf`, `line_noise_statistics.pdf` |
| S12 | Template, SVD, and Perceive parameter grids (A–C) and extra-correction / missed-beat examples (D–E). | [ECG protocol](validation/BENCHMARKS.md#ecg-validation-figures-5c-and-s12), [ecg_heatmap_stats.py](validation/ecg_heatmap_stats.py), [ecg_heatmap_viz.py](validation/ecg_heatmap_viz.py), [ecg_examples.py](validation/ecg_examples.py). | A–C: `ecg_{template,svd,perceive}_heatmap.pdf`; D–E: `ecg_false_correction_example.pdf`, `ecg_missed_r_example.pdf` |
| S13 | Steady-state spectra and band PSI for remaining 6 Multitaper 5 s P=6 metrics (A) and all 10 short-Morlet metrics (B). | [Build Tensor protocol](validation/BENCHMARKS.md#build-tensor-synthetic-benchmarks-figures-5df-and-s13s18), [overview renderer](validation/synthetic_build_tensor_overview_viz.py). | A: `synthetic_overview_steady_mt5s_p6_remaining6.pdf` (`supp_s5_steady_mt5s_remaining6`); B: `synthetic_overview_steady_morlet_0p3s.pdf` (`supp_s6_steady`) |
| S14 | Frequency-wise seed mean ± SEM MAE and low/high-beta PSI summaries (Morlet vs. Multitaper). | [Build Tensor protocol](validation/BENCHMARKS.md#build-tensor-synthetic-benchmarks-figures-5df-and-s13s18), [overview renderer](validation/synthetic_build_tensor_overview_viz.py). | `synthetic_overview_frequency_mae_canonical.pdf` (`supp_s6_freq_mae`) |
| S15 | Knee and fixed-floor periodic spectra vs. truth/comparator (A) and paired aperiodic parameter errors across three modes (B). | [SpecParam protocol](validation/BENCHMARKS.md#specparam-time-resolved-recovery-figures-s15s16), [specparam_score.py](validation/specparam_score.py), [specparam_aperiodic.py](validation/specparam_aperiodic.py). | `synthetic_overview_specparam_modes_{periodic,aperiodic}.pdf` (`supp_s7_specparam`) |
| S16 | Prefit smoothing ablation (A: spectra; B–C: 20-seed recovery, peak shape, and transition timing across 4 policies × 4 kernels). | [SpecParam protocol](validation/BENCHMARKS.md#specparam-time-resolved-recovery-figures-s15s16), [specparam_smoothing_seed.py](validation/specparam_smoothing_seed.py). | `synthetic_overview_specparam_smoothing_{psd,recovery,tradeoff}.pdf` (`supp_s8_specparam_smoothing`) |
| S17 | Known dual-carrier packet train with SNR step (A) and event F1, duration bias, short-transient detections, and baseline/transferred/recalculated P75 occupancy bias across 4 estimators (B). | [Burst protocol](validation/BENCHMARKS.md#burst-ground-truth-validation-b4-figure-s17), [burst_benchmark.py](validation/burst_benchmark.py), [burst_viz.py](validation/burst_viz.py). | `burst_waveform_truth.pdf`, `burst_detection_snr_transition.pdf` |
| S18 | Periodic/coherence/PSI leakage maps (A), Hilbert IIR boundary example (B), and OFF/ON maxima across 48 tensor conditions + 4 SpecParam pre-fit diagnostics (C; plotting floor `1e-13`, requiring finite OFF/ON pairs and both finite edge margins for raw power). | [Masking protocol](validation/BENCHMARKS.md#contamination-masking-benchmarks-20-phases-figures-5f-and-s18), [overview renderer](validation/synthetic_build_tensor_overview_viz.py). | A–B: `synthetic_overview_masking_{heatmaps,burst_iir}.pdf` (`supp_s18_masking_examples`); C: `synthetic_overview_masking_summary.pdf` (`supp_s9_masking`) |
| S19 | Five alignment modes in fixture order `stitch_trials` (A), `line_up_key_events` (B), `clip_around_event` (C), `stack_trials` (D), and `cue_response` (E) on a 500 Hz / 24 ms clock (half-open BAD boundaries). | [Synthetic checks](#synthetic-checks), [protocol](validation/BENCHMARKS.md#align-epochs-figure-s19-tables-s6s10), [alignment_viz.py](validation/alignment_viz.py), [warpers](../../src/lfptensorpipe/lfp/warp). | `stitch_trials_mapping.pdf`, `alignment_cycle_mapping.pdf`, `clip_around_event_mapping.pdf`, `stack_trials_mapping.pdf`, `cue_response_mapping.pdf` |
| S20 | Study-hardware 60 s runtime scaling (3 repeats) across metrics, CPU slots, sample rate, hop, frequency step, and method. | [Runtime protocol](validation/BENCHMARKS.md#build-tensor-runtime-benchmark-figure-s20), [build_tensor_runtime_viz.py](validation/build_tensor_runtime_viz.py). | `runtime_metrics_60s.pdf`, `runtime_cpu_scaling.pdf`, `runtime_parameter_scaling.pdf` |
| S21 | Vendor-stratified clinical channel/pair MAE and SpecParam fit-QC agreement for both kernels. | [Clinical protocol](validation/BENCHMARKS.md#clinical-cross-vendor-build-tensor-benchmark-figures-6a-s21s23), [clinical_build_tensor_viz.py](validation/clinical_build_tensor_viz.py). | `clinical_overview_mae_{morlet_0p3s,multitaper_5s_p6}.pdf` (`clinical_overview_morlet`, `clinical_overview_multitaper`) |
| S22 | Clinical frequency-wise MAE by vendor and kernel. | [Clinical protocol](validation/BENCHMARKS.md#clinical-cross-vendor-build-tensor-benchmark-figures-6a-s21s23), [clinical_build_tensor_viz.py](validation/clinical_build_tensor_viz.py). | `clinical_overview_frequency_mae_{morlet_0p3s,multitaper_5s_p6}.pdf` (`clinical_overview_morlet`, `clinical_overview_multitaper`) |
| S23 | Short-Morlet clinical beta/aperiodic agreement scatter (matching Figure 6A definitions). | [Clinical protocol](validation/BENCHMARKS.md#clinical-cross-vendor-build-tensor-benchmark-figures-6a-s21s23), [clinical_build_tensor_viz.py](validation/clinical_build_tensor_viz.py). | `clinical_overview_beta_agreement_morlet_0p3s.pdf` (`clinical_overview_morlet`) |
| S24 | Controlled case-reference and re-referenced FIF slices (A: ECG residual; B: EMG bursts; C: spectrograms). | [reref_artifact_viz.py](validation/reref_artifact_viz.py). | `fig0a_case_ecg_examples.pdf`, `fig0b_case_emg_waveforms.pdf`, `fig0c_case_emg_spectrograms.pdf` |
| S25 | Peak beta channel selection on Direct (A: SceneRay A–C, PINS) and 55–75 Hz floor, spectral agreement, and raw beta shifts (B–E). | [reref_stats.py](validation/reref_stats.py), [reref_viz.py](validation/reref_viz.py), [montage notes](#interpretation-and-limitations-of-the-multi-montage-benchmark). | `fig2_spectral_profiles_and_specparam.pdf`, `fig3_spectral_floor_and_agreement.pdf` (`reref_supp_s14`) |
| S26 | Within- and cross-hemisphere connectivity across five montages (mean ± SEM). | [reref_viz.py](validation/reref_viz.py). | `fig5_connectivity_spectra.pdf`, `fig4_connectivity_reference_and_zerolag.pdf` (`reref_supp_s14`) |
| S27 | Low-/high-beta native Burst rate (Hz), duration (ms), and occupancy (%) by montage. | [reref_viz.py](validation/reref_viz.py). | `fig6_burst_stability.pdf` (`reref_supp_s14`) |
| S28 | Single-participant OFF/ON SNr/STN burst maps (A), high-beta power and low-beta burst metrics (B–E), and low-beta `|ImCoh|`/wPLI/ciPLV + delta TRGC contrasts (F–M). | [examples/med/workflow.py](examples/med/workflow.py), [run_viz.py](viz/run_viz.py), [run_scalar.R](stats/run_scalar.R). | `run_viz.py` section `med` |
| S29 | Stand/Walk raw low-beta power (A) and high-beta burst rate/duration (B–C). | [run_viz.py](viz/run_viz.py), [run_scalar.R](stats/run_scalar.R). | `run_viz.py` spec `motor_single_scalar` |
| S30 | Inter-rater agreement: BAD duration/Dice excluding inherited BAD (A; empty masks give Dice = 1), epoch key agreement (B; `(144+30+32)/(146+31+32) = 206/209 = 98.56%`), six STN contrasts in SE units (C), and four paired STN endpoints (D). | [QC protocol](validation/BENCHMARKS.md#inter-rater-agreement-figure-s30), [reviewer_agreement.py](validation/reviewer_agreement.py), [reviewer_agreement_viz.py](validation/reviewer_agreement_viz.py). | `qc_bad_span_duration_diff.pdf`, `qc_epoch_agreement.pdf`, `qc_fig7_rlmer_forest.pdf`, `qc_primary_endpoints_scatter.pdf` |
| S31 | Percent-anchor settings (A) and contralateral-aligned traces of periodic gamma, theta coherence (`atanh(C)` before normalization/shift), low-beta ciPLV, and high-beta `|ImCoh|` (B–E) with exploratory `rlmer` bars. | [specs.py](specs.py), [cycle_trace_export.py](preproc/cycle_trace_export.py), [interval fit](stats/run_cycle_interval_fit.R), [interval postprocess](stats/run_cycle_interval_postprocess.R), [run_viz.py](viz/run_viz.py). | `run_viz.py` specs `cycle_single_trace_shift`, `cycle_double_trace_shift` |
| S32 | U-turn Clip settings (A–B), SNr–STN wPLI phase spectra and gamma trace (C–D), and ciPLV map, gamma trace, and phase contrasts across Pre/Onset/Offset/Post (E–G). | [run_viz.py](viz/run_viz.py), [run_scalar.R](stats/run_scalar.R). | `run_viz.py` section `turn` |

## Supplementary table index

| Table | Source and calculation | How to check it |
| --- | --- | --- |
| S1 | Participant availability across six analysis columns. | Compare counts against [Verifying the cohort tables](#verifying-the-cohort-tables). |
| S2 | Six bipolar contact pairs per participant. | Compare midpoint rules in Methods S4.1 and [anat.py](anat/anat.py). |
| S3 | Sustained vs. dynamic kernels, alignment, and feature reduction settings. | [Cohort analysis settings](#cohort-analysis-settings) and [TRGC lag conversion](../../src/lfptensorpipe/lfp/connectivity/lag.py). |
| S4 | Vendor exports, metadata, and event files consumed per parser. | [Medtronic](../../src/lfptensorpipe/io/medtronic), [PINS](../../src/lfptensorpipe/io/pins), [SceneRay](../../src/lfptensorpipe/io/sceneray). |
| S5 | Six public imports checked against source exports (voltage, rate, samples, gap IoU, events). | [Public replay](#table-s5-from-the-public-recordings) and [import_replay.py](validation/import_replay.py). |
| S6 | Percent-anchor duration, tolerance, missing/ambiguous anchors, and BAD boundaries. | [event_anchored_linear.py](../../src/lfptensorpipe/lfp/warp/event_anchored_linear.py), [alignment protocol](validation/BENCHMARKS.md#align-epochs-figure-s19-tables-s6s10). |
| S7 | Cue–response reaction-time bounds, eligibility, invalid pairings, and native-center interpolation. | [event_anchored_linear.py](../../src/lfptensorpipe/lfp/warp/event_anchored_linear.py), [alignment protocol](validation/BENCHMARKS.md#align-epochs-figure-s19-tables-s6s10). |
| S8 | Clip onset/offset pieces, support, BAD rejection, and fixed-window MNE/FieldTrip check. | [pad_concat.py](../../src/lfptensorpipe/lfp/warp/pad_concat.py), [fixed-window command](#fieldtrip-and-mne-comparison-for-tables-s8-and-s9). |
| S9 | Stack intervals, linear ramp, time axis, NaNs, and fixed-window MNE/FieldTrip check. | [stack.py](../../src/lfptensorpipe/lfp/warp/stack.py), [fixed-window command](#fieldtrip-and-mne-comparison-for-tables-s8-and-s9). |
| S10 | Stitch interval union, 0.720 s seam, and per-piece interpolation. | [concat.py](../../src/lfptensorpipe/lfp/warp/concat.py), [alignment protocol](validation/BENCHMARKS.md#align-epochs-figure-s19-tables-s6s10). |
| S11 | 2,320 analytical comparisons across 20 seeds (ordinary, native Clip/Stitch, native Burst) at `1e-12` tolerance. | [extract_features_benchmark.py](validation/extract_features_benchmark.py), [Table S11 protocol](validation/BENCHMARKS.md#extract-features-table-s11). |
| S12 | Within-OS and cross-OS maxima across 3 operating systems × 3 paradigms × 2 repeats. | [Application source](#code-for-the-manuscript), [Table S12 run comparisons](#table-s12-run-comparisons), [compare_runs_fast.py](validation/compare_runs_fast.py), [cli_compare.py](../../src/lfptensorpipe/app/cli_compare.py). |
| S13 | Curated software-capability comparison table. | Verify cited publications/docs, distinguishing native features from external dependencies. |
| S14 | Pipeline stage attribution to algorithms, wrappers, platform code, and persisted outputs. | [Application stages](../../src/lfptensorpipe/app), [signal methods](../../src/lfptensorpipe/lfp), and table citations. |

## Cohort analysis settings

For Figures 7–8 and S28–S32, read these settings alongside Supplementary
Methods S4 and Table S3. The 15 participants contributed 46 SceneRay recordings
(15 sitting OFF, 9 sitting ON, 15 gait, and 7 standing).

### Signal preparation

- **Signal repair ([signal_repair.py](../../src/lfptensorpipe/preproc/signal_repair.py)):**
  conditional autoregressive interpolation for eligible gaps up to 5 samples
  (common gap mask across channels); isolated single-sample peak detection via
  0.2 s running median, 1 s local residual z-score (`|z| > 5`), and linear
  interpolation.
- **Filtering and CleanLine ([filter.py](../../src/lfptensorpipe/preproc/filter.py)):**
  1 Hz zero-phase FIR high-pass (no low-pass cutoff), followed by CleanLine
  searching **±1 Hz** around **41.84, 83.68, 125.52, and 167.36 Hz** on all 46
  recordings (the 50/100/150 Hz targets in Figure 5B belong only to the
  synthetic filter benchmark). Build Tensor applied no additional notch
  interpolation, and the cohort pipeline ran without a separate ECG removal
  step.

| CleanLine parameter | Cohort setting |
| --- | --- |
| Window length and overlap | 4 s and 50% |
| Frequency estimation | Continuous multitaper F-test search, 2 Hz bandwidth |
| Significance threshold | 0.01 (every channel) |
| Adaptive subtraction | `limit_over_subtraction` enabled, 10 Hz background radius, 1 Hz background bandwidth |

### Artifact review and masking

- **Automatic QC proposals:** regular grid of non-overlapping 1 s windows plus
  an end-aligned remainder window; AutoReject random search with seed 42.
  Proposals used **1.5× the channel threshold for 45 recordings** (Methods
  S4.2) and **3.0× for one gait recording**. Both QC raters independently
  reviewed the same proposals.
- **Boundaries:** filtering isolated valid segments at `BAD` boundaries
  (`EDGE_filter` off); Finish marked physical ends with `EDGE`; Build Tensor
  applied `Mask BAD/EDGE+Margin(f)` using each kernel's support on both sides.
  Disabling whole-epoch `BAD` rejection for stitched states (Table S3) kept
  tensor-level masks active.
- **SpecParam support and effective hops:** each fit required valid support
  across the full 1–80 Hz input spectrum
  ([periodic_aperiodic_compute.py](../../src/lfptensorpipe/app/tensor/runners/periodic_aperiodic_compute.py)),
  yielding per-side margins of 2.50 s (sitting) and 2.53–2.54 s (gait/standing,
  including six frames per side for the 13-frame median). Rounded to whole
  samples, saved effective hops were 250.96 ms (sitting) and 23.88–26.17 ms
  (gait/standing).

### Tensor settings

- **TRGC:** the requested 100 ms lag yielded model order 15 (102.74 ms) on the
  2–75 Hz sitting grid and order 14 (98.59 ms) on the 4–75 Hz motor grid; the
  separate 50 ms parameter grouped analysis windows by length.
- **Burst ([grid.py](../../src/lfptensorpipe/lfp/burst/grid.py)):** order-4
  zero-phase Butterworth IIR filter, boundary isolation, 10% Hilbert edge
  tolerance, and 2-cycle minimum using band center frequency. All 979
  channel-specific 75th-percentile thresholds transferred from sitting `OFF` to
  sitting ON, gait, and standing matched their corresponding OFF values (match
  `thresholds_used` in `tensor/burst/lfptensorpipe_log.json` by participant,
  channel, and frequency limits because sitting and motor band lists differ).

### From epochs to statistical observations

| Analysis | How observations entered the analysis |
| --- | --- |
| Medication | All available finite channel/pair observations (15 participants OFF; 9 paired OFF/ON for local power). |
| Standing and walking | Standing came from gait recordings alone (7 participants), a separate standing recording alone (1), or both (6), pooled via duration-weighted native sufficient statistics in `merge/core.py` before modeling. |
| Gait cycle | Epoch review retained 115/146 eligible cycles. [cycle_trace_export.py](preproc/cycle_trace_export.py) filled gaps by circular linear interpolation, smoothed with circular LOWESS over 5% of a 500-sample cycle, and averaged five-sample blocks into 100 bins centered at 0.5%, 1.5%, …, 99.5%. |
| U-turn | Pooled 28 left and 3 right turns across four Clip phases (6 recordings had left turns only; 4 had both). The 32 Stack epochs contributed only to the inter-rater audit. |

- **Feature reduction and aggregation:** Extract Features integrates valid
  intervals trapezoidally (using [piecewise_native.py](../../src/lfptensorpipe/app/features/piecewise_native.py)
  on separate native fragments for Clip and Stitch). Raw and periodic power are
  reduced in dB and stored in linear units; connectivity is reduced on its
  native scale; Burst uses native intervals with duration-weighted geometric
  mean amplitude (`log10` of threshold multiple in plots). Native Burst
  `occupancy-scalar` tables store percentages (preserving zeros; legacy
  `occupation-scalar` tables retain their stored values). [preproc/core.py](preproc/core.py)
  averages repeated epochs within participant, channel/pair, band, phase, and
  laterality (`ddof=1` for `std`/`var` in [aggregate.py](preproc/aggregate.py))
  before applying [model-scale transforms](specs.py) (e.g., `atanh(C)` for
  coherence).
- **Statistical inference:** [run_scalar.R](stats/run_scalar.R) fits `rlmer`
  (`DAStau`) and `lmer` (`REML`), applying Tukey adjustment to phase contrasts
  within each metric, band, and region (no further adjustment across metrics,
  bands, or regions). Exploratory gait-cycle interval bars
  ([run_cycle_interval_fit.R](stats/run_cycle_interval_fit.R),
  [run_cycle_interval_postprocess.R](stats/run_cycle_interval_postprocess.R))
  require unadjusted pointwise `rlmer` `p < 0.05` across at least five
  consecutive same-sign 1% bins (missing bin centers break a run; circular
  joining occurs only across 99.5%–0.5%; `lmer` provides a sensitivity check).

### Verifying the cohort tables

Supplementary Table S1 counts unique participants; figure legends give
endpoint-specific denominators (which can be lower per metric, region, or
channel pair):

| S1 column | Criterion | Participants |
| --- | --- | ---: |
| Sit | Eligible sitting OFF recording | 15 |
| Stand / Walk | Finite periodic power in the corresponding state | 13 / 14 |
| Turn | Periodic power available for at least one turn phase | 10 |
| Cycle | Eligible contralaterally aligned periodic trace | 13 |
| Med | Finite periodic power in both sitting OFF and ON | 9 |

In Table S2, midpoint labels denote SNr alone, STN alone, both (`Mid`), or
neither (`EXT`); a missing label indicates unknown membership.

### Cohort analysis scripts

All publication figures follow [PLOT_PARAMETERS.md](PLOT_PARAMETERS.md). On
your own data, paths under `{project}/summary/...` follow the CLI/GUI layout:

| Stage | Script(s) | Inputs → outputs |
| --- | --- | --- |
| Merge | [merge/core.py](merge/core.py), [merge/features.py](merge/features.py) | `derivatives/lfptensorpipe/sub-*/.../features/**/*.pkl` + [specs.py](specs.py) → `{project}/summary/table/{name}/*.{pkl,xlsx}`. |
| Preprocessing | [preproc/core.py](preproc/core.py), [preproc/aggregate.py](preproc/aggregate.py), [preproc/features.py](preproc/features.py) | Merged tables → `*_summary`, `*_trans`, `*_normalized`, `*_shift` tables. |
| Cycle trace export | [preproc/cycle_trace_export.py](preproc/cycle_trace_export.py) | Shifted cycle traces → `cycle/preprocessed/cycle_trace_{long,parameters}.csv`. |
| Anatomy | [anat/anat.py](anat/anat.py) | `sub-*/sit/localize/channel_representative_coords.pkl` → `{project}/summary/cohort/channel_coords.csv`. |
| Medication example | [examples/med/workflow.py](examples/med/workflow.py) | Private burst tensor → Figure S28A (`log10` burst raster, 60–120 s). |
| Statistics | [stats/emm.R](stats/emm.R), [stats/run_scalar.R](stats/run_scalar.R) | `*scalar_summary_trans.xlsx` (`--project-root`, `--jobs`) → `input_band.xlsx`, `model_omnibus.csv`, `*_emm.csv`, `*_tukey.csv`. |
| Cycle intervals | [stats/run_cycle_interval_fit.R](stats/run_cycle_interval_fit.R), [stats/run_cycle_interval_postprocess.R](stats/run_cycle_interval_postprocess.R) | `cycle_trace_long.csv` → `cycle/interval/cycle_timepoint_*.csv`. |
| Visualization | [viz/visualpaper.py](viz/visualpaper.py), [viz/defaults.py](viz/defaults.py), [viz/run_viz.py](viz/run_viz.py), [viz/run_benchmark_viz.py](viz/run_benchmark_viz.py) | Preprocessed/benchmark tables → transparent 600 dpi vector PDFs (`VIZ_SPECS` / `BENCHMARK_VIZ_SPECS`). |

## Methodological clarifications and clinical summaries

### Improvements in data retention from v0.1 to v0.4

Both the v0.1 and v0.4 analyses used the same retrospective cohort of 15
participants and underlying recordings. In v0.1, removing contaminated segments
before import and concatenating the remainder fragmented behavioral events and
introduced extra spectral edge boundaries. Reprocessing in v0.4 introduced four
workflow changes: (1) reversible signal repair of brief packet dropouts and
isolated spikes, (2) continuous-timeline BAD-isolated filtering with
frequency-dependent `BAD/EDGE+Margin(f)` masking, (3) paradigm-specific
spectral kernels (multitaper for sustained states, short Morlet for dynamic
motor paradigms), and (4) explicit epoch eligibility and rule-assisted QC on
preserved event boundaries.

| Analysis | v0.1 workflow | v0.4 workflow | Change |
| --- | ---: | ---: | ---: |
| **Total cohort** | **15** | **15** | **—** |
| Resting medication-OFF | 14 | 15 | +1 |
| Paired medication-OFF/ON | 7 | 9 | +2 |
| Standing — raw power and burst occupancy | 14 | 14 | — |
| Walking — raw power and burst occupancy | 14 | 15 | +1 |
| Standing — periodic power | 14 | 13 | −1 |
| Walking — periodic power | 14 | 14 | — |
| Gait cycle — local features | 13 | 13 | — |
| Gait cycle — SNr–STN connectivity | 9 | 9 | — |
| U-turn — local feature availability | 6 | 10 | +4 |
| U-turn — SNr–STN connectivity | 5 | 7 | +2 |
| U-turn — retained epochs | 18 | 31 | +13 |

Values count unique participants except the final row (epochs). Paired
medication availability requires eligible OFF and ON data; local U-turn
availability requires valid periodic power in at least one phase; connectivity
additionally requires eligible SNr–STN pairs. Because v0.4 SpecParam enforces
valid full-range support, pre-fit smoothing margins, and `R² ≥ 0.6`, a
recording can retain raw power and burst occupancy while losing periodic power
eligibility (accounting for standing periodic power decreasing from 14 to 13).
These aggregate counts reflect combined workflow effects rather than any single
step; participant-level clinical recordings remain access-controlled.

### Interpretation of connectivity benchmark accuracy

Figure 5E separates numerical agreement between implementations from estimation
error relative to the pre-windowed generating process. Medians of 20 per-seed
MAEs on coupled C1 records (Multitaper 5 s, P = 6; 2–95 Hz, 94 bins; FieldTrip
comparator):

| Metric | TensorPipe vs. population target | FieldTrip vs. population target | Between implementations |
| --- | ---: | ---: | ---: |
| Coherence magnitude | 0.2824 | 0.2817 | 0.0021 |
| PLV | 0.6685 | 0.6663 | 0.0046 |
| wPLI | 0.6588 | 0.6569 | 0.0067 |

Independent-channel controls quantify the positive finite-sample floor: at
16 Hz before the switch, median PLV was 0.713 for independent channels vs.
0.898 for coupled channels with 5 s multitapers (vs. 0.394 independent PLV with
0.3 s Morlet). Because each 5 s window combines overlapping samples and taper
cross-products before phase normalization, those 2,501 time points are not
independent observations, contributing finite-sample bias alongside variance
and smoothing effects ([Vinck et al., 2010](https://doi.org/10.1016/j.neuroimage.2010.01.073);
[Vinck et al., 2011](https://pubmed.ncbi.nlm.nih.gov/21276857/)).

Median within-seed coupling-switch changes (After minus Before; expected
decrease at 16 Hz, increase at 25 Hz) for TensorPipe (Multitaper 5 s, P = 6):

| Metric | Change at 16 Hz | Decrease | Change at 25 Hz | Increase |
| --- | ---: | ---: | ---: | ---: |
| Coherence magnitude | −0.1631 | 16/20 | +0.1425 | 20/20 |
| PLV | −0.1288 | 14/20 | +0.1341 | 18/20 |
| wPLI | −0.1272 | 16/20 | +0.0896 | 17/20 |

After [C1 scoring](validation/BENCHMARKS.md#c1-connectivity-benchmark-figures-5de-s13s14),
select `setting == "multitaper_5s_p6"` in each metric's `data/` directory
(`seed_mae.csv` grouped by `comparison`; `seed_bands.csv` pairing Before/After
by seed and region; coherence uses `coherence_` prefix and `coherence` /
`null_floor` columns; estimator and reference in
[connectivity_undirected.py](validation/connectivity_undirected.py)).

### Interpretation and limitations of the multi-montage benchmark

Figures 6B–F and S24–S27 analyze **four participants** (3 SceneRay, 1 PINS),
each contributing two segments per montage (4 reconstructed-vs-Direct pairings
per participant = 16 non-independent comparisons; 1 Direct retest pair per
participant; PINS segments came from one acquisition per montage). Acquisition
order and temporal drift may contribute to montage differences, and four
participants cannot establish manufacturer effects or a universal reference
choice.

Band means in [reref_stats.py](validation/reref_stats.py) use half-open
`[lo, hi)` bins on the 0.5 Hz grid (75 Hz included for γ and the 55–75 Hz floor;
β is `[13, 35)`); PSI and Burst retain native band edges. Signed TRGC follows
pair orientation, and a TRGC time column is valid if any pair/frequency cell is
finite (valid duration uses that tensor's time step).

| Comparison with Direct | Highest raw β channel matches | Participants matching in all comparisons | Finite periodic β channel comparisons |
| --- | ---: | ---: | ---: |
| Direct retest | 4/4 | 4/4 | 24/24 |
| Far → Bip | 16/16 | 4/4 | 96/96 |
| Case → Bip | 8/16 | 2/4 | 88/96 |

Ranking is over the six shared bipolar channels (not individual stimulation
contacts). For Case → Bip, two participants matched on all pairings and two on
none.

**SpecParam coverage** (retained fixed-mode fits with `R² ≥ 0.6` divided by
valid raw-power cells at the first output frequency; median segment-level
percentages):

| Montage | All participants (8 segments) | SceneRay subset (6 segments) | Segments receiving ECG SVD |
| --- | ---: | ---: | ---: |
| Direct | 98.2% | 95.8% | 1/8 |
| Far → Bip | 82.2% | 77.0% | 1/8 |
| Case → Bip | 67.4% | 45.9% | 1/8 |
| Far Orig | 97.3% | 93.5% | 0/8 |
| Case Orig | 100.0% | 100.0% | 8/8 |

Median periodic β differences from Direct were −0.32 dB (Far → Bip) and
−0.54 dB (Case → Bip) across unequal finite supports; high fit retention alone
does not certify artifact-free signals.

- **Noise floor:** the +3.01 dB expectation assumes equal uncorrelated channel
  noise matching Direct; observed median 55–75 Hz shifts were +2.41 dB
  (Far → Bip) and +3.10 dB (Case → Bip) with inter-recording variability.
- **Burst thresholds (Figure S27):** Figure S27 recomputed the 75th percentile
  within each segment, channel, and band (two-cycle minimum), so similar
  occupancy/rate/duration under relative thresholds do not imply equal absolute
  amplitudes. By contrast, the clinical cohort (Table S3) transfers sitting-OFF
  thresholds across conditions (see Figure S17).

### Table S12 run comparisons

Supplementary Table S12 reports the maximum differences across 18 clinical
runs covering 3 paradigms (gait cycle, sitting OFF, sitting ON) × 3 operating
systems (macOS, Windows, Ubuntu) × 2 repeats. The [application source](#code-for-the-manuscript)
is public. The clinical runs are outside the public dataset. The comparator in
[compare_runs_fast.py](validation/compare_runs_fast.py) and
[cli_compare.py](../../src/lfptensorpipe/app/cli_compare.py) checks accepted
generations, feature definitions, and coverage.

- **Pairing (18 total):** per paradigm, 3 within-OS pairs (run 1 vs. 2) and 3
  cross-OS pairs (run 1 vs. 1, reference first: macOS–Windows, macOS–Ubuntu,
  Windows–Ubuntu; `--cross-os` allows differing project roots).
- **Metrics:** fixed-floor SpecParam estimates were used for periodic power and
  aperiodic parameters; the other ten metrics kept their original estimates.

| Table S12 column | Calculation |
| --- | --- |
| Within OS / across OS, all outputs | Maximum absolute cell difference across scalar features, tensors, traces, and spectra. |
| Across OS, features by paradigm | Maximum absolute difference among scalar features for the named paradigm (bounded by across-OS all outputs). |
| Across OS, features, relative | Maximum of `|diff| / |ref|` over all nonzero reference scalar features across paradigms. |

All within-OS maxima are zero; among the ten non-SpecParam metrics, the largest
cross-OS absolute difference is 6.21 × 10⁻⁸ (`ciPLV`, all outputs). To compare
two runs on your own [CLI](../../docs/cli/01-run-and-schemas.md) outputs, pass
`--reference`, `--candidate`, and a fresh `--output-json` to
`compare_runs_fast.py` (trusted runs only, as it reads pickled tables).

### Clinical SpecParam QC agreement convention

In the clinical cross-vendor benchmark (Figure S21,
[BENCHMARKS.md](validation/BENCHMARKS.md#clinical-cross-vendor-build-tensor-benchmark-figures-6a-s21s23)),
LFP-TensorPipe and FieldTrip SpecParam pass/fail decisions are paired on
`mask_specparam`. When both tools always pass (or always fail) across a
nonempty eligible set, observed and expected agreement both equal 1 and
standard Cohen's κ evaluates to `0/0`. By benchmark convention, such channels
are assigned **κ = 1.0** (`NaN` if no eligible paired times exist). In the
Multitaper clinical results, 13 of 24 channels passed 100% of eligible times in
both tools, yielding a median κ of **1.0** across all 24 channels and
**0.315794** across the remaining 11 channels where standard κ is finite.

### Figure 5C input clarification

Figure 5C (`ecg_waveforms_psd.pdf`) uses an **80 µV synthetic stationary
QRS waveform (E1)**, as documented in [ecg_examples.py](validation/ecg_examples.py)
and the panel metadata. In the Figure 5 legend, the input waveform
should be labeled “stationary QRS (E1)”. In the Template settings, “PQRST”
refers to the cleaning window from 250 ms before to 400 ms after the R peak.
