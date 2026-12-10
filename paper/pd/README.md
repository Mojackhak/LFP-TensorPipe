# Reproducing the PD manuscript figures and tables

The submitted artwork has eight main figures, 32 supplementary figures and
14 supplementary tables. The two results notes accompany Figures S16 and S17.
Use the index below for the **manuscript panel letters and numbers**. Some
archive filenames and CLI spec names retain their earlier numbering. Illustrator
provides the final page layout, schematics, crops and panel letters.

Run the Python examples from the repository root in the `lfptp` environment.
Install this checkout using the [installation guide](../../docs/INSTALL.md)
and [environment files](../../envs). The R scripts list their own package
dependencies. In shell examples, set `PD_ROOT` to your study project, `BENCH`
to its `summary/benchmarks` directory or a working copy, and `OUT` to a
fresh output directory. Pass those paths using the arguments shown.
The synthetic alignment replay reads the archived S19 inputs and analytic
references under `$BENCH/alignment`. The S10 feature check generates its
synthetic inputs when it runs.
Cohort panels need the accepted derivatives, workbooks and fitted models.
A GUI screenshot additionally needs the corresponding view, selection and
display settings.

## Manuscript figure index

The unit of observation matters when reading these figures. Synthetic
benchmarks use paired noise seeds. In the clinical cross-tool benchmark a
point is a channel or channel pair measured by both implementations. In the
cohort figures the observations are channels or pairs nested within
participants. The two medication and motor states can have different sample
counts. Use the model's per-band input workbook for the plotted observations.

| Figure | Inputs, computation and assembly | Reproduction entry point |
| --- | --- | --- |
| 1 | Assemble the main window (A) and the Build Tensor, Align Epochs and Extract Features controls (B–D). Capture the indicated application states and crop the control panels. | [GUI stages](../../src/lfptensorpipe/gui/stages) and [control reference](../../docs/APP_CONTROL_REFERENCE.md). |
| 2 | The author-drawn A–G workflow follows import, localization, preprocessing, tensor construction, alignment, extraction and group analysis. The anatomical inset comes from a Lead-DBS reconstruction. The heatmap is an illustration. Exact layout and inset require the artwork and authorized reconstruction. | [Localization](../../src/lfptensorpipe/app/localize), [processing stages](../../src/lfptensorpipe/gui/stages) and [cohort analysis](viz/run_viz.py). |
| 3 | A is the vendor-import schematic. B–C are import and repair-review captures. D enlarges the peak and gap before/after waveforms. E–F are the filter and ECG browsers on the illustrative recordings. Select the same review item and time interval for a like-for-like comparison. | [Import](../../src/lfptensorpipe/app/dataset/source_parser.py), [signal repair](../../src/lfptensorpipe/preproc/signal_repair.py), [tutorial](../../docs/tutorial/03-preprocess-and-qc.md). |
| 4 | A–B compare total power at the same boundary with masking off and with `Mask BAD/EDGE+Margin(f)`. C–G show the same aligned periodic tensor for all 11 cycles, the inspector decisions, one outlier and the eight retained cycles. H–J use the retained set for an alpha coherence trace and a high-beta power trace. Reuse the saved review selection. | [Masking](../../src/lfptensorpipe/lfp/mask), [epoch reviewer](../../src/lfptensorpipe/app/alignment/inspector_qc.py), [feature plots](../../docs/tutorial/06-extract-features.md). |
| 5 | A–B use paired clean/contaminated FIR boundary and line-noise fixtures. C uses the stationary negative-QRS injection (80 µV) and three cleaners. D uses steady-state multitaper 5 s, bandwidth product 6. E plots the median and quartiles of seed MAE across six kernels. F is the short-Morlet total-power mask heatmap. TRGC uses its numerical reference. | [Synthetic overview](validation/synthetic_build_tensor_overview_viz.py), [ECG examples](validation/ecg_examples.py), [raw-power mask](validation/raw_power_masking_phases.py). |
| 6 | A pairs clinical beta means or aperiodic parameters from the same finite support and reports Pearson r, Lin's CCC and MAE. The final panel uses multitaper 5 s, P=6. B–F use the separate five-montage experiment for BAD/ECG burden, spectral shifts, contact ranking and within-/cross-hemisphere connectivity. | [Clinical scoring](validation/clinical_build_tensor_benchmark.py), [re-referencing tables](validation/reref_stats.py), [benchmark renderer](viz/run_benchmark_viz.py) specs `clinical_overview_multitaper` and `reref_fig6_main`. |
| 7 | A–F combine the medication schematic and settings, Off/On periodic spectra, a representative STN Burst map (60–120 s), low-beta periodic power and occupancy. G–M combine the motor schematic and settings, Stand/Walk spectra and high-beta periodic power, occupancy, rate and duration. Scalar panels use the robust model in each band directory. | [Cohort renderer](viz/run_viz.py) sections `med`, `motor`, [Burst example](examples/med/workflow.py), [scalar models](stats/run_scalar.R). |
| 8 | A–F align gait anchors at 0, 18, 50, 68 and 100%, shift the left hemisphere by half a cycle, and plot normalized periodic power and wPLI. Alpha and low-beta periodic power and high-beta wPLI traces receive the saved robust-model interval bars. G–I use a separate 2 s U-turn, its pre-event baseline, a wPLI map and gamma phase contrasts. | [Preprocessing](preproc/core.py), [cycle trace export](preproc/cycle_trace_export.py), [interval fitting](stats/run_cycle_interval_fit.R), [interval selection](stats/run_cycle_interval_postprocess.R), [cohort renderer](viz/run_viz.py) sections `cycle`, `turn`. |

| Supplementary figure | Inputs, computation and assembly | Reproduction entry point |
| --- | --- | --- |
| S01 | Capture the two vendor-import dialogs, paired-marker synchronization and reference reset. The two sync plots show marker alignment and the fitted clock relationship for the same input. | [Import, clock correction and reset reference](../../docs/tutorial/01-setup-and-import.md), [clock fit](../../src/lfptensorpipe/io/sync/core.py). |
| S02 | Record-information and configuration-path dialogs. Use an example project and display names suitable for sharing when capturing a new illustration. | [Dataset and main window](../../docs/reference/01-main-window-and-dataset.md). |
| S03 | User-label and atlas workflows. Match contact channels, select atlas regions, export labels and capture the two 3D views from the authorized reconstruction. | [Localization tutorial](../../docs/tutorial/02-localize.md) and [localization source](../../src/lfptensorpipe/app/localize). |
| S04 | Capture the signal-repair parameters, filter controls and ECG settings in the preprocess view. The panels document settings used in the examples. | [Preprocessing controls](../../docs/reference/03-preprocess-signal.md). |
| S05 | Video/event review, the corresponding before/after PSD and the time–frequency QC display. The video frame is from the source review session. Synthetic video is available for exercising the same workflow. | [Preprocessing tutorial](../../docs/tutorial/03-preprocess-and-qc.md), [synthetic gait generator](../../demo/gait_synth/generate_gait_demo.py). |
| S06 | Capture the Raw Power and Periodic/Aperiodic panels and their advanced settings before running the tensor build. | [Build Tensor controls](../../docs/reference/04-build-tensor.md), [example configs](../../demo/configs/tensor). |
| S07 | Capture the percent-anchor and epoch-QC settings used to build and review a cycle. | [Alignment tutorial](../../docs/tutorial/05-align-epochs.md), [rule implementation](../../src/lfptensorpipe/app/alignment/inspector_qc.py). |
| S08 | The plot-settings dialog accompanies an author-drawn diagram of config export, headless execution, output logs and numerical comparison. | [Feature display](../../docs/tutorial/06-extract-features.md) and [CLI replay](../../docs/cli/02-export-and-replay.md). |
| S09 | A uses the drift-by-duration simulation grid. B–C use paired-marker estimates and dual-beta synthetic signals, fit the 16 and 25 Hz peaks, then compare spectral error for offset-only and offset-plus-drift correction. | [Sync protocol](configs/validation/sync_benchmark.yaml), [scoring](validation/sync_stats.py), [renderer](validation/sync_viz.py). Run the YAML renderer for A and call `render_dual_beta_sync_panels` with the sync archive for B–C. |
| S10 | A–C remove known samples from a clean realization and compare interpolation error in the waveform and beta power. D–F inject peaks into known samples and compare repair, ringing and spectral error against the paired clean trace. | [Gap validation](validation/signal_repair_gap_validation.py) and [peak validation](validation/signal_repair_peak_validation.py). Each module provides compute and plotting stages. |
| S11 | A–D compare band-pass waveforms, PSD, transfer response and lag against FieldTrip. E isolates BAD boundaries for three FIR notches. F plots the implementation checks. G–H show line-removal waveforms/PSD and errors against clean LFP. | [Filter protocol](configs/validation/filter_benchmark.yaml), [MATLAB references](validation/matlab/run_filter_references.m), [F1/F2/F4 panel scripts](validation/filter_figures), and `supp_s3_filter_f3` for E. |
| S12 | Template, SVD and Perceive parameter grids use the same injected beats and per-channel clean reference. The last two panels illustrate an extra correction and a missed beat. Read the cell grid and the selected channel scores before drawing. | [Heatmap scoring](validation/ecg_heatmap_stats.py), [heatmap renderer](validation/ecg_heatmap_viz.py) and [paired examples](validation/ecg_examples.py). |
| S13 | Before/after steady spectra and band PSI. A contains the six additional multitaper 5 s, P=6 metrics. B shows all ten short-Morlet metrics. Raw power, SpecParam and connectivity have separate source arrays. | [Overview](validation/synthetic_build_tensor_overview_viz.py), specs `supp_s5_steady_mt5s_remaining6` and `supp_s6_steady`. |
| S14 | Reduce the before/after frequency scores within seed, then plot between-seed mean and SEM for each frequency, with low/high beta summaries for PSI. Compare short Morlet with long multitaper. | [Overview](validation/synthetic_build_tensor_overview_viz.py), spec `supp_s6_freq_mae`, using the frequency- and band-MAE CSVs. |
| S15 | A compares knee and fixed-floor periodic spectra with analytic truth and the available comparator. B shows paired parameter errors for the three aperiodic modes. Preserve the fit-QC support and the pairing within seed. | [SpecParam scores](validation/specparam_score.py), [paired aperiodic errors](validation/specparam_aperiodic.py), spec `supp_s7_specparam`. |
| S16 | A uses the stored smoothing spectra. B–C summarize recovery, fitted peak shape and transition timing for four filters, four kernels and 20 paired seeds. Undefined crossings contribute only to their defined endpoints. The companion results note uses the seed-level metrics. | [Seed scoring](validation/specparam_smoothing_seed.py), [rendering](validation/synthetic_build_tensor_overview_viz.py), spec `supp_s8_specparam_smoothing`. |
| S17 | A shows a known packet train with an SNR step. B compares event F1, matched duration bias, short control detections and occupancy bias for four estimators. Compare baseline P75, transferred P75 and recalculated P75 within seed. The results note uses these paired rows. | [Burst input and scoring](validation/burst_benchmark.py), [protocol](configs/validation/burst_benchmark.yaml), [renderer](validation/burst_viz.py), `seed_scores.csv` and `paired_occupancy.csv`. |
| S18 | A compares periodic power, coherence and PSI leakage maps. B shows the Hilbert IIR boundary example. C shows OFF/ON maxima across 48 tensor conditions and four pre-fit diagnostics. Zeros below the log-axis floor share a plotting position. Use the recorded distortion on each estimator's valid support, in the indicated units. | [Mask and boundary panels](validation/synthetic_build_tensor_overview_viz.py), specs `supp_s18_masking_examples` (A–B) and `supp_s9_masking` (C), using the four masking archives. |
| S19 | A Stitch, B percent-anchor Line Up, C Clip, D Stack, E cue–response Line Up. Source clocks are 500 Hz with 24 ms tensor spacing. Each panel overlays the prescribed mapping and the observed samples. The case tests, including eligibility and NaN locations, are in Tables S05–S09. | [Alignment protocols](validation/alignment_features_benchmark.md), [production warpers](../../src/lfptensorpipe/lfp/warp), and each archived fixture's annotations, input tensor and independent reference. |
| S20 | Vendor-stratified channel/pair MAE and fit-QC agreement for both kernels. Each point comes from the matching unit in the clinical score CSV. | [Clinical scoring](validation/clinical_build_tensor_benchmark.py) and [overview renderer](validation/clinical_build_tensor_viz.py), `clinical_overview_mae_*`. |
| S21 | Frequency-wise MAE for clinical records, summarized by vendor for each kernel from `clinical_frequency_mae.csv`. | [Clinical overview](validation/clinical_build_tensor_viz.py), `clinical_overview_frequency_mae_*`. |
| S22 | Short-Morlet clinical agreement scatter. Use the same channel/pair support, beta summaries and concordance definitions as Figure 6A. | [Clinical overview](validation/clinical_build_tensor_viz.py), `clinical_overview_beta_agreement_morlet_0p3s.pdf`. |
| S23 | Controlled case-reference and re-referenced FIF slices. A shows ECG cancellation/residual, B isolated and repeated EMG bursts, C the corresponding channel-mean spectrograms. Stage, channel sets and time windows are specified in the renderer. | [Artifact example renderer](validation/reref_artifact_viz.py), producing the three `fig0*` panels. |
| S24 | Read the subject and vendor labels from the spectral-score table, place the SceneRay recordings first and PINS last, and select each direct-montage peak beta channel. Plot raw and periodic spectra from `channel_psd_curves.csv` and paired floor/agreement summaries from the QC and bipolar spectral tables. | [Re-reference scores](validation/reref_stats.py) and [plots](validation/reref_viz.py), `fig2_spectral_profiles_and_specparam` and `fig3_spectral_floor_and_agreement`. |
| S25 | Use record-level within-/cross-hemisphere connectivity spectra and band summaries across five montages. The spectra use record means and SEM. | [Re-reference plots](validation/reref_viz.py), `fig5_connectivity_spectra` and `fig4_connectivity_reference_and_zerolag`. |
| S26 | Summarize the low-/high-beta native Burst runs for each montage from `burst_summary.csv`. Convert events/min to Hz for the rate axis, and show duration in ms and occupancy in percent. | [Re-reference plots](validation/reref_viz.py), `fig6_burst_stability.pdf`. |
| S27 | Measured 60 s Build Tensor wall times. Select successful runs by the recorded metric, sample rate, hop, frequency step, CPU slots and integer model order. The three replicates in each cell come from the timing archive. | [Runtime renderer](validation/build_tensor_runtime_viz.py), using `single_runs.csv` and `group_runs.csv`. Use the `build_tensor/mac_mini_macos/60s/` timing bundle, which includes the driver and environment. |
| S28 | Medication extension of Figure 7. Use the SNr Burst example, theta/gamma periodic power, gamma occupancy, low-beta rate/duration, and the spectra and band contrasts for imaginary coherence, wPLI, ciPLV and TRGC. TRGC uses delta for the scalar contrast. | [Cohort renderer](viz/run_viz.py), `med` section, [Burst example](examples/med/workflow.py) and the matching `rlmer_model` tables. |
| S29 | Motor-state Burst comparisons use low-beta occupancy, low-beta rate and theta duration, split by region and phase. | [Cohort renderer](viz/run_viz.py), `motor_single_scalar`, and [scalar models](stats/run_scalar.R). |
| S30 | Compare two independent QC decisions on the same records. A shows the difference in BAD duration and quotes Dice after excluding inherited BAD spans. B matches the application's epoch keys, including the label, source intervals and anchor events, within each record and trial. C shows six STN contrasts in SE units. D uses four paired STN endpoints with r, CCC and MAE. | [Reviewer agreement replay](validation/reviewer_agreement.py) reads the two projects' filter masks, epoch decisions and feature workbooks. Panel C uses the saved paired robust-model contrasts. |
| S31 | Cycle-alignment settings plus shifted gamma periodic and theta coherence traces, imaginary coherence and ciPLV heatmaps, and their high-/low-beta traces, respectively. Use the robust cycle intervals for horizontal bars. | [Shifted cycle recipes](viz/run_viz.py) and [interval postprocessing](stats/run_cycle_interval_postprocess.R). |
| S32 | U-turn alignment and phase settings, gamma wPLI trace, periodic spectrum/map, ciPLV map, gamma trace and phase contrast. Time runs from 0 to 2 s across Pre, Onset, Offset and Post. | [Turn recipes](viz/run_viz.py), `turn` section, [scalar models](stats/run_scalar.R). |

## Manuscript table index

| Table | Source and calculation | How to check it |
| --- | --- | --- |
| S01 | One row represents one participant. The clinical workbook supplies the demographics. The six Yes/No columns describe availability in the final analysis. | Join demographics by study key. Reconstruct availability from the alignment and feature inputs listed below. |
| S02 | Pivot the cohort channel-coordinate export by participant and bipolar pair. SNr only, STN only, both and neither map to SNr, STN, Mid and EXT. Missing membership remains missing. | [Anatomy export](anat/anat.py), `channel_coords.csv`. Compare the six ordered contact-pair columns with the study workbook. |
| S03 | Transcribe the accepted cohort Tensor, alignment and feature JSON settings for medication, motor state, cycle and turn. Short-Morlet and long-multitaper settings belong to different paradigms. | Inspect the metric logs, accepted alignment parameters, bands and phase settings. Compare the saved Burst thresholds by channel and band with sitting OFF. The TRGC model lag and window-grouping resolution use separate parameters. [TRGC order conversion](../../src/lfptensorpipe/lfp/connectivity/lag.py). |
| S04 | Manually enumerate the vendor exports, metadata and event files consumed by each parser. | [Medtronic](../../src/lfptensorpipe/io/medtronic), [PINS](../../src/lfptensorpipe/io/pins), [SceneRay](../../src/lfptensorpipe/io/sceneray). |
| S05 | Percent-anchor pairs test duration, tolerance, missing/ambiguous anchors and BAD boundaries against an analytic gait template. | [Event-anchored warper](../../src/lfptensorpipe/lfp/warp/event_anchored_linear.py), `line_up_key_events/data` and the companion case table. |
| S06 | Cue–response pairs test reaction-time bounds, eligibility and interpolation of known source values. | [Cue–response implementation](../../src/lfptensorpipe/lfp/warp/event_anchored_linear.py), `cue_response/data`. Use the corrected interpolation-mask replay for exact native sample centers. |
| S07 | For Clip, encode the source column divided by 8192 and compare the onset/offset pieces, time support, BAD rejection and fixed-window samples. | [Clip warper](../../src/lfptensorpipe/lfp/warp/pad_concat.py), `clip_around_event/data`, including the fixed-window comparison. |
| S08 | For Stack, compare retained intervals, known linear ramp, time axis, NaNs and the fixed-window comparator. | [Stack warper](../../src/lfptensorpipe/lfp/warp/stack.py), `stack_trials/data`. |
| S09 | For Stitch, compare the interval union, seam and per-piece interpolation against plateaus with a known missing sample. | [Stitch warper](../../src/lfptensorpipe/lfp/warp/concat.py), `stitch_trials/data`. Use the corrected interpolation-mask replay. |
| S10 | Twenty seeds provide 160 ordinary band/phase scalars, 80 native Clip/Stitch scalars, 1,840 frequency values and 240 native Burst scalars. Compare every finite result with the analytic target at absolute tolerance 1e-12. | [Feature benchmark](validation/extract_features_benchmark.py). The ordinary observations, piecewise spectra and Burst scores supply the three blocks of the table. |
| S11 | Compare the six selected imports with their own source export after channel selection or re-referencing. Check calibrated samples at FIF float32 precision, sampling rate and count, gap-mask IoU and events. | [Receipt-based replay](validation/import_replay.py) compares fresh vendor-parser outputs with the archived FIF. [Import comparisons](validation/import_stats.py) also provides independent vendor-sidecar and cross-tool checks. |
| S12 | For each operating system and paradigm, compare the two repeats. For each pair of operating systems compare the first run. Group the saved per-metric differences by output type and paradigm and take maxima. Relative differences use nonzero reference magnitude. | [CLI comparison logic](../../src/lfptensorpipe/app/cli_compare.py), the platform archive's `compare_runs_fast.py`, recipes, and by-metric CSV. Historical platform runs used commit `0822a4c`. |
| S13 | The comparison of software capabilities is an author-curated literature and software inventory. | Trace each row to the publication or documentation cited in the table and distinguish native operations from external dependencies. |
| S14 | The method-attribution inventory traces each pipeline stage to algorithms, wrappers, platform code and persisted outputs. | [Application stages](../../src/lfptensorpipe/app), [signal methods](../../src/lfptensorpipe/lfp), and the source citations in the table. |

### Verifying the cohort tables

For S01, match the 15 demographic rows by study key to the restricted
clinical workbook (`submission/paper/figure&table/Table_S1.xlsx`). Its
earlier availability columns differ from the submitted table in eight
cells. The final flags can be verified against the inputs below.

| S01 column | Evidence for a Yes entry | Participants |
| --- | --- | ---: |
| Sit | Completed `run_align_epochs` for the sitting OFF alignment | 15 |
| Stand / Walk | Finite values for the respective phase in `summary/table/motor/periodic/mean-scalar_summary_trans.xlsx` | 13 / 14 |
| Turn | Participant present in the periodic scalar table for the turn paradigm | 10 |
| Cycle | Participant present in the shifted cycle periodic trace workbook | 13 |
| Med | Finite values for both Off and On in `summary/table/med/periodic/mean-scalar_summary_trans.xlsx` | 9 |

Pair-based endpoints can have fewer eligible participants. For S02, the
six bipolar labels for each of the same 15 participants are obtained from
`summary/cohort/channel_coords.csv` by pivoting `Subject`, `Channel` and
`Region`.

For S03, inspect `tensor/<metric>/lfptensorpipe_log.json` for each study
record. All 46 TRGC logs record a requested 100 ms model lag and 50 ms
analysis-window groups. Look up Burst thresholds by channel and by the
frequency segments saved for each band. The 15 sitting recordings computed
their thresholds from OFF annotations. The nine medication-ON, 15 gait and
seven standing recordings used provided thresholds. Every one of their
979 channel/band values matches its sitting-OFF counterpart. The sitting
and motor band lists differ, so direct array-position comparisons are
inappropriate. The empty tensor notch list concerns additional tensor-stage
interpolation. Preprocessing notch frequencies are recorded separately.

## From source to panel

- The benchmark renderers read saved scores and arrays from `$BENCH`.
  Use `--list` to find each spec by output filename. Figure S18A–B use
  `supp_s18_masking_examples`. S18C uses `supp_s9_masking`. Its plotting
  floor of 1e-13 is applied to measured values. Every OFF/ON pair must have
  two finite measured peaks. For raw power, both edge margins must have
  finite peaks before taking their maximum.
- To recompute the tables behind Figure 6B–F and Figures S24–S26, pass
  the study root and a separate output directory to the re-referencing
  scorer. Spectral, undirected-connectivity and TRGC band means use
  half-open bands [lo, hi) on the 0.5 Hz grid, so each bin belongs to one
  of δ, θ, α, low-β, high-β and γ. Bands that end at the 75 Hz grid edge
  (γ and the 55–75 Hz floor) include 75 Hz, and β is [13, 35). PSI and
  Burst band values come from the Build Tensor outputs and keep their own
  band edges. Read the signed TRGC in the orientation of each reference pair.
  Reversing the pair reverses its sign. The absolute band mean and the mean
  instantaneous magnitude are separate quantities. A TRGC time column is
  valid if any pair/frequency cell is finite. Valid duration uses that
  tensor's time step. The current archive
  includes 960 TRGC comparisons. Ten-metric records without a TRGC tensor
  still supply their original comparisons. In the archive, the PINS
  recording-duration sensitivity table is named `pins_duration_comparison.csv`.
  Its corresponding scorer output is `pins4_duration_comparison.csv`.
- Figures 7–8 and S28–S32 use the per-paradigm workbooks below
  `$PD_ROOT/summary/table/{med,motor,cycle,turn}/`. The metric, reducer,
  band and model are part of the relative output path. For example, the
  medication occupancy panel comes from
  `med/burst/occupancy-scalar_summary_trans/Beta_low/rlmer_model/Phase-Region_raw.pdf`.
  The U-turn phase comparison uses
  `turn/wpli/mean-scalar_summary_trans/Gamma/rlmer_model/Phase_raw.pdf`.
  Keep the spectrum, time trace and per-band scalar workbooks distinct when
  looking up a repeated basename such as `Phase-Region_raw.pdf`. For a new
  medication Burst example, copy the source pickle into the intended output
  directory. Its renderer saves the PDFs beside the resolved input file.
- To refit a cohort panel, run the merge and preprocessing stages documented
  below, then [the scalar models](stats/run_scalar.R). For gait-cycle
  interval bars, export the cycle trace long table, fit the
  [timepoint models](stats/run_cycle_interval_fit.R) and
  [select intervals](stats/run_cycle_interval_postprocess.R). A bar requires
  at least five adjacent one-percent bins of the same sign in the reported
  model, allowing runs across the cycle seam.
- Figure S19A–E uses the `stitch_trials`, `line_up_key_events`,
  `clip_around_event`, `stack_trials` and `cue_response` archives in that
  order. The mapping PDFs in the respective `alignment/<method>/figures/`
  directories are `stitch_trials_mapping.pdf`, `alignment_cycle_mapping.pdf`,
  `clip_around_event_mapping.pdf`, `stack_trials_mapping.pdf` and
  `cue_response_mapping.pdf`. Each method also has an annotation ledger
  and expected decisions. The [alignment replay](validation/alignment_replay.py)
  reads each archive's original `data/` directory, runs the production
  warpers and checks epoch selection, time axes,
  finite values and missing-value masks. A BAD interval ending exactly at
  an epoch onset is outside the half-open epoch.
- The [Table S10 benchmark](validation/extract_features_benchmark.py)
  reports one comparison per scalar or frequency bin. The ordinary
  band-by-phase means, native Clip/Stitch reductions and native Burst
  reductions together provide 2,320 comparisons across 20 seeds.
- The [Figure S30 replay](validation/reviewer_agreement.py) compares two
  reviewers' projects on the same set of filter records. It reports pooled
  Dice and the median record Dice. Two empty BAD masks give Dice 1 under
  both summaries. To exclude inherited spans, follow each Filter receipt
  to its input FIF and check that the two inherited masks agree. The paired
  contrasts for panel C come from the candidate project's
  `summary/reviewer_a_vs_b/contrast_fidelity_rlmer.csv`.
  The four Illustrator inputs are in `qc_reproducibility/figures/`.
  The [Table S11 replay](validation/import_replay.py) compares the six
  archived FIFs with a fresh parse of the corresponding vendor exports and
  applies each record's saved channel and reference mapping. It reports
  onset drift in seconds and compares the nearest sample indices on the
  source and FIF clocks separately. Table S11 uses a 2 µs onset tolerance
  for PINS manual markers and a zero-sample offset for SceneRay tags.

The benchmark and cohort plotters write beside their archived inputs. Use
working copies of `BENCH` and `PD_ROOT` to render into a separate tree.
Run the alignment check with `--archive "$BENCH/alignment"`. For the study's
six import comparisons, `IMPORTED_RECORDS` is
`$PD_ROOT/rawdata/sub-benchmark/ses-postop/lfp` and `VENDOR_EXPORTS` is
`demo/records` in this checkout. Set `REVIEW_B` to the second reviewer's
project for the final command.

```sh
python -m paper.pd.viz.run_benchmark_viz --list
python -m paper.pd.viz.run_benchmark_viz --benchmarks-root "$BENCH" --spec clinical_overview_multitaper
python -m paper.pd.viz.run_benchmark_viz --benchmarks-root "$BENCH" --spec supp_s18_masking_examples
python -m paper.pd.viz.run_benchmark_viz --benchmarks-root "$BENCH" --spec supp_s9_masking
python -m paper.pd.validation.reref_stats --project-root "$PD_ROOT" --output-dir "$OUT/rereference"
python -m paper.pd.validation.build_tensor_runtime_viz --benchmark "$BENCH/build_tensor/mac_mini_macos/60s" --output "$OUT/runtime"
python -m paper.pd.validation.filter_figures.f1_agreement.plot_bandpass_waveform_panels --repo . --benchmark "$BENCH/filter_validation" --output "$OUT/filter_f1"
python -m paper.pd.viz.run_viz --project-root "$PD_ROOT" --spec med_single_scalar --jobs 1
python -m paper.pd.validation.alignment_replay --archive "$BENCH/alignment"
python -m paper.pd.validation.extract_features_benchmark "$OUT/features"
python -m paper.pd.validation.import_replay --records "$IMPORTED_RECORDS" --sources "$VENDOR_EXPORTS"
python -m paper.pd.validation.reviewer_agreement --reference "$PD_ROOT" --candidate "$REVIEW_B" --output "$OUT/reviewer_agreement.json"
```

### Checks against the submitted revision

| Source | Reproduction check |
| --- | --- |
| Figure S19 and Tables S05–S09 | All 39 parameter runs reproduced the expected decisions, axes and missing-value masks to 1e-12 absolute tolerance for finite values. On a 500 Hz clock, adding a 12-sample BAD duration to sample 36,468 gives an end at sample 36,480 (72.960 s). Direct floating-point addition put it one step beyond that boundary and excluded the same cycle in five runs. The default setting now retains nine cycles. All 92 clinical epoch lists agreed with their original order and bounds across 268 epochs. |
| Table S10 | The 20-seed replay passed all 2,320 scalar and frequency-bin comparisons, including the 160 ordinary band/phase means. |
| Clinical agreement and re-referencing | Re-scoring the saved LFP-TensorPipe, FieldTrip and Brainstorm estimates reproduced 570 channel/pair rows, 32,069 frequency rows and 104 summaries to 1e-12 absolute and relative tolerance. The original inclusive-band replay reproduced all 12 re-referencing CSVs after aligning the four recording labels, including the 960 directed TRGC comparisons. With the half-open band definitions above, seven of those tables differ from the submitted versions. Channel beta-band power changed by at most 0.28 dB, the headline Δβ medians by at most 0.07 dB and coherence and TRGC beta means by at most 0.017. The delta, theta and alpha bands changed more: up to 1.27 dB for delta power and 0.45 for delta TRGC. Across-pair Pearson r in these bands changed by up to 0.76. PSI, Burst, QC and per-frequency tables are unchanged. |
| Tables S11 and S12 | All six native imports reproduced the archived channels, float32 samples, gap masks and event labels. All five PINS manual markers met the 2 µs onset tolerance. For one marker the two timestamps straddled a half-sample boundary, giving nearest indices one sample apart. The six SceneRay tags had zero sample offset. All 72 displayed platform-comparison cells matched the recorded metrics at the printed precision. |
| Figure S30 | The paired projects agreed on 206 of 209 epoch decisions. The pooled all-span Dice was 0.9765. After excluding inherited spans the pooled Dice was 0.952 and the median record Dice was 0.976 at the printed precision. |
| Final artwork | The 40 Illustrator manifests contain 181 placed-file references across the figures. Five Figure 1 screenshots and two Figure 2 heatmap images now reside in `bak/Figure_1/Links/` and `bak/Figure_2/Links/` under the revision artwork directory. The manual crops and layout remain in the Illustrator files. |

The panel check re-rendered 105 of the 114 linked numerical PDFs in a separate
output tree. The remaining five S19 mapping panels and four S30 QC panels
were checked through their numerical replays. At a 640-pixel preview size,
91 of the 105 re-renders matched pixel for pixel and 104 matched in
extracted text. The S24 spectra use the recording labels in the input table.
Their panel text matches after aligning the four display labels. Reuse the
saved timing measurements and external estimator outputs to reproduce the
reported comparisons. Measuring other hardware or refitting the models is a
separate analysis.

## Individual analysis protocols

The sections below give the detailed merge, preprocessing, anatomy,
statistics, rendering and validation recipes. The study-machine paths identify
the original archive locations. On another system, pass the corresponding
local directories to the listed commands.

## ECG ground-truth benchmark

Run the independent B3 protocol from the repository root with LFP-TensorPipe installed in the `lfptp` Conda environment. The validation YAML fixes the root seed, replicate IDs, amplitude grid, method configurations and scoring settings. The figure YAML selects the archive, panel dimensions and colors.

```sh
conda run -n lfptp python -m paper.pd.validation.ecg_stats acquire
conda run -n lfptp python -m paper.pd.validation.ecg_stats score
conda run -n lfptp python -m paper.pd.validation.ecg_stats summarize
conda run -n lfptp python -m paper.pd.validation.ecg_viz
```

`acquire` archives double-precision input FIFs, FieldTrip MAT files, exact truth arrays, cleaned samples and opt-in production beat records. Each scenario/replicate has its own directory. The emitter captures final detections, actual writes and stage-specific BAD rejections in the same Raw run. GUI calls retain their existing return data. `lfptensorpipe.ground_truth.ecg` supplies the B3 clean realization with the exact per-channel RMS and seed scheme.

`score` reads archived samples and events without running the cleaner. `summarize` combines replicate scores, calculates the gates and writes the workbook, four scenario tables, event audit and representative traces. `ecg_viz` reads those products. Select a subset for acquisition or scoring with `--scenario` and `--replicate`. The E4 single-channel comparison reads the corresponding E1 unannotated 250 µV negative-polarity run. Use `--output-root` for an independent run or replay. Existing outputs are protected. Changes to scoring affect scores and their downstream reports, and changes to plotting affect figures only. No stage uses YAML byte content to trigger a rerun.

To replay, set `--output-root` to the acquisition archive and `--products-root` to a fresh directory for both scoring and summarization. Render its figures with `ecg_viz --output-root REPLAY_DIRECTORY`. The formal audit compares the two complete sets of tabular, workbook and figure outputs, independently recomputes the two statistical gates from saved inputs and outputs, and checks the true-event geometry of each replicate. The archive includes the exact analysis sources, resolved method settings and package versions under `provenance/`, a file inventory under `manifest/`, and an English results readout. The provenance bundle also includes the local test and study plan when those files are present.

## ECG parameter heatmaps

The parameter sweep uses seed 42 and evaluation replicates 40–59. Each replicate has eight 60 s channels sampled at 500 Hz with an 8 µV RMS clean background in 1–100 Hz. It pairs the same clean LFP and R times with Clean at 0 µV, and Stationary QRS, Drifting QRS and Full PQRST each at 40 and 80 µV. ECG amplitude denotes nominal continuous R–S peak-to-peak excursion. All injected R waves are negative.

| Method | Horizontal levels | Vertical levels |
| --- | --- | --- |
| Template | Minimum R-peak heights 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5 and 6 SD (uniform 0.5 SD step) | QRS ±150, QRS ±200, QRS −250/+400 and PQRST −250/+400 ms |
| SVD | The same minimum R-peak heights | Ranks 1, 2, 3 and 4, with a fixed initial QRS window of ±150 ms |
| Perceive | Template crop thresholds 10, 20, 40, 60, 80, 100, 120 and 200 µV | RR pass fractions 0.85, 0.90, 0.95 and 1.00 |

Template and SVD force negative orientation with a 200 ms baseline and a 300 ms minimum peak separation. Perceive uses native orientation and 40–180 bpm interval bounds. The cleaners receive LFP input and the analysis uses the true R times for scoring. The scan evaluates each cell on the same inputs across all settings.

R-peak F1 uses one-to-one matching within ±20 ms. Pool event counts over channels within each replicate and average the replicate F1 scores. For QRS attenuation, compute the variance ratio of injected ECG to the cleaned-minus-clean error in the union of the true R −100/+150 ms windows. Use the channel median within each replicate and then the replicate median. Apply the same two medians separately to the mean absolute PSD difference in dB for low beta [13, 20) Hz and high beta [20, 35] Hz. Use a full-record, 1 Hz bandwidth multitaper PSD. The cell table keeps the larger of the resulting two band summaries as the absolute beta error. The plotted beta row is the beta error reduction relative to no cleaning. For each channel, take the larger of the low- and high-beta errors for the uncorrected input and for the cleaned output, and subtract the cleaned value from the uncorrected value. Apply the same two medians. Positive values mean the output is closer to the clean LFP than the uncorrected input, 0 dB means no change and negative values mean added beta error. With clean input the uncorrected error is 0 dB, so any beta distortion appears as a negative value. Clean input has gray N/A panels for F1 and attenuation. Channel-level results include detected and corrected beat counts and the Full PQRST residual P and T RMS.

Run scoring and rendering from the repository root. `reference` scores each uncorrected channel input once per replicate and waveform and writes the 1,120 rows of `ecg_heatmap_reference.csv`. `summarize` reads the replicate scores and this reference, then exports `ecg_heatmap_channels.csv.gz` and the 728 plotted cell records in `ecg_heatmap_values.csv`. Publish the three PDFs and these tables under `/Volumes/VAL/pd/summary/benchmarks/ecg_heatmaps/`.

```sh
conda run -n lfptp python -m paper.pd.validation.ecg_heatmap_stats score --output-root SWEEP --workers 8
conda run -n lfptp python -m paper.pd.validation.ecg_heatmap_stats reference --output-root SWEEP --workers 8
conda run -n lfptp python -m paper.pd.validation.ecg_heatmap_stats summarize --output-root SWEEP
conda run -n lfptp python -m paper.pd.validation.ecg_heatmap_viz SWEEP/ecg_heatmap_values.csv --output-dir FIGURES
```

Each waveform-amplitude panel is 20.0 × 10.0 mm (9 uniform horizontal cells for Template and SVD; 8 cells of 2.5 mm square for Perceive) so all three method plates align vertically across all seven waveform columns. Separate the two amplitude panels of the same waveform by 1.2 mm and different waveform groups by 2.0 mm. Align each upper waveform strip with the outer edges of its panels. Place both shared axis titles 1.2 mm from the outermost glyph edges of their visible tick labels. Center the vertical title across the three metric rows and keep the parameter ticks horizontal. Crop each PDF to its content with a 0.9 mm margin. The bold method heading sits at upper left.

Place each right-side strip 1.2 mm from the last panel and its colorbar 1.0 mm from the strip. Center two rotated 7 pt lines with a 0.38 mm glyph gap in each 5.2 × 10 mm strip. Use `R-peak` and `F1`, `QRS` and `atten.`, and `β error` and `reduct.` from top to bottom. The three colorbars match their row strips in height. Place the horizontal `dB` label above both the QRS attenuation and beta error reduction bars. The dimensionless F1 bar runs from 0 to 1 and uses `viridis`. Attenuation and beta error reduction use `cm.vik` centered at 0 dB. Numeric color limits are shared across methods. The attenuation scale is symmetric and rounds its outer limit up to include all plotted values. The beta error reduction scale rounds its negative and positive limits up separately, so the small negative values remain visible.

The PDFs contain the data, scale and axis labels. Figure styling reads the cell table and can be regenerated independently of scoring. Synthetic input, cleaner parameters or scorer changes require regenerating the affected replicate scores and their summaries. The uncorrected reference depends on the synthetic input and the scorer but not on cleaner parameters, so a cleaner-parameter change does not require `reference` to run again.

## ECG waveform and PSD examples

Replay the single stationary 80 µV QRS case from seed 42, replicate 40, channel `ch01`, at 500 Hz for 60 s. The replay uses the paired clean LFP, its negative ECG injection and the cleaner used by the heatmap sweep. The selected cells are Template at 2.5 SD with PQRST −250/+400 ms, SVD at 2.5 SD with two components and a ±150 ms window, and Perceive at a 20 µV template crop threshold and 0.95 RR pass fraction. The contrast settings change only the Perceive pass fraction to 0.85 or the SVD minimum peak height to 6 SD. Check the detected and corrected event counts, QRS attenuation and both beta errors against the corresponding channel records before rendering.

`ecg_waveforms_psd.pdf` has one row per method (`Fig. 5C`). Center the time-domain view on the true R peak nearest 30 s and overlay the contaminated input, each selected output and the clean LFP. For the two detection-contrast examples (`Supp. Fig. S12D–E`), export two separate horizontal `1×2` PDFs (`ecg_false_correction_example.pdf` and `ecg_missed_r_example.pdf`) so they sit side by side across `190 mm`. For `ecg_false_correction_example.pdf` (`S12D`), center the time view on the unmatched actual 0.85 Perceive correction nearest 30 s that has no selected-setting correction within ±20 ms. For `ecg_missed_r_example.pdf` (`S12E`), center it on the true R peak nearest 30 s that the 6 SD SVD setting misses and the selected setting corrects. Put the comparison output in orange. In all three figures, use −250 to +400 ms for the time view, draw dotted guides at the true R peaks, and use correction samples to select the event windows.

Use the benchmark multitaper scorer on each complete 60 s trace at 1 Hz bandwidth. Draw the native bins from 1 to 60 Hz on a log frequency axis and express the PSD in dB relative to 1 µV²/Hz. Apply the publication spectral preset's grey shade ramp to 1–4, 4–8, 8–13, 13–20, 20–35 and 35–60 Hz. Use 0.60 pt dotted `#404040` guides at 4, 8, 13, 20, 35 and 60 Hz with opacity 0.60. Set common time-domain and PSD ordinate limits across methods and contrasts. Use −30 dB or lower as the PSD lower limit to leave room for the legend. Use 30 × 22 mm plotting boxes for `ecg_waveforms_psd.pdf` (3 mm between rows, 12 mm between columns) and 28 × 22 mm plotting boxes (11.5 mm between columns, bottom horizontal 7 pt legend) for `ecg_false_correction_example.pdf` and `ecg_missed_r_example.pdf` so both sit at 1:1 native scale side by side on `Figure_S12.ai`. The publication preset uses Arial Unicode MS, 7 pt axis, facet-strip, and legend labels, 6 pt ticks, 1 pt curves and 0.60 pt axes and guides. Use grey-green top strips and warm grey right strips. Export transparent single-page vector PDFs.

```sh
conda run -n lfptp python -m paper.pd.validation.ecg_examples \
    --benchmark /Volumes/VAL/pd/summary/benchmarks/ecg_heatmaps \
    --output-dir FIGURES
```

Publish the three PDFs in the benchmark `figures/` directory. The command reads the archived channel scores, reconstructs this one input and applies the five specified settings.

## Merge

### `paper/pd/merge/core.py`

- Responsibility: backend for collecting feature inventory from
  `derivatives/lfptensorpipe/sub-*/.../features/**/*.pkl`, normalizing merge
  specs, simplifying table schemas, filtering region and phase combinations
  (including unordered connectivity metric `imcoh_abs` with `fisherz`
  preprocessing transform), combining multi-record `Stand` observations in
  `motor` (`gait/stand` + `standing/stand`) via duration-weighted native
  sufficient statistics equivalent to concatenating both records into one, and
  exporting named paper tables under `{project}/summary/table/{name}/...`.
- Multi-record `Stand` combination: when a subject contributes both
  `gait/stand` and `standing/stand` to the `motor` `Stand` phase, overlapping
  `(Subject, Channel[, Band], Phase, Lat)` entries are combined using each
  source record's native tensor and accepted `concat_warper` alignment segments
  (piecewise native time-frequency integration in the metric's reduction domain
  for `mean-scalar` and `mean-spectral`, additive native `valid_duration` /
  `burst_duration` / `event_count` / `log10`-amplitude integrals for Burst
  `{mean,rate,duration,occupancy}-scalar`, and sequential elapsed-time
  concatenation for `na-raw` and `mean-trace`). Channels present in only one
  record (for example when marked bad in `standing`) retain that record's
  value directly.
- Inputs: project root, merge spec and region or phase rules from
  `paper/pd/specs.py`, source feature pickles, and (when combining multiple
  records for the same subject and phase) their native tensor, alignment, and
  feature run logs.
- Outputs: merged `.pkl` tables, sibling `.xlsx` files for scalar tables, and
  a `MergeReport` for interactive review.
- Workflow position: first paper-level consolidation step before preprocessing.

### `paper/pd/merge/features.py`

- Responsibility: IPython entrypoint for previewing the discovered feature
  inventory and running `export_merge_tables`.
- Inputs: `DEFAULT_PROJECT_ROOT`, `DEFAULT_MERGE_SPEC`, and
  `DEFAULT_STRICT_SELECTION`.
- Outputs: inventory preview tables in-session plus the merge exports written
  by `paper/pd/merge/core.py`.
- Workflow position: interactive launcher for the merge stage.

## Preprocessing

Nested table summaries align observations within each subject, channel, band and phase group. Each group keeps its own time and frequency coordinates. A single input trace or matrix keeps all of its samples. Rebuild summaries and their transforms only for tables whose group grids changed.

### `paper/pd/preproc/aggregate.py`

- Responsibility: nested-aware aggregation helper used to summarize scalar,
  `Series`-valued, and `DataFrame`-valued `Value` cells without flattening the
  original nested structure. The `std` and `var` modes use the sample
  estimator (`ddof=1`) for scalar and nested values alike.
- Inputs: grouped paper-level tables, aggregation mode, grouping columns, and
  alignment rules.
- Outputs: aggregated DataFrames consumed by the preprocessing backend.
- Workflow position: utility layer used by the summary stage.

### `paper/pd/preproc/core.py`

Native Burst `occupancy-scalar` tables contain percentages. The PD preprocessing defaults preserve those values, including zero, and the scalar plot labels them as burst occupancy (%). Historical `occupation-scalar` tables retain their stored values and original label.

- Responsibility: backend for the four-stage preprocessing pipeline: summary,
  transform, normalize, and cycle shift.
- Inputs: merged tables under `{project}/summary/table/{name}/...`, transform
  mode config, normalization specs, and optional table-name filters.
- Outputs: derived `_summary`, `_trans`, `_normalized`, and `_shift` tables,
  plus a `PreprocReport` describing written outputs and skipped items.
- Workflow position: main preprocessing engine between merge and downstream
  statistics or visualization.

### `paper/pd/preproc/features.py`

- Responsibility: IPython entrypoint that lists eligible preprocessing sources
  and runs `export_preprocessed_tables`.
- Inputs: `DEFAULT_PROJECT_ROOT`, transform defaults, and normalization
  defaults from `paper/pd/specs.py`.
- Outputs: source inventory previews in-session plus the full preprocessing
  export set written by `paper/pd/preproc/core.py`.
- Workflow position: interactive launcher for preprocessing.

### `paper/pd/preproc/cycle_trace_export.py`

Shifted gait traces and their pointwise statistics share circular gap filling, LOWESS with a neighborhood of 5% of one 500-sample cycle, and five-sample block means at 0.5%, 1.5%, through 99.5%. Channel counts refer to distinct subject–channel pairs within each metric, band and region. Changes to the smoother require a new long table, pointwise fits, interval tables and shifted trace figures. A channel-count correction alone updates only the parameter table.

- Responsibility: flattens shifted cycle trace tables, fills non-finite gaps, applies
  circular LOWESS smoothing, downsamples traces to 100 cycle bins, and writes
  shared CSV inputs for interval-based analyses.
- Inputs: shifted cycle trace pickles named
  `mean-trace_summary_trans_normalized_shift.pkl`.
- Outputs:
  `{project}/summary/table/cycle/preprocessed/cycle_trace_long.csv` and
  `{project}/summary/table/cycle/preprocessed/cycle_trace_parameters.csv`.
- Workflow position: bridge from cycle trace preprocessing into the interval
  statistics pipeline.

## Anatomy

### `paper/pd/anat/anat.py`

- Responsibility: reads representative channel-coordinate pickles, validates
  required columns, recomputes `Region`, and exports a cohort anatomy summary.
- Inputs: `sub-*/sit/localize/channel_representative_coords.pkl`.
- Outputs: `{project}/summary/cohort/channel_coords.csv` and the in-memory
  channel table returned by `build_channel_coords_table`.
- Workflow position: anatomy summary export used alongside merged or
  preprocessed analysis tables.

## Examples

### `paper/pd/examples/med/workflow.py`

- Responsibility: prepares the representative Sub-014 medication burst example
  by selecting one subject, applying a `log10` transform, cropping the
  60 to 120 second window, ordering channels and phases, mapping discrete band
  labels via canonical Greek `BAND_DISPLAY_LABELS` (`δ, θ, α, low-β, high-β, γ`)
  from `paper/pd/viz/defaults.py`, labeling panel top strips with the channel's
  anatomical region and medication phase (`{Region}-{Phase}`, e.g., `STN-Off` /
  `STN-On` and `SNr-Off` / `SNr-On`) when `Region` is present, and optionally
  rendering channel-wise PDFs.
- Inputs: the merged med burst raw table
  `{project}/summary/table/med/burst/na-raw.pkl` or a previously exported
  example pickle.
- Outputs:
  `{project}/summary/eg/med/sub-014_burst_na-raw_log10_60_120.pkl` and one PDF
  per channel in the same output directory.
- Workflow position: reusable example-generation helper for demos and figures.

### `paper/pd/examples/med/export_sub014_burst.py`

- Responsibility: CLI wrapper around `export_subject_burst_example`.
- Inputs: optional `--project-root` and `--subject`.
- Outputs: prints the exported example pickle path after writing it to disk.
- Workflow position: command-line entrypoint for the example export step.

### `paper/pd/examples/med/run_sub014_burst_viz.py`

- Responsibility: CLI wrapper around `run_subject_burst_example_viz`.
- Inputs: optional `--project-root`, `--subject`, and `--source-path`.
- Outputs: prints one generated PDF path per channel.
- Workflow position: command-line entrypoint for rendering the representative
  example figures.

## Statistics

### `paper/pd/stats/emm.R`

- Responsibility: shared helper library for estimated marginal means,
  stratified Tukey contrasts, slice maps, confidence-interval normalization,
  and optional across-strata p-value adjustment.
- Inputs: fitted models and model metadata passed in by `run_scalar.R`.
- Outputs: tidy EMM tables, pairwise-comparison tables, and joint-test tables
  returned to the caller.
- Workflow position: reusable helper layer sourced by scalar mixed-effects
  analyses.

### `paper/pd/stats/run_scalar.R`

Each band owns its input snapshot and model exports. Both the fit and the figure use the observations as stored in the band workbook. Compare the parsed model columns of the previous and candidate snapshots at the same Excel serialization precision. A removed band or one with at most three usable observations retires its previous fitted outputs and figures. Changes to the model columns retire the affected band's previous contrasts before the new snapshot is published.

- Responsibility: fits `lmer` and `rlmer` models for scalar and spectral
  summaries across the `cycle`, `med`, `motor`, and `turn` sections (covering
  all 12 metrics: 4 local + 8 connectivity including `imcoh_abs`), then exports
  diagnostics and EMM or Tukey outputs. Accepts `--project-root PATH` (default
  `/Users/mojackhu/Research/pd`) and `--jobs N`.
- Inputs: preprocessed `*scalar_summary_trans.xlsx` workbooks under
  `{project}/summary/table/{section}/{metric}/...`.
- Outputs: per-band analysis folders containing `input_band.xlsx`,
  `model_omnibus.csv`, diagnostic PDFs, and `*_emm.csv` or `*_tukey.csv`
  tables.
- Workflow position: main mixed-effects statistics stage for scalar summaries.

### `paper/pd/stats/run_cycle_interval_fit.R`

- Responsibility: reads the shared cycle trace CSV input, fits timepoint-wise
  `lmer` and `rlmer` models for local (`aperiodic`, `periodic`, `raw_power`)
  and connectivity (`coherence`, `imcoh_abs`, `wpli`, `ciplv`, `pli`, `plv`,
  `psi`, `trgc`) metrics, and exports deviation estimates with significance
  metadata.
- Inputs:
  `{project}/summary/table/cycle/preprocessed/cycle_trace_long.csv`.
- Outputs:
  `{project}/summary/table/cycle/interval/cycle_timepoint_deviation.csv`.
- Workflow position: first interval-analysis step after cycle trace export.

### `paper/pd/stats/run_cycle_interval_postprocess.R`

A reported window requires at least five consecutive one-percent bins with the same direction. Missing bin centers break a window. A circular window joins only across the 99.5% and 0.5% centers.

- Responsibility: converts timepoint-wise interval statistics into contiguous
  candidate windows (`periodic`, `coherence`, `imcoh_abs`, `ciplv`, `wpli`,
  `trgc`, `psi`) and final interval summaries for `lmer`, `rlmer`, and
  joint-significance criteria.
- Inputs: `cycle_timepoint_deviation.csv`.
- Outputs:
  `cycle_timepoint_lmer_intervals.csv`,
  `cycle_timepoint_lmer_interval_candidates.csv`,
  `cycle_timepoint_rlmer_intervals.csv`,
  `cycle_timepoint_rlmer_interval_candidates.csv`,
  `cycle_timepoint_joint_intervals.csv`, and
  `cycle_timepoint_joint_interval_candidates.csv` under
  `{project}/summary/table/cycle/interval/`.
- Workflow position: second interval-analysis step that turns pointwise
  significance into reportable cycle windows.

## Visualization

Faceted scalar plots accept the scalar renderer's options. All region-coded trace curves, strip keys and significance bars share one ordering. Burst amplitude is the log10 of the threshold multiple. Named-band heatmaps use a linear categorical axis with one labeled row per band. Numerical spectra use the frequency axis in Hz.

### `paper/pd/viz/visualpaper.py`

- Responsibility: publication plotting backbone migrated from
  `lfptensorpipe.viz.visualdf` and extended for manuscript figures. Preserves
  the deterministic millimeter `boxsize` layout engine, `top`/`right` opaque
  facet strips (using explicit opaque `Rectangle` patches so transparent PDF
  export retains strip fills), single/double/triple interaction scalar, series,
  heatmap (with 600 dpi rasterized `pcolormesh`, colorbar gradient solids,
  `#EFEFEF` masked/NaN cells, and calibrated `1.50 mm` edge-to-edge X/Y/Z axis
  titles), fit, Prism boxplot, and well-heatmap APIs, while supporting
  `PLOT_PARAMETERS.md` §1–2 styling (`0.60 pt` spines/ticks, `2.5 pt` outward
  ticks, hidden minor ticks on log/categorical axes, `#333333` Boxplot outlines
  with `#222222`-outlined points, §1.7 white `#CCCCCC` legend frames, and §2.3
  top-of-panel significance interval bars).
- Inputs: tidy or nested `DataFrame` tables, physical `boxsize` `(w_mm, h_mm)`,
  `panel_var` (top strip), `facet_var` (right strip), and styling parameters.
- Outputs: matplotlib `Figure` instances sized deterministically from panel
  geometry and strip/label margins.
- Workflow position: shared visualization backbone consumed by
  `paper/pd/viz/defaults.py`, active streamlined benchmark visualizers, and
  `paper/pd/validation/import_viz.py`.

### `paper/pd/viz/defaults.py`

- Responsibility: single source of truth for [PLOT_PARAMETERS.md](PLOT_PARAMETERS.md)
  publication style constants (`FONT`, `DPI`, `TOP_STRIP_BG`, `RIGHT_STRIP_BG`,
  ordered 10-color `NPG_PALETTE`, canonical Greek `BAND_DISPLAY_LABELS`,
  `BAND_BOUNDARIES_HZ`, `BAND_SHADOWS_2_75`, `BAND_SHADOWS_2_95`,
  `SPARSE_FREQ_TICKS_75`, `SPARSE_FREQ_TICKS_95`) and shared Matplotlib layout
  primitives (`rc_style`, `style_1d_axis`, `apply_log_freq_axis`,
  `add_opaque_top_strip`, `add_opaque_right_strip`,
  `visible_inbounds_tick_bboxes`, `place_global_axis_labels_edge_gap`,
  `place_colorbar_label_edge_gap`, `place_per_axis_ylabel_edge_gap`,
  `place_per_axis_xlabel_edge_gap`, `style_legend`, `place_bottom_legend`,
  `save_pdf`), together with the PD cohort wrapper layer
  (`plot_scalar_wrapper`, `plot_series_wrapper`, `plot_raw_wrapper`) aligned to
  [PLOT_PARAMETERS.md](PLOT_PARAMETERS.md) (ordered NPG palette, `#D7E3E0` top
  / `#E3DCCF` right strips, canonical `low-β` / `high-β` band text,
  `imcoh_abs-mean` Fisher-z label, `Arial Unicode MS`, inside-box `6 pt`
  legends, `0.60`/`0.70`/`1.00 pt` stroke hierarchy, `#333333` Boxplot outlines
  with EMM line + 95% CI + Tukey brackets and no redundant raw-mean dashed line,
  `med` `2–75 Hz` / `cycle`–`motor`–`turn` `4–75 Hz` sparse log-frequency axes
  with band boundary guides, colormap-locked heatmap guide colors, and optional
  §2.3 significance interval bars).
- Inputs: prepared analysis tables, plot role variables, parameter labels, and
  section-specific config.
- Outputs: matplotlib figures saved to disk as transparent 600 dpi TrueType PDFs.
- Workflow position: shared style/primitive module imported by both PD cohort
  plotting (`paper/pd/viz/run_viz.py`, `paper/pd/examples/med/workflow.py`) and
  active streamlined benchmark renderers
  (`synthetic_build_tensor_overview_viz.py`, `reref_viz.py`,
  `clinical_build_tensor_viz.py`).

### `paper/pd/viz/run_viz.py`

- Responsibility: declarative Python Spec CLI (`VIZ_SPECS`, `--all`,
  `--section`, `--spec`, `--jobs`, `--project-root`) for PD cohort `cycle`,
  `med`, `motor`, `turn`, and `turn_stack` analyses across all 12 metrics
  (4 local + 8 connectivity including `imcoh_abs`), automatically overlaying
  significant `cycle_timepoint_rlmer_intervals.csv` windows on shifted `cycle`
  trace plots per [PLOT_PARAMETERS.md](PLOT_PARAMETERS.md) §2.3 when present.
- Inputs: preprocessed `.xlsx` and `.pkl` tables plus selected spec names or
  section names.
- Outputs: exported scalar, spectral, trace, and raw figure sets generated by
  the plotting wrappers in `paper/pd/viz/defaults.py`.
- Workflow position: main batch figure-generation entrypoint for the PD cohort
  after preprocessing and statistical export.

### `paper/pd/viz/run_benchmark_viz.py`

- Responsibility: unified declarative Python Spec CLI (`BENCHMARK_VIZ_SPECS`,
  `--all`, `--section`, `--spec`, `--list`, `--benchmarks-root`) mirroring
  `paper/pd/viz/run_viz.py` for the registered streamlined benchmark PDFs across
  three sections (`synthetic_overview`, `reref`, `clinical_overview`). Enables
  selective single-spec regeneration without triggering unrelated benchmark
  figures, while keeping the archived historical benchmark scripts and the
  three legacy visualization YAMLs (`configs/viz/{sync,filter,ecg}_validation.yaml`)
  untouched for replay compatibility.
- Inputs: archived benchmark tables and arrays under
  `/Volumes/VAL/pd/summary/benchmarks/`.
- Outputs: selected streamlined benchmark PDFs exported by
  `synthetic_build_tensor_overview_viz.py`, `reref_viz.py`, and
  `clinical_build_tensor_viz.py`.
- Workflow position: single CLI entrypoint for selectively or fully redrawing
  the active streamlined benchmark figures.

## Validation

Use the `lfp-tensorpipe` branch of the local FieldTrip checkout for the
manuscript's time-frequency DPSS benchmarks. The Raw Power, time-resolved
SpecParam, undirected connectivity, and PSI runners set
`cfg.dpsszeromean = 'yes'` and `cfg.dpsscenter = 'earlier'` for DPSS multitaper
convolution. This selects the earlier central sample for even-length kernels
and reports the requested output times.

### C1 connectivity benchmark

C1 uses 20 matched pairs of coupled and independent dual-beta records. Each
record contains 120 s at 500 Hz. In the coupled records, A drives B in the
16 and 25 Hz components with a five-sample (10 ms) delay. Their coupling
strengths exchange over 59.5–60.5 s. Coherence preparation exports identical
FIF and MATLAB waveforms, analytical reference spectra, and the shared
time-frequency design. The undirected metrics and PSI reduce the spectral
coefficients on the matched grid and verify selected estimates against native
Build Tensor calls. TRGC uses matched forward and time-reversed cross-spectral
inputs and checks the native GC estimates at selected centers. The saved
scores compare estimates with the relevant reference and with the other tool.

Use FieldTrip commit `f4be6fca98b979ccb48c8f515c3960f928064056` on the
`lfp-tensorpipe` branch for C1 connectivity comparisons.

Run from the repository root in the `lfptp` environment with `PYTHONPATH=src`.
Run each action as `python -m paper.pd.validation.<module> <action> --output <directory>`
and provide `--fieldtrip-root` for the MATLAB comparisons. Use a fresh
`coherence_root` for the shared design and a separate `undirected_root` for
the remaining undirected outputs.

| Metrics | Module | Actions in order | Output and archive arguments |
| --- | --- | --- | --- |
| Coherence | `connectivity_benchmark` | `prepare`, `compute-lfp`, `compute-fieldtrip`, `render` | `--output coherence_root`, which creates `coherence/` within that root |
| Abs. imaginary Coherence, PLV, wPLI | `connectivity_undirected` | `compute-lfp`, `compute-fieldtrip`, `render` | `--output undirected_root --archive coherence_root` |
| ciPLV, PLI | `connectivity_undirected` | reuse `compute-lfp` results, run `prepare-brainstorm`, supply Brainstorm results, then `render-brainstorm` | `--output undirected_root --archive coherence_root` |
| PSI | `connectivity_psi` | `prepare`, `compute-lfp`, `compute-fieldtrip`, `score`, `render` | `--output coherence_root/psi --archive coherence_root` |
| TRGC | `connectivity_trgc` | `compute-lfp`, `compute-fieldtrip`, `score`, `render` | `--output coherence_root/trgc --archive coherence_root` |

For ciPLV and PLI, supply `brainstorm_<setting>.mat` under each metric's
`data/` directory. The files hold record names, frequencies, native center
indices, and metric values. The Morlet comparison uses Brainstorm, and the
Multitaper comparison uses FieldTrip DPSS coefficients with Brainstorm phase
statistics. Archived inputs, scores, and figures are under
`/Volumes/VAL/pd/summary/benchmarks/build_tensor/connectivity/`. To replay the
figures, use the saved estimates and scores with the render actions. Give the
undirected renderers a fresh output directory containing the necessary input
arrays because they write scoring tables alongside those arrays.

### Raw Power benchmark

Use the Raw Power archive at `/Volumes/VAL/pd/summary/benchmarks/build_tensor/raw_power/`. The compute command writes the calibrated TFR and both seed-level MAE tables to `data/` by default. Render the panels to `figures/` from those scores. Set `--output` to select a different directory.

```sh
raw_power="/Volumes/VAL/pd/summary/benchmarks/build_tensor/raw_power"
python -m paper.pd.validation.raw_power_benchmark --fieldtrip "$fieldtrip_root"
python -m paper.pd.validation.spectral_viz
python -m paper.pd.validation.spectral_viz --estimated-tfr
python -m paper.pd.validation.spectral_viz --steady-psd
python -m paper.pd.validation.spectral_stats "$raw_power/data/spectral_s1_seed_mae.csv"
python -m paper.pd.validation.spectral_stats "$raw_power/data/spectral_s1_seed_frequency_mae.csv" --by-frequency
```

When given a custom TFR archive, `spectral_viz` writes beside that archive unless `--output` is supplied.

Mark the transition midpoint on every spectral time axis, including the truth, estimate, difference, and aperiodic parameter and coverage panels. The current transition is at 60 s. Match the Coherence time-frequency figures with a dotted `#444444` line at 0.45 pt and 0.80 opacity.

#### Raw Power masking across 20 contamination phases

Regenerate `seed01` from the Build Tensor Raw Power S1 generator. The single-channel 120 s record is sampled at 500 Hz and transitions over 59.5–60.5 s from a 1/f^1.5 background with 16 and 25 Hz peaks to a 1/f^2.0 background with 19 and 30 Hz peaks. Verify its realized 1–100 Hz RMS of 8 µV and its calibration gain against the S1 TFR archive. Hold the clean waveform fixed and annotate [60, 61) s as global BAD in the clean and contaminated copies. Each of the 20 contamination phases has 1 mV RMS and equal power at each integer frequency from 2 to 95 Hz. Run the clean reference and each contaminated input through Preprocess Finish and the production Raw Power runner with masking OFF and ON. Use four conditions (Morlet target FWHM of 0.3 or 5 s and DPSS Multitaper target window of 0.3 or 5 s at P = 4). Use a minimum of three cycles, no maximum-cycle cap, a 1 Hz frequency step across 2–95 Hz and the same 24 ms effective output hop for all four conditions (25 ms nominal at 500 Hz).

The heatmap displays the largest absolute contaminated-to-clean power difference in dB across the 20 seeds at each OFF time-frequency cell. Shade the BAD body. Place the BAD label inside the band in the 0.3 s panels. In the 5 s panels the gray band identifies BAD. Trace the actual ON mask at the pixel edges between the last retained and first missing centers on the left, and the last missing and first retained centers on the right. Check the full observed mask on the output grid against the independent support prediction from five Gaussian standard deviations for Morlet or half the effective DPSS window for Multitaper. The boundary curves use the two adjacent **retained centers** themselves. For each frequency and each side, select the largest ON residual across seeds at that center. Record the contributing seeds, the retained-center times and the maximum across all retained cells.

Run `python -m paper.pd.validation.raw_power_masking_phases compute`, then `python -m paper.pd.validation.raw_power_masking_phases plot`. The default output root is `/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/raw_power/`, with results in `data/` and figures in `figures/`. Compute generates its inputs from fixed seeds and saves each condition in `data/<condition>/`. Repeat `--condition` to compute selected missing conditions. Pass an empty directory to `--output` for an independent run. Plot reads the four saved leakage grids and boundary tables and exports one heatmap and one boundary curve PDF per condition. Name each `spectral_tfr_<condition>_mask_heatmap.pdf` or `spectral_tfr_<condition>_boundary_max_curves.pdf`, using `morlet_fwhm0p3s`, `morlet_fwhm5s`, `multitaper_t0_0p3s_p4`, or `multitaper_t0_5s_p4` as the condition. The summaries record the reference duration, S1 transition, realized RMS, and calibration gain. The per-phase scores record the contamination and leakage checks. Use 30 × 25 mm plotting boxes. Give the viridis heatmap a **Total power** top strip and label its colorbar **Max. power distortion (dB)**. Use a linear color scale from 0 to 0.1 dB and logarithmic scaling above 0.1 dB with `SymLogNorm(linthresh=0.1, linscale=0.35)`. Use 58.4–62.6 s for both 0.3 s heatmaps and 48–73 s for both 5 s heatmaps. Round the shared colorbar upper limit up to a multiple of 10 dB from the largest value outside BAD across all four conditions. Label ticks at 0, 0.1, 1, 10, and the upper limit in dB. Draw the observed mask boundaries as white 0.60 pt dashed lines. Omit the heatmap legend. Draw the left and right curves at their native frequencies in the first two NPG colors. Center both lines of the y-axis label on the vertical midpoint of the plotting box. Place the 6 pt legend inside the upper-left corner with a white face, a rounded `#CCCCCC` edge at 0.60 pt, and opacity 0.90. Follow the [publication plot parameters](PLOT_PARAMETERS.md) for typography, stroke widths, and PDF export.

Use the **Total power** top strip on both panels. The strip is 4.5 mm high with a 2 mm gap above the plotting box. Label the curve y-axis **Max. power distortion**, with the shared scientific multiplier and dB on a separate line. Use a common linear scale based on the largest boundary residual across the four conditions. With the common 0–100 dB color scale, set the heatmap colorbar title offset to 7.385 mm. Set the curve panel y-axis title offset to 7.585 mm for the decimal tick labels. These settings preserve gaps of 2.79 mm between the colorbar tick text and title and 3.43 mm between the y-axis tick text and title. [Single-panel Coherence reference](/Volumes/VAL/pd/summary/benchmarks/build_tensor/connectivity/coherence/figures/coherence_tfr_truth.pdf)

All 20 phase seeds in each condition produced the same observed ON mask. Every mask matched the independent support prediction at all 94 frequencies and 5,000 output times. The shared heatmap scale is 0–100 dB. The shared curve scale is 0–1.6 in units of 10⁻¹¹ dB. The largest boundary residual was 1.27e-11 dB at the right retained center for 84 Hz under Morlet 0.3 s. No retained sample exceeded the numerical tolerance of 1e-6 dB.

| Condition | Retained cells per seed | Left OFF peak (dB) | Right OFF peak (dB) | Peak over retained cells (dB) | Figures and data |
| --- | ---: | ---: | ---: | ---: | --- |
| Morlet 0.3 s | 455,969 | 76.19 | 87.92 | 2.05e-10 | [Heatmap](/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/raw_power/figures/spectral_tfr_morlet_fwhm0p3s_mask_heatmap.pdf) · [Boundary curves](/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/raw_power/figures/spectral_tfr_morlet_fwhm0p3s_boundary_max_curves.pdf) · [Summary](/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/raw_power/data/morlet_fwhm0p3s/summary.json) |
| Morlet 5 s | 299,766 | 86.53 | 92.91 | 7.14e-10 | [Heatmap](/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/raw_power/figures/spectral_tfr_morlet_fwhm5s_mask_heatmap.pdf) · [Boundary curves](/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/raw_power/figures/spectral_tfr_morlet_fwhm5s_boundary_max_curves.pdf) · [Summary](/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/raw_power/data/morlet_fwhm5s/summary.json) |
| Multitaper 0.3 s, P = 4 | 463,449 | 60.56 | 67.14 | 3.97e-12 | [Heatmap](/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/raw_power/figures/spectral_tfr_multitaper_t0_0p3s_p4_mask_heatmap.pdf) · [Boundary curves](/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/raw_power/figures/spectral_tfr_multitaper_t0_0p3s_p4_boundary_max_curves.pdf) · [Summary](/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/raw_power/data/multitaper_t0_0p3s_p4/summary.json) |
| Multitaper 5 s, P = 4 | 426,854 | 60.61 | 67.06 | 2.67e-12 | [Heatmap](/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/raw_power/figures/spectral_tfr_multitaper_t0_5s_p4_mask_heatmap.pdf) · [Boundary curves](/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/raw_power/figures/spectral_tfr_multitaper_t0_5s_p4_boundary_max_curves.pdf) · [Summary](/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/raw_power/data/multitaper_t0_5s_p4/summary.json) |

#### Connectivity masking across 20 contamination phases

Use one stationary 120 s A/B record at 500 Hz from the Coherence dual-beta generator, with fixed coupling of 0.6 at 16 Hz and 0.3 at 25 Hz, a five-sample A-to-B delay, and 8 µV RMS per channel in 1–100 Hz. Annotate [60, 61) s as BAD for A on both copies. On the contaminated copy add each of the 20 Raw Power broadband phase realizations to A only. Use the four Raw Power masking conditions on the same 2–95 Hz and 24 ms grids, with three minimum cycles, no maximum-cycle cap, and Multitaper P = 4. Leave notches empty for this comparison. Use A–B for the six undirected estimates and A→B with 100 ms GC lag and 50 ms window grouping for TRGC.

Use the production Connectivity grid to estimate each epoch independently. Share the native undirected estimator call across the six metrics, and derive TRGC from the native forward and reversed GC tensors. Evaluate every feasible clean epoch. For each contaminated realization, evaluate every epoch whose input intersects the injection and the first retained epoch on each side for every frequency group. Reuse the clean value for the remaining epochs, whose input samples are identical. Check native results independently at selected masked and retained centers. Workers reuse the identical DPSS tapers and concentration weights generated by MNE in both the transform and the Connectivity weight calculation. Repeated construction took about 12 s for 16 long-window epochs on the benchmark host. The independent checks call uncached MNE and verify exact equality. Apply the production BAD/EDGE mask to the native tensors for Mask ON. Check observed boundaries against the rounded source-sample prediction. Save the maximum OFF absolute difference and its phase at each eligible position, separate intrinsic missingness from annotation masking, and score the ON differences at the first retained cell on each side and over all retained cells. Report native metric units.

Run `python -m paper.pd.validation.connectivity_masking_phases compute` and `python -m paper.pd.validation.connectivity_masking_phases plot` in `lfptp`. The default root is `/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/connectivity/`. Pass `--output` for an independent run. Each `data/<metric>/<condition>/` stores `phase_leakage.npz`, `boundary_by_frequency.csv`, `phase_scores.csv`, and `summary.json`. The observed white-line positions are the midpoints between the masked and retained centers. The CSV includes the predicted annotation endpoints, observed line positions, first retained centers, and the corresponding worst phase and difference.

Export eight single-panel figures per metric into `figures/`. For each of the four Raw Power condition names, save `<metric>_tfr_<condition>_mask_heatmap.pdf` and `<metric>_tfr_<condition>_boundary_max_curves.pdf`. Use metric keys `coherence`, `imcoh_abs`, `plv`, `ciplv`, `pli`, `wpli`, and `trgc`, for 56 PDFs in total. Use the 30 × 25 mm PD plotting boxes with the metric name in the top strip. The OFF heatmaps use 57–64 s for the short settings and 37–84 s for the long settings. Mark the A-only BAD body in gray and the observed Mask ON sides with white 0.60 pt dashes. The six undirected heatmap scales span 0–1, and TRGC shares its measured scale across its four figures. Draw the ON curves at native frequencies with the first two NPG colors and a framed legend inside the box. Share the linear y range across the four curves figures for each metric. Export transparent PDFs.

Reserve the upper-left corner for the curve legend when setting each metric's shared y range. The audit of the former full-record prefix-sum implementation reproduced zero contamination effects through the production estimator at each of the seven selected right-boundary peaks. The production rerun covered all 28 metric-setting combinations and all 20 phases. The measured maximum absolute difference was zero at both first retained centers and across all retained cells in each combination. Observed masks and retained coordinates matched the rounded prediction and the previous output geometry exactly.

#### PSI masking across 20 contamination phases

Reuse the stationary 120 s, 500 Hz A/B recording, A-only [60, 61) s BAD annotation, 20 broadband phase seeds, and four spectral settings from Connectivity masking. Use the directed A-to-B pair on the 2–95 Hz input grid with a 24 ms effective hop. Low beta (13–20 Hz) uses five adjacent products from 14–19 Hz. High beta (20–35 Hz) uses thirteen from 21–34 Hz. Score absolute differences in signed, unnormalized PSI units.

Use the native PSI planner, local coherency blocks, and output assembly for Mask OFF and Mask ON. Evaluate the clean record in both modes. For each contamination phase, rerun intact production blocks containing a window that intersects the injected samples or the first retained window on either side. Reuse the paired clean values for the other blocks, whose input samples are identical. Preserve the original block lengths so platform-dependent floating-point reductions use the same layout. Compare against full production calls. Track incomplete record-edge windows separately from annotated missingness. Predict the central mask on the sample grid and verify it against the actual output, with per-side radii of 1.276, 21.236, 0.300, and 5.000 s in condition order. Check the first retained outputs and the full retained grid against a tolerance of 1e-6 PSI units.

Run `python -m paper.pd.validation.connectivity_psi_masking_phases compute` and `python -m paper.pd.validation.connectivity_psi_masking_phases plot` in `lfptp`. Both commands accept `--output` and default to `/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/connectivity/`. Compute writes `phase_leakage.npz`, `phase_scores.csv`, `summary.json`, and `boundary_by_band.csv` under `data/psi/<condition>/`. The boundary table includes the white-line positions, adjacent retained centers, and the maximum absolute differences and their phase seeds. The archive preserves the paired OFF and ON differences for each phase and the incomplete and observed masks.

Export `psi_tfr_<condition>_mask_heatmap.pdf` and `psi_band_<condition>_boundary_max_points.pdf` in `figures/`. Use the same four condition names as Connectivity masking. All eight panels use the **PSI** top strip and 30 × 25 mm plotting boxes. Plot the maximum absolute OFF difference across phases with one row per beta band, using 57–64 s for the short settings and 37–84 s for the long settings. Mark BAD in gray and the actual Mask ON boundaries in 0.60 pt white dashes. Use one shared **Max. absolute PSI change** colorbar with linear scaling to 0.001 PSI units and logarithmic scaling above it. Plot the two ON boundary points per band with horizontal offsets and the first two NPG colors. Use one shared linear y scale and a framed legend inside the plotting box. Follow the [publication plot parameters](PLOT_PARAMETERS.md).

All four settings matched the predicted masks at both bands and all 5,000 output centers. The maximum ON difference was exactly zero at the first retained centers and across all 607,920 retained phase, band, and time cells. The production Build Tensor runner, following Preprocess Finish and using phase seed 1, reproduced the paired differences exactly at every grid cell in both modes for all four settings. The largest OFF difference outside BAD was 2.149 PSI units for Multitaper 5 s. The heatmaps share a 0–2.4 color scale and the boundary point figures share a labeled range from 0 to 1e-6 PSI units.

#### SpecParam masking across 20 contamination phases

Use the first `fixed` waveform in the S3 input archive. Keep the original 120 s, 500 Hz signal with an 8 µV in-band RMS and its transition at 59.5–60.5 s. Annotate [60, 61) s as BAD in all copies. Add each of the 20 Raw Power broadband phase realizations only in this interval. Use the four Raw Power masking conditions with three minimum cycles, no maximum-cycle cap, and Multitaper P = 4. Run Preprocess Finish and the production Periodic/Aperiodic runner with Mask OFF and ON. Fit 1–100 Hz and retain 2–95 Hz at 0.5 Hz spacing and a 24 ms effective hop. Use the S3 peak settings and a fit QC threshold of 0.6. Use a 1.5-bin frequency Gaussian, a centered 13-column time median, and an empty notch list. Keep the production decomposition and record its fit-eligibility mask and pre-QC fit quality. Disable temporary per-record fit reports during benchmark measurement.

Predict the joint-fit exclusion using the largest consumed TFR support radius plus 0.144 s for the six neighboring centers on each side. The predicted single-side radii are 2.531, 10.761, 1.644, and 2.644 s in condition order. Check the observed pre-fit exclusions and saved tensors. Locate the central white lines between adjacent excluded and eligible time centers. Use the first eligible center outside each line in each boundary comparison. Require paired QC passes for power differences, count the available phases, and report QC disagreements separately. Score Periodic from its saved dB contrast and Aperiodic in dB from the reconstructed fixed curve `10 * (offset - exponent * log10(frequency))`. Record native offset and exponent differences. Compare boundary and all retained differences with a tolerance of 1e-6 dB and record the input-spectrum difference before fitting.

Run `python -m paper.pd.validation.specparam_masking_phases compute` and `python -m paper.pd.validation.specparam_masking_phases plot` in `lfptp`. The default archive is `/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/specparam/`. Pass an empty directory to `--output` for an independent run. Save `phase_leakage.npz`, `phase_scores.csv`, `boundary_by_frequency.csv`, and `summary.json` under `data/<condition>/`. Use separate Periodic and Aperiodic panels and export 16 single-panel PDFs to `figures/`. The names are `specparam_<component>_tfr_<condition>_mask_heatmap.pdf` and `specparam_<component>_tfr_<condition>_boundary_max_curves.pdf`, using `periodic` or `aperiodic` as the component. Apply the [publication plot parameters](PLOT_PARAMETERS.md) with 30 × 25 mm boxes and **Periodic power** or **Aperiodic power** in the top strip. Use a shared color scale across the eight OFF heatmaps with a linear interval from 0 to 0.1 dB and logarithmic scaling above it. The short heatmaps span 57–64 s and the long heatmaps span 48–73 s. Shade BAD in gray and mark both observed boundaries with white dashed lines. Use light gray for time columns with zero valid QC-paired phases. Plot a common linear y scale for the ON curves and keep the left/right legend in the plotting box.

All 20 phases in every setting matched the predicted annotation mask. Both first eligible centers had 20 QC-paired phases in each setting, and QC pass status agreed between the clean and contaminated copies throughout the ON region. The maximum retained pre-fit spectral difference was 1.30e-11 dB. The eight heatmaps share a 0–60 dB color scale, and the eight curves share a labeled range of 0–1e-6 dB.

| Output | Maximum first-retained difference (dB) | Maximum over all retained cells (dB) | Retained cells above 1e-6 dB |
| --- | ---: | ---: | ---: |
| Periodic | 1.78e-7 | 0.02318 | 37,285 |
| Aperiodic | 1.68e-7 | 8.66e-4 | 22,804 |

The largest final differences for both components occurred at 30.360 s with Multitaper 5 s and phase seed 1. That column's pre-fit difference was 1.24e-13 dB. Refitting its clean and contaminated spectra individually with the same SpecParam model reproduced the final differences. Repeating the fit on the identical clean spectrum reproduced its output exactly. This identifies fit sensitivity to very small numerical input differences, including at times far from the annotated interval.

### SpecParam time-resolved recovery

Generate 20 single-channel, 120 s records per model at 500 Hz for `fixed`, `knee`, and `fixed_floor`. State A has exponent 1.5 and peaks at 16 and 25 Hz. State B has exponent 2.0 and peaks at 19 and 30 Hz. Gaussian standard deviations are 2 and 2.5 Hz and peak heights above background are 8 and 6 dB. The knee transition is 8 Hz in both states. The power-law and floor terms are equal at 80 Hz in both states. Generate independent Timmer–König states and crossfade from 59.5 to 60.5 s. Set the actual 1–100 Hz RMS of every final clean waveform to 8 µV with a single voltage gain. Apply the squared gain to the full and aperiodic PSD references. The periodic truth in dB is ten times the log10 ratio of the mixed full PSD to the mixed aperiodic PSD.

Use the Raw Power kernel-energy calibration and native time grids. Morlet FWHM is 0.3 or 5.0 s with a 24 or 250 ms effective hop. Multitaper uses T₀ of 0.3 or 5.0 s and P of 4 or 6 with a 50 ms hop. Estimate the native spectra over 11–109 s. Fit 1–100 Hz at 0.5 Hz spacing and score 2–95 Hz over 12.25–107.75 s. Use Gaussian peak width limits of 2–8 Hz (two standard deviations), maximum 8 peaks, minimum peak height 0.15 log10 power, peak threshold 2, and fit quality threshold 0.6. Fit quality is squared Pearson correlation of the fitted full and input log-power on the fit bins. Failed columns are missing. LFP-TensorPipe uses the package TFR and SpecParam fit. FieldTrip uses the same waveforms and its pinned MATLAB FOOOF for `fixed` and `knee`. The 50 Hz bin is included. Score the common valid columns per seed on each native grid. Average signed periodic differences across seeds for the TFR maps and compute MAE within each seed for the distributions.

Run from the repository root in `lfptp`. The staged inputs and backend fits allow each backend to run independently and the figures to be reproduced from the score archive. The SpecParam score commands default to `data/`, the per-seed scorer to `tables/`, and the renderers to `figures/` under the archive root. Use `--output` to override the destination. Keep the intermediate work directory explicit through `--work`.

```sh
archive="/Volumes/VAL/pd/summary/benchmarks/build_tensor/specparam"
python -m paper.pd.validation.specparam_benchmark prepare --work "$work"
python -m paper.pd.validation.specparam_benchmark lfp-tensorpipe --work "$work" --workers 4
python -m paper.pd.validation.specparam_benchmark fieldtrip-estimate --work "$work" --fieldtrip "$fieldtrip_root"
python -m paper.pd.validation.specparam_benchmark fieldtrip-fit --work "$work" --fieldtrip "$fieldtrip_root" --workers 4
python -m paper.pd.validation.specparam_benchmark score --work "$work" --output "$archive/data"
python -m paper.pd.validation.specparam_viz "$archive/data" --output "$archive/figures"
```

Archive results under `/Volumes/VAL/pd/summary/benchmarks/build_tensor/specparam/`. The `data/` directory contains the generating waveforms and parameters, the mean signed TFR differences with valid counts, paired seed-level scores, and the smoothing summary. The periodic figure set contains 36 baseline PDFs and fourteen smoothing PDFs. The baseline `spectral_periodic_<mode>_<method>.pdf` and `spectral_periodic_<mode>_<method>_seed_mae.pdf` show LFP-TensorPipe minus truth, FieldTrip minus truth, and LFP-TensorPipe minus FieldTrip as applicable. Use the Raw Power facet order. The separate `spectral_periodic_<mode>_tfr_truth.pdf` and `spectral_periodic_<mode>_psd_truth.pdf` show the analytic periodic contrast over time and in the two steady states, respectively. Both plot power relative to the aperiodic background in dB.

Label the TFR difference colorbars `Morlet periodic power difference (dB)` and `Multitaper periodic power difference (dB)`. Gray cells have zero QC-passing paired estimates across the seeds.

Export the estimated periodic TFRs as `spectral_periodic_<mode>_<method>_power.pdf` and `spectral_periodic_smoothing_<method>_power.pdf`. Reconstruct each seed-mean estimate in dB by adding the analytic periodic truth to the archived signed error for that estimate. Use the same QC support and native time columns as in the difference maps. Use the Raw Power sequential viridis colorbar, estimator columns, and time ticks at 30, 60, and 90 s. The fixed-floor figures contain the LFP-TensorPipe column. The smoothing figures show the four LFP-TensorPipe settings side by side. Use a common scale for all eight power figures, starting at 0 dB and rounding the largest fitted value up to the next 5 dB limit. Label the colorbar with the estimator name and `periodic power (dB)`. Use `--estimated-tfr` with the renderer to produce only the power TFR figures from the score archive.

Use a 6 × 25 mm plotting box for each `fixed_floor` MAE facet. The comparison panels in `fixed` and `knee` use 18 × 25 mm. The two-line method and model strip is 18 mm wide.

#### Steady-state periodic spectra and frequency-resolved MAE

Use inclusive Before (12.25–47.25 s) and After (72.75–107.75 s) windows. At each native 2–95 Hz bin, compute the mean absolute difference in periodic dB within each seed and state on the common valid samples. Save these paired scores in `spectral_s3_seed_frequency_mae.csv`. Average Before and After equally within each seed and show the seed mean with a pointwise ±1 SEM ribbon.

Plot the steady spectra as arithmetic means of fitted periodic dB contrasts on the paired valid support, averaging columns within each seed and then seeds equally. The vertical distance between an estimated curve and truth is the corresponding mean signed steady-state error. Use separate Before and After columns with dotted red truth, solid blue LFP-TensorPipe, and dashed green FieldTrip curves where available.

Export `spectral_periodic_<mode>_<method>_frequency_mae.pdf` and `spectral_periodic_<mode>_psd_<method>_steady.pdf`. Use the Raw Power parameter order, 30 × 25 mm plotting boxes, a logarithmic frequency axis, and shared ordinate limits within each figure family. Keep a clear gap between plotted data and the first-panel legend, above the MAE curves and below the steady spectra. The MAE panels use solid red for LFP-TensorPipe against truth, dashed blue for FieldTrip against truth, and solid green for the cross-tool comparison.

#### Prefit smoothing ablation

Compare LFP-TensorPipe with analytic truth in `fixed` for Morlet FWHM of 0.3 and 5.0 s and multitaper windows of 0.3 and 5.0 s at P = 4. Evaluate no smoothing, frequency only, time only, and frequency plus time. Smooth calibrated spectra in dB before fitting. Frequency smoothing is Gaussian with a standard deviation of 1.5 bins (0.75 Hz). Time smoothing is a centered 13-column median. Its first-to-last span is 0.288 s for 0.3 s Morlet, 3.000 s for 5 s Morlet, and 0.600 s for either multitaper window. The ablation compares the same setting on each method's native sampling grid. Apply frequency smoothing first when both are enabled. Use the same native estimator outputs and paired seeds as the baseline. For ablation TFR, overall MAE, frequency MAE, and Before/After spectra, use the intersection of the QC-passing time columns across the four LFP-TensorPipe variants for each seed. The FieldTrip fit stage runs the unsmoothed baseline cases.

For each estimator, facet each Periodic smoothing figure into 0.3 and 5.0 s rows. Place the four signed LFP-TensorPipe-minus-truth TFRs and the four estimated periodic TFRs side by side within each row of their respective figures. Share a colorbar across both rows. At each frequency, overlay four MAE curves and their seed-level SEM in a single 30 × 25 mm plotting box. Place the four seed-MAE boxplots in one 24 × 25 mm plotting box. In each 30 × 25 mm Before/After PSD panel, overlay the four fitted periodic curves and the corresponding analytic truth. Use the first four ordered NPG colors consistently across settings.

Place the TFR comparison in the colorbar label. Label the Before/After PSD y-axis `Periodic power (dB)` with the estimator and `fixed` setting on a second line. Identify the window in each row strip and the estimator and model in the frequency-MAE column strip. Reserve the space above facet strips as margin. Center the lines of each wrapped label and center the label on its axis or colorbar.

To extend an existing short-window run, retain its fit files in the work directory and run `lfp-smoothing --window 5` with the same SpecParam input archive. This fits only the fixed-mode 5 s Morlet and 5 s multitaper P = 4 spectra, including the unsmoothed fit that supplies Gaussian peak parameters. Each fit saves the periodic curve, Gaussian peaks, aperiodic parameters, R², and QC together. The eight 5 s fit files are archived in `data/periodic_smoothing_fits/`. Use the existing SpecParam score archive in the output directory to update the periodic smoothing entries and render the ten corresponding PDFs.

```sh
python -m paper.pd.validation.specparam_benchmark lfp-smoothing --work "$work" --window 5 --workers 4
python -m paper.pd.validation.specparam_benchmark score-smoothing --work "$work" --output "$archive/data" --window 5
python -m paper.pd.validation.specparam_viz "$archive/data" --output "$archive/figures" --smoothing-only
```

The `spectral_s3_smoothing_metrics.csv` table records input log-PSD error SD across seeds, steady 2–95 Hz and 10–36 Hz MAE, dual local-peak recovery (within 2 Hz of both true centers and at least 2 dB), matched Gaussian width bias, loss of inter-peak valley depth, switch midpoint bias, 10–90% transition broadening, and retention of valid fitted columns. For input variability, take the square root of the mean cross-seed sample variance across steady-state time–frequency cells. Width bias is the fitted minus true Gaussian width in units of two standard deviations. Valley depth is the difference between the smaller of the two recovered peaks and the minimum between them. The reported loss is truth depth minus fitted depth, conditional on dual-peak recovery. Include unusable columns in the dual-peak denominator and report the numbers of widths and valleys measured.

Use the 30 Hz minus 25 Hz periodic contrast, normalized by the Before and After means, for transition timing. Compare each estimate with the generating truth at the same sampling times. Within 57–63 s, select the rising midpoint crossing closest to the nominal 60 s switch. Compute width from the closest rising 10% and 90% crossings bracketing that midpoint in the same contiguous run of QC-passing columns. Require that this run spans the 10–90% truth interval to report a width. Report the number of seeds with measurable timing. Noisy estimates can cross the two thresholds during a brief excursion, so interpret width together with recovery and coverage. Score and plot again after changes to fits or scoring definitions. Changes confined to figure styles require only the rendering stage.

For seed-level periodic results, export `spectral_s3_smoothing_seed_metrics.csv` in `tables/` with one row per method, window, smoothing setting, and seed. Use 20 seeds in each of the sixteen groups. Record each available metric, its within-seed difference from no smoothing at the same window, and its contributing counts. Use percentage-point differences for dual-peak hit and QC rates. Keep undetectable transition metrics missing. Calculate full-band and beta MAE on the shared steady QC support, and quantify peak shape and timing with the existing recovery rules. QC retention covers the full 12.25–107.75 s evaluation interval. For within-seed prefit error SD, compute the time variance of PSD errors in dB at each frequency in each steady state, then take the square root of their mean. Rebuild the calibrated fixed-mode input spectra for the four Periodic TFR settings and reuse the saved periodic curves and Gaussian peaks for the remaining metrics.

For each estimator, export `spectral_periodic_smoothing_<method>_seed_recovery.pdf` and `spectral_periodic_smoothing_<method>_seed_shape_timing.pdf` with a row for each window. The recovery figure has five columns for within-seed prefit SD, full-band MAE, beta MAE, dual-peak hit rate, and QC retention. The shape and timing figure has four columns for peak-width bias, valley-depth loss, midpoint bias, and 10–90% broadening. Draw one 24 × 25 mm boxplot panel per metric with four NPG-colored categories and their seed points. Use the same seed jitter across categories, linear y-axes shared across windows and estimators for each metric, and transparent backgrounds. Span the pooled recovery values across all four settings and include zero for signed errors. Label groups with fewer than 20 valid seed values.

```sh
python -m paper.pd.validation.specparam_smoothing_seed --archive "$archive/data" --work "$work" --output "$archive/tables"
python -m paper.pd.validation.specparam_smoothing_seed_viz "$archive/tables" --output "$archive/figures"
```

Pass `--window 5` to the seed-metric scorer to update the 5 s rows of an existing 0.3 s seed table. Both scoring commands retain previously computed rows for the other window when given a window selector.

#### Aperiodic parameter recovery

Use the same waveforms, estimator settings, fit bins, peak settings, seed pairing, and fit-quality threshold as the periodic benchmark. For `fixed` and `knee`, compare LFP-TensorPipe minus truth, FieldTrip minus truth, and LFP-TensorPipe minus FieldTrip. For `fixed_floor`, compare LFP-TensorPipe minus truth. For the `fixed` smoothing ablation, compare each of the four LFP-TensorPipe settings with truth on their common valid columns. The standard fit stages save the periodic curve, fitted aperiodic parameters, squared correlation, and QC status together from each fit. Validate that the exported parameters reconstruct each backend's fitted aperiodic spectrum.

Take the stable-state amplitude from the nominal aperiodic PSD and its generating model. Multiply the amplitude and linear floor by the squared per-record voltage gain before computing truth in fitted units. Score offset differences as ten times the difference of log10 offsets, exponent and native knee differences by subtraction, and floor differences in µV²/Hz. Also compare knee frequency $k^{1/\chi}$ in Hz, with 8 Hz as the truth in both states. Retain $k=0$ as 0 Hz for a positive exponent. Count knee frequency only where the conversion is finite and the exponent is positive. A fitted floor of zero is a valid boundary value. The true exponent is 1.5 in A and 2.0 in B. The floor and the power-law term cross at 80 Hz in both states.

Exclude 59.5–60.5 s, inclusive, from parameter differences and their coverage. For each parameter and time point plot the mean signed difference over the QC-passing paired seeds and ±1 SEM where at least two seeds contribute. Draw isolated valid time points and report the effective seed count at each time. Use the Before (12.25–47.25 s) and After (72.75–107.75 s) windows for the steady summary. Average signed and absolute errors within each seed before aggregating across seeds. Report mean, quartiles, contributing seeds, valid seed–time columns, and eligible columns for each state, parameter, setting, and comparison.

Export `spectral_aperiodic_<mode>_<method>_difference.pdf` for the three modes and `spectral_aperiodic_smoothing_<method>_difference.pdf` for the ablation. Use one row per native estimator setting, one column per parameter, and a coverage column. Overlay applicable comparisons in each 30 × 25 mm parameter box. Use an 8 mm horizontal gap for parameter tick labels. Share linear parameter limits across settings and estimators within each mode. Use ±10 dB for fixed and fixed-floor offset and ±0.6 for fixed exponent. Use the fixed limits for its smoothing ablation. Use ±40 dB for knee offset, ±2.5 for its exponent, ±10⁶ for native knee error, and ±25 Hz for knee frequency error. Use ±1.0 for fixed-floor exponent and ±0.04 µV²/Hz for floor error. Count panels span 0–20 seeds. Mark each continuous excursion of the mean beyond a panel limit with a directional triangle at its boundary and clip the visible SEM band at that boundary. Report the fraction of finite native knee means outside the visible range in each row. Use the Coherence-style transition midpoint marker on the parameter and coverage axes. Export a transparent page and plotting area with colored facet strips. Archive both fitted components in `spectral_s3_aperiodic.npz` for every backend, condition, mode, and smoothing combination. Each fit has `periodic_db`, `parameters`, `r_squared`, and `qc_pass` entries with its existing fit-file stem as a prefix. Periodic curves use the saved score frequency bins. Both components use the condition's native time grid, given by `times_s` and `sampled`. The same archive contains the parameter truth and plot statistics. Save the Before/After summary as `spectral_s3_aperiodic_steady.csv`.

After the standard fit stages, score and render the aperiodic figures from their combined output.

```sh
python -m paper.pd.validation.specparam_aperiodic score --work "$work" --output "$archive/data"
python -m paper.pd.validation.specparam_aperiodic_viz "$archive/data" --output "$archive/figures"
```

For an existing run with periodic-only fit files, run the aperiodic export stages on the matching SpecParam inputs and prepared FieldTrip spectra. Keep the original periodic fit files available in that work directory. Use `--backfill` so scoring joins the newly exported parameters with those original periodic curves after checking their native time axes and QC masks.

```sh
python -m paper.pd.validation.specparam_benchmark lfp-aperiodic --work "$work" --workers 4
python -m paper.pd.validation.specparam_benchmark fieldtrip-aperiodic --work "$work" --fieldtrip "$fieldtrip_root" --workers 4
python -m paper.pd.validation.specparam_aperiodic score --work "$work" --output "$archive/data" --backfill
python -m paper.pd.validation.specparam_aperiodic_viz "$archive/data" --output "$archive/figures"
```

### Burst ground-truth validation

B4 evaluates four Burst estimators against the known low-beta events in a dual-carrier synthetic signal. The 16 Hz and 25 Hz carriers share Tukey envelopes, and scoring uses the 13–20 Hz band. The validation YAML fixes the 20 paired seeds, estimator settings, and threshold and duration rules. Event and occupancy scoring apply a two-cycle minimum with no maximum duration.

Run from the repository root in the `lfptp` Conda environment. Set `burst_output` to a fresh output directory.

```sh
PYTHONPATH=src python -m paper.pd.validation.burst_benchmark --output-root "$burst_output"
PYTHONPATH=src python -m paper.pd.validation.burst_viz "$burst_output"
```

Use `--replicate 1` with the compute command for a one-seed check. The benchmark archives truth, scores, and threshold replay checks under `data/`. The renderer writes `burst_waveform_truth.pdf` and `burst_detection_snr_transition.pdf` under `figures/` following [PLOT_PARAMETERS.md](PLOT_PARAMETERS.md) via shared primitives in `paper/pd/viz/defaults.py`: canonical Section 2.1 Tukey boxplots (`width = 0.54`, `cap = 0.26`, NPG 30% fill, `#333333` `0.60 pt` borders/whiskers, `#111111` `0.70 pt` 100% median and `1.00 pt` 75% mean lines, `s = 4.0` `#222222`-outlined dots), 6-slot paired `(Threshold only, Threshold + 2-cycle gate)` boxplots with `#777777` `0.45 pt` `alpha = 0.70` paired lines and `o`/`s` markers in `Short transients (/5)`, `4.5 mm` opaque top/right facet strips, dynamic tick-aware horizontal panel gaps, one framed bottom legend (`Patch` swatches for `A/B/C` and outlined `o`/`s` gate markers), and calibrated `1.50 mm` axis-title edge gaps on `burst_waveform_truth.pdf`. Editing `burst_viz.py` invalidates only the two exported PDFs (not upstream `data/` tables). The full run is archived under `/Volumes/VAL/pd/summary/benchmarks/build_tensor/burst/`.

#### Burst masking across 20 clean records and 20 contamination phases

Use all 20 archived B4 `ch01` waveforms at 500 Hz for 120 s, from `seed-01` to `seed-20`. Add the same 16 Hz probe within the packet-free [57, 63) s interval of each waveform. Set its peak amplitude to the archived `seed-01` low-SNR 16 Hz packet amplitude of about 3.82 µV and its phase to π/4 at 60 s. Use one-second raised-cosine ramps on [57, 58) and [62, 63) s around the [58, 62) s plateau. Add the [60, 61) s BAD annotation to each clean probe trace and its 20 contaminated copies. Inject the Raw Power 2–95 Hz equal-power broadband disturbance at 1 mV RMS inside BAD. Cross every clean waveform with the same 20 contamination phases to obtain 400 matched cases. Replay the P75 threshold archived for each clean seed and method for `beta_low` (13–20 Hz) in both modes and all its contaminated copies. Inherit the B4 duration gate with `min_cycles=2.0` and `max_cycles=None`. Use an empty notch list and the native 2 ms grid. Run Preprocess Finish and the production Burst runner for Hilbert IIR, Hilbert FIR, Morlet, and Multitaper. Their expected per-side guards are 169, 121, 215, and 135 samples, respectively.

Run OFF and Mask + isolation for all 420 waveforms. Observe each estimator's magnitude before thresholding and guard exclusion inside the production run. Use the recorded raw support to map each observed segment back to its native samples. Check the actual output masks and retained values against the predicted support. For the segment edge curve, compare each contaminated Mask + isolation pre-guard envelope with the corresponding clean OFF envelope. Verify pre-guard agreement between the clean and contaminated isolation runs outside BAD to identify the segmentation effect. Divide each pair's absolute error by its clean P75 and take the pointwise maximum across all 400 pairs. On each side compare the RMS of that curve within the guard and the adjacent retained window of equal length. For BAD leakage, compare the dirty and corresponding clean envelopes within the same mode before guard exclusion, divide the absolute difference by the pair's P75, and take the pointwise maximum across both seed axes. Evaluate it outside the BAD body, including the valid raw samples in the guards. For final Burst states, native output differences, and occupancy, use each method's common finite sample support across both modes and all pairs. Record the native valid and burst durations and the paired occupancy difference in percentage points.

Run `python -m paper.pd.validation.burst_masking_phases compute` and `python -m paper.pd.validation.burst_masking_phases plot` in `lfptp`. The default archive is `/Volumes/VAL/pd/summary/benchmarks/build_tensor/masking/burst/`. Use an empty `--output` for an independent run. Save `edge_guard.npz`, `phase_leakage.npz`, `phase_scores.csv`, `boundaries.csv`, and `summary.json` under `data/<method>/`. Save the clean seed, contamination phase, and mode axes with the native outputs and pre-guard envelopes, and identify every paired score by both seeds. Write `burst_<method>_edge_guard.pdf` and `burst_<method>_bad_leakage.pdf` from the pointwise maxima across the 400 pairs. Use 59–62 s on both figures, distinct shading for BAD and the guards, and dashed lines at the actual isolation boundaries. Share y limits across the four methods for each figure type. Use the [publication plot parameters](PLOT_PARAMETERS.md) with 30 × 25 mm boxes, the method name in the top strip, and PDF-only export.

All 3,360 production runs matched the predicted masks. For each clean recording and method, all 20 contaminated ON envelopes matched the paired clean ON envelope exactly outside BAD before guard exclusion. The native Burst outputs agree on every retained sample, and occupancy differences in ON are zero. The edge-guard maximum across 400 pairs equals the maximum across the 20 clean traces. Its RMS is evaluated over each guard and each adjacent equal-length retained window.

| Method | Edge RMS left / right guard (P75 units) | Largest retained-window edge RMS (P75 units) | OFF peak BAD leakage inside guard (P75 units) | ON peak BAD leakage inside guard (P75 units) | Maximum retained OFF state mismatch (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hilbert IIR | 0.400 / 0.525 | 0.0319 | 160.30 | 0 | 0.422 |
| Hilbert FIR | 0.475 / 0.613 | 0.0490 | 160.60 | 0 | 0.336 |
| Morlet | 0.284 / 0.289 | 1.04e-15 | 165.54 | 0 | 0.0017 |
| Multitaper | 0.396 / 0.455 | 7.57e-16 | 130.26 | 0 | 0.0729 |

The maximum Morlet OFF mismatch affected one sample at the fixed threshold. In the worst Multitaper OFF pair, contamination extended a 50-sample supra-threshold run to 875 samples. It passed the 61-sample duration gate and changed the state of 43 retained samples, whose pre-guard envelope values agreed within numerical precision.

### Filter ground-truth validation

The Filter benchmark evaluates synthetic 500 Hz LFPs. It scores the centered band-pass response (F1), paired ON/OFF interference subtraction (F2), BAD-boundary leakage and clean segmentation effects (F3), and MNE/MATLAB numerical equivalence (F4). Filter FIF and FieldTrip MAT exports preserve identical double-precision input samples. The two tools use the same generated records. The adjacent physiological peak is part of the clean reference.

Run these commands from the repository root in the `lfptp` environment.

```sh
python -m paper.pd.validation.filter_stats --config paper/pd/configs/validation/filter_benchmark.yaml --stage export --workers 4
```

Start MATLAB from the repository root and pass the `output_root` in the benchmark configuration to the reference runner. The runner uses the pinned original CleanLine and removePLI sources exported alongside the inputs. FieldTrip's conventional and matched FIR outputs and wall times are saved per synthetic case.

```matlab
addpath(fullfile(pwd, 'paper', 'pd', 'validation', 'matlab'));
run_filter_references("/Volumes/VAL/pd/summary/benchmarks/filter_validation", "all");
```

```sh
python -m paper.pd.validation.filter_stats --config paper/pd/configs/validation/filter_benchmark.yaml --stage all --workers 4
python -m paper.pd.validation.filter_viz --config paper/pd/configs/viz/filter_validation.yaml
```

`--dry-run` shows the selected cases or figures. The compute CLI also accepts `f1`, `f2`, `f3`, or `f4`. Per-case F2 scores allow the long external comparison to resume. A visualization YAML may select individual figures for redraw while preserving the other entries in the figure manifest. The results directory contains the input and external manifests, replicate-level CSVs, the 64 prespecified paired contrasts, the acceptance table, the summary workbook, and five descriptively named PDF figures. Original-input snapshots and execution settings accompany the results for replay.

### Filter figure replay

Use the source modules under `paper.pd.validation.filter_figures` to replay the selected manuscript figures. Run modules with `python -m` from the repository root in `lfptp`, give `--repo` the checkout path, and use a fresh destination for each output. The figure data come from the Filter benchmark archive. [Panel specifications](PLOT_PARAMETERS.md)

| Figure family | Module suffix | Replay input and arguments |
| --- | --- | --- |
| F1 band-pass agreement | `f1_agreement.plot_bandpass_psd_panels`, `f1_agreement.plot_bandpass_waveform_panels`, `f1_agreement.plot_bandpass_acceptance_panels` | Give `--benchmark` the Filter archive root and `--output` an output directory. These panels use the archived `diagnostics/f1_agreement/f1_08_clean_fieldtrip_fir.mat` and the F1 response and alignment results. |
| F2 waveforms and PSD | `f2_line_noise.plot_line_noise_grid` | Give `--example` the archived `diagnostics/f2_line_noise/line_noise_example.npz`, `--removepli-waveforms` the companion `removepli_entered_frequency_waveforms.npz`, and `--output` the PDF path. Use `--methods-only` for the manuscript's four method rows. |
| F2 descriptive statistics | `f2_line_noise.plot_line_noise_statistics` | Its scoring CLI accepts `--benchmark` and an empty `--output` directory for the 20 stationary 60 s cases. For redraws, load `diagnostics/f2_line_noise/line_noise_statistics.csv` with pandas and pass the resulting DataFrame to `plot_statistics()`. Save the returned figure. |
| F4 implementation error | `f4_equivalence.plot_implementation_error` | Give `--results` the archived `diagnostics/f4_equivalence/implementation_error_checks.csv` and `--output` the PDF path. |

To regenerate the 20 F4 inputs, run `f4_equivalence.run_implementation_equivalence prepare` with `--repo`, `--archive`, and a fresh `--stage` directory. Run the MATLAB reference runner from the preceding section on that stage, then use `score` with the same paths. The resulting `implementation_error_checks.csv` supplies the F4 plot.

### `paper/pd/validation/import_stats.py`

- Responsibility: Layer 3 cross-vendor import validation statistics,
  orchestration, and environment-decoupled adapters covering all three vendors
  under `/Volumes/VAL/pd/demo/`:
  - **Cross-tool agreement**: **Medtronic** (3 real clinical Percept JSON
    reports totaling 18 `BrainSenseTimeDomain` streaming runs evaluated at
    per-run `(record_id, run_index)` granularity, plus `MOCK9` pure
    `IndefiniteStreaming` unsupported-mode boundary check; 5 corrupted
    Perceive MockData files `MOCK2/6/8/10/14` excluded by default via
    `DEFAULT_EXCLUDED_RECORDS`) vs. DBScope, ALFA, BRAVO, and DBSsync.
  - **Vendor sidecar consistency**: **PINS** (7 clinical 4-file bundles)
    verifying native LFP-TensorPipe parsing against an independent
    `vendor_sidecar` reference reconstructed directly from `_Para.txt`
    (`Sampling channel`, `Sampling rate`, and `Part 4: Packet loss` detail),
    raw `.txt` µV samples, and `RealTimeMarker_*.txt` (`NNSR_TOOLBOX` excluded
    as a comparator due to closed-source `.data` framing and off-by-one NaN
    defects).
  - **Dual-export format consistency**: **SceneRay** (61 paired recordings
    across 15 subjects) comparing native LFP-TensorPipe parsing of packet-row
    `*_uv.csv` against vendor sample-row `*_uv_reorg.csv`.
- Inputs: `/Volumes/VAL/pd/demo/` vendor records parsed directly with
  `lfptensorpipe.io`, plus standardized external comparator exports (`.npz`,
  `.fif`, `.mat`, `.csv`, or in-memory `ImportedRecord` objects) indexed via a
  manifest with optional `run_index` (scaffolded by
  `write_external_manifest_template`).
- Outputs: record-level and channel-level comparison tables (channel mapping
  and polarity sign, sampling rate difference, sample-count difference, unit
  and amplitude scale ratio, packet-loss mask IoU/Dice and gap policy,
  valid-overlap grid waveform errors, conditional de-gapped valid-sequence
  errors `ValidSeq*` when grid alignment/gap policy differs, and Bland-Altman
  bias/LoA), vendor-by-comparator summary tables, faceted contract matrix
  tables (including subject-level SceneRay aggregation), optional gap-window
  trace tables, and CSV/XLSX/PKL exports via `run_import_benchmark` and
  `export_import_benchmark`.
- Workflow position: standalone technical validation backend and orchestrator
  for cross-vendor import benchmarking prior to plotting in
  `paper/pd/validation/import_viz.py`.

### `paper/pd/validation/import_viz.py`

- Responsibility: publication-ready visualization wrappers for cross-vendor
  import validation built on `paper.pd.viz.visualpaper` (`boxsize` in mm with
  `top` and `right` facet strips) and styling defaults from
  `paper/pd/viz/defaults.py`.
- Inputs: `ImportBenchmarkBundle` or tidy DataFrames produced by
  `paper/pd/validation/import_stats.py`.
- Outputs: PDF/PNG figures for (1) the faceted contract and packet-loss
  compliance matrix (`plot_import_contract_matrix`, supporting compact summary
  mode and record mode with optional `aggregate_sceneray_by="subject"`),
  (2) channel-level waveform error, de-gapped sequence error, scale-ratio, and
  gap-IoU distributions (`plot_import_error_distributions`, with explicit
  `ε = 1e-9 µV` floor and tolerance reference lines), and (3) representative
  packet-loss window waveform and residual traces (`plot_import_gap_traces`),
  plus a batch driver (`plot_import_validation_suite`).
- Workflow position: manuscript and supplement figure generator for Layer 3
  cross-vendor import validation.

### `paper/pd/validation/signal_repair_gap_validation.py`

- Responsibility: synthetic packet-scale `BAD_gap` interpolation benchmark and
  figure renderer evaluating all four `Signal Repair` gap methods (`Linear`,
  `PCHIP`, `Empirical residual`, `AR conditional`) through
  `lfptensorpipe.preproc.signal_repair.repair_signal` across `6`, `45`, and
  `125` dropped samples (`12`, `90`, and `250 ms` at `500 Hz`).
- Inputs: Timmer–König stationary LFP replicates generated via
  `lfptensorpipe.ground_truth.ecg.generate_b3_base_lfp` (`seed = 42`,
  `replicates = 40..59`, `ch01..ch08`, calibrated to `8 µV` RMS across
  `1–100 Hz`), with downstream Morlet Raw Power (`FWHM = 0.3 s`,
  `hop_s = 0.025 s`, `2–95 Hz`).
- Outputs: archived data (`gap_validation.npz`, `gap_summary_metrics.csv`,
  `run_summary.json`) and 3×4 panel-by-facet publication PDFs (`±180 ms`
  time-domain overlays/residuals, `±0.5 s` Morlet difference and MAE heatmaps,
  and pointwise Low/High beta `[13, 20]` / `[20, 35]` Hz Mean ± SEM curves)
  under `/Volumes/VAL/pd/summary/benchmarks/signal_repair_validation/`.
- Workflow position: standalone `compute` / `plot` / `all` validation runner
  for `Signal Repair` gap interpolation prior to filtering and TFR extraction.

### `paper/pd/validation/signal_repair_peak_validation.py`

- Responsibility: synthetic single-sample peak interpolation benchmark and
  figure renderer comparing `Uncorrected`, `Linear` (`interp_linear_1d`), and
  `PCHIP` (`interp_pchip_1d`, `context_samples = 2`) across injected peak
  amplitudes of `50`, `250`, and `1000 µV` without detector confounding.
- Inputs: the same 20-replicate × 8-channel `8 µV` LFP pool, Morlet Raw Power
  grid (`FWHM = 0.3 s`, `hop_s = 0.025 s`, `2–95 Hz`), and `1–200 Hz`
  band-pass FIR filtering via
  `lfptensorpipe.preproc.filter.finalize_reviewed_lfp_filter` for Gibbs
  ringing comparison.
- Outputs: archived data (`peak_validation.npz`, `peak_summary_metrics.csv`,
  `peak_run_summary.json`) and 3×3 panel-by-facet publication PDFs (`±50 ms`
  raw overlays/residuals and filtered Gibbs ringing residuals, `±0.5 s` Morlet
  difference/MAE heatmaps, and pointwise Low/High beta Mean ± SEM curves)
  under `/Volumes/VAL/pd/summary/benchmarks/signal_repair_validation/`.
- Workflow position: standalone `compute` / `plot` / `all` validation runner
  for `Signal Repair` single-sample peak interpolation.

### Build Tensor runtime benchmark figures

Render three unnumbered transparent vector PDF panels from the archived 60 s
Apple M6 Mac mini `Build Tensor` timing run
(`/Volumes/VAL/pd/summary/benchmarks/build_tensor/mac_mini_macos/60s/`,
reading `single_runs.csv` and `group_runs.csv`) using
`paper/pd/validation/build_tensor_runtime_viz.py`.

```sh
conda run -n lfptp python -m paper.pd.validation.build_tensor_runtime_viz
```

Pass `--benchmark` to select another 60 s archive root and `--output` to
override the default destination
(`/Volumes/VAL/pd/summary/benchmarks/build_tensor/mac_mini_macos/figures/`).
Rendering reads archived CSV measurements only and does not trigger benchmark
recomputation.

All three panels follow [publication plot parameters](PLOT_PARAMETERS.md):
Arial Unicode MS (`pdf.fonttype = 42`), 7 pt axis and bold top-strip labels,
6 pt tick labels and legends, 0.60 pt left/bottom spines, major ticks, bar
outlines, and legend frames, 1.00 pt data curves, `grid=False`, ordered NPG
colors starting at `#E64B35`, 4.5 mm `#D7E3E0` top strips with 2.0 mm padding
drawn via `visualpaper._add_strips_mm`, and transparent 600 dpi vector PDF
export.

| Output PDF | Content (60 s, 500 Hz, 8 ch / 6 pairs, 5–45 Hz baseline) | Geometry |
| --- | --- | --- |
| `runtime_metrics_60s.pdf` | Vertical barplot (median wall time with 3 formal repeat points and numeric annotations) across all 11 single metrics (including `fixed`, `knee`, and `fixed_floor` SpecParam), combined 6 undirected metrics, and all 11 metrics combined at 75% CPU (9 slots), grouped into Local, Undirected, Directed, and Combined families using the first four NPG colors. | 96 × 25 mm plotting box |
| `runtime_cpu_scaling.pdf` | Wall time versus CPU slot budget (`1, 3, 6, 9, 12` slots on the 12-core host) for `All 11 (fixed)`, `TRGC`, `All 6 undirected`, and `PSI`, with a dotted reference line at the default 75% budget (9 slots) and 3 repeat points per setting. | 30 × 25 mm plotting box |
| `runtime_parameter_scaling.pdf` | 1×4 faceted grouped barplot at 75% CPU comparing `TRGC`, `SpecParam (fixed)`, and `Coherence` across `Hop (s)` (`0.1, 0.05, 0.025`), `Freq. step (Hz)` (`1.0, 0.5`), `Method` (`Morlet, Multitaper`), and `Sample rate (Hz)` (`250, 500`) on a shared 0–45 s y-axis with 3 repeat points per bar. | `(30, 25, 25, 25) × 25 mm` boxes, 3 mm gaps |

### Clinical cross-vendor Build Tensor benchmark

Evaluate cross-tool agreement on six preprocessed clinical DBS recordings spanning
three manufacturers under `/Volumes/VAL/pd/derivatives/lfptensorpipe/sub-benchmark/`
(`Medtronic1`, `Medtronic2`, `PINS1`, `PINS2`, `Sceneray1`, `Sceneray2`; 24 usable
channels, `preproc/finish/raw.fif`, `notches = []`). Both `LFP-TensorPipe` and the
external comparators consume identical double-precision waveforms and intersect
strict `BAD`/`EDGE` support-radius masks with estimator finite boundaries.

- **Connectivity pairs (21 ordered pairs shared by undirected and directed metrics)**:
  - `Medtronic1` (`1_3_L -> 0_2_R`), `Medtronic2` (`0_2_L -> 1_3_R`), and `PINS1`
    (`2_4 -> 6_8`) each contribute one bilateral left-to-right pair because only one
    usable channel is present per hemisphere.
  - `PINS2` (`1–4` left, `5–8` right) and `Sceneray1`/`Sceneray2` (`0–7` left, `8–15`
    right) retain ipsilateral pairs only, ordered strictly from smaller to larger
    contact index (6 pairs per record; reverse directions are omitted for directed
    metrics).
- **Kernels and grids**:
  - `morlet_0p3s`: Morlet wavelet, `FWHM = 0.3 s`, `min_cycles = 3.0`, nominal
    `hop_s = 0.025 s`.
  - `multitaper_5s_p6`: DPSS multitaper, `T0 = 5.0 s`, `P = 6.0`,
    `mt_min_cycles = 3.0`, nominal `hop_s = 0.250 s` (FieldTrip sets
    `cfg.dpsszeromean = 'yes'` and `cfg.dpsscenter = 'earlier'`).
  - Raw Power and frequency-resolved connectivity (`Coh`, `|imCoh|`, `PLV`, `ciPLV`,
    `PLI`, `wPLI`, `TRGC`): `2–75 Hz` at `1.0 Hz` step (`74` bins).
  - `PSI` uses frequencies strictly inside each beta band. The 1 Hz grid supplies
    14–19 Hz for low beta (five adjacent products) and 21–34 Hz for high beta
    (thirteen adjacent products).
  - `SpecParam` (`fixed` mode only): unsmoothed impulse-calibrated PSD fitted across
    `1–80 Hz` (`0.5 Hz` step, `peak_width_limits = (2.0, 8.0)`, `max_n_peaks = 8`,
    `min_peak_height = 0.15`, `peak_threshold = 2.0`, `QC R² >= 0.6`), scored and
    exported over `2–75 Hz` (`147` bins).
- **Comparators**: FieldTrip (`/Users/mojackhu/Github/fieldtrip`, `lfp-tensorpipe`
  branch) for Raw Power, SpecParam `fixed` (`ft_specest_fitparametric`), `Coh`,
  `|imCoh|`, `PLV`, `wPLI`, `PSI`, and `TRGC`; Brainstorm
  (`/Users/mojackhu/Github/brainstorm3`) for `ciPLV` and `PLI` (native Brainstorm
  `morlet_transform` + `bst_phase_sync` for Morlet; FieldTrip DPSS coefficients +
  `bst_phase_sync` for Multitaper).
- **SpecParam QC agreement.** For each channel and estimator setting, pair the
  LFP-TensorPipe and FieldTrip pass/fail decisions at the same eligible time
  points (`mask_specparam`). Report the percentage of matching decisions and
  Cohen’s κ. When both tools always pass or both always fail on a nonempty set
  of eligible times, observed and expected agreement both equal 1. The standard
  κ formula then gives `0/0`. By benchmark convention, report **κ = 1.0** for
  that channel and include it in the channel median. With no eligible paired
  times, both agreement measures are undefined (`NaN`).
  - In the archived Multitaper results, both tools passed at every eligible time
    on 13 of 24 channels (100% observed agreement on each). The median κ across
    all 24 channels is **1.0** under this convention. The median for the other
    11 channels, where the standard formula is defined, is **0.315794**.
- **Decoupled stages and invalidation**:
  - Clinical pair masks use both constituent channel identities. Each TRGC fit
    group uses its own valid window centers in forward and reversed time.
    Fully masked representative surfaces are rendered as missing data.
  - `paper/pd/validation/clinical_build_tensor_benchmark.py` (`prepare`, `compute-lfp`,
    `compute-fieldtrip`, `compute-fieldtrip-spectral`, `compute-brainstorm`, `score`) and
    `paper/pd/validation/run_fieldtrip_clinical.m` archive matched inputs, paired
    estimates, and summary tables under
    `/Volumes/VAL/pd/summary/benchmarks/build_tensor/clinical/{data,tables}/`.
  - `paper/pd/validation/clinical_build_tensor_viz.py` (`render`, supporting
    `--overview-only` for the six Tier 1 overview figures) reads only archived
    `.npz` and `.csv` outputs to generate publication PDFs under
    `/Volumes/VAL/pd/summary/benchmarks/build_tensor/clinical/figures/{overview,raw_power,specparam,connectivity}/`
    following [publication plot parameters](PLOT_PARAMETERS.md): Arial Unicode MS
    (`pdf.fonttype = 42`, `7 pt` axis / bold `#D7E3E0` top-strip / legend labels
    with `2.0 mm` pad, `6 pt` ticks and callouts, strict `>= 6 pt` floor), `1.50 mm` edge-to-edge
    global axis-label gaps, ordered NPG vendor palette (`#E64B35` Medtronic /
    `#4DBBD5` PINS / `#00A087` SceneRay), and transparent 600 dpi vector PDF
    export. The six Tier 1 overview PDFs keep total exported width `<= 190 mm`,
    encode the kernel setting (`Morlet 0.3 s` or `Multitaper 5 s, P = 6`) in the
    shared y-axis label, and use `(18, 25) mm` (`3×5` MAE boxplots with `0.30`
    fill, median `0.70 pt`, mean `1.00 pt`, `s = 4` points, legend in the
    bottom-right empty cell), `(28, 23) mm` (`3×4` beta agreement scatter with
    pooled `low-β` + `high-β` `PSI (β)`, `15.5 mm` horizontal gap, and centered
    horizontal bottom legend, matching the exact `28 × 23 mm` box size and
    4-column pitch of `Fig. 6B–C`), and `(24, 25) mm` (`2×5`
    frequency MAE lineplots with `band_shadows`, log ticks
    `2, 4, 8, 13, 35, 75 Hz`, and legend in the bottom-right empty cell).
    Editing figure styling invalidates only `render`.

```sh
clinical_out="/Volumes/VAL/pd/summary/benchmarks/build_tensor/clinical"
conda run -n lfptp env PYTHONPATH=src python -m paper.pd.validation.clinical_build_tensor_benchmark prepare --output "$clinical_out"
conda run -n lfptp env PYTHONPATH=src python -m paper.pd.validation.clinical_build_tensor_benchmark compute-lfp --output "$clinical_out"
conda run -n lfptp env PYTHONPATH=src python -m paper.pd.validation.clinical_build_tensor_benchmark compute-fieldtrip --output "$clinical_out" --fieldtrip-root ~/Github/fieldtrip
conda run -n lfptp env PYTHONPATH=src python -m paper.pd.validation.clinical_build_tensor_benchmark compute-brainstorm --output "$clinical_out" --fieldtrip-root ~/Github/fieldtrip --brainstorm-root ~/Github/brainstorm3
conda run -n lfptp env PYTHONPATH=src python -m paper.pd.validation.clinical_build_tensor_benchmark score --output "$clinical_out"
conda run -n lfptp env PYTHONPATH=src python -m paper.pd.validation.clinical_build_tensor_viz --archive "$clinical_out"
```

## Streamlined synthetic Build Tensor, Masking, Filter F3, and re-referencing publication figures

To condense the archived synthetic Build Tensor (`raw_power`, `specparam`, `burst`,
8 connectivity metrics), shared annotation masking (48 conditions), Filter F3
(`BAD`-boundary isolation), and clinical multi-reference re-referencing outputs
into `<= 190 mm` publication-ready vector PDFs strictly compliant with
[publication plot parameters](PLOT_PARAMETERS.md) (homogeneous canvases per
Section 1.1, Arial Unicode MS `7 pt` axis / bold `#D7E3E0` top and `#E3DCCF`
right opaque facet strips with `2.0 mm` padding, `6 pt` ticks / inside-box
legends / callouts, outward `0.60 pt × 2.5 pt` ticks with `1.0 pt` pad,
`1.50 mm` calibrated edge-to-edge axis-label spacing, ordered NPG palette,
lowercase Greek band names `δ, θ, α, low-β, high-β, γ`, 6-band `band_shadows`,
and 600 dpi transparent vector PDF export):

- **`paper/pd/validation/synthetic_build_tensor_overview_viz.py`** reads
  already-archived CSV, NPZ, JSON, PKL, and MAT outputs under
  `/Volumes/VAL/pd/summary/benchmarks/` (recomputing only the bandpass-only
  `1–200 Hz` FIR traces for `fig5_filter_f3_compact.pdf` and pure FIR-notch
  `50/100/150 Hz` traces for `filter_f3_boundary_isolation.pdf` from archived
  `filter_validation/inputs/f3_global_{step,spike}.mat` alongside their
  archived FieldTrip `firws` references) and exports streamlined overview and
  main-figure (`Fig. 5`) PDFs under
  `/Volumes/VAL/pd/summary/benchmarks/build_tensor/synthetic_overview/figures/`
  plus the single-page Filter F3 boundary-isolation PDF under
  `/Volumes/VAL/pd/summary/benchmarks/filter_validation/diagnostics/f3_boundary/`:
  - `synthetic_overview_mae_morlet_0p3s.pdf`,
    `synthetic_overview_mae_multitaper_5s_p6.pdf`, and
    `synthetic_overview_mae_all6_settings.pdf` (Figure 5E, 10 spectral
    and connectivity metrics across canonical kernels with two-line centered
    x-tick labels and all 6 kernel settings with 90° vertically centered
    x-tick labels);
  - `synthetic_overview_steady_morlet_0p3s.pdf` supplies Figure S13B.
    `synthetic_overview_frequency_mae_canonical.pdf` supplies Figure S14.
  - `synthetic_overview_specparam_modes_periodic.pdf`,
    `synthetic_overview_specparam_modes_aperiodic.pdf`, and
    `synthetic_overview_specparam_smoothing.pdf` (the two modes PDFs supply Figure S15, and the ancillary smoothing PDF shows SpecParam
    `fixed`/`knee`/`fixed_floor` recovery and smoothing trade-offs);
  - `synthetic_overview_masking_summary.pdf` (current Illustrator revision,
    Figure S18C, available through the existing S9 renderer spec).
    It shows 48 tensor-output comparisons and four SpecParam pre-fit diagnostics.
    Each pre-fit point uses the maximum absolute contaminated-to-clean input
    power difference in dB over the 20 contamination phases for that setting.
  - `filter_f3_boundary_isolation.pdf` (Figure S11E, compact `1×3`
    pure FIR-notch `50/100/150 Hz` global `BAD step leakage`, `BAD spike
    leakage` with matched FieldTrip `firws` `bsfilter` references from
    `filter_validation/external/f3_global_{step,spike}_notch.mat`, and
    `Clean seg. (EDGE)` on unified `0–3.5 s` showing the light-gray
    `3.30 s` `EDGE_filter` guard zone; all three panels plot `20 ms`
    [10-sample, one `50 Hz` cycle] upper peak envelopes over translucent
    `20 ms` min–max carrier-oscillation bands);
  - Main-figure `Fig. 5` native `1:1` panels (`Morlet 0.3 s` canonical kernel):
    `fig5_filter_f3_compact.pdf` (bandpass-only `1–200 Hz` FIR `BAD step
    leakage` with matched FieldTrip `firws` bandpass reference from
    `filter_validation/external/f3_global_step_bandpass.mat` and `Clean seg.
    (EDGE)` on `0–2 s` showing the light-gray `1.65 s` `EDGE_filter` guard
    zone),
    `fig5_representative_curves.pdf`
    (`Raw Power`, `Periodic power`, undirected `Coherence`, directed `TRGC`),
    `fig5_burst_compact.pdf` (`Event F1` and `Occupancy bias`), and
    `fig5_all10_mae_strip.pdf`.
- **`paper/pd/validation/reref_artifact_viz.py`** renders the three standalone
  within-vendor SceneRay IPG-case artifact panels for Figure S23
  (`fig0a_case_ecg_examples.pdf`, `fig0b_case_emg_waveforms.pdf`, and
  `fig0c_case_emg_spectrograms.pdf`) directly from preprocessed
  `preproc/{filter,finish}/raw.fif` waveforms under
  `/Volumes/VAL/pd/derivatives/lfptensorpipe/` to
  `/Volumes/VAL/pd/summary/benchmarks/rereference/figures/` following
  [PLOT_PARAMETERS.md](PLOT_PARAMETERS.md). Editing these renderers invalidates
  only the three `fig0*` PDFs and leaves all summary tables and downstream
  re-referencing plots untouched.
- **`paper/pd/validation/reref_viz.py`** renders the supplementary
  re-referencing figures (`fig2_spectral_profiles_and_specparam.pdf` with
  `PINS4` in the last column, `fig3_spectral_floor_and_agreement.pdf` as 1×4
  Figure S24B–E, `fig5_connectivity_spectra.pdf` as pooled 4-subject 2×2
  Figure S25A, `fig4_connectivity_reference_and_zerolag.pdf` ordered
  `PLV | PLI | ciPLV | wPLI` as Figure S25B, and
  `fig6_burst_stability.pdf` in `Hz` with `low-β`/`high-β` strips as
  Figure S26, plus ancillary preprocessor and directed PSI diagnostics) and the two side-by-side 2×2 main-figure
  `Fig. 6B–F` panels (`fig6_reref_spectral_summary.pdf` as 2×2 `Fig. 6B–E`
  with `SVD x/8` and `Top-1` badges, and `fig6_reref_connectivity_summary.pdf`
  as 2×2 `Fig. 6F` with `β connectivity` y-axis labeling; rotated x-ticks use
  `30°` `rotation_mode = "anchor"` throughout)
  from `/Volumes/VAL/pd/summary/benchmarks/rereference/tables/` following
  [PLOT_PARAMETERS.md](PLOT_PARAMETERS.md).
- **`paper/pd/validation/sync_viz.py`** (`configs/viz/sync_validation.yaml`)
  renders `drift_heatmap_main` (Figure S09A, `500 Hz` `Drift × Duration`
  heatmap, `>= 6 pt` contour annotations and ticks, `7 pt` axis/strip labels),
  plus `render_dual_beta_sync_panels(...)` which evaluates the shared
  `Base-LFP` dual-β (`16 / 25 Hz`, `1/f^1.5` Timmer–König `irfft`) time-domain
  model through production `build_synced_raw` across all 168 archived S1 sync
  cases, archives `sync_s1_dual_beta_peak_errors.csv`, and exports two
  independent `PLOT_PARAMETERS.md` panels (`7 pt` legend / axis / strip text,
  `6 pt` ticks / annotations):
  `validation-sync-validation_figure-dual_beta_psd.pdf` (Figure S09B,
  `2–75 Hz` dual-β PSD spectrum) and
  `validation-sync-validation_figure-dual_beta_peak_shift.pdf` (Figure S09C, `16 / 25 Hz` peak frequency error vs `0–5000 ppm` clock drift).
- All three active streamlined benchmark visualizers
  (`synthetic_build_tensor_overview_viz.py`, `reref_viz.py`, and
  `clinical_build_tensor_viz.py`) import shared constants and layout primitives
  from `paper/pd/viz/defaults.py` (built on `paper/pd/viz/visualpaper.py`) and
  can be invoked either individually or selectively via the unified Python Spec
  CLI `paper/pd/viz/run_benchmark_viz.py`. Editing a shared primitive in
  `paper/pd/viz/defaults.py` invalidates only figure rendering (not upstream
  statistics or archived data); editing one benchmark spec invalidates only its
  exported PDFs.

```sh
# List all registered outputs or render a selected group.
conda run -n lfptp env PYTHONPATH=src python -m paper.pd.viz.run_benchmark_viz --list
conda run -n lfptp env PYTHONPATH=src python -m paper.pd.viz.run_benchmark_viz --all --benchmarks-root /Volumes/VAL/pd/summary/benchmarks
conda run -n lfptp env PYTHONPATH=src python -m paper.pd.viz.run_benchmark_viz --spec fig5_filter_f3_compact --benchmarks-root /Volumes/VAL/pd/summary/benchmarks
# Direct per-suite CLIs remain supported for backwards compatibility:
conda run -n lfptp env PYTHONPATH=src python -m paper.pd.validation.synthetic_build_tensor_overview_viz --benchmarks-root /Volumes/VAL/pd/summary/benchmarks
conda run -n lfptp env PYTHONPATH=src python -m paper.pd.validation.reref_viz --summary-dir /Volumes/VAL/pd/summary/benchmarks/rereference
conda run -n lfptp env PYTHONPATH=src python -m paper.pd.validation.clinical_build_tensor_viz --archive /Volumes/VAL/pd/summary/benchmarks/build_tensor/clinical --overview-only
```
