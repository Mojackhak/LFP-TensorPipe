# PD Script Guide

This document summarizes the maintained analysis scripts under `paper/pd`.
It covers the merge, preprocessing, anatomy, example, statistics, and
visualization stages. The local-only `paper/pd/submission` workspace is
intentionally excluded.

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
| Template | Minimum R-peak heights 2.5, 4, 5, 5.25, 5.5, 5.75, 6 and 6.5 SD | QRS ±150, QRS ±200, QRS −250/+400 and PQRST −250/+400 ms |
| SVD | The same minimum R-peak heights | Ranks 1, 2, 3 and 4, with a fixed initial QRS window of ±150 ms |
| Perceive | Template crop thresholds 10, 20, 40, 60, 80, 100, 120 and 200 µV | RR pass fractions 0.85, 0.90, 0.95 and 1.00 |

Template and SVD force negative orientation with a 200 ms baseline and a 300 ms minimum peak separation. Perceive uses native orientation and 40–180 bpm interval bounds. The cleaners receive LFP input and the analysis uses the true R times for scoring. The scan evaluates each cell on the same inputs across all settings.

R-peak F1 uses one-to-one matching within ±20 ms. Pool event counts over channels within each replicate and average the replicate F1 scores. For QRS attenuation, compute the variance ratio of injected ECG to the cleaned-minus-clean error in the union of the true R −100/+150 ms windows. Use the channel median within each replicate and then the replicate median. Apply the same two medians separately to the mean absolute PSD difference in dB for low beta [13, 20) Hz and high beta [20, 35] Hz. Use a full-record, 1 Hz bandwidth multitaper PSD. The cell table keeps the larger of the resulting two band summaries as the absolute beta error. The plotted beta row is the beta error reduction relative to no cleaning. For each channel, take the larger of the low- and high-beta errors for the uncorrected input and for the cleaned output, and subtract the cleaned value from the uncorrected value. Apply the same two medians. Positive values mean the output is closer to the clean LFP than the uncorrected input, 0 dB means no change and negative values mean added beta error. With clean input the uncorrected error is 0 dB, so any beta distortion appears as a negative value. Clean input has gray N/A panels for F1 and attenuation. Channel-level results include detected and corrected beat counts and the Full PQRST residual P and T RMS.

Run scoring and rendering from the repository root. `reference` scores each uncorrected channel input once per replicate and waveform and writes the 1,120 rows of `ecg_heatmap_reference.csv`. `summarize` reads the replicate scores and this reference, then exports `ecg_heatmap_channels.csv.gz` and the 672 plotted cell records in `ecg_heatmap_values.csv`. Publish the three PDFs and these tables under `/Volumes/VAL/pd/summary/benchmarks/ecg_heatmaps/`.

```sh
conda run -n lfptp python -m paper.pd.validation.ecg_heatmap_stats score --output-root SWEEP --workers 8
conda run -n lfptp python -m paper.pd.validation.ecg_heatmap_stats reference --output-root SWEEP --workers 8
conda run -n lfptp python -m paper.pd.validation.ecg_heatmap_stats summarize --output-root SWEEP
conda run -n lfptp python -m paper.pd.validation.ecg_heatmap_viz SWEEP/ecg_heatmap_values.csv --output-dir FIGURES
```

Each method uses 2.5 mm square cells. Separate the two amplitude panels of the same waveform by 1.2 mm and different waveform groups by 2.0 mm. Align each upper waveform strip with the outer edges of its panels. Place both shared axis titles 1.2 mm from the outermost glyph edges of their visible tick labels. Center the vertical title across the three metric rows and keep the parameter ticks horizontal. Crop each PDF to its content with a 0.9 mm margin. The bold method heading sits at upper left.

Place each right-side strip 1.2 mm from the last panel and its colorbar 1.0 mm from the strip. Center two rotated 7 pt lines with a 0.38 mm glyph gap in each 5.2 × 10 mm strip. Use `R-peak` and `F1`, `QRS` and `atten.`, and `β error` and `reduct.` from top to bottom. The three colorbars match their row strips in height. Place the horizontal `dB` label above both the QRS attenuation and beta error reduction bars. The dimensionless F1 bar runs from 0 to 1 and uses `viridis`. Attenuation and beta error reduction use `cm.vik` centered at 0 dB. Numeric color limits are shared across methods. The attenuation scale is symmetric and rounds its outer limit up to include all plotted values. The beta error reduction scale rounds its negative and positive limits up separately, so the small negative values remain visible.

The PDFs contain the data, scale and axis labels. Figure styling reads the cell table and can be regenerated independently of scoring. Synthetic input, cleaner parameters or scorer changes require regenerating the affected replicate scores and their summaries. The uncorrected reference depends on the synthetic input and the scorer but not on cleaner parameters, so a cleaner-parameter change does not require `reference` to run again.

## ECG waveform and PSD examples

Replay the single stationary 80 µV QRS case from seed 42, replicate 40, channel `ch01`, at 500 Hz for 60 s. The replay uses the paired clean LFP, its negative ECG injection and the cleaner used by the heatmap sweep. The selected cells are Template at 2.5 SD with PQRST −250/+400 ms, SVD at 2.5 SD with two components and a ±150 ms window, and Perceive at a 20 µV template crop threshold and 0.95 RR pass fraction. The contrast settings change only the Perceive pass fraction to 0.85 or the SVD minimum peak height to 5.75 SD. Check the detected and corrected event counts, QRS attenuation and both beta errors against the corresponding channel records before rendering.

`ecg_waveforms_psd.pdf` has one row per method. Center the time-domain view on the true R peak nearest 30 s and overlay the contaminated input, each selected output and the clean LFP. `ecg_detection_examples.pdf` has two rows. For the false correction row, center the time view on the unmatched actual 0.85 Perceive correction nearest 30 s that has no selected-setting correction within ±20 ms. For the missed R row, center it on the true R peak nearest 30 s that the 5.75 SD SVD setting misses and the selected setting corrects. Put the comparison output in orange. In both figures, use −250 to +400 ms for the time view. Draw dotted guides at the true R peaks. Use correction samples to select the event windows.

Use the benchmark multitaper scorer on each complete 60 s trace at 1 Hz bandwidth. Draw the native bins from 1 to 60 Hz on a log frequency axis and express the PSD in dB relative to 1 µV²/Hz. Apply the publication spectral preset's grey shade ramp to 1–4, 4–8, 8–13, 13–20, 20–35 and 35–60 Hz. Use 0.60 pt dotted `#404040` guides at 4, 8, 13, 20, 35 and 60 Hz with opacity 0.60. Set common time-domain and PSD ordinate limits across methods and contrasts. Use −30 dB or lower as the PSD lower limit to leave room for the legend. Use 30 × 25 mm plotting boxes, 3 mm between rows and 12 mm between columns. The publication preset uses Arial Unicode MS, 7 pt axis and facet labels, 6 pt ticks and legend, 1 pt curves and 0.60 pt axes and guides. Use grey-green top strips and warm grey right strips. Place a shared legend with compact labels in the lower-left corner of the first PSD box of each figure. Export transparent single-page vector PDFs.

```sh
conda run -n lfptp python -m paper.pd.validation.ecg_examples \
    --benchmark /Volumes/VAL/pd/summary/benchmarks/ecg_heatmaps \
    --output-dir FIGURES
```

Publish the two PDFs in the benchmark `figures/` directory. The command reads the archived channel scores, reconstructs this one input and applies the five specified settings.

## Merge

### `paper/pd/merge/core.py`

- Responsibility: backend for collecting feature inventory from
  `derivatives/lfptensorpipe/sub-*/.../features/**/*.pkl`, normalizing merge
  specs, simplifying table schemas, filtering region and phase combinations,
  and exporting named paper tables under `{project}/summary/table/{name}/...`.
- Inputs: project root, merge spec and region or phase rules from
  `paper/pd/specs.py`, and source feature pickles.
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

### `paper/pd/preproc/aggregate.py`

- Responsibility: nested-aware aggregation helper used to summarize scalar,
  `Series`-valued, and `DataFrame`-valued `Value` cells without flattening the
  original nested structure.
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

- Responsibility: flattens shifted cycle trace tables, fills NaN gaps, applies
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
  60 to 120 second window, ordering channels and phases, and optionally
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

- Responsibility: fits `lmer` and `rlmer` models for scalar and spectral
  summaries across the cycle, med, motor, and turn sections, then exports
  diagnostics and EMM or Tukey outputs.
- Inputs: preprocessed `*scalar_summary_trans.xlsx` workbooks under
  `{project}/summary/table/{section}/{metric}/...`.
- Outputs: per-band analysis folders containing `input_band.xlsx`,
  `model_omnibus.csv`, diagnostic PDFs, and `*_emm.csv` or `*_tukey.csv`
  tables.
- Workflow position: main mixed-effects statistics stage for scalar summaries.

### `paper/pd/stats/run_cycle_interval_fit.R`

- Responsibility: reads the shared cycle trace CSV input, fits timepoint-wise
  `lmer` and `rlmer` models for local and connectivity metrics, and exports
  deviation estimates with significance metadata.
- Inputs:
  `{project}/summary/table/cycle/preprocessed/cycle_trace_long.csv`.
- Outputs:
  `{project}/summary/table/cycle/interval/cycle_timepoint_deviation.csv`.
- Workflow position: first interval-analysis step after cycle trace export.

### `paper/pd/stats/run_cycle_interval_postprocess.R`

- Responsibility: converts timepoint-wise interval statistics into contiguous
  candidate windows and final interval summaries for `lmer`, `rlmer`, and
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

### `paper/pd/viz/defaults.py`

- Responsibility: central plot styling and wrapper layer for scalar, spectral,
  trace, and raw figures built on `lfptensorpipe.viz.visualdf`.
- Inputs: prepared analysis tables, plot role variables, parameter labels, and
  section-specific config.
- Outputs: matplotlib figures saved to disk, typically as PDF files.
- Workflow position: reusable plotting backend used by scripted figures and
  example rendering.

### `paper/pd/viz/run_viz.py`

- Responsibility: defines visualization specs for cycle, med, motor, and turn
  analyses, discovers matching workbooks, and runs plotting tasks sequentially
  or in parallel.
- Inputs: preprocessed `.xlsx` and `.pkl` tables plus selected spec names or
  section names.
- Outputs: exported scalar, spectral, trace, and raw figure sets generated by
  the plotting wrappers in `paper/pd/viz/defaults.py`.
- Workflow position: main batch figure-generation entrypoint after
  preprocessing and statistical export.

## Validation

### Burst ground-truth validation

B4 evaluates four Burst estimators against the known low-beta events in a dual-carrier synthetic signal. The 16 Hz and 25 Hz carriers share Tukey envelopes, and scoring uses the 13–20 Hz band. The validation YAML fixes the 20 paired seeds, estimator settings, and threshold and duration rules.

Run from the repository root in the `lfptp` Conda environment. Set `burst_output` to a fresh output directory.

```sh
PYTHONPATH=src python -m paper.pd.validation.burst_benchmark --output-root "$burst_output"
PYTHONPATH=src python -m paper.pd.validation.burst_viz "$burst_output"
```

Use `--replicate 1` with the compute command for a one-seed check. The benchmark archives truth, scores, and threshold replay checks under `data/`. The renderer writes `burst_waveform_truth.pdf` and `burst_detection_snr_transition.pdf` under `figures/`. The full run is archived under `/Volumes/VAL/pd/summary/benchmarks/build_tensor/burst/`.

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
