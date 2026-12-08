# 07. Exported Config Suite & Headless CLI Reproduction

[← 06. Extract Features & Feature Showcase](06-extract-features.md) · [Tutorial Index](../APP_TUTORIAL.md)

Every stage in this tutorial exported a canonical JSON configuration file so the exact pipeline can be imported into another record in the GUI (**Import Configs...**) or replayed headlessly via `lfptp run`.

## 1. Exported Configuration Layout

All 13 exported tutorial configurations live under `<project-root>/dataset/configs/` (shown below using the example path `/Volumes/Data/demo`; replace `/Volumes/Data/demo` with your own real local project path):

```text
/Volumes/Data/demo/dataset/configs/
├── localize/
│   └── lfptensorpipe_localize_config.json
├── preproc/
│   └── lfptensorpipe_preprocess_config.json
├── tensor/
│   └── lfptensorpipe_tensor_config.json
├── align/
│   ├── lfptensorpipe_alignment_cycle-l_config.json
│   ├── lfptensorpipe_alignment_turn_config.json
│   ├── lfptensorpipe_alignment_turn-stack_config.json
│   ├── lfptensorpipe_alignment_walk_config.json
│   └── lfptensorpipe_alignment_stand_config.json
└── feature/
    ├── lfptensorpipe_features_cycle-l_config.json
    ├── lfptensorpipe_features_turn_config.json
    ├── lfptensorpipe_features_turn-stack_config.json
    ├── lfptensorpipe_features_walk_config.json
    └── lfptensorpipe_features_stand_config.json
```

## 2. Generated Derivatives Directory Layout

After completing Chapters 01–06 on `sub-001 / gait`, the project derivatives tree contains:

```text
/Volumes/Data/demo/derivatives/lfptensorpipe/sub-001/gait/
├── lfptensorpipe_ui_state.json          # Persisted GUI drafts and active selections
├── localize/                            # Channel, ordered-pair, and undirected-pair MNI & region tables
├── preproc/
│   ├── raw/                             # Step 0 accepted raw FIF + log
│   ├── signal_repair/                   # Step 1 repaired FIF + log (7 gaps, 2 peaks)
│   ├── filter/                          # Step 2 CleanLine filtered FIF + QC log
│   ├── ecg_artifact_removal/            # Step 3 SVD ECG-cleaned FIF + log (6/6 channels)
│   ├── annotations/                     # Step 4 annotated FIF + video revisions + log (258 rows)
│   └── finish/                          # Step 5 finalized FIF consumed by Build Tensor
├── tensor/                              # 11 metrics (12 folders: periodic + aperiodic split)
├── alignment/                           # 5 trials × 12 location-merged raw tables + epoch review logs
└── features/                            # 5 trials × 46 feature tables (raw, trace, spectral, scalar)
```

## 3. Replaying the Pipeline via CLI (`lfptp run`)

Once a record has been imported through the GUI (`rawdata/` exists), every downstream stage can be replayed non-interactively with the exported configs. Replace `/Volumes/Data/demo` below with your own real local project root:

```bash
PROJECT_ROOT=/Volumes/Data/demo   # Example path — replace with your real local project path
SUBJECT="$PROJECT_ROOT/derivatives/lfptensorpipe/sub-001"
CFG="$PROJECT_ROOT/dataset/configs"

# 1. Localize (Lead-DBS atlas or User Labels)
conda run -n lfptp lfptp run --subject-path "$SUBJECT" --record gait \
  --config "$CFG/localize/lfptensorpipe_localize_config.json"

# 2. Preprocess (Steps 1-5)
conda run -n lfptp lfptp run --subject-path "$SUBJECT" --record gait \
  --config "$CFG/preproc/lfptensorpipe_preprocess_config.json"

# 3. Build Tensor (all 11 metrics)
conda run -n lfptp lfptp run --subject-path "$SUBJECT" --record gait \
  --config "$CFG/tensor/lfptensorpipe_tensor_config.json"

# 4. Align Epochs & 5. Extract Features for all 5 paradigms
for TRIAL in cycle-l turn turn-stack walk stand; do
  conda run -n lfptp lfptp run --subject-path "$SUBJECT" --record gait \
    --trial "$TRIAL" --config "$CFG/align/lfptensorpipe_alignment_${TRIAL}_config.json"
  conda run -n lfptp lfptp run --subject-path "$SUBJECT" --record gait \
    --trial "$TRIAL" --config "$CFG/feature/lfptensorpipe_features_${TRIAL}_config.json"
done
```

For full documentation of CLI flags, epoch-selection export (`lfptp export`), preprocessing sensitivity plans, and repeat-comparison verification (`lfptp compare-features`), see the [Command-Line Interface Guide](../CLI.md). For complete widget-by-widget parameter descriptions, see the [Control Reference](../APP_CONTROL_REFERENCE.md).

---

[← 06. Extract Features & Feature Showcase](06-extract-features.md) · [Back to Tutorial Index](../APP_TUTORIAL.md)
