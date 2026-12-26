---
---

# LFP-TensorPipe Desktop App Control Reference

This reference lists every panel, button, input field, indicator light and dialog in the **LFP-TensorPipe** desktop app. For each control it gives the allowed values, the default, and what the control does.

For a guided, step-by-step walkthrough, start with the [Desktop App Tutorial](APP_TUTORIAL.md).

## Chapters

| Chapter | Panels & Dialogs Covered |
|---|---|
| [01. Main Window, Dataset & Import](reference/01-main-window-and-dataset.md) | Dataset controls, stage buttons and indicator lights, Configs, Import Record, Acquisition Reference, Sync Import Signal, Reset Reference, Record Information, Delete Record |
| [02. Anatomical Localization](reference/02-localize.md) | Localize panel and its output tables, Match, Atlas (`Representative point` / `Contact geometry overlap`), Contact Viewer, Channel Region Labels (User Labels) |
| [03. Preprocess Signal & QC](reference/03-preprocess-signal.md) | Steps Raw to Finish, Signal Repair (gap and spike repair, Repair review), Filter (band-pass, notch and the CleanLine, Sinusoidal regression, MNE spectrum_fit and removePLI models, CleanLine QC), ECG removal (SVD, Template, Perceive), Annotations and Video Annotations, PSD and TFR plots |
| [04. Build Tensor](reference/04-build-tensor.md) | Metric selection, GPU/CPU and BAD/EDGE masking, Task Details, metric panels, Bands, Channels and Pairs selectors, all metric Advance dialogs and Spectral Fit QC |
| [05. Align Epochs & Epoch Inspector](reference/05-align-epochs.md) | Trials, the four alignment methods and their parameters (Line Up Key Events in Percent anchors and Cue-response modes, Clip Around Event, Stack Trials, Stitch Trials), Epoch list, QC Advance, Preview |
| [06. Extract Features & Plotting](reference/06-extract-features.md) | Features panel and the saved tables, Bands and Phases (`%` or seconds), Available Features, Subset Selection, Plot Settings, Plot Advance, Baseline Configure |

## Related Documentation

- [Desktop App Tutorial](APP_TUTORIAL.md)
- [Command-Line Interface (CLI) Guide](CLI.md)
- [Installation Guide](INSTALL.md)
