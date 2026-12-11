---
---

# LFP-TensorPipe Desktop App Tutorial

This tutorial walks through a complete end-to-end local field potential (LFP) analysis in the **LFP-TensorPipe** desktop GUI—from raw data import, multi-modal synchronization, and anatomical localization through preprocessing, dual-camera video annotation, 11-metric time-frequency and connectivity tensor construction, multi-paradigm epoch alignment, and feature extraction/plotting.

This walkthrough and its screenshots were recorded on **macOS** from a live run on the 2-minute **Repetitive 180° Walk-and-Turn** demo project (`/Volumes/Data/demo`, `Subject = sub-001`, `Record = gait`), demonstrating every stage control, parameter dialog, indicator-light transition (`gray` → `yellow` → `green`), and feature output. The demo dataset is **synthetically generated** for software demonstration only; its signals and resulting plots do not represent real physiological or clinical phenomena. The same workflow also runs on **Windows** (via the desktop application or the `lfptp` Conda environment) and **Linux** (tested on Ubuntu via the `lfptp` Conda environment); see the [Installation Guide](INSTALL.md) for platform setup details.

> **Path Note:** `/Volumes/Data/demo` (as well as `/Applications/leaddbs` and `/Applications/MATLAB_R2024b.app`) is an illustrative example path used in the tutorial screenshots and commands. Always replace `/Volumes/Data/demo` with the real local path to your own project directory on your machine.

## Chapters

| Chapter | Scope | Key Outputs & Highlights |
|---|---|---|
| [Installation Guide](INSTALL.md) | Prerequisite setup before starting the tutorial | Desktop app (macOS, Windows) or `lfptp` Conda environment (macOS, Windows, Linux/Ubuntu), plus optional MATLAB & Lead-DBS |
| [00. Overview & Demo Dataset](tutorial/00-overview.md) | Dataset structure, indicator-light contract, 5 paradigms | Synthetic input inventory, parameter summary, workflow map |
| [01. Setup, Import, Sync & Reference Reset](tutorial/01-setup-and-import.md) | Global paths, Legacy/vendor imports, Audio & CSV sync, bipolar montage | `gait_tmp` → `gait`, `500.1000 Hz`, 6 bipolar channels, provenance |
| [02. Anatomical Localization](tutorial/02-localize.md) | Lead-DBS atlas matching (MATLAB) & MATLAB-free User Labels | `SNr` & `STN` contact/pair coordinates, 3D Contact Viewer, CSV labels |
| [03. Preprocess Signal, Video Annotation & QC](tutorial/03-preprocess-and-qc.md) | Steps 0–5: Raw, Signal Repair, CleanLine Filter, ECG SVD, Dual-Camera Video, Finish & PSD/TFR QC | Single- & multi-channel BAD annotation, 6-channel SVD ECG removal, 100 fps dual-camera occlusion switch |
| [04. Build Tensor (All 11 Metrics)](tutorial/04-build-tensor.md) | Power, SpecParam, 6 undirected & 2 directed connectivity metrics, Hilbert Burst | CleanLine notch inheritance, TRGC lag preview (`98.59 ms`), `stand`-referenced bursts |
| [05. Align Epochs & Epoch Inspector](tutorial/05-align-epochs.md) | All 5 paradigms (`cycle-l`, `turn`, `turn-stack`, `walk`, `stand`) & all 4 warp engines | Automated QC flagging (`4/58`), 4-panel Preview, Lead-DBS location merge |
| [06. Extract Features & Feature Showcase](tutorial/06-extract-features.md) | Bands, Phases (`%` vs `s` time units), all 5 paradigms, Plot Advance & Baseline | Synthetic Left/Right STN anti-phase beta modulation, turning burst occupancy, turning wPLI/TRGC |
| [07. Exported Configs & CLI Reproduction](tutorial/07-reproduction-and-configs.md) | Reproducible JSON config suite & headless CLI replay | 13 exported configs across `localize/`, `preproc/`, `tensor/`, `align/`, `feature/` |

## Related Documentation

- [Control Reference](APP_CONTROL_REFERENCE.md)
- [Command-Line Interface (CLI) Guide](CLI.md)
