---
---

# 00\. Tutorial Overview & Demo Dataset

[← Prerequisite: Installation Guide](../INSTALL.md) · [Tutorial Index](../APP_TUTORIAL.md) · [Next: 01. Setup, Import, Sync & Reference Reset →](01-setup-and-import.md)

## 1. Workflow Roadmap

LFP-TensorPipe organizes bilateral deep brain stimulation (DBS) LFP analysis into five sequential, dependency-tracked stages:

1. **Dataset & Import** — Import raw vendor or MNE-compatible recordings into a canonical project layout, align timestamps with external behavioral clocks (**Sync**), and construct bipolar montages (**Reset Reference**).
2. **Localize** (parallel to Preprocess) — Map bipolar channels and channel pairs to anatomical regions via **Lead-DBS** (MATLAB) or MATLAB-free **User Labels** CSV tables.
3. **Preprocess Signal** — Run six ordered steps (`0. Raw` → `1. Signal Repair` → `2. Filter` → `3. ECG Artifact Removal` → `4. Annotations` → `5. Finish`) with interactive waveform review, dual-camera video event annotation, and PSD/TFR quality control.
4. **Build Tensor** — Compute time-resolved power, SpecParam periodic/aperiodic decomposition, undirected/directed connectivity, and temporal burst tensors\* with channel-aware `BAD`/`EDGE` masking.
5. **Align Epochs → Extract Features** — Segment continuous tensors into event-aligned trials across one or more paradigms, inspect and screen epochs in **Epoch Inspector**, merge anatomical coordinates, summarize into band/phase feature tables, and plot publication-ready figures.

\* Every Build Tensor output is a four-dimensional array (a *tensor*) with the
axes **epoch × channel × frequency × time**:

| Axis | Meaning |
|---|---|
| Epoch | Always length 1 after Build Tensor, because the whole continuous record is processed as one epoch. Align Epochs later cuts this axis into trials, for example 58 gait cycles for `cycle-l`. |
| Channel | One entry per channel (for example `0_1`) for power, SpecParam, and burst metrics. Connectivity metrics have one entry per channel pair instead (for example `('0_1', '1_2')`); for the directed metric TRGC, this pair means from `0_1` to `1_2`. |
| Frequency | Frequencies in Hz for power, periodic, and most connectivity metrics. Burst and PSI use named frequency bands (for example `theta`, `beta_low`). The aperiodic tensor holds fit parameters here (`offset`, `exponent`, `error_mae`, `gof_rsquared`). |
| Time | Seconds from the start of the record. Time-frequency metrics are sampled once per hop (0.026 s in this demo, because the 0.025 s hop is rounded to whole samples at 500.1 Hz). Burst tensors keep the recording's sample rate (0.002 s). |

In this demo, `raw_power` has shape `(1, 6, 143, 4694)`: 1 epoch, 6 bipolar
channels, 143 frequencies from 4 to 75 Hz, and 4694 time points over 122 s.

## 2. Indicator-Light Contract

Every stage button, preprocessing step, tensor metric, alignment block, and feature panel carries a circular status indicator that updates automatically from saved run logs and current UI drafts:

| Light Color | Meaning | Typical Transition |
|---|---|---|
| **Gray** | Not yet run, skipped, or locked because an upstream stage is not complete | Initial state before running a step or stage |
| **Yellow** | Draft parameters differ from the last accepted run, a step failed, or a preview/run output is waiting for interactive review or **Finish** | Shown after configuring Localize before **Apply**, after running **Filter** before closing the review browser, or after **Align Epochs** before clicking **Finish** |
| **Green** | Current parameters match an accepted, up-to-date output on disk | Unlocks the next downstream stage (`Preprocess` → `Build Tensor` → `Align Epochs` → `Extract Features`) |

## 3. Demo Dataset: Repetitive 180° Walk-and-Turn

This tutorial uses a deterministic 2-minute synthetically generated bilateral STN/SNr gait recording placed at `/Volumes/Data/demo` (`Subject = sub-001`, `Record = gait`).

> **Synthetic Data Notice:** Every signal, event, and resulting plot in this demo dataset is **synthetically generated** for software demonstration only and does **not** represent real physiological or clinical phenomena.

> **Important — Replace the Example Path:** Throughout this tutorial, `/Volumes/Data/demo` is only a demonstration path shown in the screenshots and command examples. Replace `/Volumes/Data/demo` with the actual local path where you unpacked the demo project (or your own study project root).

### Input Bundle (`/Volumes/Data/demo/dataset/sub-001-gait/`)

| File | Role in Tutorial |
|---|---|
| `sub-001_gait_raw.fif` | 9-channel raw MNE FIF (`500.0 Hz` nominal, `122.0 s`): 8 monopolar contacts (`0_7..3_7`, `8_15..11_15`) plus a `SYNC` pulse channel (`12` sync pulses), containing realistic line noise (`50/100 Hz`), cardiac QRS/PQRST ECG artifact across all leads, short sample dropouts (gaps), single-sample spikes (peaks), a `1.8 s` `BAD_motion` stumble, left/right anti-phase gait beta modulation, and elevated turning beta bursts and STN–STN coupling |
| `sync_audio.wav` | External `48 kHz` audio track with 12 synchronization clicks (`+2.350 s` clock offset and `+200 ppm` linear clock drift → corrected sampling rate `500.1000 Hz`) |
| `sync_markers.csv` | Headerless single-column CSV of the same 12 external sync timestamps (demonstrating the Channel Peaks + CSV sync workflow) |
| `gait_cam_left.mp4` | Synchronized `100 fps` CFR left-side gait video (`12,000` frames, `120.0 s`) with an equipment-cart occlusion window during `26.5–30.5 s` |
| `gait_cam_right.mp4` | Synchronized `100 fps` CFR right-side gait video (`12,000` frames, `120.0 s`) providing an unobstructed view during Camera 1 occlusion |
| `annotations.csv` | Complete behavioral event table (`258` rows: `stand`, `walk`, `strike_L`, `off_R`, `strike_R`, `off_L`, `turn_L`, `BAD_motion`) |
| `user_labels.csv` | MATLAB-free anatomical region label table (`SNr_in`, `STN_in`) for demonstrating the `User Labels` localization workflow |

### Five Analysis Paradigms

To demonstrate all four alignment engines and both feature time units (`Percentage (%)` and `Absolute time (s)`), the same continuous tensors are aligned and analyzed across five complementary paradigms:

| Trial Slug | Alignment Method | Definition | Feature Time Unit | Simulated Target Pattern |
|---|---|---|---|---|
| `cycle-l` | **Line Up Key Events** (`linear_warper`) | `0% strike_L`, `18% off_R`, `50% strike_R`, `68% off_L`, `100% strike_L` (`0.6–2.0 s`) | `Percentage (%)` | Left vs Right STN anti-phase beta modulation across the gait cycle |
| `turn` | **Clip Around Event** (`pad_warper`) | `turn_L` with `0.5 s` pre-pad, `0.5 s` onset, `0.5 s` offset, `0.5 s` post-pad (`2.0 s` fixed window) | `Absolute time (s)` | Elevated beta burst occupancy and STN–STN wPLI/TRGC coupling during 180° turning |
| `turn-stack` | **Stack Trials** (`stack_warper`) | Full `turn_L` segments warped to `0–100%` (`1.0–10.0 s`) | `Percentage (%)` | Whole-turn epoch comparison |
| `walk` | **Stitch Trials** (`concat_warper`) | All `walk` laps stitched continuously (`74.036 s`) | `Percentage (%)` | Sustained walking spectral baseline |
| `stand` | **Stitch Trials** (`concat_warper`) | Pre- and post-walk `stand` epochs stitched continuously (`21.681 s`) | `Percentage (%)` | Quiet standing reference state |

---

[Next: 01. Setup, Import, Sync & Reference Reset →](01-setup-and-import.md)
