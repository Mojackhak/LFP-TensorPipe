---
---

# 03\. Preprocess Signal & Quality Control Controls

[← 02. Anatomical Localization](02-localize.md) · [Control Reference Index](../APP_CONTROL_REFERENCE.md) · [Next: 04. Build Tensor →](04-build-tensor.md)

Preprocess Signal cleans the imported recording in six ordered steps. Each step reads the result of the step before it. Values in parentheses in the tables below are the built-in defaults; **Set as Default** in a dialog replaces them with your own defaults on this computer.

## 1. Preprocess Signal Workspace Overview

![Preprocess Signal panel](../assets/app-control-reference/controlref-basic-preprocess-signal.png)

### Controls Shared by the Steps

| Control | What it does |
|---|---|
| Indicator light | `gray` = not run; `yellow` = out of date (an earlier step or a setting changed), failed, or waiting for review; `green` = up to date |
| **Apply** | Runs the step. Available when the step before it is green or skipped |
| **Plot** | Opens the step's result in a signal browser. Annotations and bad channels you change there are saved to that step's result when you close the browser; later steps then become out of date |
| **Advance** | Opens the step's detailed settings |
| **Skip** | Checked: the step is bypassed and the next step reads the result of the step before it. The step's own result and light are kept; click **Skip** again to use them again. Available once the step has been run (for Signal Repair, once Raw is green) |

### Step Blocks

| Step | Control | Values (default) | What it does |
|---|---|---|---|
| **0. Raw** | **Plot** | — | Opens the recording. The first time, it opens the imported file; closing the browser accepts it as the Raw step (the light turns green) |
| | **Restore** | — | After a confirmation, replaces Raw with the imported original: edits made in Raw Plot are discarded and all later results become out of date |
| **1. Signal Repair** | **Interpolate gaps** | Checked / unchecked (unchecked) | Fills short dropouts marked `BAD_gap` (section 2) |
| | **Interpolate peaks** | Checked / unchecked (unchecked) | Finds and fills short spikes (section 2). **Apply** needs at least one of the two checked |
| | **Plot** | — | Opens the repaired signal with the **Repair review** list (section 2) |
| **2. Filter** | **Notches** | Comma-separated Hz, or blank (`50,100`) | Line-noise frequencies to remove, each below half the sampling rate. Blank = no notch. Ignored by the `removePLI` model, which uses its own frequencies |
| | **Low freq** | Hz, or blank (`1`) | High-pass cutoff: slower activity is removed. Blank = no high-pass |
| | **High freq** | Hz, or blank (`200`) | Low-pass cutoff, below half the sampling rate: faster activity is removed. Blank = no low-pass |
| | **Apply** / **Plot** | — | **Apply** filters the signal and marks bad segments (section 3), producing a preview; the light stays yellow until you open it with **Plot** and close the browser, which accepts it |
| **3. ECG Artifact Removal** | **Method** | `template`, `perceive`, `svd` (`svd`) | How heartbeat artifacts are removed (section 4) |
| | **Channels → Select Channels (n/N)** | Channel list (none) | Channels to clean. At least one is needed. Channels without a visible heartbeat can be left out |
| **4. Annotations** | Event table (**Description**, **Onset**, **Duration**) | Read-only | The events of the record, in seconds |
| | **Configure...** | — | Opens **Configure Annotations** (section 5) |
| | **Advance** | — | Opens **Annotations Advance** (section 5) |
| | **Apply** | — | Writes the current events into the signal as this step's result |
| | **Update** | — | Writes the current events and re-runs **5. Finish** in one go. Available when Finish is up to date and was built from Annotations. Later results that do not use the changed events stay up to date |
| **5. Finish** | **Apply** | — | Saves the result of the latest step that was run and not skipped as `preproc/finish/raw.fif`, and adds a zero-length `EDGE` marker at the first and last sample. Unlocks **Build Tensor** |
| | **Plot** | — | Opens the final recording |

## 2. Signal Repair

### Signal Repair Advance Dialog

The **Gap interpolation** group is available only while **Interpolate gaps** is checked on the main panel, and the **Peak interpolation** group only while **Interpolate peaks** is checked. Only non-bad signal channels are repaired.

#### Amplitude MAD Detector (Default)

![Signal Repair Advance with Amplitude MAD and PCHIP](../assets/app-control-reference/controlref-advance-signal-repair-mad-pchip.png)

#### Local z-score Detector

![Signal Repair Advance with Local z-score and AR conditional](../assets/app-control-reference/controlref-advance-signal-repair-dialog.png)

#### Local Discontinuity Detector

![Signal Repair Advance with Local discontinuity detector](../assets/app-control-reference/controlref-advance-signal-repair-discontinuity.png)

**Gap interpolation.** A gap is a `BAD_gap` annotation, usually written by the import when the device lost data packets.

| Control | Values (default) | What it does |
|---|---|---|
| **Interpolation method** | `Linear`, `PCHIP`, `Empirical residual`, `AR conditional` (`Linear`) | How the missing samples are filled (see the list below) |
| **Interpolate per channel** | Checked / unchecked (unchecked) | Unchecked: each gap is repaired on all affected channels together and listed once in Repair review; if any of these channels cannot be repaired, the whole gap is skipped. Checked: each channel is repaired and listed on its own. See the note in [Tutorial 03](../tutorial/03-preprocess-and-qc.md) |
| **Max gap samples** | Whole number ≥ 1 (`1`) | Longest gap that is repaired, in samples. Longer gaps stay marked `BAD_gap` |
| **Duration** | Read-only | **Max gap samples** in milliseconds at this recording's sampling rate |
| **Context samples per side** | Whole number ≥ 2 (`2`) | `PCHIP` only: clean samples on each side used to draw the curve |

**Peak interpolation.**

| Control | Values (default) | What it does |
|---|---|---|
| **Detection method** | `Amplitude MAD`, `Local discontinuity`, `Local z-score` (`Amplitude MAD`) | How spikes are found. `Amplitude MAD` and `Local z-score` first remove the slow baseline, then flag samples that stand out from their neighbourhood. `Local discontinuity` flags single samples whose jump in and out is much steeper than the background on both sides |
| **Interpolation method** | `Linear`, `PCHIP` (`Linear`) | How a spike is replaced. A spike is replaced only if the signal changes direction at it |
| **Max peak samples** | Whole number ≥ 1 (`1`); fixed at `1` with `Local discontinuity` | Longest spike that is replaced, in samples. Longer spikes are left as they are |
| **Duration** | Read-only | **Max peak samples** in milliseconds |
| **Context samples per side** | Whole number ≥ 2 (`2`) | `PCHIP` only: as above |
| **Baseline window (s)** | Seconds > 0 (`0.2`) | `Amplitude MAD` and `Local z-score`: length of the moving median that is removed as the slow baseline |
| **Detection window (s)** | Seconds > 0 (`1.0`) | `Amplitude MAD` and `Local z-score`: length of the neighbourhood each sample is compared with |
| **MAD threshold** | Number > 0 (`8.0`) | `Amplitude MAD`: a sample is a spike when it lies more than this many robust standard deviations (1.4826 × median absolute deviation) from the neighbourhood median. Higher = fewer spikes found |
| **Z-score threshold** | Number > 0 (`3.0`) | `Local z-score`: the same, using the neighbourhood mean and standard deviation |
| **Background window (s)** | Seconds > 0 (`1.0`) | `Local discontinuity`: total length of the comparison background, half before and half after the sample |
| **Guard interval (ms)** | Milliseconds ≥ 0 (`10`) | `Local discontinuity`: extra time left out between the sample and each background half |
| **Prediction residual threshold** | Number > 0 (`6.0`) | `Local discontinuity`: how far the sample must lie from the straight line between its two neighbours, in robust standard deviations of the background |
| **Boundary slope threshold** | Number > 0 (`6.0`) | `Local discontinuity`: how steep the jumps into and out of the sample must be, in robust standard deviations of the background slopes |

| Button | What it does |
|---|---|
| **Save** | Uses the settings for this record |
| **Set as Default** | Saves the settings and the two main-panel checkboxes as your default |
| **Restore Default** | Fills the dialog with your saved defaults |
| **Cancel** | Closes without changes |

Interpolation methods:

- `Linear`: a straight line between the samples on either side.
- `PCHIP`: a smooth curve through the neighbouring samples that does not overshoot.
- `Empirical residual`: the straight line plus the fine detail of a clean neighbouring stretch of the same length.
- `AR conditional`: values drawn from a model fitted to the clean signal on both sides.

### Repair Review Panel (Signal Repair → Plot)

Repaired spans are shown in the browser as `INTERPOLATED_gap` and `INTERPOLATED_peak` annotations, and listed in the **Repair review** panel:

| Control | What it does |
|---|---|
| **Accept** | Checked (default): keeps the repaired samples. Unchecked: restores the original samples |
| **Channel**, **Type**, **Start (s)**, **End (s)**, **Samples** | Read-only. **Channel** is `-` for a gap repaired on all channels together |
| Clicking a row | Centres the browser on that repair |

The `INTERPOLATED_*` annotations are managed by this list and cannot be moved or deleted in the browser.

## 3. Filter Advance Dialog & Line-Noise Models

The Filter step works in this order: band-pass (**Low freq**/**High freq**), then line-noise removal at **Notches**, then marking of bad segments. Line noise is removed either with a regular notch filter (**Model** unchecked) or with a model that estimates and subtracts the line-noise waveform (**Model** checked).

### Conventional Notch Filter (`Model` Unchecked)

![Filter Advance in conventional FIR mode](../assets/app-control-reference/controlref-advance-filter-dialog.png)

### Model 1: CleanLine

![Filter Advance configured with CleanLine](../assets/app-control-reference/controlref-advance-filter-cleanline.png)

### Model 2: Sinusoidal Regression

![Filter Advance configured with Sinusoidal regression](../assets/app-control-reference/controlref-advance-filter-sinusoidal.png)

### Model 3: MNE `spectrum_fit`

![Filter Advance configured with MNE spectrum_fit](../assets/app-control-reference/controlref-advance-filter-mne.png)

### Model 4: `removePLI` (Basic & More Model Parameters)

![Filter Advance configured with removePLI basic parameters](../assets/app-control-reference/controlref-advance-filter-removepli.png)

![Filter Advance configured with removePLI expanded frequency tracking](../assets/app-control-reference/controlref-advance-filter-removepli-tracking.png)

**General settings.**

| Control | Values (default) | What it does |
|---|---|---|
| **notch widths** | Hz > 0: one value for all notches, or one per notch (`2`) | Width of each regular notch filter. Disabled while **Model** is checked |
| **Model** + method list | Checked / unchecked (unchecked); `MNE spectrum_fit`, `Sinusoidal regression`, `CleanLine`, `removePLI` (`CleanLine`) | Removes line noise with the chosen model instead of a notch filter. Each model keeps its own settings (below) |
| **epoch duration** | Seconds > 0 (`1.0`) | Bad-segment marking cuts the signal into pieces of this length and tests each one. Shorter pieces catch shorter artifacts |
| **peak-to-peak threshold (min, max)** | Two values in volts, or blank (`1e-6, 1e-3`) | A piece whose peak-to-peak amplitude is below *min* (flat) or above *max* (too large) is marked `BAD`. Blank turns this test off |
| **autoreject correct factor** | Number > 0 (`1.5`) | The AutoReject tool learns an amplitude limit for each channel; this multiplies those limits. Higher = fewer pieces marked `BAD` |
| **Isolate BAD/EDGE boundaries** | Checked / unchecked (checked) | Filters each clean stretch between `BAD`/`EDGE` spans on its own, so bad data cannot leak into clean data. Unchecked: the whole recording is filtered at once |
| **mark filter edges** | Checked / unchecked (unchecked) | Marks the start and end of each clean stretch, where the filter is affected by the boundary, as `EDGE_filter`. Available only when **Isolate BAD/EDGE boundaries** is checked and the model does not use the whole stretch (not with `CleanLine`, `removePLI` or **Limit over-subtraction**) |

After the pieces are tested, clean stretches shorter than 3 s between `BAD` spans are also marked, and `BAD` spans less than 0.5 s apart are merged into one `BAD` span. Samples already inside upstream `BAD*` annotations (such as `BAD_gap`, `BAD_sync_padding`, or previously marked `BAD` intervals) are excluded from peak-to-peak and AutoReject threshold calculation and evaluation, so isolated gaps do not cause the surrounding clean signal in the same epoch to be marked `BAD`.

**Settings shared by all models.**

| Control | Values (default) | What it does |
|---|---|---|
| **Limit over-subtraction** | Checked / unchecked (unchecked) | Instead of subtracting the full line-noise estimate, scales it (one factor per channel, notch and clean stretch) so that the result matches the surrounding spectrum. This avoids leaving a dip at the notch; it is not a strict floor at every frequency |
| **Background radius (Hz)** | Hz (`10`) | How far on each side of each notch the surrounding spectrum is measured. Used with **Limit over-subtraction** |
| **Background bandwidth (Hz)** | Hz (`1`) | Frequency smoothing of the surrounding spectrum. Used with **Limit over-subtraction** |

**CleanLine** subtracts only line components that pass a statistical test (F-test) in sliding windows.

| Control | Values (default) | What it does |
|---|---|---|
| **Window length (s)** | Seconds (`4`) | Length of each sliding window. Every clean stretch must be at least this long, otherwise Filter fails (see the warning in [Tutorial 03](../tutorial/03-preprocess-and-qc.md)) |
| **Window overlap (%)** | `0`–`100` (`50`) | Overlap between neighbouring windows |
| **Frequency search** | Checked / unchecked (checked) | Looks for the exact line frequency within **Search radius** of each notch. Unchecked: tests only the frequency closest to the notch |
| **Search radius (Hz)** | Hz (`0.5`) | How far from each notch to search |
| **Per-channel thresholds** + **Configure...** | Checked / unchecked (unchecked) | Sets a different **Significance threshold** for named channels. In the **Configure...** table, blank = the general threshold |
| **More model parameters** → **Significance threshold** | `0`–`1` (`0.01`) | A line is removed only when its test p-value is below this. Smaller = fewer components removed |
| **More model parameters** → **Multitaper bandwidth (Hz)** | Hz (`2`) | Frequency smoothing used to fit the line |

**Sinusoidal regression** fits a sine and cosine at each notch in overlapping windows and subtracts them.

| Control | Values (default) | What it does |
|---|---|---|
| **Window length (s)** | Seconds (`4`) | As for CleanLine, including the minimum clean-stretch length |
| **Window overlap (%)** | `0`–`100` (`50`) | Overlap between neighbouring windows |

**MNE spectrum_fit** uses MNE's line-noise fitting.

| Control | Values (default) | What it does |
|---|---|---|
| **Window length (s)** | Seconds (`4`) | As for CleanLine, including the minimum clean-stretch length |
| **Fit width (Hz)** | Hz (`1`) | Width of the frequency range fitted around each notch; `0` fits only the closest frequency |
| **More model parameters** → **Multitaper bandwidth (Hz)** | Hz, or blank (blank = chosen by MNE) | Frequency smoothing used for the fit |

**removePLI** follows the line frequency over time and subtracts the fundamental and its harmonics. It ignores **Notches** on the main panel.

| Control | Values (default) | What it does |
|---|---|---|
| **Fundamental frequency (Hz)** | Hz (`50`) | Nominal mains frequency (`50` or `60`) |
| **Harmonic count** | Whole number ≥ 1 (`2`) | Number of frequencies removed: the fundamental and its multiples (`2` → 50 and 100 Hz) |
| **Amplitude/phase settling time (s)** | Seconds (`1`) | How fast the model follows changes in line-noise strength |
| **More model parameters** → **Starting frequency** | `Start at entered frequency`, `Estimate from signal at startup` (`Start at entered frequency`) | Where frequency tracking starts. Both options then follow frequency changes |
| **More model parameters** → **Initial / Final tracking bandwidth (Hz)** | Hz (`50` / `0.2`) | How widely the frequency tracker searches at the start, and after it has settled |
| **More model parameters** → **Bandwidth transition time (s)** | Seconds (`1`) | Time to change from the initial to the final bandwidth |
| **More model parameters** → **Initial / Final frequency settling time (s)** | Seconds (`0.1` / `4`) | How fast the tracked frequency follows changes at the start, and after it has settled |
| **More model parameters** → **Settling-time transition (s)** | Seconds (`1`) | Time to change from the initial to the final settling time |

| Button | What it does |
|---|---|
| **Save** | Uses the settings for this record |
| **Set as Default** | Saves these settings and the main-panel **Notches**, **Low freq** and **High freq** as your default |
| **Restore Defaults** | Fills the dialog and those three fields with your saved defaults |
| **Cancel** | Closes without changes |

### CleanLine QC Dialog (Advanced)

The main window has no button for this dialog. When Filter runs CleanLine with
**Limit over-subtraction** enabled, it stores per-channel, per-segment
measurements in the Filter run log under `params.cleanline_adaptive`:

- accepted result: `derivatives/lfptensorpipe/<subject>/<record>/preproc/filter/lfptensorpipe_log.json`
- pending Preview: `derivatives/lfptensorpipe/<subject>/<record>/preproc/filter/qc/preview_log.json`

To view them in the QC dialog, run from the `lfptp` Conda environment:

```bash
conda run --no-capture-output -n lfptp python - /Volumes/Data/demo/derivatives/lfptensorpipe/sub-001/gait/preproc/filter/lfptensorpipe_log.json <<'EOF'
import json, sys
from PySide6.QtWidgets import QApplication
from lfptensorpipe.gui.dialogs.cleanline_qc import CleanLineQCDialog
rows = json.load(open(sys.argv[1]))["params"]["cleanline_adaptive"]
app = QApplication([])
CleanLineQCDialog(rows, "Finalized").exec()
EOF
```

To view a pending Preview, pass `qc/preview_log.json` instead and replace
`"Finalized"` with `"Preview"`. The dialog shows per-channel, per-segment
detected/eligible windows, adaptive scale coefficient, and input → output power
delta (`Δ dB`) at peak and trough frequencies:

![CleanLine QC dialog](../assets/app-control-reference/controlref-advance-cleanline-qc-dialog.png)

## 4. ECG Artifact Removal Advance Dialogs

**Advance** opens the settings of the method chosen in **3. ECG Artifact Removal → Method**. Heartbeats that overlap a `BAD` span are left unchanged.

| Method | How it works |
|---|---|
| `template` | Finds the heartbeats, averages them into one heartbeat shape (template), fits it to each beat and subtracts it |
| `svd` | Finds the heartbeats, extracts the main shapes shared by all beats (singular value decomposition), and subtracts the first few of them from each beat |
| `perceive` | Finds the heartbeats by matching a template, then replaces each beat with mirrored neighbouring signal (as in the Perceive toolbox) |

### SVD Method (Default)

![ECG Advance dialog for SVD](../assets/app-control-reference/controlref-advance-ecg-method-selector.png)

### Template Method

![ECG Advance dialog for Template](../assets/app-control-reference/controlref-advance-ecg-template-dialog.png)

**Template and SVD settings.**

| Group / Control | Values (default) | What it does |
|---|---|---|
| **Detection → Baseline window (ms)** | ms (`200`) | Length of the moving median removed before heartbeat detection, so heartbeats stand out |
| **Detection → Peak height minimum (z-score)** | Number (`2.5`) | A heartbeat peak must be at least this many standard deviations high |
| **Detection → Peak height maximum (z-score)** | **Limit maximum peak height** checked + number, or unchecked (unchecked = no limit) | Ignores peaks higher than this, for example movement artifacts |
| **Detection → Minimum interpeak interval (ms)** | ms (`300`) | Two peaks closer than this count as one |
| **Detection → Peak orientation** | `Dominant`, `Positive`, `Negative` (`Dominant`) | Whether heartbeats point up or down. `Dominant` picks the direction with more detected peaks |
| **Artifact Window → Pre-peak duration (ms)** | ms (`150`) | Part of each beat before the peak that is cleaned |
| **Artifact Window → Post-peak duration (ms)** | ms (`150`) | Part of each beat after the peak that is cleaned |
| **Artifact Window → Boundary tail (ms)** | ms (`60`) | Length of the stretch at each end of the window where the cut is placed so the cleaned beat joins the signal smoothly |
| **Artifact Window → QRS duration (ms)** | ms (`120`) | Expected width of the sharp QRS part of the heartbeat, used to find its start and end |
| **Artifact Window → Use full PQRST** | Checked / unchecked (unchecked) | Cleans the whole heartbeat window instead of only the QRS part |
| **Reconstruction → SVD components** | Whole number ≥ 1 (`2`) | `svd` only: number of shared shapes subtracted. More = more artifact removed, but more risk of removing brain signal |
| **Review → mark filter edges** | Checked / unchecked (unchecked) | When you close the ECG Plot, marks the Filter edge zones (`EDGE_filter`) only around `BAD` spans you added or enlarged. Needs a Filter result with finite edge zones directly before ECG |

### Perceive Method

![ECG Advance dialog for Perceive](../assets/app-control-reference/controlref-advance-ecg-perceive-dialog.png)

| Group / Control | Values (default) | What it does |
|---|---|---|
| **Initial Template → Epoch length (ms)** | ms (`1000`) | Length of the pieces used to build the first heartbeat template |
| **Initial Template → Baseline window (ms)** | ms (`200`) | Length of the moving median removed before building the template |
| **Initial Template → Amplitude threshold (µV)** | µV (`200`) | Smallest deflection in the first template that counts as part of the QRS; used to crop the template around it |
| **Initial Template → Crop padding (ms)** | ms (`15`) | Extra time kept around the heartbeat when the template is cropped |
| **Heart-rate Limits → Minimum / Maximum heart rate (BPM)** | Beats per minute (`40` / `180`) | Expected heart-rate range. Intervals outside it count as wrong detections |
| **Threshold Search → Threshold mode** | `Data-driven`, `Manual` (`Data-driven`) | How the template-matching threshold is searched. `Manual` lets you set **Threshold start** and **Threshold step** |
| **Threshold Search → Threshold start / Threshold step** | Numbers (`Data-driven`) | First threshold tried, and how much it changes per attempt |
| **Threshold Search → Maximum attempts** | Whole number (`100`) | Most thresholds tried before giving up |
| **Threshold Search → Pass rate (%)** | `0`–`100` (`95`) | The search stops when at least this share of beat-to-beat intervals lies within the heart-rate limits |
| **Refined Template → Before peak (ms)** / **After peak (ms)** | ms (`50` / `100`) | Part of each beat that is replaced |
| **Refined Template → Enforce maximum interval** | Checked / unchecked (checked) | Also counts intervals longer than the minimum heart rate allows as wrong |
| **Review → mark filter edges** | Checked / unchecked (unchecked) | As for Template and SVD |

| Button | What it does |
|---|---|
| **Save** / **Set as Default** / **Restore Defaults** / **Cancel** | As in the other Advance dialogs, for the selected method |

## 5. Annotations, Annotations Advance & Video Annotations

### Configure Annotations Dialog

![Configure Annotations dialog](../assets/app-control-reference/controlref-advance-annotations-dialog.png)

| Control | Values (default) | What it does |
|---|---|---|
| **Search** | Text | Filters the rows by description |
| Event table (**#**, **Description**, **Start**, **Duration**, **End(optional)**, **Action**, **Source**) | — | The events. **Source** is `Manual` or `Video`. Click **Del** to remove a row |
| Draft row: **Description** | Text, required | Event name, for example `turn_L` |
| Draft row: **Start** | Seconds, required | Event onset |
| Draft row: **Duration** | Seconds ≥ 0 | Event length; `0` for an instant event |
| Draft row: **End(optional)** | Seconds ≥ Start | Used instead of **Duration** when **Duration** is blank |
| Draft row: **Apply** | — | Adds the draft as a new row |
| **Clear Draft** / **Clear All** | — | Empties the draft / removes every row |
| **Import Annotations** | CSV file | Adds the rows of a CSV whose header includes `description`, `onset` and `duration` (onset and duration in seconds). Existing rows are kept, so avoid importing the same file twice |
| **Video...** | — | Opens **Video Annotations** (below) |
| **Save** / **Cancel** | — | Uses the rows for the Annotations step / closes without changes. Click **Apply** (or **Update**) on the main panel afterwards to write them into the signal |

### Annotations Advance Dialog

![Annotations Advance dialog](../assets/app-control-reference/controlref-advance-annotations-advance-dialog.png)

| Control | Values (default) | What it does |
|---|---|---|
| **mark filter edges** | Checked / unchecked (unchecked) | Marks the Filter edge zones (`EDGE_filter`) only around `BAD` spans added or enlarged in the Annotations step. Needs an up-to-date Filter result with finite edge zones |
| **Save** / **Cancel** | — | Keeps the setting for this record / closes without changes |

### Video Annotations Dialog

Marks events while watching one or more videos that share the record's time axis.

![Video Annotations dialog](../assets/app-control-reference/controlref-advance-video-annotation-dialog.png)

| Region / Control | What it does |
|---|---|
| **Video** list | Chooses the camera shown. Switching keeps the same frame and time |
| **Add Video...** | Registers video files with this record. Videos must have a constant frame rate |
| **Locate...** | Points the selected camera to a moved or renamed file |
| **Remove** | Unregisters the selected camera from this record |
| Slider and event strip | Seek to a frame; click an event in the strip to select it |
| **\|◀** / **−10** / **−1** / **◀** / **▶** / **+1** / **+10** / **▶\|** | First frame, back 10 frames, back 1 frame, play backwards, play forwards, forward 1 frame, forward 10 frames, last frame |
| **Slower** / **Faster** | Changes the playback speed (shown between them) |
| **Frame** | Jumps to a frame number |
| Signal strip + **Channels...** | Shows the signal that the Annotations step reads, aligned with the video, and chooses which channels to show. Click the signal to move the video there |
| **Event types** + **New event type** + **Add** / **Delete Type** | The event names. Select one, or press its number key `1`–`9`. **Delete Type** removes a type that no event uses |
| **Mark Start (M)** / **Cancel Mark** | While paused, the first press marks the onset of an event of the selected type at the shown frame; the second press marks its last frame. **Cancel Mark** discards a pending onset |
| **Search events** | Filters the event table |
| Event table (**Description**, **Onset**, **Offset**, **Duration**) | The video events. Double-click a row to go to its onset |
| **Add Event...** / **Edit...** | Adds an event / edits the selected one by typing its frames |
| **Go To** | Goes to the selected event's onset (hold **Shift** for its last frame) |
| **Set Onset** / **Set Offset** | Moves the selected event's onset / last frame to the shown frame |
| **Delete** | Removes the selected events (also the **Delete** key) |
| **Import** | Saves and replaces the video rows in **Configure Annotations** with the current video events |
| **Save** | Saves the video registrations and events (also `Ctrl+S` / `Cmd+S`) without changing **Configure Annotations** |
| **Close** | Closes the window |

Keyboard: **Space** play/pause; **←**/**→** one frame; **Shift+←**/**Shift+→** ten frames; **J**/**K**/**L** play backwards / pause / play forwards; **[**/**]** slower / faster; **M** mark; **Esc** cancel.

## 6. Visualization (PSD, TFR & Channels)

The **Visualization** bar plots the spectrum (PSD) or time-frequency map (TFR) of any step's result, to check what a step changed.

| Control | Values (default) | What it does |
|---|---|---|
| **Step** | `0. Raw` … `5. Finish` (steps that have a result) | Which step's result to plot |
| **Channels → Select Channels (n/N)** | Channel list (all) | Channels to plot (**Select All**, **Clear**, **Save**, **Cancel** in the dialog) |
| **PSD → Advance** / **Plot** | — | PSD settings (below) / plots the PSD |
| **TFR → Advance** / **Plot** | — | TFR settings (below) / plots the TFR |

### PSD Advance Dialog

![PSD Advance dialog](../assets/app-control-reference/controlref-advance-psd-dialog.png)

Only the fields used by the selected **Method** are shown.

| Control | Values (default) | What it does |
|---|---|---|
| **Method** | `welch`, `multitaper`, `morlet` (`welch`) | How the spectrum is estimated |
| **Low freq** / **High freq** | Hz (`1` / `200`) | Frequency range plotted |
| **Start time (s)** / **Stop time (s)** | Seconds, or blank (blank = whole recording) | Time range used |
| **Mask BAD/EDGE+Margin(f)** | Checked / unchecked (checked) | Leaves out `BAD`/`EDGE` spans, widened by the analysis window at each frequency |
| **Average channels** | `True`, `False` (`True`) | `True`: one averaged curve; `False`: one curve per channel |
| **Multitaper mode** | `Whole segment`, `Windowed` (`Whole segment`) | `multitaper` only: treat each clean stretch as one piece, or average fixed-length windows |
| **n_fft** | Samples (`1024`) | `welch` only: window length. Longer = finer frequency steps |
| **Window overlap (%)** | `0`–`100` (`welch`: `0`; `multitaper` windowed: `50`) | Overlap between neighbouring windows |
| **Frequency spacing** | `linear`, `log` (`linear`) | Not `welch`: spacing of the computed frequencies |
| **n_freqs** | Whole number (`400`) | Not `welch`: number of frequencies between Low and High freq |
| **Morlet cycles** | Number, or blank (blank = max(2, frequency ÷ 4)) | `morlet` only: wavelet cycles at each frequency |
| **Window length (s)** | Seconds (`4`) | `multitaper` windowed only: window length |
| **Bandwidth (Hz)** | Hz (`1`) | `multitaper` only: frequency smoothing |

### TFR Advance Dialog

![TFR Advance dialog](../assets/app-control-reference/controlref-advance-tfr-dialog.png)

| Control | Values (default) | What it does |
|---|---|---|
| **Method** | `morlet`, `multitaper` (`morlet`) | How the time-frequency map is computed |
| **Low freq** / **High freq** | Hz (`1` / `120`) | Frequency range plotted |
| **Start time (s)** / **Stop time (s)** | Seconds, or blank (blank = whole recording) | Time range used |
| **Mask BAD/EDGE+Margin(f)** | Checked / unchecked (checked) | As for PSD |
| **Average channels** | `True`, `False` (`True`) | `True`: one averaged map; `False`: one map per channel |
| **Frequency spacing** | `linear`, `log` (`log`) | Spacing of the computed frequencies |
| **n_freqs** | Whole number (`40`) | Number of frequencies |
| **Morlet cycles** | Number, or blank (blank = max(2, frequency ÷ 4)) | `morlet` only |
| **Window length (s)** | Seconds (`4`) | `multitaper` only: window length |
| **Window overlap (%)** | `0`–`100`, or blank (blank = use **decim**) | `multitaper` only: overlap between windows |
| **Bandwidth (Hz)** | Hz (`1`) | `multitaper` only: frequency smoothing |
| **decim** | Whole number (`4`) | Keeps every *n*-th time point, to make the plot faster. Not used by `multitaper` when **Window overlap** is set |

The PSD and TFR dialogs have **Save**, **Set as Default**, **Restore Defaults** and **Cancel**.

---

[← 02. Anatomical Localization](02-localize.md) · [Next: 04. Build Tensor →](04-build-tensor.md)
