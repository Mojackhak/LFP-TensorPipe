---
---

# 01\. Main Window, Dataset & Import Controls

[← Control Reference Index](../APP_CONTROL_REFERENCE.md) · [Next: 02. Anatomical Localization →](02-localize.md)

This chapter covers the left side of the main window (**Dataset** and **Stages**), the **Configs** dialog, and the dialogs used to import a record. Values in parentheses in the tables below are the built-in defaults.

## 1. Main Window Layout & Stage Sidebar

The window has a left column with three panels (**Dataset**, **Localize**, **Stages**) and, on the right, the workspace of the stage you opened. The status bar at the bottom shows the result of the last action and, during long runs, a progress bar.

![Main window overview](../assets/app-control-reference/controlref-basic-main-window-overview.png)

### Dataset Controls

| Control | What it does |
|---|---|
| **Project** list | Chooses the project folder you work in. The list remembers the folders you added before |
| **Project `+`** | Adds an existing folder to the **Project** list and opens it. It does not create a folder: make an empty folder first if you are starting a new project. An existing Lead-DBS project folder also works ([Installation Guide → First Launch](../INSTALL.md#5-first-launch)) |
| **Subject** list | Chooses a subject in the current project |
| **Subject `+`** | Creates a new subject. The name must look like `sub-` followed by letters or digits only (for example `sub-001`), and must not exist yet. Creates `sourcedata/<subject>/` and `rawdata/<subject>/` |
| **Record** list | The records of the current subject. Selecting one loads it in every stage |
| **Record `+`** | Opens **Import Record** (section 3). Needs a project and a subject |
| **Record `-`** | Opens **Delete Record** (section 7) for the selected record |
| **Record `R`** | Renames the selected record. The new name may use letters, digits, `_` and `-` only, and must not be used yet. All three record folders (`sourcedata`, `rawdata`, `derivatives`) are renamed, and the saved results are kept |
| **Record `I`** | Opens **Record Information** (section 6) for the selected record |

### Stages Navigation & Indicator Lights

![Stages overview](../assets/app-control-reference/controlref-basic-stages-overview.png)

Each stage button has an indicator light. A stage button can be clicked only when the lights of all earlier stages are green. If an earlier stage turns gray or yellow, later stages that already have results are shown yellow.

| Stage | When it opens | `gray` | `yellow` | `green` |
|---|---|---|---|---|
| **Preprocess Signal** | Always | **5. Finish** has not been run | **5. Finish** is out of date (an earlier step changed) or failed | **5. Finish** is up to date |
| **Build Tensor** | Preprocess Signal is green | No metric has been built | Metric results exist, but none is up to date | At least one metric result is up to date |
| **Align Epochs** | Build Tensor is green | The selected trial has not been run | The selected trial's run or epoch selection is out of date, or **Finish** has not been clicked | The selected trial is finished and up to date |
| **Extract Features** | Align Epochs is green | No features for the selected trial | Features are out of date, or the trial in Align Epochs is not green | Features for the selected trial are up to date |

Align Epochs and Extract Features show the state of the trial selected in the **Trials** list, so their lights can change when you select another trial.

## 2. Configs Dialog

Open it from `LFP-TensorPipe → Preferences...` on macOS or `Settings → Configs` on Windows and Linux. The paths are saved on this computer, not in the project. They are needed only for atlas-based **Localize** and **Contact Viewer**.

![Global Configs dialog](../assets/app-control-reference/controlref-advance-configs-dialog.png)

| Control | Values (default) | What it does |
|---|---|---|
| **Lead-DBS Directory** + **Browse...** | Existing folder (blank) | The Lead-DBS installation folder. Localize uses its atlases and runs its MATLAB functions |
| **MATLAB Installation Path** + **Browse...** | Existing folder (blank) | The MATLAB installation. On macOS, choose the `MATLAB_R20xxx.app` in `Applications` |
| **Save** / **Cancel** | — | **Save** checks that both folders exist and saves them; a field turns red if its folder is missing. **Cancel** closes without changes |

## 3. Import Record Dialog

Reads a recording, optionally synchronizes it with an external clock and changes its reference, then saves it into the project.

![Import Record dialog](../assets/app-control-reference/controlref-basic-import-record.png)

| Control | Values (default) | What it does |
|---|---|---|
| **Import Type** | `Medtronic`, `PINS`, `Sceneray`, `Legacy (MNE supported)`, `Legacy (CSV)` (the type used last time) | Chooses the reader for your file format (see the table below) |
| **Record Name** | Letters, digits, `_` and `-` (the file name, filled in when you browse) | Name of the new record. It must not be used yet in this subject; if it is, the folders that already use it are listed below the field |
| **File Path** + **Browse** | Existing file | The recording file to import |
| **Advanced** | Checked / unchecked (unchecked) | For `PINS` and `Sceneray`, shows the optional companion files below |
| **Metadata** + **Meta** | File, or blank (blank) | `PINS` and `Sceneray` only, with **Advanced** checked: the companion parameter file (for PINS, the `*_Para.txt` file). Blank = read the recording alone |
| **Marker** + **Marker** | File, or blank (blank) | `PINS` only, with **Advanced** checked: the companion event-marker file |
| **Sampling rate** | Number > 0 (blank) | `Legacy (CSV)` only, required: samples per second of the CSV |
| **Unit** | `V`, `mV`, `uV`, `nV` (`V`) | `Legacy (CSV)` only: the unit of the values in the CSV |
| **Parse** | — | Reads the file and shows the result on the right. Changing any field above clears the result, so click **Parse** again |
| **Recording** | `All recordings (N)` or one recording (`All recordings`) | `Medtronic` only, after Parse: imports all recordings in the file, or only one of them. Each entry shows its number, start time (UTC), length and hemispheres |
| **Sync** + **Configure...** | Checked / unchecked (unchecked) | Aligns the recording with an external clock before import. **Configure...** opens **Sync Import Signal** (section 4) and is available after Parse. The line below shows `Sync: Off`, `Sync: Needs config` or `Sync: Ready (pairs, lag)` |
| **Reset reference** + **Configure...** | Checked / unchecked (unchecked) | Builds new channels from the parsed ones, for example bipolar pairs. **Configure...** opens **Reset Reference** (section 5). The line below shows how many output channels are configured |
| **Parse Result** | Read-only | Vendor, file version, number of channels, sampling rate, duration and sync state. For `Medtronic`, also the number of stimulation intervals found |
| **Acquisition Reference…** | — | After Parse: opens a table where you can enter or correct each input channel's recording and reference contacts (see below). They are saved with the record and shown in **Record Information** |
| **Confirm Import** | — | Saves the record. Available only after a successful Parse, with a valid unused name, and with Sync and Reset reference configured if they are checked |
| **Cancel** | — | Closes without importing |

| Import Type | File to choose |
|---|---|
| `Medtronic` | The Percept session `.json` file |
| `PINS` | The `EEGRealTime_*.txt` recording (not the `*_Para.txt` file, which goes into **Metadata**) |
| `Sceneray` | The `*_uv.csv` or `*_uv_reorg.csv` file |
| `Legacy (MNE supported)` | A file MNE can read, such as `.fif`, `.edf`, `.bdf`, `.vhdr`, `.set` or `.gdf` |
| `Legacy (CSV)` | A CSV whose first row holds the channel names and whose columns hold one channel each. A `Time` column is not allowed |

**What Confirm Import saves.** The imported recording is written to `rawdata/<subject>/ses-postop/lfp/<record>/raw/raw.fif`, together with `record_info.json` (the information shown in **Record Information**). For every type except `Legacy (MNE supported)`, the original file and its companion files are also copied to `sourcedata/<subject>/lfp/<record>/`.

### Acquisition Reference Dialog

| Control | What it does |
|---|---|
| Table (**Input**, **Recording contact**, **Reference contact**) | One row per parsed channel. Type the contact names into the two contact columns; the app fills them in when the file contains them |
| **Common reference** + **Fill missing** | Writes the typed contact into every empty **Reference contact** cell of the selected rows, or of all rows when none is selected |
| **Save** / **Cancel** | Keeps the edits for this import / closes without changes |

## 4. Sync Import Signal Dialog

Matches events that appear in both the recording (**LFP Markers**) and an external clock such as a video or audio track (**External Markers**). From the matched pairs it estimates the time offset (**lag**) and, optionally, the recording's true sampling rate.

![Sync Import Signal dialog](../assets/app-control-reference/controlref-advance-sync-import-signal-dialog.png)

### LFP Markers (left)

| Control | Values (default) | What it does |
|---|---|---|
| **Source** | `Parsed annotations`, `Channel peaks` (`Parsed annotations`) | `Parsed annotations`: uses the events stored in the file (events starting with `BAD` and Medtronic stimulation intervals are left out). `Channel peaks`: finds the peaks of one channel, for example a `SYNC` pulse channel |
| **Channel** | A parsed channel | `Channel peaks` only: the channel to search |
| **Min distance** | Seconds > 0 (`1.0`) | `Channel peaks` only: two peaks closer than this count as one (the higher one is kept) |
| **Advance** | — | `Channel peaks` only: opens the peak-detection settings (below) |
| **Detect / Reload** | — | Rebuilds the marker list from the settings above. Clears all pairs and the estimate |

### External Markers (right)

| Control | Values (default) | What it does |
|---|---|---|
| **Input Type** | `CSV times`, `Audio` (`CSV times`) | `CSV times`: a CSV with one column of times in seconds, no header, no repeated values. `Audio`: finds the peaks (for example clicks) in an audio file; several audio channels are averaged |
| **File Path** + **Browse** | Existing file | The CSV or audio file |
| **Min distance** | Seconds > 0 (`1.0`) | `Audio` only: as above |
| **Advance** | — | `Audio` only: opens the peak-detection settings (below) |
| **Load / Detect** | — | Reads the file and rebuilds the marker list. Clears all pairs and the estimate |

### Both Marker Tables

| Control | What it does |
|---|---|
| Marker table (**Idx**, **Time (s)**, **Label**, **Source**) | The markers, sorted by time. Click a row to select it |
| **Add** | Adds a marker at a time you type, in seconds |
| **Delete** | Removes the selected marker |

Adding or deleting a marker clears all pairs.

### Peak-Detection Settings (**Advance**)

| Control | Values (default) | What it does |
|---|---|---|
| **Search start (s)** / **Search stop (s)** | Seconds, both or neither (blank = whole signal) | Searches for peaks only between these times. Requires `0 ≤ start < stop` |
| **Height** | Number, or blank (blank = no limit) | Ignores peaks lower than this, in the signal's units |
| **Prominence** | Number ≥ 0, or blank (blank = no limit) | Ignores peaks that rise less than this above their surroundings |
| **Save** / **Cancel** | — | Keeps / discards the settings |

Peaks are searched in the absolute value of the signal, so negative pulses are also found.

### Pairs and Estimate

| Control | Values (default) | What it does |
|---|---|---|
| **Pair Selected** | — | Pairs the selected LFP marker with the selected external marker. A marker can be in only one pair |
| **Remove Pair** | — | Removes the selected pair |
| **Auto Pair by Order** | — | Pairs the first LFP marker with the first external marker, the second with the second, and so on. Check the **Delta t** column: it should be almost the same in every row |
| **Correct sfreq** | Checked / unchecked (unchecked) | Also estimates the recording's true sampling rate from the drift between the two clocks. Needs at least 2 pairs; without it, 1 pair is enough. Changing it clears the estimate |
| Pair table (**Pair**, **LFP idx**, **LFP t**, **External idx**, **External t**, **Delta t**) | Read-only | The pairs. **Delta t** = LFP time − external time |
| **Summary** | Read-only | After **Sync**: number of pairs, lag, sampling rate, and how well the pairs fit (`rmse` in ms; `r2` with Correct sfreq) |
| **Sync** | — | Estimates the lag (and the sampling rate) from the pairs, with a robust method that down-weights pairs that do not fit the others, and opens a figure of the result |
| **Save** | — | Keeps the estimate for the import. Available after **Sync** |
| **Cancel** | — | Closes without changes |

**What the saved estimate does.** The **lag** is the LFP time at which the external clock reads 0. When it is positive, the first *lag* seconds of the recording are dropped; when it is negative, that much empty signal is added at the start and marked `BAD_sync_padding`. Time 0 of the imported record then matches time 0 of the external clock. With **Correct sfreq**, the sampling rate of the record is replaced by the estimated one (for example `500.0 → 500.1 Hz` in the demo), without changing any samples. Annotations are moved to match.

## 5. Reset Reference Dialog

Builds the channels that will be imported, each as one parsed channel minus another (for example a bipolar channel `0_1` = contact 0 − contact 1). Only the channels listed here are imported.

![Reset Reference dialog](../assets/app-control-reference/controlref-advance-reset-reference-dialog.png)

| Control | Values (default) | What it does |
|---|---|---|
| **Search** | Text | Filters the input channel list and the output table |
| **Input channels** | Parsed channels | Click a channel to fill **Signal channel** (and **Output name**, if empty), then click a second one to fill **Reference channel**. Clicking the signal channel again clears the draft |
| **Signal channel** + **Invert** | A parsed channel, or blank; Invert off | The channel to keep. **Invert** flips its sign (−Signal) |
| **Reference channel** + **Invert** | A parsed channel, or blank; Invert off | The channel subtracted from the signal channel. **Invert** flips its sign first, so the output becomes Signal + Reference. Used without a signal channel, the output is −Reference |
| **Output name** | Text (the signal channel's name) | Name of the new channel. Names must be unique |
| **Apply** | — | Adds the draft as an output. The signal and reference channels must differ |
| Output table (**#**, **Signal channel**, **Reference channel**, **Output name**, **Action**) | — | The configured outputs. An inverted channel is shown with a minus sign. Click **Del** to remove a row |
| **Clear Draft** / **Clear All** | — | Empties the draft fields / removes every output |
| **Set as Default** | — | Saves the outputs as your default on this computer |
| **Restore Default** | — | Replaces the outputs with your saved default. Default rows whose channels do not exist in this recording are skipped |
| **Save** / **Cancel** | — | Uses the outputs for this import (at least one is needed) / closes without changes |

If you change the import (for example choose another Medtronic recording) and the parsed channels change, the outputs are cleared and must be configured again.

## 6. Record Information Dialog (`I`)

Shows where the selected record came from. Nothing can be edited here.

![Record Information dialog](../assets/app-control-reference/controlref-advance-record-information-dialog.png)

| Element | What it shows |
|---|---|
| Left summary | Subject, Import type, Source file, and, when used, Source recording (Medtronic), Metadata file, Marker file and Sync source |
| Right summary | Record, Sampling rate (after Sync), Duration, Channels (inputs → outputs when Reset reference changed them), Sampling rate before Sync (when Sync corrected it), and Source sampling rate (when the file's own rate differs) |
| **Output channels** tab | Each imported channel with its recording contact, reference contact and recorded signal (for example `0_7 - 1_7`) |
| **Input channels** tab | Each channel as parsed from the file, before Reset reference. Hover over a contact to see where it came from (the file or your entry) |
| **Close** | Closes the dialog |

## 7. Delete Record Dialog (`-`)

| Control | Values (default) | What it does |
|---|---|---|
| **Derivatives** | Checked / unchecked (checked) | Deletes all processing results of the record (`derivatives/lfptensorpipe/<subject>/<record>/`) |
| **Rawdata** | Checked / unchecked (unchecked) | Deletes the imported `raw.fif` and its record information. Without it, the record cannot be processed again |
| **Sourcedata** | Checked / unchecked (unchecked) | Deletes the copied original files |
| **Delete** / **Cancel** | — | Deletes the checked folders / closes without changes |

The full path of each folder is shown under its checkbox. Folders that do not exist are greyed out; if `derivatives` does not exist, the first folder that does is checked instead. **Deleted files are not moved to the Trash and cannot be restored.**

---

[← Control Reference Index](../APP_CONTROL_REFERENCE.md) · [Next: 02. Anatomical Localization →](02-localize.md)
