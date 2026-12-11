---
---

# 03\. Preprocess Signal, Dual-Camera Video Annotation & QC

[← 02. Anatomical Localization](02-localize.md) · [Tutorial Index](../APP_TUTORIAL.md) · [Next: 04. Build Tensor →](04-build-tensor.md)

The **Preprocess Signal** stage guides the recording through six transparent, non-destructive steps (`0. Raw` through `5. Finish`). Every step writes its own versioned artifact (`preproc/<step>/raw.fif` + `lfptensorpipe_log.json`), lets you inspect waveforms before moving downstream, and supports skipping optional steps when not required.

## Step 0: Raw Inspection & Restore

Click **0. Raw → Plot** to open the interactive MNE waveform browser on the freshly imported 6-channel bipolar recording:

![Step 0 Raw waveform browser](../assets/app-tutorial/14-preprocess-step0-raw-browser.png)

Review the raw traces for gross dropout, saturation, line interference (`50/100 Hz`), cardiac QRS spikes, and behavioral motion artifacts. Close the browser window to accept Step 0 (**0. Raw** light turns **green**):

![Preprocess panel with Step 0 Raw green](../assets/app-tutorial/14b-preprocess-step0-raw-green.png)

> **Tip (`Restore`)**: If you accidentally modify annotations or bad-channel flags on `0. Raw`, click **0. Raw → Restore** to reset `preproc/raw/raw.fif` cleanly from the immutable `rawdata/` import snapshot.

## Step 1: Signal Repair (Gaps & Single-Sample Peaks)

Wireless DBS telemetry streams occasionally exhibit short packet drops (flat zero/NaN gaps) and sharp single-sample spikes.

1. Check both **Interpolate gaps** and **Interpolate peaks**, then click **1. Signal Repair → Advance**.
2. Configure the following parameters:
   - **Gap interpolation**: `AR conditional`, **Interpolate per channel** checked, **Max gap samples** = `5` (`10 ms` at `500.1 Hz`)
   - **Peak interpolation**: **Detection method** = `Local discontinuity`, **Interpolation method** = `Linear`, **Max peak samples** = `1` (`2 ms`), **Background window (s)** = `1.000`, **Guard interval (ms)** = `10.000`, **Prediction residual threshold** = `8.000`, **Boundary slope threshold** = `8.000` (`Local discontinuity` tests each sample's local prediction residual and entry/exit slopes against guard-separated left/right backgrounds, capturing isolated single-sample spikes without clipping smooth physiological ECG QRS peaks)

![Signal Repair Advance dialog](../assets/app-tutorial/15a-signal-repair-advance-dialog.png)

> **Note — Interpolate per channel:** In real recordings a dropped packet usually takes out all channels at the same time, so you can leave **Interpolate per channel** unchecked (its default). Each gap is then repaired on all affected channels together and appears as one row in the **Repair review** panel; if the gap cannot be repaired on any one of those channels, the whole gap is skipped. Check the option only when gaps differ between channels, so that each channel is repaired and reviewed on its own. The repair counts in step 4 were produced with the option checked.

3. Click **Save**, then click **1. Signal Repair → Apply**.
4. When **Apply** finishes, the status bar reports the repair counts. On `sub-001 / gait`, Signal Repair repairs **7 gap intervals (`28` samples, `0` skipped)** and **2 peak intervals (`2` samples, `0` skipped)**.
5. Click **1. Signal Repair → Plot** to open the interactive MNE waveform browser on the repaired recording. Repaired spans are marked as `INTERPOLATED_gap` and `INTERPOLATED_peak` annotations, and the **Repair review** panel lists every repaired interval with an **Accept** checkbox. All intervals start checked; only checked intervals keep their interpolated samples, and unchecking an interval restores its original samples. Your choices are saved when you close the browser, so you can use this panel to review each repair manually:

![Signal Repair review browser](../assets/app-tutorial/15b-signal-repair-review-browser.png)

   The figure below is not produced by **Plot**. It was drawn separately for this tutorial to illustrate a single repair: a single-sample spike on channel `0_1` at about `11.06 s`, before (top) and after (bottom) linear peak interpolation. Note that the two panels use different amplitude scales:

![Signal Repair before vs after comparison](../assets/app-tutorial/15c-signal-repair-comparison.png)

The **1. Signal Repair** light turns **green**:

![Preprocess panel with Step 1 Signal Repair green](../assets/app-tutorial/15d-preprocess-step1-repair-green.png)

## Step 2: Filter, CleanLine Line-Noise Removal & BAD Segment Annotation

1. In **2. Filter**, enter:
   - **Notches**: `50.0,100.0`
   - **Low freq**: `1.0`
   - **High freq**: leave blank (`None`, keeping full Nyquist bandwidth)
2. Click **2. Filter → Advance**, enable **Model** = `CleanLine`, and configure:
   - **Window length (s)**: `4`
   - **Window overlap (%)**: `50`
   - **Frequency search**: checked, **Search radius (Hz)** = `1`
   - **Limit over-subtraction**: checked (**Background radius** = `10 Hz`, **Background bandwidth** = `1 Hz`)
   - **Isolate BAD/EDGE boundaries**: checked

![Filter Advance dialog configured with CleanLine](../assets/app-tutorial/16a-filter-advance-dialog.png)

> **Warning — clean stretches must be at least one window long.** With **Isolate BAD/EDGE boundaries** checked, Filter splits each channel at every BAD and EDGE span and filters each clean stretch between them on its own. `CleanLine`, `Sinusoidal regression`, and `MNE spectrum_fit` need every clean stretch to be at least one **Window length** long (`4 s` here). If two BAD spans on the same channel are less than `4 s` apart, Filter stops with an error such as `cleanline requires at least 2000 samples (4 s); segment has 1000`. This can happen at **Apply**, or when you close the Filter browser after drawing new BAD spans. Single-channel BAD spans count for their own channel.
>
> To fix it, drag one BAD span that covers both artifacts and the short clean stretch between them. Do this before Filter **Apply**, in the **0. Raw → Plot** or **1. Signal Repair → Plot** browser. Signal Repair is the step just before Filter, so its browser shows exactly the BAD spans Filter will receive. If you draw new BAD spans in the Filter browser, merge them there before closing it. Alternatively, shorten **Window length**, or use `removePLI` or the regular notch (Model unchecked), which have no minimum length.

3. Click **Save**, then click **2. Filter → Apply**.
   - **Indicator transition**: Step 2 first generates a Filter **Preview** and turns **yellow** while awaiting interactive review (or QC inspection):

![Step 2 Filter pending review with yellow light](../assets/app-tutorial/16a2-preprocess-step2-filter-preview-yellow.png)

4. *(Optional, advanced)* CleanLine records a separate result for each channel, segment, and target frequency. Compare the paired input and output power in the Filter run log. For example, the first `0_1` segment in this demo shows a decrease of about `22 dB` at `50.01 Hz`. For details on reading these measurements, see [CleanLine QC Dialog (Advanced)](../reference/03-preprocess-signal.md#cleanline-qc-dialog-advanced).

![CleanLine QC dialog showing per-channel dB attenuation](../assets/app-tutorial/16b-cleanline-qc-dialog.png)

5. Click **2. Filter → Plot** to open the interactive MNE Filter review browser (press `a` to toggle the annotation dock). LFP-TensorPipe preserves **channel-aware** MNE annotations so downstream masking only excludes affected channels:
   - **Single-channel BAD annotation**: marks a localized artifact on one channel (`BAD_ch`) without discarding clean data on the other 5 channels. In annotation mode, choose or add the `BAD_ch` label in the annotation dock and drag a span over the artifact. Then hold **Shift** and left-click the `0_1` trace inside that span: the span now covers only `0_1`. Shift + left-click the trace again to undo:

![Filter browser demonstrating single-channel BAD annotation](../assets/app-tutorial/16c-filter-browser-single-channel-bad.png)

   - **Multi-channel / Global BAD annotation**: a span you drag without Shift-clicking any trace covers all channels. Use this for whole-montage artifacts such as the `1.8 s` gait stumble (`BAD_motion`). To cover only some channels, Shift + left-click each of their traces inside the span:

![Filter browser demonstrating multi-channel/global BAD annotation](../assets/app-tutorial/16d-filter-browser-multi-channel-bad.png)

6. Close the browser window to finalize Step 2. The **2. Filter** light turns **green**:

![Preprocess panel with Step 2 Filter green](../assets/app-tutorial/16e-preprocess-step2-filter-green.png)

## Step 3: ECG Artifact Removal (All 6 Channels, SVD)

Cardioballistic / ECG interference frequently contaminates monopolar and bipolar DBS LFP recordings across both hemispheres.

1. In **3. ECG Artifact Removal**, choose **Method** = `svd` and click **Select Channels** to select all 6 bipolar channels (`6/6`):

![Step 3 ECG selected with SVD across all 6 channels](../assets/app-tutorial/17a-preprocess-step3-ecg-selected.png)

2. Click **3. ECG Artifact Removal → Advance** and confirm the SVD settings (`SVD components = 2`, **Use full PQRST** checked, `Pre-peak = 150 ms`, `Post-peak = 150 ms`, `Boundary tail = 60 ms`, `QRS duration = 120 ms`):

![ECG Advance dialog for SVD method](../assets/app-tutorial/17b-ecg-advance-dialog.png)

3. Click **Save**, then click **3. ECG Artifact Removal → Apply**.
4. Click **3. ECG Artifact Removal → Plot** to review the cleaned recording in the interactive MNE waveform browser.

   The figure below is not produced by **Plot**. It was drawn separately for this tutorial to illustrate the effect on channel `0_1` during standing (`5–10 s`): the waveform before and after SVD removal (top) and the corresponding power spectra (bottom):

![ECG before vs after removal comparison](../assets/app-tutorial/17c-ecg-before-after-comparison.png)

The **3. ECG Artifact Removal** light turns **green**:

![Preprocess panel with Step 3 ECG green](../assets/app-tutorial/17d-preprocess-step3-ecg-green.png)

## Step 4: Behavioral Annotations & Dual-Camera Video Annotation

Step 4 attaches behavioral events (`stand`, `walk`, `strike_L`, `off_R`, `strike_R`, `off_L`, `turn_L`, `BAD_motion`) to the record. Every event goes into the **Configure Annotations** table, and **4. Annotations → Apply** writes that table. You can fill it in two ways: mark events while watching synchronized video (4.1), or import a table you already have (4.2). In this tutorial you practice video marking on a few events, then import the complete 258-event table.

### 4.1 Mark Events on Video

1. Click **4. Annotations → Configure...** to open **Configure Annotations**, then click **Video...** to open **Video Annotations**.
2. Click **Add Video...** and add both `100 fps` cameras (`gait_cam_left.mp4` and `gait_cam_right.mp4`). Choose the camera to watch in the **Video** dropdown. The lower panel shows the LFP signal that Step 4 receives (here, the ECG-cleaned signal), kept in time with the video.
3. Create the event types: type a name such as `strike_L` in **New event type** and click **Add**. Repeat this for each event you want to mark. To choose a type, click it or press its number key (`1`–`9`).
4. Mark an event:
   - Pause on its first frame. **Space** plays and pauses. **Left** and **Right** move one frame; **Shift+Left** and **Shift+Right** move ten frames.
   - Press **M** (**Mark Start**), move to the event's last frame, and press **M** again (**Mark End**). The event then appears in the event table.
   - For an instant event such as a foot strike, press **M** twice on the same frame; it gets a duration of `0`. At `100 fps`, each frame is `10 ms`.

   During clear walking laps (e.g., frame `1850`, `00:18.500`), Camera 1 (`gait_cam_left.mp4`) shows foot strikes and toe-offs clearly:

![Video Annotation showing Camera 1 clear gait view](../assets/app-tutorial/18b-video-annotation-cam1-clear.png)

5. When an obstacle blocks Camera 1 (the equipment cart at frame `2850`, `00:28.500`):

![Video Annotation showing Camera 1 occluded by equipment cart](../assets/app-tutorial/18c-video-annotation-cam1-occluded.png)

   switch the **Video** dropdown to Camera 2 (`gait_cam_right.mp4`). The playhead stays on frame `2850`, so you can keep marking from the clear view:

![Video Annotation switched to Camera 2 clear view at exact same frame 2850](../assets/app-tutorial/18d-video-annotation-cam2-clear.png)

6. Click **Save** to save the video events. To copy them into the **Configure Annotations** table, click **Import**. Import replaces any video rows imported earlier and keeps all other rows.

> **In this tutorial:** mark a few events to practice, click **Save**, then click **Close** without clicking **Import**. The complete event list comes from the CSV in 4.2. Your saved video events stay in the video editor, and you can import them later.

### 4.2 Import an Existing Annotation Table

If the events were already marked elsewhere, for example in another video tool or a lab spreadsheet, import them as a CSV file. It needs the columns `description,onset,duration`: times are in seconds from the start of the record, and instant events have a `duration` of `0`.

In **Configure Annotations**, click **Import Annotations** and load `/Volumes/Data/demo/dataset/sub-001-gait/annotations.csv` (`258` rows):

![Configure Annotations dialog loaded with 258 rows](../assets/app-tutorial/18a-configure-annotations-dialog.png)

> **Note — avoid duplicates:** **Import Annotations** adds the CSV rows to the rows already in the table; it does not replace them. If the same events come in from both video and CSV, or the same CSV is imported twice, they appear twice. Click **Clear All** to empty the table and start over.

### 4.3 Apply and Verify

1. Click **Save** in **Configure Annotations**, then click **4. Annotations → Apply**.
2. Click **4. Annotations → Plot** to check that the events line up with the ECG-cleaned LFP traces:

![Step 4 Annotations MNE browser verification](../assets/app-tutorial/18e-preprocess-step4-annotations-browser.png)

The **4. Annotations** light turns **green**:

![Preprocess panel with Step 4 Annotations green](../assets/app-tutorial/18f-preprocess-step4-annotations-green.png)

## Step 5: Finish & Spectral QC (PSD & TFR)

> **What Finish does:** Finish does not change the signal. It takes the result of the latest completed preprocessing step (here `4. Annotations`; skipped optional steps are passed over) and saves it as `preproc/finish/raw.fif`, the file that **Build Tensor** reads. It also adds two zero-length `EDGE` markers, one at the first sample and one at the last (`0.000 s` and `121.9996 s` in this demo), to record where the recording starts and ends. The markers do not remove any data.

1. Click **5. Finish → Apply** to publish `preproc/finish/raw.fif` from the latest accepted preprocessing step (`4. Annotations`).
   - **Stage unlock**: **5. Finish** turns **green**, the **Preprocess Signal** stage button turns **green**, and **Build Tensor** unlocks!

![Preprocess Signal finished green unlocking Build Tensor](../assets/app-tutorial/19a-preprocess-step5-finish-green.png)

2. Use the bottom **Visualization** bar to compare spectral quality before and after preprocessing. Click **PSD → Advance** and **TFR → Advance** to inspect or adjust Welch/Morlet QC settings (with **Mask BAD/EDGE+Margin(f)** enabled):

![PSD Advance QC dialog](../assets/app-tutorial/19b-qc-psd-advance-dialog.png)

![TFR Advance QC dialog](../assets/app-tutorial/19c-qc-tfr-advance-dialog.png)

3. Set **Step** = `0. Raw` and click **PSD → Plot**, then set **Step** = `5. Finish` and click **PSD → Plot** and **TFR → Plot**:
   - **Raw PSD**: strong `50 Hz` and `100 Hz` mains peaks plus broadband low-frequency drift and cardiac harmonic contamination:

![Raw step PSD plot](../assets/app-tutorial/19d-preprocess-psd-raw.png)

   - **Finish PSD**: `50 Hz` and `100 Hz` peaks cleanly suppressed by CleanLine (with zero FIR notch crater!), low-frequency drift removed above `1 Hz`, and crisp simulated low-beta (`~16 Hz`) and high-beta (`~25 Hz`) spectral peaks clearly preserved:

![Finish step PSD plot showing CleanLine suppression and preserved beta peaks](../assets/app-tutorial/19e-preprocess-psd-finish.png)

   - **Finish TFR**: clean time-frequency spectrogram across the 2-minute session with `BAD_motion` masked cleanly and periodic gait/turn beta dynamics visible:

![Finish step TFR plot](../assets/app-tutorial/19f-preprocess-tfr-finish.png)

To save the accepted preprocessing decisions, open a terminal in the extracted `demo` project folder. With the `lfptp` environment active, run:

```shell
lfptp export --subject-path derivatives/lfptensorpipe/sub-001 --record gait --page preprocess --output gait-preprocess.json
```

With the packaged desktop app, replace `lfptp` with `/Applications/LFP-TensorPipe.app/Contents/MacOS/LFP-TensorPipe` on macOS. In Windows PowerShell, use `& "C:\path\to\LFP-TensorPipe.exe"` with the location of your extracted executable. The command writes `gait-preprocess.json` in the project folder. The recipe supplied with the demo is in `dataset/configs/preproc/`.

---

[← 02. Anatomical Localization](02-localize.md) · [Next: 04. Build Tensor (All 11 Metrics) →](04-build-tensor.md)
