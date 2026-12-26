---
---

# 01\. Setup, Import, Sync & Reference Reset

[← 00. Overview](00-overview.md) · [Tutorial Index](../APP_TUTORIAL.md) · [Next: 02. Anatomical Localization →](02-localize.md)

## 1. Launch the Application

Start LFP-TensorPipe in the way that matches your installation (see the
[Installation Guide](../INSTALL.md)):

- **Desktop application:** open `LFP-TensorPipe` from `Applications` on macOS,
  or run `LFP-TensorPipe.exe` from its folder on Windows.
- **Source installation:** start it from the `lfptp` Conda environment:

```bash
conda run -n lfptp lfptp
```

Extract the [demo archive](https://raw.githubusercontent.com/Mojackhak/LFP-TensorPipe/main/demo/project/demo.zip). In **Dataset → Project**, select the extracted `demo` folder containing `dataset_description.json`. Select `sub-001` in **Dataset → Subject**. Use this folder wherever the tutorial shows `/Volumes/Data/demo`. Before importing a record, **Record** is empty and all workflow stages are locked (`gray`):

![Pre-import main window](../assets/app-tutorial/01-home-pre-import.png)

## 2. Configure External Tool Paths (Lead-DBS & MATLAB)

If you plan to run Lead-DBS anatomical localization (Chapter 02), open the configuration dialog:

- **macOS:** **LFP-TensorPipe → Preferences...** in the system menu bar.
- **Windows and Linux:** **Settings → Configs** in the application menu.

Then set:

- **Lead-DBS Directory**: path to your local Lead-DBS installation (e.g., `/Applications/leaddbs`)
- **MATLAB Installation Path**: path to your MATLAB application bundle or root folder (e.g., `/Applications/MATLAB_R2024b.app`)

![Global Configs dialog](../assets/app-tutorial/02-configs-dialog.png)

> If you only need MATLAB-free **User Labels** localization, you can leave these fields blank and skip directly to **Import**.

## 3. Open Import Record & Parse Raw Data

Click the **`+`** button beside **Dataset → Record** to open **Import Record**.

### Mainline Legacy (MNE Supported) Import

1. Set **Import Type** to `Legacy (MNE supported)`.
2. Browse to `/Volumes/Data/demo/dataset/sub-001-gait/sub-001_gait_raw.fif`.
3. Enter a temporary record name (`gait_tmp`) so we can also demonstrate **Rename (`R`)** below.
4. Click **Parse**. The preview populates with the detected channels (`0_7`, `1_7`, `2_7`, `3_7`, `8_15`, `9_15`, `10_15`, `11_15`, `SYNC`), sampling rate (`500.0 Hz`), and duration (`122.00 s`).

![Legacy FIF import dialog](../assets/app-tutorial/03-import-legacy-fif.png)

### Native Clinical Vendor Importers

LFP-TensorPipe also ships with dedicated parsers for major DBS IPG formats under **Import Type** (sample files are bundled in `demo/records/`):

- **Medtronic** (`.json` BrainSense exports — supports **Select Session** and optional **Use Wireless Re-reference**):

![Medtronic JSON import example](../assets/app-tutorial/03b-import-medtronic.png)

- **PINS** (`.txt` / multi-file exports with optional `RealTimeMarker` file):

![PINS import example](../assets/app-tutorial/03c-import-pins.png)

- **Sceneray** (microvolt `.csv` export with optional `.txt` metadata file under **Advanced**). Either CSV layout can be selected directly:
  - `*_uv.csv`: samples organized by packet.
  - `*_uv_reorg.csv`: samples reorganized by channel.

  A `.txt` metadata file with the same base name next to the CSV is used automatically. If raw SceneRay CSV recordings exhibit hardware packet-clock interference or periodic comb lines, clean them before import with [`lfptp repair-sceneray-csv`](../cli/05-repair-sceneray-csv.md).

![Sceneray import example](../assets/app-tutorial/03d-import-sceneray.png)

## 4. Synchronize LFP & External Behavioral Clocks (Sync)

Implanted DBS pulse generators often drift by tens to hundreds of parts per million relative to external video or motion-capture systems, so implanted recordings must be synchronized with external data before multimodal analysis ([Vivien et al., 2026](https://doi.org/10.1038/s41531-026-01439-z)). Even a modest `+200 ppm` drift shifts timestamps by `24 ms` over 2 minutes and `120 ms` over 10 minutes:

![Clock drift impact across recording duration](../assets/app-tutorial/sync-drift-heatmap.png)

LFP-TensorPipe fits a linear mapping (offset + effective sampling rate) between LFP sync events and external sync events using a reweighted least-trimmed-squares (reweighted-LTS) estimator, which tolerates spurious or mismatched sync events. The comparison below shows its accuracy against ordinary least squares and the Theil–Sen median estimator:

![Sync estimator accuracy comparison](../assets/app-tutorial/sync-estimator-comparison-heatmap.png)

Click **Sync...** inside **Import Record** to open **Sync Import Signal**. Two equivalent synchronization paths are supported:

### Path A (Mainline): Parsed Annotations + Audio WAV

1. Set **LFP source** to `Parsed annotations` and click **Reload** (`12` `sync_01..sync_12` events loaded from the FIF).
2. Set **External source** to `Audio`, select `/Volumes/Data/demo/dataset/sub-001-gait/sync_audio.wav`, set **Min distance (s)** to `2.0`, and click **Reload** (`12` audio click peaks detected).
3. Click **Estimate**, verify the estimated lag (`2.349999 s`) and corrected sampling rate (`500.1000 Hz`), and click **Preview** to inspect pulse alignment residuals.

![Sync dialog configured with Parsed annotations and Audio WAV](../assets/app-tutorial/04a-sync-audio-dialog.png)

![Sync preview figure for Audio WAV alignment](../assets/app-tutorial/04b-sync-audio-preview.png)

### Path B (Alternative): Channel Peaks (`SYNC`) + CSV Timestamps

When sync pulses are recorded on a dedicated analog/digital trigger channel rather than embedded annotations:

1. Set **LFP source** to `Channel peaks`, select channel `SYNC`, set **Min distance (s)** to `2.0`, and click **Reload**.
2. Set **External source** to `CSV / TXT timestamps`, select `/Volumes/Data/demo/dataset/sub-001-gait/sync_markers.csv`, and click **Reload**.
3. Click **Estimate** and **Preview**. With the demo's sampled trigger peaks and CSV timestamps, the estimated lag is approximately `2.3494 s` and the corrected sampling rate is `500.1048 Hz`.

![Sync dialog configured with Channel peaks and CSV timestamps](../assets/app-tutorial/04c-sync-csv-dialog.png)

![Sync preview figure for CSV alignment](../assets/app-tutorial/04d-sync-csv-preview.png)

Click **Save** on Path A to attach the synchronization solution to the pending import.

## 5. Reset Reference (Monopolar → Bipolar Montage)

Check **Reset Reference** in **Import Record** and click **Configure...** to convert the 8 monopolar contacts into 6 bipolar DBS derivations (`0_1`, `1_2`, `2_3` on the left lead; `8_9`, `9_10`, `10_11` on the right lead):

| Output name | Signal channel | Reference channel | Formula |
|---|---|---|---|
| `0_1` | `0_7` | `1_7` | `0_7 - 1_7` |
| `1_2` | `1_7` | `2_7` | `1_7 - 2_7` |
| `2_3` | `2_7` | `3_7` | `2_7 - 3_7` |
| `8_9` | `8_15` | `9_15` | `8_15 - 9_15` |
| `9_10` | `9_15` | `10_15` | `9_15 - 10_15` |
| `10_11` | `10_15` | `11_15` | `10_15 - 11_15` |

![Reset Reference dialog with 6 bipolar pairs](../assets/app-tutorial/05-reset-reference-dialog.png)

### Polarity Inversion Toggle (`Invert`)

If a monopolar contact was recorded with inverted polarity, click **Invert** beside the **Signal channel** (or **Reference channel**) field while composing a row below the table. The button becomes available once that field holds a channel, and it negates that input (`-(0_7) - 1_7`) before you click **Apply**:

![Reset Reference Invert toggle demonstration](../assets/app-tutorial/05b-reset-reference-invert.png)

Click **Save** to return to **Import Record**. Both **Sync** and **Reset Reference** now display configured summaries and **Import** is enabled:

![Import Record ready to confirm](../assets/app-tutorial/05c-import-ready-confirm.png)

Click **Import** to write the canonical raw FIF and import provenance metadata under `/Volumes/Data/demo/derivatives/lfptensorpipe/sub-001/gait_tmp/`.

## 6. Rename Record (`R`) & Inspect Record Information (`I`)

### Renaming an Imported Record (`R` Button)

If you want to rename a record after importing it, you can do so at any time using the **`R`** button beside **Dataset → Record**. Here, select `gait_tmp` in **Dataset → Record** and click **`R`** (**Rename**) to rename the record cleanly across `rawdata/` and `derivatives/` to `gait`:

![Record Rename dialog](../assets/app-tutorial/06-record-rename-dialog.png)

After renaming, `gait` appears in **Dataset → Record**. Notice the indicator lights:

- **Preprocess Signal → 0. Raw** is ready, while **Preprocess Signal** is active and **Localize** is unlocked (`gray`, ready for configuration).
- Downstream stages (**Build Tensor**, **Align Epochs**, **Extract Features**) stay locked until **Preprocess Signal** finishes (`green`).

![Main window immediately after import and rename](../assets/app-tutorial/07-home-post-import.png)

### Viewing Record Information (`I` Button)

To inspect the provenance and metadata of any imported record, select the record in **Dataset → Record** and click the **`I`** button beside the record list. Clicking **`I`** opens the **Record Information** dialog, where you can verify:

- **Header summary**: `Subject` (`sub-001`), `Record` (`gait`), `Import type` (`Legacy (MNE supported)`), `Source file` (`sub-001_gait_raw.fif`), `Sync source` (`sync_audio.wav`), `Sampling rate` (`500.1 Hz`), `Sampling rate before Sync` (`500 Hz`), `Duration` (`122.002 s`), and `Channels` (`9 inputs → 6 outputs`).
- **`Output channels` and `Input channels` tabs**: review each output channel's contact metadata and exact bipolar formula (`0_7 - 1_7`, ..., `10_15 - 11_15`), or switch to **Input channels** to inspect the original pre-reference channels.

![Record Information dialog showing full provenance](../assets/app-tutorial/08-record-information-dialog.png)

---

[← 00. Overview](00-overview.md) · [Next: 02. Anatomical Localization →](02-localize.md)
