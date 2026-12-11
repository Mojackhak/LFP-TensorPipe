---
---

# 06\. Extract Features, Time Units & Feature Showcase

[← 05. Align Epochs & Epoch Inspector](05-align-epochs.md) · [Tutorial Index](../APP_TUTORIAL.md) · [Next: 07. Exported Configs & CLI Reproduction →](07-reproduction-and-configs.md)

Click **Stages → Extract Features** to summarize aligned tensors into structured tabular features (raw TFRs, band traces, phase spectra, and scalar band × phase summaries) and visualize feature patterns directly inside the app.

## 1. Pre-Run Overview

All five finished trials appear automatically in **Trials**. Initially, **Features** is `gray` and **Phases Configure... (0)** is highlighted until at least one phase window is configured (metrics with native band axes such as `burst` and `psi` automatically show `Bands Auto (5)`):

![Extract Features pre-run main window](../assets/app-tutorial/27-features-pre-run.png)

## 2. Configure Frequency Bands & Time Phases (`%` vs `s`)

Select `raw_power` in **Features → Metric**:

### Frequency Bands (Shared Across All 5 Paradigms)

Click **Bands Configure...** and enter the five canonical bands (`theta 4–8`, `alpha 8–13`, `beta_low 13–20`, `beta_high 20–35`, `gamma 35–75 Hz`), then click **Save**:

![Feature Bands Configure dialog](../assets/app-tutorial/28a-features-bands-dialog.png)

### Phases in `Percentage (%)` (`cycle-l`, `turn-stack`, `walk`, `stand`)

On `cycle-l`, click **Phases Configure...**, keep **Time unit** set to `Percentage (%)`, and define the five gait-cycle phase windows. Notice that repeating the same phase name (`strike_L` at `0–5%` and `95–100%`) cleanly merges wrap-around heel-strike windows into one phase:

![cycle-l Phases dialog configured in Percentage (% mode)](../assets/app-tutorial/28b-features-phases-cycle-l-percent.png)

For `turn-stack`, `walk`, and `stand`, configure a single full-epoch phase (`all: 0–100%`) in `Percentage (%)`.

### Phases in `Absolute time (s)` (`turn`)

Because `turn` was created with **Clip Around Event** (`pad_warper`), its trials have a real seconds axis (`0–2.0 s`), so the **Time unit** dropdown offers **`Absolute time (s)`**. Switch **Time unit** to `Absolute time (s)` and configure four `0.5 s` turning phases matching the clip geometry:

| Phase | Start (s) | End (s) | Physical Meaning |
|---|---|---|---|
| `pre` | `0.0` | `0.5` | Pre-turn walking approach |
| `onset` | `0.5` | `1.0` | First `0.5 s` after turn onset |
| `offset` | `1.0` | `1.5` | Final `0.5 s` before turn offset |
| `post` | `1.5` | `2.0` | Post-turn walk resumption |

![turn Phases dialog configured in Absolute time (s mode)](../assets/app-tutorial/28c-features-phases-turn-seconds.png)

> **Percentage (%) works too:** You can keep **Time unit** at `Percentage (%)` for any trial. `Absolute time (s)` is offered only when the trial has a seconds axis: Clip Around Event, Stitch Trials, and Line Up Key Events in Cue-response mode. In percent, `0–100%` spans the whole aligned trial, so for `turn` the conversion is percent = seconds ÷ `2.0` × 100. The same four phases in percent are:
>
> | Phase | Start (%) | End (%) |
> |---|---|---|
> | `pre` | `0` | `25` |
> | `onset` | `25` | `50` |
> | `offset` | `50` | `75` |
> | `post` | `75` | `100` |
>
> The percentages refer to the `2.0 s` clip, not to the turn itself: `50%` is where the onset and offset windows are joined, not the middle of the turn. If you switch **Time unit** after entering phases, the dialog converts the existing rows for you.

After setting Bands and Phases on `raw_power`, click **Apply to All Metrics** to propagate those exact definitions to all 12 metrics in the selected trial (auto-band metrics `burst`, `psi`, and `aperiodic` automatically preserve their native frequency/parameter axes).

## 3. Extract Features Across All 5 Paradigms

Click **Extract Features** for each of the five trials and export its feature config JSON via **Export Configs...** into `/Volumes/Data/demo/dataset/configs/feature/`.

Every paradigm completes cleanly, writing **`46` feature tables** (`raw`, `trace`, `spectral`, and `scalar` across all 12 metrics, including Burst `duration`, `mean`, `occupancy`, and `rate`) and turning **all five pipeline indicator lights green** (`Localize`, `Preprocess Signal`, `Build Tensor`, `Align Epochs`, `Extract Features`):

- **`cycle-l`** (`5` bands, `5` percentage phases):

![Extract Features finished green for cycle-l](../assets/app-tutorial/29a-features-cycle-l-green.png)

- **`turn`** (`5` bands, `4` seconds phases):

![Extract Features finished green for turn](../assets/app-tutorial/29b-features-turn-green.png)

- **`turn-stack`** (`5` bands, `1` full-epoch phase):

![Extract Features finished green for turn-stack](../assets/app-tutorial/29c-features-turn-stack-green.png)

- **`walk`** (`5` bands, `1` full-epoch phase):

![Extract Features finished green for walk](../assets/app-tutorial/29d-features-walk-green.png)

- **`stand`** (`5` bands, `1` full-epoch phase):

![Extract Features finished green for stand](../assets/app-tutorial/29e-features-stand-green.png)

## 4. Where the Feature Tables Are Saved

Every **Extract Features** run saves its feature tables to disk. You can collect them across subjects and analyze them further in Excel, SPSS, R, Python, or another tool.

**Location:** one folder per trial and metric:

```
<project>/derivatives/lfptensorpipe/<subject>/<record>/features/<trial>/<metric>/
```

In this demo, for example: `/Volumes/Data/demo/derivatives/lfptensorpipe/sub-001/gait/features/cycle-l/raw_power/`.

**Files in each metric folder:**

| File | One row is… | `Value` holds | Excel copy |
|---|---|---|---|
| `mean-scalar.pkl` | one trial × channel × band × phase | a single number | `mean-scalar.xlsx` |
| `mean-spectral.pkl` | one trial × channel × phase | a spectrum (values across frequency) | — |
| `mean-trace.pkl` | one trial × channel × band | a time course (values across the trial) | — |
| `na-raw.pkl` | one trial × channel | the full frequency × time grid | — |

Burst saves `na-raw.pkl` and four scalar tables instead: `duration-scalar`, `mean-scalar`, `occupancy-scalar`, and `rate-scalar`, each as `.pkl` and `.xlsx`.

**Columns:** each row describes itself, so tables from different subjects can simply be stacked:
- `Subject`, `Record`, `Trial`, `Metric`, `Channel`;
- `Band` and/or `Phase`, where the table has them;
- `Value`;
- localization columns: `anode`, `cathode`, `mni_x`, `mni_y`, `mni_z`, and one `<region>_in` column per selected region (for example `STN_in`, `SNr_in`);
- `SourceEpoch`, which records where in the original recording each trial came from (in seconds). `Epoch` is the trial's event label and is the same for every trial of one paradigm, so use `SourceEpoch` to tell individual trials apart.

For example, `cycle-l/raw_power/mean-scalar.xlsx` has `6960` rows: `58` gait cycles × `6` channels × `5` bands × `4` phases. `strike_L` counts once because its two windows are merged. Each Excel file also has a second sheet, `Phases`, listing the phase definitions used.

**Collecting tables for group analysis:**
- **Scalar features:** take the same `*-scalar.xlsx` file (same trial and metric) from every subject's folder and stack the rows into one sheet. The subject, channel, and region columns are already there, so the result is ready for statistics.
- **Spectra, time courses, and full grids:** these exist only as `.pkl` files, because their `Value` cells hold whole series or grids. Read them in Python with `pandas.read_pickle`.
- **Units:** the saved values are not baseline-normalized. **Plot Advance** baseline normalization and transforms affect only the plots. To save a plotted figure together with its data, click the **Export** button next to **Plot**.

## 5. Configure Plot Advance & Baseline Normalization

Select any feature row in **Available Features**, filter by **Subset Selection** (`Band`, `Channel`, `Region`), and click **Plot Settings → Advance** to configure transforms, baseline normalization, colormaps (`viridis`, `cmcrameri.vik`, etc.), and log axes:

![Plot Advance dialog configured with log10 transform, mean normalization, and cmcrameri.vik](../assets/app-tutorial/30a-features-plot-advance-dialog.png)

Click **Baseline Configure...** to specify one or more baseline percentage intervals (e.g., `0–100%` for full-gait-cycle mean baseline normalization):

![Baseline Configure dialog set to 0-100%](../assets/app-tutorial/30b-features-baseline-range-dialog.png)

## 6. Feature Showcase Plots

> **Reminder:** All patterns below come from the **synthetically generated** demo dataset designed to illustrate LFP-TensorPipe's plotting and feature-extraction capabilities; they do **not** represent real physiological or clinical findings.

### Showcase 1: Left vs Right STN Anti-Phase Beta Modulation (`cycle-l`, `Percentage (%)`)

1. Select trial `cycle-l` and feature **`raw_power | raw | na`**.
2. In **Plot Advance**, set `Transform = log10`, `Normalize = mean`, `Baseline stat = mean`, `Baseline = 0–100%`, and `Colormap = cmcrameri.vik`.
3. Plot **Channel = `1_2`** (Left STN) and **Channel = `9_10`** (Right STN):
   - Left STN (`1_2`) exhibits strong dual-band low-beta (`~16 Hz`) and high-beta (`~25 Hz`) synchronization during `0–45%` (left stance / right swing) followed by pronounced desynchronization during `50–95%` (left swing / right stance).
   - Right STN (`9_10`) displays the exact mirror-image anti-phase pattern!

![Left STN raw power gait-cycle TFR showing 0-45% beta sync and 50-95% desync](../assets/app-tutorial/31a-plot-cycle-l-raw-power-stn-left.png)

![Right STN raw power gait-cycle TFR showing anti-phase mirror modulation](../assets/app-tutorial/31b-plot-cycle-l-raw-power-stn-right.png)

4. Select **`periodic | trace | mean`** with **Band = `beta_high`** and **Region = `STN`** to verify that SpecParam periodic decomposition isolates clean oscillatory gait modulation free of broadband aperiodic drift:

![STN periodic high-beta trace across the gait cycle](../assets/app-tutorial/31c-plot-cycle-l-periodic-band-trace.png)

### Showcase 2: Turning Beta Burst Occupancy Elevation (`turn`, `Absolute time (s)`)

Select trial `turn`, feature **`burst | scalar | occupancy`**, **Band = `beta_high`**, and **Region = `STN`** (`Transform = none`, `Normalize = none`). Across the four `0.5 s` physical-time windows (`pre`, `onset`, `offset`, `post`), STN high-beta burst occupancy rises sharply during `onset` turning (`~38%` median) compared to `pre` approach (`~16%` mean) and returns toward baseline by `post`:

![Turning beta burst occupancy boxplot across pre, onset, offset, and post](../assets/app-tutorial/31d-plot-turn-burst-occupancy.png)

### Showcase 3: Turning STN–STN Connectivity Elevation (`turn`, `0–2.0 s` Physical Time Axis)

1. Select trial `turn`, feature **`wpli | raw | na`**, and **Region = `STN-STN`** (`Colormap = viridis`). The `0–2.0 s` physical seconds x-axis reveals elevated beta-band `wPLI` (`~0.85`) entering `onset` (`0.5–1.0 s`) and spanning `offset` (`1.0–1.5 s`), with the vertical boundary at `1.0 s` marking the `pad_warper` splice between `anno_left` and `anno_right`:

![Turning wPLI time-frequency plot in STN-STN on 0-2.0 s axis](../assets/app-tutorial/31e-plot-turn-wpli-tfr.png)

2. Select **`trgc | raw | na`** and **Region = `STN-STN`** (`Colormap = cmcrameri.vik`) to inspect directed net Granger causality (`1_2 -> 2_3` and `9_10 -> 10_11`), peaking positively in the beta band during `onset` (`0.5–1.0 s`):

![Turning Net TRGC time-frequency plot in STN-STN on 0-2.0 s axis](../assets/app-tutorial/31f-plot-turn-trgc-tfr.png)

> Click **Plot Settings → Export** after any plot to save the figure (`.png`/`.pdf`/`.svg`) together with its exact plotted numeric DataFrame (`.pkl` and `.xlsx`).

---

[← 05. Align Epochs & Epoch Inspector](05-align-epochs.md) · [Next: 07. Exported Configs & CLI Reproduction →](07-reproduction-and-configs.md)
