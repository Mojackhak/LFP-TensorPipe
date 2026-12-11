---
---

# 06\. Extract Features & Plotting Controls

[← 05. Align Epochs & Epoch Inspector](05-align-epochs.md) · [Control Reference Index](../APP_CONTROL_REFERENCE.md)

Extract Features summarizes the aligned epochs of a trial into tables you can analyze or plot. It averages the values inside named frequency **bands** and named time **phases** that you define (for example the beta band during the swing phase). Values in parentheses in the tables below are the built-in defaults.

## 1. Extract Features Panel

![Extract Features panel](../assets/app-control-reference/controlref-basic-extract-features.png)

### Trials

| Control | Values (default) | What it does |
|---|---|---|
| **Trials** list | The record's trials | Selects the trial. The same trial is selected in **Align Epochs**. Trials whose Align Epochs is not finished (not green) are greyed out |
| **+** / **-** | — | Always unavailable here. Create and delete trials in **Align Epochs** |

### Features

| Control | Values (default) | What it does |
|---|---|---|
| Indicator light | `gray` / `yellow` / `green` | `gray` = not run; `yellow` = the result is out of date (bands, phases or the aligned epochs changed) or the last run failed; `green` = the result matches the current settings |
| **Metric** | The trial's aligned metrics | The metric whose bands and phases you are editing. **Extract Features** always runs every metric |
| **Bands** → **Bands Configure... (N)** | — | Opens the bands dialog for this metric (section 2). `N` is the number of bands. The button turns red if the metric has no band or a band lies outside the metric's frequency range |
| **Bands** → **Bands Auto (N)** | — | Shown, and not clickable, for metrics whose bands are already fixed: **Aperiodic** (its fit parameters), **PSI** and **Burst** (the named bands set in Build Tensor) |
| **Phases** → **Phases Configure... (N)** | — | Opens the phases dialog for this metric (section 3). `N` is the number of phases. Every metric needs at least one phase; the button turns red if it has none |
| **Apply to All Metrics** | — | Copies this metric's phases to every metric of the trial. Its bands are copied to every other metric that has editable bands |
| **Extract Features** | — | Builds the feature tables for every metric of the trial. Requires a green Align Epochs |
| **Import Configs...** / **Export Configs...** | JSON file | Loads / saves the bands and phases of every metric, to reuse them on another trial or record |

**What Extract Features saves.** For each metric, in `derivatives/lfptensorpipe/<subject>/<record>/features/<trial>/<metric>/`:

| Table | Feature | One value per | Use it for |
|---|---|---|---|
| `na-raw` | `raw` | Epoch × channel: the full aligned frequency × time map, not averaged | Time-frequency plots |
| `mean-trace` | `trace` | Epoch × channel × band: a time course, averaged over the band's frequencies | How a band changes over the epoch |
| `mean-spectral` | `spectral` | Epoch × channel × phase: a spectrum, averaged over the phase's time | Comparing spectra between phases |
| `mean-scalar` | `scalar` | Epoch × channel × band × phase: one number | Statistics; also saved as an Excel file (`.xlsx`) |

Each table also has the channel's region columns if Localize was merged at **Finish** in Align Epochs. Not every metric has every table:

| Metric | Tables |
|---|---|
| **Aperiodic** | `trace`, `scalar` |
| **PSI** | `raw`, `trace`, `scalar` |
| **Burst** | `raw`, and four scalar tables: `mean-scalar` (average burst amplitude, as a multiple of the threshold), `rate-scalar` (bursts per second), `duration-scalar` (average burst length in seconds), `occupancy-scalar` (percent of time in bursts) |
| All other metrics | `raw`, `trace`, `spectral`, `scalar` |

### Available Features

| Control | Values (default) | What it does |
|---|---|---|
| **Search** | Text | Shows only the rows that contain this text |
| **Refresh Features** | — | Reads the feature folder again, for example after files were changed outside the app |
| Table (**Metric**, **Feature**, **Property**) | One row per saved table | Click a row to choose the table to plot. **Feature** is `raw`, `trace`, `spectral` or `scalar`; **Property** is how the values were summarized (`na` = not summarized, `mean`, or a Burst measure: `rate`, `duration`, `occupancy`) |

### Subset Selection

Limits the rows of the selected table before plotting. Each list only offers values that still exist under the other two choices.

| Control | Values (default) | What it does |
|---|---|---|
| **Band** | `All` or a band name (`All`) | Keeps one band. Choose one band for a `trace` plot; with `All`, the bands are averaged into one line |
| **Channel** | `All` or a channel or pair (`All`) | Keeps one channel or channel pair |
| **Region** | `All` or a region (`All`) | Keeps the channels in this region (needs Localize region columns) |

### Plot Settings

| Control | Values (default) | What it does |
|---|---|---|
| **X label** / **Y label** / **Colorbar label** | Text (blank) | Replaces the axis or colorbar title. Blank uses the default title, for example `Percent / Time` or `Frequency (Hz)` |
| **Advance** | — | Opens **Plot Advance** (section 4) for the selected table |
| **Plot** | — | Plots the selected table, after the subset and **Plot Advance** settings. What you see depends on the **Feature**: `raw` is a heatmap (time × frequency) of the mean over the selected rows; `trace` and `spectral` are lines showing the mean with a shaded standard error (one line per phase for `spectral`); `scalar` is a box plot per phase with one dot per row |
| **Export** | `.png`, `.pdf` or `.svg` | Saves the last plot, plus the exact plotted data as `.pkl` and `.xlsx` files with the same name. Run **Plot** first |

## 2. Feature Bands Configure Dialog

Sets the named frequency bands (in Hz) used for the `trace` and `scalar` tables of this metric.

![Feature Bands Configure dialog](../assets/app-control-reference/controlref-advance-features-bands-dialog.png)

| Control | Values (default) | What it does |
|---|---|---|
| Bands table (**#**, **Band**, **Start (Hz)**, **End (Hz)**, **Action**) | Raw power and Periodic: `theta` 4–8, `alpha` 8–13, `beta_low` 13–20, `beta_high` 20–35, `gamma` 35–75. Other metrics: none | The bands, sorted by start. Click **Del** to remove one |
| **Band** + **Start (Hz)** + **End (Hz)** + **Add** | Name, numbers | Adds a band. Names must be unique; **End** must be greater than **Start**, and **Start** ≥ 0. The band must lie inside the metric's frequency range |
| **Clear All** | — | Removes every band |
| **Set as Default** | — | Saves the bands as your default for this metric, on this computer |
| **Restore Default** | — | Replaces the bands with your default (else the built-in one) |
| **Cancel** / **Save** | — | Closes without changes / keeps the bands for this metric. Click **Extract Features** afterwards |

## 3. Feature Phases Configure Dialog

Sets the named time intervals of the epoch used for the `spectral` and `scalar` tables of this metric. Several rows may share one name: they are then treated as one phase. This is useful for a phase that wraps around the epoch ends, such as `strike_L` at `0–5%` and `95–100%`. Phases may overlap.

| Control | Values (default) | What it does |
|---|---|---|
| **Time unit** | `Percentage (%)`, `Absolute time (s)` (`Percentage (%)`) | The unit of the phase bounds. `Absolute time (s)` is only available when the trial's time axis is in seconds (**Clip Around Event**, **Stitch Trials**, and **Line Up Key Events** in Cue-response mode). Switching converts the existing rows |
| Phases table (**#**, **Phase**, **Start**, **End**, **Action**) | None | The phases, sorted by start. Click **Del** to remove one |
| **Phase** + **Start** + **End** + **Add** | Name, numbers | Adds a phase. Bounds must lie within `0–100` (%) or `0` to the epoch length (s), with **End** greater than **Start** |
| **Clear All** | — | Removes every phase |
| **Set as Default** | — | Saves the phases as your default for this metric and this time unit, on this computer |
| **Restore Default** | — | Replaces the phases with your default for this time unit. Unavailable when none is saved |
| **Cancel** / **Save** | — | Closes without changes / keeps the phases for this metric. Click **Extract Features** afterwards |

### Percentage Mode

![Feature Phases dialog in Percentage mode](../assets/app-control-reference/controlref-advance-features-phases-dialog.png)

### Absolute Time Mode

![Feature Phases dialog in Absolute time (s) mode](../assets/app-control-reference/controlref-advance-features-phases-seconds-dialog.png)

## 4. Plot Advance & Baseline Configure Dialogs

### Plot Advance Dialog

These settings change only the plot, never the saved feature tables. The transform is applied first, then the normalization.

![Plot Advance dialog](../assets/app-control-reference/controlref-advance-features-plot-dialog.png)

| Control | Values (default) | What it does |
|---|---|---|
| **Transform** | `none`, `dB`, `ln`, `log10`, `fisherz`, `fisherz_sqrt`, `logit`, `asinh` (`none`) | Changes each value before plotting. `dB` = 10 × log10(x); `ln` and `log10` are logarithms; `fisherz` = artanh(x), for values between −1 and 1 (such as coherence); `fisherz_sqrt` = artanh(√x), for values from 0 to 1; `logit` = ln(x / (1 − x)), for values between 0 and 1; `asinh` works for any value |
| **Normalize** | `none`, `mean`, `ratio`, `percent`, `zscore` (`mean`) | Compares each curve with its baseline value `b`: `mean` = x − b; `ratio` = x / b; `percent` = (x − b) / b; `zscore` = (x − b) / (standard deviation of the baseline values). Not available for `scalar` tables |
| **Baseline stat** | `mean`, `median`, `max`, `min` (`mean`) | How the baseline values are summarized into `b`. Available when **Normalize** is not `none` |
| **Baseline** → **Baseline Configure... (N)** | Ranges (`0–100`%) | Opens **Baseline Configure** (below). `N` is the number of ranges. Available when **Normalize** is not `none` |
| **Colormap** | `viridis`, `cmcrameri.vik` (`viridis`) | Colors of heatmaps (`raw` plots). `cmcrameri.vik` is blue–white–red with white at zero, for values that can be negative (such as normalized values) |
| **Axis log** → **x_log** / **y_log** | Checked / unchecked (unchecked) | Uses a logarithmic axis. Available only for axes with numbers, not names |
| **Save** | — | Uses these settings for the next plots |
| **Set as Default** | — | Saves these settings as your default on this computer |
| **Restore Defaults** | — | Loads your default settings |
| **Cancel** | — | Closes without changes |

### Baseline Configure Dialog

![Baseline Configure dialog](../assets/app-control-reference/controlref-advance-features-baseline-dialog.png)

Sets the part of the plot's x-axis used as baseline, in percent of its length. For `raw` and `trace` plots this is a part of the epoch time; for `spectral` plots it is a part of the frequency axis. With the default `0–100`, the baseline is the whole curve.

| Control | Values (default) | What it does |
|---|---|---|
| Ranges table (**#**, **Start (%)**, **End (%)**, **Action**) | `0–100` | The baseline ranges. Click **Del** to remove one |
| **Start** + **End** + **Add** | `0`–`100` | Adds a range. **End** must be greater than **Start**, and ranges must not overlap |
| **Clear All** | — | Removes every range |
| **Cancel** / **Save** | — | Closes without changes / keeps the ranges |

---

[← 05. Align Epochs & Epoch Inspector](05-align-epochs.md) · [Back to Control Reference Index](../APP_CONTROL_REFERENCE.md)
