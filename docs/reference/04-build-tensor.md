---
---

# 04\. Build Tensor Controls

[← 03. Preprocess Signal & QC](03-preprocess-signal.md) · [Control Reference Index](../APP_CONTROL_REFERENCE.md) · [Next: 05. Align Epochs & Epoch Inspector →](05-align-epochs.md)

Build Tensor turns the finished preprocessing result (`preproc/finish/raw.fif`) into one four-dimensional tensor per metric (epoch × channel × frequency × time). Values in parentheses in the tables below are the built-in defaults; **Set as Default** in any dialog replaces them with your own defaults on this computer.

## 1. Build Tensor Workspace & Run Controls

![Build Tensor panel (Raw power active)](../assets/app-control-reference/controlref-basic-build-tensor.png)

### Metrics Selection

Each metric row has three parts:

| Part | What it does |
|---|---|
| Indicator light | `gray` = not run yet; `yellow` = the saved result is out of date (parameters or inputs changed) or the last run failed; `green` = the saved result matches the current parameters |
| Checkbox | Includes the metric in the next **Build Tensor** run. Unchecked metrics keep their saved results |
| Metric name | Shows that metric's settings in the **Metric Parameter Panel**. Clicking a name does not change its checkbox |

The eleven metrics:

| Metric | What it measures | Channels or pairs | Frequency axis |
|---|---|---|---|
| **Raw power** | Signal power at each frequency and time | Channels | Hz |
| **Periodic/APeriodic (SpecParam)** | Splits each spectrum into oscillatory peaks (**Periodic**) and the 1/f background (**Aperiodic**) | Channels | Periodic: Hz; Aperiodic: fit parameters (`offset`, `exponent`, `error_mae`, `gof_rsquared`, plus `knee` in `knee` mode or `floor` in `fixed_floor` mode) |
| **Coherence** | How consistently two channels share amplitude and phase (0–1) | Undirected pairs | Hz |
| **Absolute imaginary coherence (\|ImCoh\|)** | The part of coherence with a time lag; ignores zero-lag coupling such as volume conduction | Undirected pairs | Hz |
| **PLV** | Phase-locking value: how constant the phase difference between two channels is (0–1) | Undirected pairs | Hz |
| **ciPLV** | Corrected imaginary PLV: phase locking with a time lag only | Undirected pairs | Hz |
| **PLI** | Phase lag index: whether one channel consistently leads or lags the other | Undirected pairs | Hz |
| **wPLI** | Weighted PLI: PLI weighted by the size of the lag, less sensitive to noise | Undirected pairs | Hz |
| **TRGC** | Time-reversed Granger causality: directed influence from the first to the second channel of a pair | Directed pairs | Hz |
| **PSI** | Phase slope index: direction of coupling within each named band | Directed pairs | Named bands |
| **Burst** | Periods when a band's amplitude stays above a threshold | Channels | Named bands |

### Run Build Tensor

| Control | Values (default) | What it does |
|---|---|---|
| **Import Configs...** | JSON file | Loads all metric settings from an exported `lfptensorpipe.tensor-config` file |
| **Export Configs...** | JSON file | Saves all metric settings to a file, for reuse on other records or with the `lfptp run` command line |
| **Mask BAD/EDGE+Margin(f)** | Checked / unchecked (checked) | Sets values that overlap a `BAD` or `EDGE` annotation to empty (NaN), and widens each masked span on both sides by the analysis window length at each frequency, so no value is computed from bad data. Unchecked, bad spans are analyzed like clean data |
| **GPU** | Checked / unchecked (unchecked, unless `LFPTENSORPIPE_USE_METAL=1` or `LFPTENSORPIPE_USE_CUDA=1` is set on launch) | Uses optional GPU acceleration alongside the native CPU backend. On **Apple Silicon**, Metal accelerates Raw power, supported connectivity work, and large SpecParam temporal medians (CPU fits spectra and runs Burst; requires the macOS accelerator). On **Windows** and **Linux x86-64**, CUDA accelerates supported power and connectivity calculations, large SpecParam temporal medians, and eligible batched peak fits (CPU handles background fitting, joint correction, sensitive peaks, and Burst; requires native CPU and CUDA accelerators, and on Linux the box stays disabled unless both `tensor_cpu.so` and `tensor_cuda.so` are built). **CPU (%)** still applies, **Stop** cancels both CPU and GPU work, and changing **GPU** never invalidates saved results. See the [Installation Guide](../INSTALL.md#43-optional-native-cpu-and-gpu-accelerators-build-tensor) |
| **CPU (%)** | `0`–`100` (`75`) | Share of the computer's processor cores the run may use. At least one core is always used. Changing it never makes a result out of date |
| **Build Tensor** | — | Runs every checked metric. While running, the button becomes **Stop**, which asks the run to stop |

When idle, the bottom status bar summarizes the current selection: `Est. total ~...` (when a matching timing reference is available), the number of selected metrics, selected channels/pairs, and `Est. data ...`. During a run, it shows `Build Tensor · Preparing / Running / Saving · Est. total ~...`, a progress bar with the percentage done, the number of metrics saved, and the elapsed time (`minutes:seconds`). Click **Details…** on the right end of the status bar to inspect the full workload breakdown.

### Task Details Dialog (**Details…**)

Click **Details…** at the bottom right of **Build Tensor** to open **Build Tensor — Task Details**, a read-only preview of planned work, output size, per-metric time share, and execution path:

![Build Tensor Task Details dialog](../assets/app-control-reference/controlref-advance-tensor-task-details-dialog.png)

| Section / Column | What it shows |
|---|---|
| **Header** | Active **Platform** (`macOS`, `Windows`, or `Linux`) and detected execution backend (`Standard CPU`, `ARM64 CPU`, `ARM64 CPU + Metal`, `AVX2 CPU`, or `AVX2 CPU + CUDA`), **CPU budget** (`%` and CPU slots), and **Record** (`duration · sampling rate · input channels`) |
| **Metric** / **Selection** / **Output grid** | Each checked metric, its selected channel or pair count, and its output shape (frequencies or bands × time points) |
| **Planned work** | Effective spectral, window, or envelope work count after masking and shared-estimator grouping; hover for window-group details |
| **Time share** | Estimated share (`%`) of total plan work. Parallel metric plans overlap, and shared spectral/coherence calculations are counted once |
| **Processor** | Planned execution path for that metric (`CPU`, `CPU + Metal`, or `CPU + CUDA`). Hover over a GPU-assisted row to see eligible GPU steps and note that background fitting, joint correction, and numerically sensitive windows run on CPU |
| **State** | Current metric status (`—` before a run, live `%`, `Saving`, `Saved`, `Not saved`, or a validation/run error) |
| **Footer** | **Estimated result data** (combined output tensor size), **Estimated total** runtime alongside the **Reference** machine and scaling basis (`Scaled` or `Extrapolated from CLI timings at 75% CPU · Includes startup and saving · Shared work counts once`), or `Workload only · No matching timing reference` when no reference table matches |

Toggling **GPU** updates the estimated total, time shares, and **Processor** column immediately without re-reading the recording.

## 2. Metric Parameter Panel

The panel shows only the fields the active metric uses:

| Field | Raw power, SpecParam, connectivity, TRGC | PSI | Burst |
|---|---|---|---|
| Low freq / High freq / Step | ✓ | Step only | — |
| Time resolution / Hop | ✓ | ✓ | — |
| SpecParam freq range | SpecParam only | — | — |
| Bands | — | ✓ | ✓ |
| Percentile | — | — | ✓ |
| Channels or Pairs | ✓ | Pairs | Channels |

| Control | Values (default) | What it does |
|---|---|---|
| **Low freq (Hz)** | Number (Filter's low cutoff, at least `0.5`) | Lowest frequency computed. Must not be below the Filter step's low cutoff |
| **High freq (Hz)** | Number (Filter's high cutoff, or the Nyquist frequency) | Highest frequency computed. Must not exceed the Filter step's high cutoff or half the sampling rate |
| **Step (Hz)** | Number > 0 (`0.5`) | Spacing between computed frequencies. A smaller step gives more frequencies and a longer run |
| **Time resolution (s)** | Number > 0 (`0.5`) | How much time each estimate covers. With **Morlet**, it is the wavelet's duration (full width at half maximum), the same at every frequency; with **Multitaper**, it is the shortest analysis window. Shorter values follow fast changes better but give noisier, less frequency-precise estimates |
| **Hop (s)** | Number > 0 (`0.025`) | Time between consecutive output points. It is rounded to whole samples (for example `0.025 s` becomes `0.026 s` at `500.1 Hz`). Smaller hops give more time points and larger files |
| **SpecParam freq range** | `low, high` in Hz (Low freq, High freq) | Frequency range the SpecParam model is fitted over. It must contain Low/High freq and stay below the Nyquist frequency. A slightly wider range helps fit peaks near the edges of the output range |
| **Bands → Bands Configure...** | Band list (see below) | Named frequency bands used by PSI and Burst |
| **Percentile** | `0`–`100` (`75`) | Burst threshold: a sample counts as part of a burst when its band amplitude is above this percentile of the baseline amplitude |
| **Channels → Select Channels (n/N)** | Channel list (all channels) | Channels the metric is computed for |
| **Pairs → Select Pairs (n/N)** | Pair list | Channel pairs the metric is computed for |
| **Advanced → Advance** | — | Opens the metric's Advance dialog (section 4) |
| **Status** | Read-only | Short status message for the active metric |

### Undirected Connectivity Panel (`Coherence`, `|ImCoh|`, `PLV`, `ciPLV`, `PLI`, `wPLI`)

![Undirected connectivity metric panel](../assets/app-control-reference/controlref-basic-tensor-undirected-panel.png)

### Periodic / Aperiodic (SpecParam) Panel

![Periodic/Aperiodic SpecParam panel](../assets/app-control-reference/controlref-advance-tensor-periodic-aperiodic-panel.png)

### PSI Panel (Named Bands + Directed Pairs)

![PSI metric panel](../assets/app-control-reference/controlref-advance-tensor-psi-panel.png)

### Burst Panel (Named Bands + Percentile)

![Burst metric panel](../assets/app-control-reference/controlref-advance-tensor-burst-panel.png)

## 3. Bands, Channel & Pair Selectors

### Bands Configure Dialog

| Control | Values (default) | What it does |
|---|---|---|
| Band table | Name, Start, End (`delta 1–4`, `theta 4–8`, `alpha 8–13`, `beta_low 13–20`, `beta_high 20–35`, `gamma 35–100 Hz`) | Current bands, sorted by start frequency. Use the row's action button to remove a band |
| **Band** / **Start** / **End** + **Apply** | Name and frequencies in Hz | Adds a new band. Names must be unique, and `0 < Start < End` |
| **Clear Draft** | — | Empties the Band/Start/End fields |
| **Clear All** | — | Removes every band. At least one band is needed to save |
| **Set as Default** | — | Saves the current bands as your default for this metric |
| **Restore Defaults** | — | Replaces the list with your saved defaults |
| **Save** / **Cancel** | — | Uses the bands for the active metric / closes without changes |

### Tensor Channels Dialog (Power & Burst Metrics)

![Tensor Channels dialog](../assets/app-control-reference/controlref-advance-tensor-channels-dialog.png)

| Control | What it does |
|---|---|
| Channel list | Check the channels to compute. At least one is required |
| **Select All** / **Clear** | Checks or unchecks every channel |
| **Set as Default** / **Restore Defaults** | Saves the current selection as your default / restores the saved default |
| **Save** / **Cancel** | Uses the selection for the active metric / closes without changes |

### Tensor Pairs Dialog — Undirected (`A-B`)

![Undirected Tensor Pairs dialog](../assets/app-control-reference/controlref-advance-tensor-pairs-undirected-dialog.png)

### Tensor Pairs Dialog — Directed (`A -> B`)

![Directed Tensor Pairs dialog](../assets/app-control-reference/controlref-advance-tensor-pairs-directed-dialog.png)

Undirected pairs have no order (`0_1-1_2` is the same as `1_2-0_1`). Directed pairs do: `0_1 -> 1_2` means from `0_1` to `1_2`.

| Control | What it does |
|---|---|
| **Search** | Filters both the channel list and the pair table |
| Channel list | Click a channel to fill **Source**, then click a second one to fill **Target** |
| **Source** / **Target** | The two channels of the draft pair; the preview shows the pair as it will be stored |
| **Apply** | Adds the draft pair |
| **All** | Adds every valid pair of the listed channels |
| Pair table | Current pairs; use the row's action button to remove one |
| **Clear Draft** / **Clear All** | Empties the draft / removes every pair |
| **Set as Default** / **Restore Defaults** | Saves the current pairs as your default / restores the saved default |
| **Save** / **Cancel** | Uses the pairs for the active metric / closes without changes |

## 4. Metric Advance Dialogs

Every Advance dialog ends with the same buttons:

| Button | What it does |
|---|---|
| **Save** | Uses these settings for the active metric in this session |
| **Set as Default** | Saves these settings as your default for this metric |
| **Restore Defaults** | Fills the dialog with your saved defaults |
| **Cancel** | Closes without changes |

### Shared Spectral Estimator Controls

Raw power, SpecParam, the six undirected connectivity metrics, TRGC, and PSI share these controls. Fields that do not apply to the selected **Method** are disabled.

| Control | Values (default) | What it does |
|---|---|---|
| **Method** | `morlet`, `multitaper` (`morlet`) | **Morlet** uses one wavelet per frequency: sharp in time, but each value is a single noisy estimate. **Multitaper** averages several tapered windows: smoother and less noisy, but less sharp in time |
| **Morlet min cycles** | Number > 0 (`3.0`) | Smallest number of oscillation cycles per wavelet. At low frequencies, **Time resolution** would give very few cycles; this floor keeps the frequency estimate usable there |
| **Morlet max cycles** | Number ≥ min cycles, or blank (blank = no limit) | Largest number of cycles per wavelet; caps the wavelet length at high frequencies |
| **MT time-bandwidth product** | Number > 0 (`4.0`) | Trade-off between frequency smoothing and noise. Larger values average more tapers (less noise) but smear across a wider frequency band. The bandwidth in Hz is this value divided by the window length |
| **MT min cycles** | Number > 0 (`3.0`) | Smallest number of cycles in a Multitaper window. Low frequencies get a longer window than **Time resolution** when needed |
| **MT max cycles** | Number ≥ MT min cycles, or blank (blank = no limit) | Largest number of cycles per window; high frequencies get a shorter window when capped. Set it equal to **MT min cycles** for the same number of cycles at every frequency |

### Notch Controls

Every Advance dialog has these controls. They tell the metric which frequencies to leave out because line noise was removed there.

| Control | Values (default) | What it does |
|---|---|---|
| **Notches** | Comma-separated Hz, or blank (copied from the Filter step's FIR notches; blank when Filter used a model such as CleanLine) | Centre frequencies to exclude, for example `50, 100`. Blank turns exclusion off |
| **Notch radius (Hz)** | One value for all notches, or one per notch (`2`) | Half-width excluded around each centre: `50` with radius `2` excludes `48–52 Hz`. Required while **Notches** is set |
| **Notch interpolation** | Depends on the metric (see below) | How the excluded frequencies are filled in |

| Metric | Notch interpolation choices (default first) |
|---|---|
| Raw power, undirected connectivity | `Linear`, `PCHIP` |
| Periodic/APeriodic | `Empirical residual`, `Linear`, `PCHIP`, `AR conditional` |
| TRGC | `Linear`, `PCHIP`, `Coherency unwrap` |
| PSI | `None` |
| Burst | `None` with Hilbert; `None`, `Linear`, `PCHIP` with Morlet or Multitaper |

- `Linear`: a straight line between the values on either side.
- `PCHIP`: a smooth curve through the neighbouring values that does not overshoot.
- `Empirical residual`: the line between the edges plus the fine shape of a clean neighbouring stretch of equal width.
- `AR conditional`: values drawn from a model fitted to the clean frequencies on both sides.
- `Coherency unwrap`: rebuilds the cross-spectrum from coherency magnitude and phase on both sides.
- `None`: no reconstruction.

### Raw Power Advance

![Raw power Advance dialog](../assets/app-control-reference/controlref-advance-tensor-raw-power-dialog.png)

Shared spectral estimator controls and notch controls only.

### Periodic / Aperiodic (SpecParam) Advance

![Periodic/Aperiodic Advance dialog](../assets/app-control-reference/controlref-advance-tensor-periodic-aperiodic-dialog.png)

Shared spectral estimator controls, notch controls, and:

| Control | Values (default) | What it does |
|---|---|---|
| **Freq** | Checked / unchecked (checked) | Smooths each spectrum across neighbouring frequencies before fitting. Recommended with Morlet, whose single estimates are noisy |
| **Freq smooth sigma** | Number > 0, in frequency steps (`1.5`) | Width of the frequency smoothing (Gaussian). `1.5` steps is `0.75 Hz` at a `0.5 Hz` step |
| **Time** | Checked / unchecked (checked) | Takes the median over neighbouring time points before fitting |
| **Time smooth kernel size** | Odd whole number, or blank (blank = Time resolution ÷ Hop, rounded up to an odd number) | Number of time points in the median. Larger values give steadier fits but blur fast changes |
| **Aperiodic mode** | `fixed`, `knee`, `fixed_floor` (`fixed`) | Shape of the 1/f background. `fixed`: a straight line on log–log axes. `knee`: allows a bend at low frequencies. `fixed_floor`: a straight line plus a constant noise floor |
| **Peak width limits** | `low, high` in Hz (`2, 12`) | Narrowest and widest peak the model may fit |
| **Max n peaks** | Whole number or `inf` (`inf`) | Most peaks fitted per spectrum |
| **Min peak height** | Number ≥ 0, in log10 power (`0.0`) | Peaks lower than this above the background are ignored |
| **Peak threshold** | Number > 0 (`2.0`) | A peak must rise this many standard deviations above the flattened spectrum's noise |
| **Fit QC R²** | `0`–`1` (`0.6`) | Minimum squared correlation (R²) required to keep a fit. Fits below this value are masked as empty (NaN) in both the Periodic and Aperiodic tensors |
| **Advance…** (beside **Fit QC R²**) | — | Opens **Spectral Fit QC** to review or customize model-specific post-fit checks for the active **Aperiodic mode**. Hover over the button to preview the active checks |

#### Spectral Fit QC Dialog

Click **Advance…** beside **Fit QC R²** to configure post-fit quality checks for the selected **Aperiodic mode** (`fixed`, `knee`, or `fixed_floor`). The top of the dialog shows the active **Aperiodic mode** and **Fitting range** so you can set limits in context. Uncheck any rule to turn it off; all enabled bounds are inclusive (values equal to a minimum or maximum are kept).

##### `fixed` Mode

![Spectral Fit QC dialog in fixed mode](../assets/app-control-reference/controlref-advance-tensor-spectral-fit-qc-fixed.png)

##### `knee` Mode

![Spectral Fit QC dialog in knee mode](../assets/app-control-reference/controlref-advance-tensor-spectral-fit-qc-knee.png)

##### `fixed_floor` Mode

![Spectral Fit QC dialog in fixed_floor mode](../assets/app-control-reference/controlref-advance-tensor-spectral-fit-qc-fixed-floor.png)

| Control | Values (default) | What it does |
|---|---|---|
| **Minimum R²** | `0`–`1` (`0.6`) | Minimum squared correlation between observed and fitted log power; stays in sync with **Fit QC R²** in the parent Advance dialog |
| **Exponent range** | Checked / unchecked (checked); `Min`, `Max` (`0.1`–`5.0` for `fixed`; `0.1`–`8.0` for `knee` and `fixed_floor`) | Keeps only fits whose aperiodic exponent lies within the inclusive range |
| **Offset range** | Checked / unchecked (unchecked); `Min`, `Max` | Keeps only fits whose aperiodic offset lies within the inclusive range. Unchecked by default because the offset depends on your signal's power units |
| **Knee frequency (Hz)** (`knee` mode only) | Checked / unchecked (unchecked); `Fit range` or `Custom` (`Min`, `Max` > 0) | Checks the knee frequency `k^(1/exponent)` in Hz (requiring both positive knee `k` and positive exponent) against either the active fitting range or custom bounds. When unchecked, a zero knee is allowed |
| **Minimum contribution (%)** (`fixed_floor` mode only) | Checked / unchecked (checked); `0`–`100` (`1.0`) | Minimum percentage of the aperiodic background explained by the power-law component at the **Reference frequency** (the lowest frequency of the fitting range). A zero noise floor counts as `100%` |
| **Restore Defaults** | — | Reloads your saved defaults (or the built-in defaults) for **Minimum R²** and the active aperiodic mode |
| **OK** / **Cancel** | — | **OK** validates your edits and stages them in the parent Advance dialog; **Cancel** closes this dialog without changing the staged settings |

After clicking **OK** in **Spectral Fit QC**, use **Save** in the parent Advance dialog to apply the settings for this session, **Set as Default** to store them as your default on this computer, or **Restore Defaults** to reload your saved defaults.

How these checks are applied during **Build Tensor**:

- **Built-in defaults are starting points**, not rigid physiological limits—inspect representative spectra from your recordings before tightening or loosening them.
- **R²-only mode**: when all optional rules for the active model are unchecked (or omitted in an imported configuration), only **Fit QC R²** is enforced.
- **Parameter validity**: whenever at least one optional rule is enabled, kept fits must also have finite model parameters and lie within a valid model domain (non-negative knee for `knee`; non-negative floor and positive exponent for `fixed_floor`).
- **Joint masking without dropping epochs**: any channel and time point that fails an active check is set to empty (`NaN`) in both the **Periodic** and **Aperiodic** tensors; whole epochs are never removed.
- **Diagnostics and coverage**: when optional rules are active, the Aperiodic metadata saves the pre-mask fit parameters, validity and QC masks, per-reason failure masks, and summary counts. A spectrum that fails multiple checks is counted once in the total rejected count, and spans already excluded by `BAD` or `EDGE` annotations are tracked separately.
- **Updating downstream results**: after changing active Fit QC rules, rerun `Periodic/APeriodic (SpecParam)` in **Build Tensor** and refresh any dependent **Align Epochs** and **Extract Features** results.

The fit-range, smoothing, and Spectral Fit QC notes in [Tutorial 04](../tutorial/04-build-tensor.md#periodicaperiodic-specparam-advance) walk through how to choose these settings in practice.

### Undirected Connectivity Advance (`PLV`, `Coherence`, `|ImCoh|`, `ciPLV`, `PLI`, `wPLI`)

![PLV / undirected connectivity Advance dialog](../assets/app-control-reference/controlref-advance-tensor-plv-dialog.png)

Shared spectral estimator controls and notch controls only.

### TRGC Advance

![TRGC Advance dialog](../assets/app-control-reference/controlref-advance-tensor-trgc-dialog.png)

Shared spectral estimator controls, notch controls, and:

| Control | Values (default) | What it does |
|---|---|---|
| **Target GC model lag (ms)** | Number > 0 (`100`) | How far back in time the Granger model looks. The actual lag is rounded to the nearest order the frequency grid supports |
| **Effective GC model lag** | Read-only | The lag that will actually be used, updated as you type |
| **Group by samples** | Checked / unchecked (unchecked) | Groups frequencies that share exactly the same window length in samples. Leave it off for most runs |
| **Round ms** | Number > 0 (`50`) | When **Group by samples** is off, window lengths are rounded to this many milliseconds and frequencies with the same rounded length are computed together. Smaller values keep finer timing differences but create more groups and a longer run. Disabled while **Group by samples** is on |

If a setting cannot be used, a message below the form explains why.

### PSI Advance

![PSI Advance dialog](../assets/app-control-reference/controlref-advance-tensor-psi-dialog.png)

Shared spectral estimator controls and notch controls only (**Notch interpolation** is always `None`).

### Burst Advance

![Burst Advance dialog](../assets/app-control-reference/controlref-advance-tensor-burst-dialog.png)

Burst keeps the recording's own sample rate. In the output, burst samples hold the amplitude divided by the threshold, non-burst samples are `0`, and masked samples are empty (NaN). Fields that do not apply to the selected **Method** are disabled.

| Control | Values (default) | What it does |
|---|---|---|
| **Method** | `hilbert`, `morlet`, `multitaper` (`hilbert`) | How the band amplitude is estimated. **Hilbert** band-pass filters each band and takes its envelope |
| **Hilbert filter** | `IIR`, `FIR` (`IIR`) | Band-pass filter for Hilbert: `IIR` is a 4th-order zero-phase Butterworth filter; `FIR` is an automatically designed Hamming-window filter |
| **Step (Hz)** | Number > 0 (`1.0`) | Frequency spacing for Morlet or Multitaper |
| **Morlet cycles** | Number > 0 (`7.0`) | Cycles per wavelet, the same at every frequency |
| **MT cycles** | Number > 0 (`7.0`) | Cycles per Multitaper window, the same at every frequency |
| **MT time-bandwidth product** | Number > 0 (`4.0`) | As in the shared controls |
| **Hilbert edge tolerance (%)** | Between `0` and `100` (`10`) | Sets how much of each clean stretch's edges is masked in each band. Near an edge, the filtered envelope is distorted; the app masks the shortest margin outside which the error stays below this percentage. Smaller values mask more samples |
| **Thresholds** (**Load thresholds.json** / **Clear thresholds**) | File or none (none) | Uses thresholds saved from another run, for example from a separate resting recording. While a file is loaded, **Percentile** and **Baseline annotations** are not used. The file must match the current channels and bands, which is checked when Burst runs |
| **Baseline annotations** | Annotation label, or blank (blank) | Computes the threshold only from the samples covered by this annotation (for example `stand`) and applies it to the whole recording. Blank uses the whole recording |
| **Burst min cycles** | Number > 0 (`2.0`) | Shortest burst kept, in cycles of the band's centre frequency |
| **Burst max cycles** | Number, or blank (blank = no limit) | Longest burst kept; longer bursts are dropped entirely |
| **Isolate BAD/EDGE boundaries** | Checked / unchecked (checked) | Processes each clean stretch between BAD/EDGE spans on its own, so filtering never crosses bad data. Available only while **Mask BAD/EDGE+Margin(f)** is checked |

---

[← 03. Preprocess Signal & QC](03-preprocess-signal.md) · [Next: 05. Align Epochs & Epoch Inspector →](05-align-epochs.md)
