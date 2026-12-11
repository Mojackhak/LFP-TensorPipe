---
---

# 04\. Build Tensor (All 11 Metrics)

[← 03. Preprocess Signal, Video Annotation & QC](03-preprocess-and-qc.md) · [Tutorial Index](../APP_TUTORIAL.md) · [Next: 05. Align Epochs & Epoch Inspector →](05-align-epochs.md)

Click **Stages → Build Tensor** to open the tensor-building workspace. **Build Tensor** transforms the preprocessed continuous LFP (`preproc/finish/raw.fif`) into time-resolved four-dimensional tensors (epoch × channel × frequency × time; see [Tensor axes](00-overview.md#1-workflow-roadmap)) across **11 metrics** grouped into four families:

- **Power**: `Raw power`, `Periodic/APeriodic (SpecParam)`
- **Undirected Connectivity**: `Coherence`, `Absolute imaginary coherence (|ImCoh|)`, `PLV`, `ciPLV`, `PLI`, `wPLI`
- **Directed Connectivity**: `TRGC`, `PSI`
- **Temporal Events**: `Burst`

## 1. Pre-Run Overview & Global Execution Controls

Check all 11 metrics in **Metrics Selection**. Notice the bottom summary bar automatically reports the exact computational scope and estimated disk footprint (`11 metrics · 6 undirected pairs · 6 directed pairs · 6 channels · Est. data ~306.6 MB`).

Under **Run Build Tensor**:

- Keep **Mask BAD/EDGE+Margin(f)** checked so every `BAD` and `EDGE` annotation is masked symmetrically using each frequency's exact analysis-kernel time support (channel-aware for single-channel annotations).
- Set **CPU (%)** to `75` to parallelize across available cores while leaving headroom for the OS.

![Build Tensor pre-run main window with all 11 metrics checked](../assets/app-tutorial/20-tensor-pre-run.png)

## 2. Channel & Pair Selection

Click each metric name (without toggling its run checkbox) to inspect or edit its parameters on the right **Metric Parameter Panel**.

### Power & Burst Channels (`6/6`)

Click **Channels → Select Channels** on `Raw power`, `Periodic/APeriodic`, or `Burst` and keep all 6 bipolar channels selected (`0_1`, `1_2`, `2_3`, `8_9`, `9_10`, `10_11`):

![Tensor Channels selection dialog](../assets/app-tutorial/21a-tensor-channels-dialog.png)

### Undirected Connectivity Pairs (6 Intra-Hemispheric Pairs)

For `Coherence`, `|ImCoh|`, `PLV`, `ciPLV`, `PLI`, and `wPLI`, click **Pairs → Select Pairs** and configure the 6 intra-hemispheric pairs (`0_1-1_2`, `0_1-2_3`, `1_2-2_3`, `8_9-9_10`, `10_11-8_9`, `10_11-9_10`):

![Undirected Tensor Pairs dialog](../assets/app-tutorial/21b-tensor-pairs-undirected-dialog.png)

### Directed Connectivity Pairs (6 Directed Intra-Hemispheric Pairs)

For `TRGC` and `PSI`, click **Pairs → Select Pairs** and configure the 6 directed intra-hemispheric pairs (`0_1 -> 1_2`, `0_1 -> 2_3`, `1_2 -> 2_3`, `8_9 -> 9_10`, `8_9 -> 10_11`, `9_10 -> 10_11`):

![Directed Tensor Pairs dialog](../assets/app-tutorial/21c-tensor-pairs-directed-dialog.png)

## 3. Metric Parameters & CleanLine Notch Inheritance

All spectral power and connectivity metrics use the shared Morlet grid (`Low freq = 4 Hz`, `High freq = 75 Hz`, `Step = 0.5 Hz`, `Time resolution = 0.3 s`, `Hop = 0.025 s`, `Method = morlet`, `Morlet min cycles = 3.0`, `Morlet max cycles = blank`).

### Raw Power Advance (and Why `Notches` Is Empty After CleanLine)

Click **Advanced → Advance** on `Raw power`:

![Raw Power Advance dialog](../assets/app-tutorial/21d-tensor-raw-power-advance.png)

> **Why is `Notches` blank even though Filter removed 50 Hz and 100 Hz?**
> When **Preprocess → Filter** uses a model-based notch remover (**CleanLine**, **Sinusoidal regression**, **MNE spectrum_fit**, or **removePLI**), narrow sinusoidal interference is subtracted without carving a zeroed FIR notch crater into the spectrum. **Build Tensor** therefore inherits `notches = []` automatically so physiological power near `48–52 Hz` is preserved intact. If you instead ran a conventional FIR notch filter in Preprocess, **Build Tensor** automatically inherits `[50.0, 100.0]` and interpolates across the notch bands.

### Periodic/APeriodic (SpecParam) Advance

On `Periodic/APeriodic (SpecParam)`, set **SpecParam freq range** to `1, 80` on the main panel and verify the **Advance** settings (`Freq smooth sigma = 1.5`, `Time smooth kernel size = 13`, `Aperiodic mode = fixed`, `Peak width limits = 2, 8`, `Max n peaks = 8.0`, `Min peak height = 0.15`, `Peak threshold = 2.0`, `Fit QC threshold = 0.6`, `Notch interpolation = Empirical residual`):

> **Why the fit range is wider than Low/High freq:** SpecParam fits the spectrum from `1` to `80 Hz`, but the Periodic tensor keeps only the shared `4–75 Hz` grid. The extra few hertz on each side matter because SpecParam ignores any peak whose center lies too close to either end of the fit range (closer than half the peak's width). A peak right at the edge is also only half visible, so its height and width cannot be estimated reliably. Fitting a slightly wider range lets peaks near `4 Hz` or `75 Hz` be fitted with their full shape. The fit range must include the Low/High freq range, and its upper end cannot exceed the Nyquist frequency (half the sampling rate).

> **Why smoothing is on with Morlet:** With `Method = morlet`, each time–frequency value comes from a single wavelet estimate with no averaging, so the spectrum at any one time point is noisy (multitaper averages several estimates and is less noisy). SpecParam fits one spectrum per time point, and this noise can create false peaks or make fits fail the **Fit QC threshold**. Keep both smoothing options on: **Freq** smooths each spectrum across neighbouring frequencies (`Freq smooth sigma = 1.5` bins, about `0.75 Hz` here), and **Time** takes the median over neighbouring time points (`Time smooth kernel size = 13`, about `0.3 s`; left blank, it is derived from Time resolution ÷ Hop). This makes the fits more reliable, at the cost of slightly blurring very narrow peaks and very fast changes. Smoothing applies only to the spectra SpecParam fits; the **Raw power** tensor is not smoothed.

![Periodic/APeriodic SpecParam Advance dialog](../assets/app-tutorial/21e-tensor-periodic-aperiodic-advance.png)

### TRGC Advance (Target vs Effective Model Lag)

On `TRGC`, click **Advance** and set **Target GC model lag (ms)** = `100.0`, **Group by samples** = unchecked, and **Round ms** = `50.0`. Notice the dialog computes the exact achievable lag on the active sampling grid live (`Effective GC model lag: 98.59 ms`):

![TRGC Advance dialog showing Target 100 ms and Effective 98.59 ms](../assets/app-tutorial/21f-tensor-trgc-advance.png)

### PSI & Burst Frequency Bands

On `PSI` (and identically on `Burst`), click **Bands Configure...** and define the five canonical frequency bands:

| Band | Start (Hz) | End (Hz) |
|---|---|---|
| `theta` | `4` | `8` |
| `alpha` | `8` | `13` |
| `beta_low` | `13` | `20` |
| `beta_high` | `20` | `35` |
| `gamma` | `35` | `75` |

![PSI Bands Configure dialog](../assets/app-tutorial/21g-tensor-psi-bands.png)

### Burst Advance (Hilbert IIR + Standing Baseline)

On `Burst`, set **Percentile** = `75` and **Min cycles** = `2` on the main panel, then click **Advance**:

- **Method**: `hilbert` (**Hilbert filter** = `IIR`, **Hilbert edge tolerance (%)** = `10.0`)
- **Baseline annotations**: `stand` (computes each channel × band amplitude threshold directly from the quiet standing epochs in this recording; alternatively, click **Load thresholds.json** to import external rest thresholds)
- **Isolate BAD/EDGE boundaries**: checked

![Burst Advance dialog configured with Hilbert IIR and stand baseline](../assets/app-tutorial/21h-tensor-burst-advance.png)

## 4. Run Build Tensor & Export Config

Click **Run Build Tensor → Build Tensor**. A progress bar at the bottom of the window tracks worker completion live (with a **Stop** button for safe cooperative cancellation).

On `sub-001 / gait` (6 channels, 122 s, 75% CPU), all 11 metrics finish cleanly in about **6 min**:

- All 11 metric indicators turn **green** (`11/11 saved`).
- The **Build Tensor** stage button turns **green**.
- **Align Epochs** unlocks immediately in the left **Stages** panel!

![Build Tensor completed with all 11 metrics green and Align Epochs unlocked](../assets/app-tutorial/22-tensor-post-run-green.png)

Click **Export Configs...** under **Run Build Tensor** to save your canonical Tensor configuration (`/Volumes/Data/demo/dataset/configs/tensor/lfptensorpipe_tensor_config.json`).

---

[← 03. Preprocess Signal, Video Annotation & QC](03-preprocess-and-qc.md) · [Next: 05. Align Epochs & Epoch Inspector →](05-align-epochs.md)
