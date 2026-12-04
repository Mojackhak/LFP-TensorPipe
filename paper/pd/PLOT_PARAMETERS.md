# Publication plot parameters

Use `visualpaper.py` for fixed-size plotting boxes and axes. The Filter waveform and spectral line panels use 30 × 25 mm plotting boxes with axis labels and ticks outside the box. Use a descriptive filename and export a transparent vector PDF. [Plotting backbone](viz/visualpaper.py)

## Boxplot geometry

For each boxplot panel, count the variables or comparison categories displayed along the x-axis. For `n` variables, set the plotting box width to `6 * n` mm and the height to 25 mm with `boxsize=(6 * n, 25)`. One variable uses 6 × 25 mm, two variables use **12 × 25 mm**, and three variables use 18 × 25 mm.

## Ordered NPG palette for data variables

Use the following ordered palette for all PD line plots, boxplots and barplots. Assign colors to the plotted variables or groups in their declared display order. For `n` variables, take the first `n` colors, starting with `#E64B35`. Two variables use `#E64B35` and `#4DBBD5`, respectively. Use the same mapping for the corresponding curves, boxes, bars and legend swatches in related panels.

```r
npg_colors <- c(
  "#E64B35", "#4DBBD5", "#00A087", "#3C5488",
  "#F39B7F", "#8491B4", "#91D1C2", "#DC0000",
  "#7E6148", "#B09C85"
)
```

The F1 specifications below record the existing exports. Use the ordered NPG palette when drawing or refreshing line, box and bar plots.

## Alignment panel label spacing

Use a horizontal gap of **1.50 mm** from the right edge of the y-axis title's text box to the leftmost edge of the visible y-axis tick-label text boxes. Measure the gap in the exported PDF and accept **1.40–1.60 mm**. Place the title after laying out the tick labels so the gap accounts for their actual widths. For panels with one shared y-axis title, use the tick labels on the left panel.

## Alignment legends

Place a single shared 6 pt legend inside an open area of one plotting box. Check its rendered frame against the data curves and sample markers, and use shared y-axis limits for paired panels. Label the epoch durations in Line Up Key Events and Stack Trials with `s epoch`. Cue-response reaction times use `s RT`.

## lfp_viz spectral line preset

The exported F1 PSD panels use the M1-tDCS spectral line preset recorded below.

| Setting | Spectral preset |
| --- | --- |
| Typeface | Arial Unicode MS |
| Type size | Axis labels 7 pt, tick labels 6 pt, facet labels 7 pt, legend 6 pt |
| Stroke widths | Data curves 1.00 pt, axes and ticks 0.60 pt, frequency boundaries 0.60 pt |
| Palette | `#F2000E`, `#0E6AAF`, `#0CA228`, `#E87000`, `#884392` |
| Geometry | 30 × 25 mm per panel, 3 mm gaps when faceted, x/y label offsets of 5/7 mm |
| Axes | Logarithmic frequency axis with a default range of 2–90 Hz, linear dB axis, left and bottom spines, `grid=False` |
| Facet strips | 4.5 mm top and right strips with 2 mm padding, top `#D7E3E0`, right `#E3DCCF`, bold black text |
| Frequency guides | Grey band shading and dotted `#404040` boundaries at 4, 8, 13, 20, 35 and 60 Hz, opacity 0.60 |
| Group summaries | SEM ribbon with opacity 0.30 |
| Legend | Outside right, framed in white with a `#CCCCCC` edge and frame opacity 0.90 |
| Export | PDF, transparent background, 600 dpi for rasterized elements |

The PD spectral defaults use Arial, 1.00 pt data and axis lines, 5/9 mm x/y label offsets and 7 pt legends. The settings below define the two standalone PSD panels. The Sync heatmaps apply the same publication typography to their faceted grids. [PD line defaults](viz/defaults.py#L329) · [Sync configuration](configs/viz/sync_validation.yaml#L36)

## F1 PSD calculation

Use the clean component of archived case `f1_08 / ch06`. The archived mixed-input comparison selected this channel for its nearest-to-median LFP-TensorPipe–FieldTrip FIR waveform nRMSE. Rescale the clean component to **8 µV RMS in 1–100 Hz** before filtering. Reconstruct the 1–100 Hz component from the inclusive real FFT bins and multiply the complete clean waveform by the ratio of 8 µV to that component's RMS. Feed the identical calibrated samples to the LFP-TensorPipe 1–200 Hz FIR and the matched FieldTrip FIR. Analyze the same 28,316-sample interior of each 500 Hz output. Removing 842 samples from each end leaves 56.632 s per method. [Archived F1 case selection](/Volumes/VAL/pd/summary/benchmarks/filter_validation/diagnostics/f1_agreement/figure_plan.md)

Use `paper.pd.validation.filter_f2.spectrum` on the LFP-TensorPipe and matched FieldTrip FIR outputs. It computes a one-sided DPSS multitaper PSD over the entire shared interior. The equivalent public API in MNE 1.11.0 is `mne.time_frequency.psd_array_multitaper` with the settings below. [Benchmark PSD helper](validation/filter_f2.py#L36)

| Argument | Value |
| --- | --- |
| `sfreq` | `500.0` |
| `bandwidth` | `1.0` Hz full bandwidth |
| `adaptive` | `False` |
| `low_bias` | `True` |
| `normalization` | `"full"` |
| `remove_dc` | `True` |

The PSD arrays are in V²/Hz. Compute the ratio from the two linear PSD arrays on their shared native frequency grid.

## F1 panel settings

Use `visualpaper.plot_double_interaction_series` with one panel level and `n_grid=None` to draw the native frequency bins. Use `boxsize=(30, 25)`, `title=None`, `font_family="Arial Unicode MS"`, `axis_label_fontsize=7` and `tick_label_fontsize=6`. Set the visible spines and major ticks to 0.60 pt, x/y label offsets to 5/7 mm, and data lines to 1.00 pt. Both panels use a logarithmic x-axis from 1 to 200 Hz with ticks at 1, 5, 20, 50 and 200 Hz. The x-axis label is `Frequency (Hz)`.

Use `grid=False`, `show_top_right_axes=False` and `show_ribbon=False`. Set the top strip size to zero and leave vertical guides and band shading unset. Place the 6 pt single-column legend inside the lower-left corner of the absolute PSD panel. Use compact spacing and the `lfp_viz` legend frame with a white face, a rounded `#CCCCCC` edge at 0.60 pt and opacity 0.90.

| Output file | Plotted values | Appearance |
| --- | --- | --- |
| `bandpass_psd.pdf` | Absolute PSD of each FIR output, expressed as `10 * log10(psd * 1e12)` relative to 1 µV²/Hz. | LFP-TensorPipe solid red `#F2000E` and FieldTrip FIR dashed blue `#0E6AAF`. Y label `PSD (dB)`. Limits −25 to 15 dB, ticks −20, −10, 0 and 10. Legend entries `LFP-TensorPipe` and `FieldTrip FIR` use the corresponding line styles. |
| `bandpass_psd_ratio.pdf` | `10 * log10(psd_fieldtrip_fir / psd_tensorpipe)`. Zero dB indicates equal PSD at that frequency. | Solid blue `#0E6AAF` and a dotted 0 dB reference `#404040` at 0.60 pt and opacity 0.60. Center each line of the y label `PSD ratio (dB)\nFieldTrip FIR /\nLFP-TensorPipe` on the vertical midpoint of the plotting box. Set `legend_loc="none"`. Limits −0.01 to 0.06 dB, ticks 0, 0.02, 0.04 and 0.06. |

The caption gives the case, channel, shared analysis interval, multitaper bandwidth, method mapping and ratio direction (FieldTrip FIR divided by LFP-TensorPipe).

The archived mixed-input F1 case adds drift and noise above 200 Hz to evaluate out-of-band attenuation. These PSD panels illustrate agreement on the paired clean input. The replay files beside the panels record the calibrated input and the FieldTrip FIR output.

## F1 time-domain panels

Use the same clean `f1_08 / ch06` input and complete-record FIR outputs as the F1 PSD panels. Extract `[29.750, 30.250) s` on both outputs at 500 Hz. This gives 250 original samples at 2 ms spacing. Express amplitudes and differences in µV.

Use the F1 panel typography, line widths and 30 × 25 mm plotting box. Use `visualpaper.plot_double_interaction_series` with `n_grid=None`, `title=None` and a linear `Time in window (ms)` axis from 0 to 500 ms with ticks at 0, 250 and 500 ms. Export each panel as its own transparent vector PDF.

| Output file | Plotted values and appearance |
| --- | --- |
| `bandpass_waveforms.pdf` | Overlay LFP-TensorPipe in solid red `#F2000E` and FieldTrip FIR in dashed blue `#0E6AAF`. Label the y-axis `Amplitude (µV)`. Use limits −25 to 30 µV and ticks −20, −10, 0, 10, 20 and 30 µV. Place the compact 6 pt legend inside the lower-right corner, using the F1 PSD legend frame. |
| `bandpass_waveform_difference.pdf` | Plot FieldTrip FIR minus LFP-TensorPipe sample by sample in solid blue `#0E6AAF`. Mark zero with a dotted `#404040` line at 0.60 pt and opacity 0.60. Center the three y-label lines `Difference (µV)\nFieldTrip FIR −\nLFP-TensorPipe` on the vertical midpoint of the plotting box. Set `legend_loc="none"`. Use limits −0.08 to +0.08 µV and ticks −0.08, −0.04, 0, 0.04 and 0.08 µV. |

The waveform replay script `plot_bandpass_waveform_panels.py` takes `--repo`, `--benchmark` and `--output`. It shares the FIR input and plot renderer with the PSD replay script.

## F1 frequency-response and sample-alignment panels

Use the F1 typography, 1.00 pt blue data lines (`#0E6AAF`) and 30 × 25 mm plotting box. Use `visualpaper.plot_double_interaction_series` with `n_grid=None`, `title=None` and `legend_loc="none"`. Center each y-label line on the plotting box and export each panel as a separate transparent vector PDF.

| Output file | Plotted values and appearance |
| --- | --- |
| `bandpass_response_error.pdf` | From `filter_f1_response.pkl`, plot the magnitude of the difference between the LFP-TensorPipe response to a centered unit impulse and the group-delay-compensated MNE theoretical response. Use the full 11,941 DFT bins in 1–200 Hz. Label the linear x-axis `Frequency (Hz)` with ticks at 1, 50, 100, 150 and 200 Hz. Label the logarithmic y-axis `Complex response\nerror` with limits `1e-17` to `3e-10` and ticks at `1e-16`, `1e-14`, `1e-12` and `1e-10`. Draw the acceptance threshold from `filter_acceptance.csv` as a dashed `#404040` line at 0.60 pt and opacity 0.60. |
| `bandpass_sample_alignment.pdf` | Compute demeaned normalized cross-correlation of FieldTrip FIR against LFP-TensorPipe over the 28,316-sample (56.632 s) common interior of the clean `f1_08 / ch06` pair. Locate the peak on the full correlation. Plot the 17 integer lags from −8 to +8 with 2 pt filled blue circles joined by a solid line. Label the x-axis `Lag (samples)` with limits −8.5 to 8.5 and ticks −8, −4, 0, 4 and 8. Label the y-axis `Normalized\ncross-correlation` with limits 0.55–1.05 and ticks 0.6, 0.7, 0.8, 0.9 and 1.0. Draw a dotted `#404040` line at zero lag, 0.60 pt and opacity 0.60. |

**Response error caption.** The measured complex response to a centered unit impulse is compared with the MNE theoretical FIR response after group-delay compensation. Across 1–200 Hz, the largest absolute complex error is \(5.54\times10^{-13}\) at 198.95 Hz. The dashed line marks the \(10^{-10}\) acceptance threshold.

**Sample alignment caption.** Demeaned normalized cross-correlation between FieldTrip FIR and LFP-TensorPipe for clean `f1_08 / ch06`. The maximum over the common interior occurs at zero lag. One sample equals 2 ms. In the archived mixed-input F1 tests, the zero-lag counts were 160/160 channel records for LFP-TensorPipe versus the independently centered band-pass of the clean signal, 160/160 for FieldTrip FIR versus that clean reference, and 160/160 for FieldTrip FIR versus LFP-TensorPipe.

The acceptance-panel replay script `plot_bandpass_acceptance_panels.py` takes `--repo`, `--benchmark` and `--output`. It reads the archived impulse response and shares the clean-case FIR input and plot renderer with the PSD and waveform panels.

## F2 input and line-noise removal panels

Use the archived random realization `f2_60_stationary_20_00`, the first 60 s stationary +20 dB record at 500 Hz. Set each of its eight clean backgrounds to exactly 8 µV RMS in the inclusive 1–100 Hz Fourier band. Apply each channel's voltage scale to its injected 50, 100 and 150 Hz waveforms to preserve the +20 dB power relation in the 1 Hz calibration bands. Form `Input = Clean LFP + injected line noise`. Run all four built-in models with `limit_over_subtraction` OFF and ON on the identical full eight-channel input. Plot `ch01`. The replay covers this representative record. Aggregate F2 scores refer to the input calibration in the archived run.

The two panel types are **Time domain** and **PSD**. The input pair precedes the four method facets in the layout. Each table cell is a separate PDF for assembly.

| Input or method facet | Time domain | PSD |
| --- | --- | --- |
| Input | `line_noise_input_waveform.pdf`. Input and Clean, the clean LFP ground truth. | `line_noise_input_psd.pdf`. PSD of those two signals. |
| Sinusoidal regression | `line_noise_sinusoidal_regression_waveform.pdf`. Input, Clean, OFF and ON in bottom-to-top order. | `line_noise_sinusoidal_regression_psd.pdf`. PSD of the same four signals. |
| MNE spectrum fit | `line_noise_mne_spectrum_fit_waveform.pdf`. Input, Clean, OFF and ON in bottom-to-top order. | `line_noise_mne_spectrum_fit_psd.pdf`. PSD of the same four signals. |
| CleanLine | `line_noise_cleanline_waveform.pdf`. Input, Clean, OFF and ON in bottom-to-top order. | `line_noise_cleanline_psd.pdf`. PSD of the same four signals. |
| removePLI | `line_noise_removepli_waveform.pdf`. Input, Clean, OFF and ON in bottom-to-top order. | `line_noise_removepli_psd.pdf`. PSD of the same four signals. |

Use the original samples in `[30.000, 30.100) s` for each time-domain panel. Label the x-axis `Time in window (ms)` with limits 0–100 ms and ticks at 0, 50 and 100 ms. Label the y-axis `Amplitude (µV)`. For PSD use `paper.pd.validation.filter_f2.spectrum` over the full 60 s with 1 Hz multitaper bandwidth. Use `10 * log10(psd * 1e12)`, relative to 1 µV²/Hz. Label the linear axes `Frequency (Hz)` and `PSD (dB)`. Show 1–200 Hz with ticks at 1, 50, 100, 150 and 200 Hz. Set one shared linear y range per panel type from all displayed values. Add one unit of clearance on each side, round outward to multiples of 10, and use ticks every 10 units.

Use `visualpaper.plot_double_interaction_series` with the 30 × 25 mm F1 plotting box, Arial Unicode MS, 7 pt axis labels and 6 pt tick labels. Use `n_grid=None` and `title=None`. Draw Input, Clean, OFF and ON in that order and assign the first four NPG colors in the same order. The two-curve input panels use the first two colors. Clean is the synthesized LFP before adding line noise.

| Curve | Stroke in both panel types | Markers at 50, 100 and 150 Hz in PSD |
| --- | --- | --- |
| Input | Solid `#E64B35`, 0.60 pt | |
| Clean | Dotted `#4DBBD5`, 0.60 pt | 5.0 pt open circle with a 0.45 pt outline in `#4DBBD5` |
| OFF | Solid `#00A087`, 0.85 pt | 3.2 pt open square with a 0.45 pt outline in `#00A087` |
| ON | Dashed `#3C5488`, 0.85 pt | 1.7 pt solid circle in `#3C5488` |

Draw the harmonic markers over all PSD curves in Clean, OFF, ON order. Use each signal's actual PSD at the three harmonic bins for the marker heights. Place the input legend inside the upper-right corner of `line_noise_input_psd.pdf`. Use one shared 6 pt method legend in a single row above the plotting box of `line_noise_sinusoidal_regression_psd.pdf`, with Input, Clean, OFF and ON in order. Show the marker styles alongside the matching line swatches. Export ten unnumbered transparent vector PDFs.

The replay script `plot_line_noise_panels.py` takes `--repo`, `--benchmark` and `--output`. It loads the source realization, recalibrates the background, applies the existing F2 methods and stores the plotted channel's complete waveforms, calibration and sample metadata in `line_noise_example.npz` alongside the PDFs. For styling changes, reuse the saved waveforms and calibration as the render input.

### F2 combined time-domain and PSD figure

Export `line_noise_waveforms_psd.pdf` with `visualpaper.plot_triple_interaction_series`. Use two columns, **Time domain** and **PSD**, and five rows in the order Input, Sinusoidal regression, MNE spectrum fit, CleanLine and removePLI. The Input row shows Input and Clean. The four method rows show Input, Clean, OFF and ON. Read the saved `line_noise_example.npz` and use the same samples, spectra, limits, NPG colors, line widths and harmonic markers as the standalone panels.

Use a 30 × 25 mm plotting box in each cell with 12 mm horizontal and 3 mm vertical gaps. Share axes within each column, show x ticks and labels along the bottom row and put a single centered y label beside each column. Use the 4.5 mm top and right facet strips with a 2 mm pad, `#D7E3E0` top fill, `#E3DCCF` right fill and bold 7 pt labels. Use `title=None` and export one transparent vector PDF.

Place one compact 6 pt legend inside the upper-right corner of the Sinusoidal regression PSD box. Arrange the items in two rows as Input and Clean, then OFF and ON. Include the harmonic marker symbols and the line swatches. Check the legend frame against the plotted curves and markers.

Render with `plot_line_noise_grid.py` using `--repo`, `--example` and `--output`. The example path is the archived `line_noise_example.npz` and the output path is the combined PDF.

Export `line_noise_method_waveforms_psd.pdf` with `--methods-only` and `--removepli-waveforms removepli_entered_frequency_waveforms.npz`. Use four method rows with Input, Clean, OFF and ON in both the time-domain and PSD panels. Keep the 30 × 25 mm plotting boxes and the 2 × 2 legend inside the Sinusoidal regression PSD box. The companion file supplies the two removePLI outputs for the same example, generated on the complete eight-channel input with Start at entered frequency at 50 Hz. The five-row figure uses the original example file.

### F2 descriptive statistics

Export `line_noise_statistics.pdf` with top strips **Signal RMSE** and **Line-band error** and the four method rows used in the waveform figure. Use the 20 archived 60 s stationary +20 dB realizations and calibrate each clean channel to 8 µV RMS over 1–100 Hz before adding its scaled line-noise waveform. Use `limit_over_subtraction` OFF and ON on each complete eight-channel record. For removePLI, use Start at entered frequency at 50 Hz. Reuse the paired `nominal` results from `removepli_start_frequency_comparison.csv` for the 20 seeds. Report descriptive statistics for these inputs.

| Metric column | Seed-level value |
| --- | --- |
| Subtraction RMSE | Compute the full-record RMS of `y − s` in µV in each channel and average the eight channel RMSEs. Here `s` is Clean and `y` is the plotted setting's output. For Input, the waveform error equals the injected line noise. |
| Line-band power error | For each channel at 50, 100 and 150 Hz, integrate the 1 Hz multitaper PSD of the plotted signal and its matched Clean waveform over ±1.5 Hz around the target. Compute `10 log10(P_signal / P_clean)`, take the absolute value, and average equally across the three targets and eight channels. Use the contaminated signal for Input. Zero dB indicates equal band power. Label the y-axis `Absolute error vs Clean (dB)`. |

Draw boxplots with median and interquartile range, Tukey whiskers and 20 horizontally jittered seed points per setting. Use the setting order **Input, OFF, ON** and the first three NPG colors `#E64B35`, `#4DBBD5` and `#00A087`. Use 25% box fill, 0.60 pt outlines and 2 pt seed markers. Each model has the same Input baseline. Use `visualpaper.plot_triple_interaction_scalar` for the fixed box geometry and facet strips. Use 18 × 25 mm plotting boxes for the statistics. Match the waveform figure's gaps, typography and shared column labels. Use common y limits within each metric column and print setting labels on the bottom row. Export one transparent vector PDF with the two metrics and their descriptive distributions.

The script `plot_line_noise_statistics.py` takes `--repo`, `--benchmark` and `--output`. It writes the seed-level values used to plot the figure to `line_noise_statistics.csv`.

## F4 implementation equivalence error

Export `implementation_error.pdf` using `visualpaper.plot_single_effect_scalar`, with one box and 20 seed points in the order **MNE**, **CleanLine**, **removePLI**. Generate 20 independent records at 500 Hz with 8 channels and 60 s per channel. Calibrate each clean channel to 8 µV RMS over 1–100 Hz before adding the F4 sinusoids at 50, 100 and 150 Hz with respective peak amplitudes of 30, 15 and 10 µV. Feed the same floating-point input to LFP-TensorPipe and its reference for each check. Use the original F4 reference modes and tolerances.

For each seed, pool all valid compared samples and channels by taking the maximum absolute difference in V. The MNE point takes the maximum across `bp_notch_continuous`, `isolated_no_annotations`, `isolated_segments` and `mne_spectrum_fit`. The CleanLine and removePLI points use their corresponding original MATLAB oracle rows. Record the selected checks and seed identifiers in `implementation_error_checks.csv`.

Use an **18 × 25 mm** plotting box, Arial Unicode MS, a 7 pt axis label, 6 pt ticks and 0.60 pt visible axes and ticks. Label the y-axis `Max. abs. error (V)`. Angle the method tick labels to fit the narrow box. Use Tukey whiskers, 25% box fill, 0.60 pt outlines and 2 pt points with horizontal jitter. Assign the NPG colors `#E64B35`, `#4DBBD5` and `#00A087`. Draw a symmetric logarithmic y-axis with a linear threshold of `1e-18 V` and ticks at 0 V and the relevant positive decades. Leave clearance around the zero value. Exact matches are plotted at 0 V. Use `title=None`, `legend_loc="none"` and export a transparent vector PDF.

**Caption.** Each point is the maximum absolute pointwise difference in a different 60 s, eight-channel simulation at 500 Hz. Direct MNE waveform comparisons require 0 V. The original MATLAB CleanLine and removePLI comparisons use a tolerance of \(10^{-13}\) V. CleanLine uses the upstream bin-rounded frequency mode and removePLI uses the original MATLAB initialization. The boxes summarize the distributions across seeds.

Use `run_implementation_equivalence.py` to prepare the 20 inputs and score the archived reference runner's outputs. Render with `plot_implementation_error.py` using `--repo`, `--results` and `--output`. The results path is `implementation_error_checks.csv`.

## Sync heatmap settings

The drift–duration heatmap and estimator comparison heatmap both use the publication heatmap layout in `visualpaper.py`. Read the archived S2 and T1 grids for a style refresh. These two heatmaps use the `style.heatmap` settings for typography, strip backgrounds and contour width. [Sync visualization configuration](configs/viz/sync_validation.yaml#L42)

| Setting | Parameter |
| --- | --- |
| Typography | Arial Unicode MS. Axis and facet labels 7 pt, ticks 6 pt. |
| Panel geometry | 30 × 25 mm plotting area per panel. Gaps 3 mm. Drift–duration grid 4 columns by 2 rows. Estimator comparison grid 3 columns by 2 rows. |
| Facet strips | 4.5 mm top and right strips, 2 mm padding. Top `#D7E3E0`, right `#E3DCCF`. |
| Axes and guides | Linear drift and duration axes, 0.60 pt panel lines and ticks. White 0.60 pt contours at 5, 20 and 100 ms. |
| Color encoding | Viridis with the logarithmic error scale and a shared colorbar in ms. |
| Export | One PDF per heatmap grid. Render the tutorial PNG from its PDF on a white background at 300 dpi so the axis labels remain legible across tutorial themes. |

| Heatmap | Tutorial asset |
| --- | --- |
| Clock drift and recording duration | `docs/assets/app-tutorial/sync-drift-heatmap.png` |
| Estimator comparison | `docs/assets/app-tutorial/sync-estimator-comparison-heatmap.png` |

## PD spectral frequency-band shading

For PD spectral series generated by `plot_series_wrapper`, use `vertical_shadows` to draw full-height background spans behind the data. Fill colors use `#RRGGBBAA`. Every band uses alpha `0x40`, giving an opacity of `64/255` (25.10%). [Palette definitions](viz/defaults.py#L34) · [Span renderer](viz/visualpaper.py#L1551)

| Band | Shaded span (Hz) | Fill (`#RRGGBBAA`) |
| --- | --- | --- |
| Delta | 1–4 | `#E5E5E540` |
| Theta | 4–8 | `#CCCCCC40` |
| Alpha | 8–13 | `#B3B3B340` |
| Low beta | 13–20 | `#9A9A9A40` |
| High beta | 20–35 | `#81818140` |
| Gamma | 35–80 | `#68686840` |

The `med` section uses `band_shadows` on a logarithmic 1–75 Hz axis, starting at delta. The default preset for `cycle`, `motor`, and `turn` uses `band_shadows2` on a logarithmic 4–75 Hz axis, starting at theta. Both presets display the gamma shading through 75 Hz. [PD spectral presets](viz/defaults.py#L379)
