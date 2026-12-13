# Publication plot parameters

The [manuscript index](README.md#manuscript-figure-index) maps output basenames
and spec names to the figure numbers in the paper. All PD manuscript and
technical validation figures use [visualpaper.py](viz/visualpaper.py) and
[defaults.py](viz/defaults.py) for deterministic millimeter plotting-box
geometry and transparent vector PDF export.

---

## 1. General publication rules

### 1.1 Separate figures and faceting scope
- **Export distinct figures separately.** Do not combine heterogeneous metrics
  or different plot types into one composite Matplotlib canvas. Export each
  metric/plot type as its own transparent vector PDF and assemble multi-panel
  plates in Adobe Illustrator.
- **Faceting within one figure.** Multi-panel grids (`nrows × ncols` with top
  and/or right facet strips) are used only for facets of the same metric and
  chart type sharing consistent encodings.

### 1.2 Typography
Use `Arial Unicode MS` with editable TrueType PDF fonts (`pdf.fonttype = 42`,
`ps.fonttype = 42`) and a strict **`>= 6.0 pt`** printed minimum at 1:1 scale:

| Element | Size (pt) | Weight & color |
| --- | ---: | --- |
| Axis titles (`x_label`, `y_label`, `colorbar_label`) | 7.0 | Regular, `#000000` |
| Facet strip labels (`top` and `right`) | 7.0 | **Bold**, `#000000` |
| Legend entries | 7.0 | Regular, `#000000` |
| Axis/colorbar tick labels, statistical brackets, callouts | 6.0 | Regular, `#000000` |
| Heatmap cell numeric annotations (when shown) | 6.0 | Regular, auto-contrasting `#000000` / `#FFFFFF` |

### 1.3 Axes, spines, ticks, and reference lines

| Property | Fixed specification |
| --- | --- |
| Spines | 1D charts: left & bottom only (`show_top_right_axes = False`); 2D heatmaps & colorbars: all four spines; all `0.60 pt`, `#000000` |
| Ticks & grid | Major ticks outward (`0.60 pt`, length `2.5 pt`, pad `1.0 pt`); minor ticks hidden (`NullLocator()`) on log and categorical axes; `grid = False` |
| Reference lines (1D) | `0.60 pt`, `#404040`, opacity `0.60`; dotted `:` for zero/band/event guides, dashed `--` for thresholds |
| Statistical brackets (1D) | Flat horizontal bar (`bracket_height_frac = 0.0`), `#000000`, `0.60 pt`; stars `6.0 pt` (`* < 0.05`, `** < 0.01`, `*** < 0.001`), `hide_ns = True` |

### 1.4 Fixed edge-to-edge label spacing (X, Y, and Colorbar Z)
Lay out final tick labels before placing titles and measure edge-to-edge from
the rendered tick-label bounding boxes (**target `1.50 mm`**, accepted PDF
tolerance **`1.40–1.60 mm`**):
- **X-axis title:** top edge of `x_label` → bottom edge of lowest visible
  x-tick label (centered horizontally on the box/grid).
- **Y-axis title:** right edge of `y_label` → leftmost visible y-tick label
  (centered vertically on the box/grid; `multialignment = "center"`).
- **Colorbar title (Z):** left edge of `90°`-rotated `colorbar_label` →
  rightmost visible colorbar tick label (centered vertically).

### 1.5 Facet strips (top and right)

| Property | Top strip | Right strip |
| --- | --- | --- |
| Background fill | **`#D7E3E0`** (sage, opaque) | **`#E3DCCF`** (sand, opaque) |
| Dimension & pad | Height **`4.5 mm`**, gap **`2.0 mm`** | Width **`4.5 mm`**, gap **`2.0 mm`** |
| Label & borders | `7.0 pt` bold `#000000` horizontal, no spines | `7.0 pt` bold `#000000` rotated `-90°`, no spines |
| Single-panel & multi-region | Show top strip on single-panel heatmaps and single-region connectivity plots (`SNr-STN` / `SNr→STN`). For multi-region (`SNr`, `STN`) gait/turning traces, replace the inside-box legend with a top-strip line legend (`— SNr \| — STN`, `1.6 pt` NPG swatches, `7.0 pt` bold text, `#555555` `0.65 pt` separator). | Show right strip when `facet_var` is supplied and `show_single_strip = True` |
| Inter-panel gap | Default **`(3.0, 3.0) mm`** for shared axes; for independent y-ticks, horizontal gap = max rendered right-column y-tick width + **`3.0 mm`** | |

> **Transparent PDF rule:** `savefig(..., transparent=True)` strips plain
> `Axes.patch` fills in Matplotlib. Add an explicit opaque `Rectangle((0, 0), 1, 1, transform=strip.transAxes, facecolor=color, edgecolor="none", zorder=0)`
> to every strip axis (or set `fig.patch` and data `ax.patch` alpha to `0` and
> save with `transparent=False`).

### 1.6 Color palettes and background shading
- **Ordered NPG palette** (assigned strictly in declared group order starting
  at `#E64B35`):
  `#E64B35`, `#4DBBD5`, `#00A087`, `#3C5488`, `#F39B7F`, `#8491B4`, `#91D1C2`,
  `#DC0000`, `#7E6148`, `#B09C85`.
- **Frequency-band labels and shading.** [defaults.py](viz/defaults.py)
  defines `BAND_DISPLAY_LABELS` and the shared shading presets. For cohort
  spectra, [visualpaper.py](viz/visualpaper.py) draws `vertical_shadows` with
  `_safe_axvspan` at `zorder = 0`. Each fill spans the full height of the
  axes with alpha `0x40`, no border, and no overlaid text.

| Key | Display text | Span (Hz) | Fill (`#RRGGBBAA`) | Notes |
| --- | --- | --- | --- | --- |
| `delta` | **`δ`** | 1–4 or 2–4 | `#E5E5E540` | Omitted when the axis starts at 4 Hz |
| `theta` | **`θ`** | 4–8 | `#CCCCCC40` | First band in `band_shadows2` (`cycle`/`motor`/`turn`) |
| `alpha` | **`α`** | 8–13 | `#B3B3B340` | |
| `beta` | **`β`** | 13–35 | — | Broadband label only; shading splits `low-β` / `high-β` |
| `beta_low` | **`low-β`** | 13–20 | `#9A9A9A40` | |
| `beta_high` | **`high-β`** | 20–35 | `#81818140` | |
| `gamma` | **`γ`** | 35 to the upper axis limit | `#68686840` | 60, 75, or 95 Hz, depending on the panel |

The ranges below describe background shading on frequency axes. Feature
extraction uses the analysis bands specified for each metric.

| Frequency-axis panels | Axis (Hz) | δ fill (Hz) | γ fill (Hz) | Plot settings |
| --- | --- | --- | --- | --- |
| ECG example PSDs (Figures 5C and S12D–E) | 1–60 | 1–4 | 35–60 | [`PSD_BAND_EDGES`](validation/ecg_examples.py) |
| Medication OFF/ON spectra (Figure 7, `med`) | 2–75 | 2–4 | 35–75 | [`band_shadows`](viz/defaults.py) |
| Stand/Walk (Figure 7, `motor`), U-turn (Figure S32C, `turn`), and gait-cycle (`cycle`) spectra | 4–75 | None | 35–75 | [`band_shadows2`](viz/defaults.py) |
| [Synchronization PSD](validation/sync_viz.py) (S9B), [clinical frequency-wise MAE](validation/clinical_build_tensor_viz.py) (S22), and [re-referencing spectra](validation/reref_viz.py) (S25–S26) | 2–75 | 2–4 | 35–75 | [`BAND_SHADOWS_2_75`](viz/defaults.py) |
| [Synthetic Build Tensor spectra and frequency-wise errors](validation/synthetic_build_tensor_overview_viz.py) (Figures 5D, S13, S14, S15A, and S16A) | 2–95 | 2–4 | 35–95 | [`BAND_SHADOWS_2_95`](viz/defaults.py) |

- **Temporal-phase `vertical_shadows`:** gait cycle (`0–100%`) uses `#B3B3B340`
  at `(0, 5)`, `(13, 23)`, `(45, 55)`, `(63, 73)`, `(95, 100)` with guides at
  `18, 50, 68%`; turning (`0–2 s`) uses `#E5E5E540`..`#9A9A9A40` across the
  four `0.5 s` phases with guides at `0.5, 1.0, 1.5 s`.
- **Heatmap colormaps:** **`cmcrameri.cm.vik`** (`vmode = "sym"`) for
  bidirectional/diverging scales; **`viridis`** otherwise; masked/`NaN` cells
  `#EFEFEF` (or transparent `nan_color = "none"` for sparse burst rasters).

### 1.7 Legends and PDF export
- **Legends:** inside an open area of the plotting box (one shared legend per
  faceted figure; `legend_loc = "none"` when x-ticks identify the variable);
  white `#FFFFFF` face, rounded `#CCCCCC` `0.60 pt` border, opacity `0.90`,
  `handlelength = 1.2`, `handletextpad = 0.4`, `borderpad = 0.35`,
  `labelspacing = 0.25`.
- **PDF export:** transparent vector PDF at **`600 dpi`** (`bbox_inches = "tight"`).
  On heatmaps, rasterize **both** the 2D mesh (`set_rasterized(True)`) and
  colorbar gradient (`cbar.solids.set_rasterized(True)`) at `600 dpi` while
  keeping spines, ticks, guides, strips, and text vector.

---

## 2. Fixed specifications by chart type

All six chart types inherit Section 1 typography, `1.50 mm` edge-to-edge label
gaps, `grid = False`, and `600 dpi` transparent PDF export.

| Chart type | Plotting box (`W × H`, mm) | Spines (`0.60 pt`) | Primary data encoding | Legend default | Rasterization (`600 dpi`) |
| --- | --- | --- | --- | --- | --- |
| **Boxplot** | `(6 × n, 25)` | L, B | NPG `30%` fill, `#333` `0.60 pt` box, median `0.70 pt` (`100%`), mean `1.00 pt` (`75%`), `s=4` dots | Inside box (or none) | Pure vector |
| **Barplot** | `(6 × n, 25)` | L, B | NPG `75%` fill (`30%` w/ points), `#333` `0.60 pt` border, `#111` `0.60 pt` errorbar (`2.0 pt` cap) | Inside box (when grouped) | Pure vector |
| **Lineplot — continuous X** | `(30, 25)` | L, B | Curve `1.00 pt` NPG + `30%` borderless ribbon + `band_shadows` | Inside box (or top-strip) | Pure vector |
| **Lineplot — discrete X** | `(30, 25)` | L, B | Line `1.00 pt` NPG + `3.0 pt` outlined markers + `0.60 pt` errorbar (`2.0 pt` cap) | Inside box | Pure vector |
| **Heatmap — continuous Y** | `(30, 25)` | L, B, T, R | `pcolormesh`/`imshow` (`cm.vik` or `viridis`), colorbar `3.0 mm` w / `2.0 mm` pad | None (colorbar) | **Mesh + `cbar.solids`** |
| **Heatmap — discrete Y** | `(30, 25)` | L, B, T, R | Centered integer rows `0..m-1` (`cm.vik` or `viridis`), colorbar `3.0 mm` w / `2.0 mm` pad | None (colorbar) | **Mesh + `cbar.solids`** |

Chart-specific rules beyond the matrix:
- **Boxplot:** width `0.54`, cap `0.26`, Tukey whiskers (`1.5 × IQR`,
  `showfliers = False`); overlaid points `s = 4.0 pt²` (`#222222` `0.35 pt`
  outline, `α = 0.90`) with deterministic jitter `±0.16` (unpaired) or shared
  offset `±0.14` connected by `#777777` `0.45 pt` `α = 0.70` lines (paired);
  median/mean use `#111111` (`solid_capstyle = "butt"`); optional EMM overlay
  uses `#111111` `0.75 pt` line, capless `1.00 pt` 95% CI, and `2.0 pt` `"o"`
  marker; `xlim = (-0.55, n - 0.45)`, long labels rotated `30°`
  (`ha = "right"`, `rotation_mode = "anchor"`).
- **Barplot:** bar width `0.60` (single) or `0.75 / g` (grouped); optional
  points/paired lines use `±0.12` offset; `xlim = (-0.55, n - 0.45)`; anchor y
  at `0` for non-negative metrics or draw a dotted zero guide for signed
  deltas; long labels rotated `30°`.
- **Lineplot (continuous X):** use dashed/dotted lines only for a secondary
  state sharing hue; optional top-of-panel significance bars sit at axes
  `y = 0.96` (`1.50 pt` solid `#000000`, or stacked downward by `Δy = 0.04` in
  matching NPG colors, clear of legend frames); log frequency axes hide minor
  ticks.
- **Lineplot (discrete X):** `"o"` markers (`#222222` `0.35 pt` outline;
  `s`/`^`/`D` for hue-sharing secondary groups); dodge overlapping series by
  `±0.08`; `xlim = (-0.45, n - 0.55)`, long labels rotated `30°`.
- **Heatmap (continuous & discrete Y):** dotted `0.60 pt` guides are locked to
  colormap (**`#000000` `α = 0.40`** on `cm.vik`; **`#FFFFFF` `α = 0.60`** on
  `viridis`); `BAD` boundaries remain vector above the mesh; discrete-Y
  matrices use `ylim = (-0.5, m - 0.5)` with optional `#FFFFFF` `0.40 pt` cell
  borders and `30°` rotated long x-ticks; medication Burst rasters use the
  dimensionless colorbar label `log10(A_burst/A_threshold)`.

---

## 3. Shared panel overrides

- **F1 and Sync series:** [filter_figures/f1_agreement](validation/filter_figures/f1_agreement)
  and [sync_config.py](validation/sync_config.py) retain the five-color palette
  (`#F2000E`, `#0E6AAF`, `#0CA228`, `#E87000`, `#884392`) and fixed `5 / 7 mm`
  label offsets.
- **Sync heatmaps (Figure S9A):** `viridis` logarithmic ms scale with white
  `0.60 pt` contours at `5, 20, 100 ms`.
- **Canonical panel labels:** Raw Power masking panels use the metric strip
  `Raw Power (Morlet 0.3 s)` (and matching kernel labels); alignment panels
  label epoch durations as `s epoch` (Line Up Key Events, Stack Trials) and
  cue–response reaction times as `s RT`.
- **Multi-panel geometry overrides:** multi-panel plates scale box widths and
  gaps to fit journal width budgets (`<= 190 mm`) while preserving Section 1–2
  typography, strokes, and `1.50 mm` gaps; exact per-panel dimensions, limits,
  and jitters live in the corresponding renderers
  (`paper/pd/validation/*_viz.py`, [run_benchmark_viz.py](viz/run_benchmark_viz.py)).
