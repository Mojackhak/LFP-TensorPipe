# Publication plot parameters

The [manuscript index](README.md#manuscript-figure-index) maps output basenames and historical spec names to the submitted figure numbers.

All PD manuscript and technical validation figures use `visualpaper.py` for deterministic millimeter plotting-box geometry and transparent vector PDF export. [Plotting backbone](viz/visualpaper.py)

This specification defines:
1. **General publication rules** shared by every figure;
2. **Fixed specifications by chart type** for all six canonical plot families (**Boxplot**, **Barplot**, **Continuous-X Lineplot [ribbon]**, **Discrete-X Lineplot [error bar]**, **Continuous-Y Heatmap**, and **Discrete-Y Heatmap**);
3. **Archived benchmark figure specifications** preserving exact replay parameters for previously exported historical panels.

---

## 1. General publication rules

### 1.1 Separate figures and faceting scope
- **Export distinct figures separately.** Do not combine heterogeneous metrics or different plot types into one composite Matplotlib figure canvas. Export each distinct metric/plot type as its own standalone transparent vector PDF with a descriptive filename, and assemble multi-panel manuscript plates in Adobe Illustrator.
- **Faceting within one figure.** Multi-panel grids (`nrows × ncols` with top and/or right facet strips) are permitted **only** for facets of the same metric and chart type sharing consistent semantics and encodings.

### 1.2 Typography
Use `Arial Unicode MS` with editable TrueType PDF fonts (`pdf.fonttype = 42`, `ps.fonttype = 42`). All exported figures must obey a strict minimum printed font size of **`>= 6.0 pt`** (at 1:1 final print scale, matching Elsevier / *Brain Stimulation* legibility requirements), with **axis titles**, **facet strip labels**, and **legend entries** fixed at **`7.0 pt`**:

| Element | Font family | Size (pt) | Weight & color |
| --- | --- | ---: | --- |
| Axis titles (`x_label`, `y_label`, `colorbar_label`) | Arial Unicode MS | 7.0 | Regular, `#000000` |
| Facet strip labels (`top` and `right`) | Arial Unicode MS | 7.0 | **Bold**, `#000000` |
| Legend entries | Arial Unicode MS | 7.0 | Regular, `#000000` |
| Axis tick labels & colorbar tick labels | Arial Unicode MS | 6.0 | Regular, `#000000` |
| Statistical brackets & in-panel callouts | Arial Unicode MS | 6.0 | Regular, `#000000` |
| Heatmap cell numeric annotations (when shown) | Arial Unicode MS | 6.0 | Regular, auto-contrasting `#000000` / `#FFFFFF` |

### 1.3 Axes, spines, ticks, and reference lines

| Property | Fixed specification |
| --- | --- |
| Spines (1D charts: boxplot, barplot, lineplot) | Left and bottom only (`show_top_right_axes = False`), `0.60 pt`, `#000000` |
| Spines (2D charts: heatmaps and colorbars) | All four spines visible, `0.60 pt`, `#000000` |
| Major ticks | Outward, width `0.60 pt`, length `2.5 pt`, tick pad `1.0 pt` |
| Minor ticks | Hidden (`NullLocator()`) on logarithmic and categorical axes |
| Grid | Off (`grid = False`) |
| Reference lines (zero line, threshold, band boundaries) | `0.60 pt`, `#404040`, dotted `:` for zero/band/event guides and dashed `--` for thresholds, opacity `0.60` (for heatmaps see colormap-locked rules in Sections 2.5–2.6) |
| Statistical brackets & stars (optional, 1D charts) | Flat horizontal bar without vertical legs (`bracket_height_frac = 0.0`), `#000000`, `0.60 pt`; stars `6.0 pt` (`* p < 0.05`, `** p < 0.01`, `*** p < 0.001`; no 4-star tier), `hide_ns = True` |

### 1.4 Fixed edge-to-edge label spacing (X, Y, and Colorbar Z)
All three axis titles are positioned relative to the **rendered bounding box of their corresponding tick labels**, never by a hard-coded distance from the spine alone:

| Axis title | Measured edge-to-edge gap | Target gap | Accepted PDF tolerance |
| --- | --- | ---: | ---: |
| **X-axis title** (`x_label`) | **Top edge** of `x_label` bbox → **bottom edge** of the lowest visible x-axis tick-label bbox | **1.50 mm** | **1.40–1.60 mm** |
| **Y-axis title** (`y_label`) | **Right edge** of `y_label` bbox → **leftmost edge** of visible y-axis tick-label bboxes | **1.50 mm** | **1.40–1.60 mm** |
| **Colorbar title** (`colorbar_label`, Z) | **Left edge** of `colorbar_label` bbox (rotated **`90°`**, bottom-to-top) → **rightmost edge** of visible colorbar tick-label bboxes | **1.50 mm** | **1.40–1.60 mm** |

Placement and verification rules:
- Lay out the final tick labels (including rotated x-ticks, negative signs, decimals, or scientific exponents) **before** placing each axis title so the measured edge-to-edge gap accounts for actual rendered text extents.
- For shared multi-panel titles, measure against the bottom row (X), leftmost column (Y), or rightmost colorbar (Z).
- Center multi-line Y and Z titles (`multialignment = "center"`) on the vertical midpoint of the plotting box / panel grid; center X titles on the horizontal midpoint.

### 1.5 Facet strips (top and right)
Every top strip and right strip **must display an opaque background fill** behind its bold label:

| Property | Top strip | Right strip |
| --- | --- | --- |
| Background fill | **`#D7E3E0`** (sage, opaque) | **`#E3DCCF`** (sand, opaque) |
| Strip dimension | Height **`4.5 mm`**, width matched to column box | Width **`4.5 mm`**, height matched to row box |
| Strip-to-panel gap (`strip_pad_mm`) | **`2.0 mm`** | **`2.0 mm`** |
| Label typography | `7.0 pt` bold `#000000`, horizontal centered | `7.0 pt` bold `#000000`, rotated `-90°`, centered |
| Strip borders | None (`spines` hidden) | None (`spines` hidden) |
| Single-panel strips | Show the standard `4.5 mm` `#D7E3E0` top strip on single-panel heatmaps, single-region connectivity spectral plots, single-region connectivity boxplots, and single-region connectivity traces (`SNr-STN` for undirected metrics or `SNr→STN` for directed metrics; `show_single_strip = True` / `top_strip_label`). For multi-region (`SNr`, `STN`) continuous-X gait/turning traces, replace the inside-box legend with a horizontal pure-line top-strip legend inside the `4.5 mm` `#D7E3E0` strip (`— SNr | — STN`, `1.6 pt` solid NPG line swatches, `7.0 pt` bold `#000000` text, `#555555` `0.65 pt` vertical `|` separator) | Show right strip when `facet_var` is supplied and `show_single_strip = True` |
| Inter-panel gap (`panel_gap_mm`) | Default **`(3.0, 3.0) mm`** for shared axes; when adjacent columns have independent y-ticks, set horizontal gap = **max rendered y-tick-label width of right column + `3.0 mm`** (or **`3.0 mm`** from left spine/y-title bbox left edge to preceding panel right spine when independent y-titles are drawn) |

> **Transparent PDF preservation rule:** Calling `fig.savefig(..., transparent=True)` strips plain `Axes.patch` facecolors in Matplotlib. Always either (a) add an explicit opaque `Rectangle((0, 0), 1, 1, transform=strip.transAxes, facecolor=color, edgecolor="none", zorder=0)` to every strip axis before `savefig(..., transparent=True)`, or (b) set `fig.patch.set_alpha(0)` and data `ax.patch.set_alpha(0)` while leaving strip axes opaque and calling `savefig(..., transparent=False)`.

### 1.6 Color palettes and frequency-band shading

#### Ordered NPG palette for data variables
Use the following ordered 10-color NPG palette for **all** PD boxplots, barplots, and lineplots. Assign colors strictly in the declared display order of plotted variables or groups (`n` variables take the first `n` colors starting at `#E64B35`; e.g., two groups use `#E64B35` and `#4DBBD5`). Keep identical color mappings across curves, boxes, bars, markers, and legend swatches in related figures.

```r
npg_colors <- c(
  "#E64B35", "#4DBBD5", "#00A087", "#3C5488",
  "#F39B7F", "#8491B4", "#91D1C2", "#DC0000",
  "#7E6148", "#B09C85"
)
```

*(The legacy 5-color `lfp_viz` palette `#F2000E, #0E6AAF, #0CA228, #E87000, #884392` is retained solely for archived historical F1 replay scripts in Section 3.)*

#### Frequency-band display text and background shading (`band_shadows`)
Use one unified lowercase Greek-prefix display text set across all axis tick labels, axis titles (e.g., `Periodic low-β power (dB)`, `high-β burst occupancy (%)`, `PSI (low-β)`), legend entries, and facet strips. Append frequency limits with an en-dash only when a strip or title explicitly states the Hz bounds (e.g., `low-β (13–20 Hz)`). Do **not** use alternative variants (`Delta`, `Low beta`, `Low β`, `β-low`, `βL`, `βH`) in new figures, and do **not** overlay band text labels inside `band_shadows` on continuous spectral line plots.

For spectral line plots (and matching spectral reference spans), draw borderless (`edgecolor = "none"`, `linewidth = 0`) full-height background spans behind the data (`zorder = 0`) using exact `#RRGGBBAA` fills with uniform alpha `0x40` (`64/255 = 25.10%`), paired with dotted `#404040` (`0.60 pt`, opacity `0.60`) boundary lines where applicable. [Palette definitions](viz/defaults.py#L33) · [Span renderer](viz/visualpaper.py#L1551)

| Canonical key | Fixed band text | Shaded span (Hz) | Fill (`#RRGGBBAA`) | Notes |
| --- | --- | --- | --- | --- |
| `delta` | **`δ`** | 1–4 (or 2–4 when axis starts at 2 Hz) | `#E5E5E540` | Included in `band_shadows` (`med` / 1–75 Hz or 2–75 Hz) |
| `theta` | **`θ`** | 4–8 | `#CCCCCC40` | First shaded band in `band_shadows2` (`cycle`/`motor`/`turn`, 4–75 Hz) |
| `alpha` | **`α`** | 8–13 | `#B3B3B340` | |
| `beta` (broadband) | **`β`** | 13–35 | — | Use only for combined broadband beta; spectral shading still splits `low-β` and `high-β` |
| `beta_low` | **`low-β`** | 13–20 | `#9A9A9A40` | |
| `beta_high` | **`high-β`** | 20–35 | `#81818140` | |
| `gamma` | **`γ`** | 35–80 (clipped to axis upper limit, e.g., 75 Hz) | `#68686840` | |

Aperiodic parameter rows stored in the `Band` column (`Exponent`, `Offset`, `Floor`, `Error_mae`, `Gof_rsquared`) map to plain-text prefixes (`Exponent `, `Offset `, `Floor `, `Error mae `, `Gof rsquared `) in `BAND_TPL`.

For PD gait/turning temporal-phase traces (`defaults.py`), render `vertical_shadows` as borderless (`edgecolor = "none"`, `linewidth = 0`) full-height background fills behind curves:
- Gait cycle (`0–100%`): `#B3B3B340` spans at `(0, 5)`, `(13, 23)`, `(45, 55)`, `(63, 73)`, `(95, 100)` with vertical guides at `18, 50, 68%`.
- Turning (`0–2 s`): `#E5E5E540` (`0–0.5 s`), `#CCCCCC40` (`0.5–1.0 s`), `#B3B3B340` (`1.0–1.5 s`), `#9A9A9A40` (`1.5–2.0 s`) with vertical guides at `0.5, 1.0, 1.5 s`.

#### Heatmap colormaps
- **Bidirectional (diverging) colorbars** (centered signed/contrast scales, e.g., baseline-normalized dB, signed Δ, signed correlation): **`cmcrameri.cm.vik`** (`cm.vik`, symmetric limits `vmode = "sym"`).
- **All other (unidirectional / sequential) colorbars**: **`viridis`** (`vmode = "auto"` or `"manual"`).
- **Masked / `NaN` cells**: neutral light grey `#EFEFEF` (`cmap.with_extremes(bad="#EFEFEF")`) for missing data in standard heatmaps; use transparent (`nan_color = "none"`, `rgba(0, 0, 0, 0)`) for sparse event-raster heatmaps where `NaN` indicates absence of an event (e.g., single-subject burst detection rasters).

### 1.7 Legends
- **Default placement: inside the plotting box.** Unless explicitly specified otherwise, place the legend inside an open area of the plotting box (for multi-panel facets, place one single shared legend inside an open area of one panel).
- **Appearance:** `7.0 pt` regular Arial Unicode MS, white face (`#FFFFFF`), rounded `#CCCCCC` border at `0.60 pt`, frame opacity `0.90`, compact spacing (`handlelength = 1.2`, `handletextpad = 0.4`, `borderpad = 0.35`, `labelspacing = 0.25`).
- Visually check every exported PDF to confirm the legend frame does not obscure data curves, boxes, bars, or scatter points. Omit legends (`legend_loc = "none"`) when x-axis tick labels already uniquely identify the single plotted variable.

### 1.8 PDF export and rasterization
- Export **transparent vector PDF** at **`dpi = 600`** with `bbox_inches = "tight"`, keeping all text, spines, ticks, curves, boxes, bars, contours, reference lines, and facet strips as crisp vectors.
- **Mandatory heatmap & colorbar rasterization:** For every heatmap figure (including TFRs and categorical matrices), rasterize **both** the 2D heatmap mesh (`mesh.set_rasterized(True)` / `im.set_rasterized(True)`) **and** the colorbar gradient fill (`cbar.solids.set_rasterized(True)`) at **`600 dpi`**. Keep colorbar spines, ticks, tick labels, and title vector.

---

## 2. Fixed specifications by chart type

### Quick-reference matrix (all 6 chart types)

| Chart type | Plotting box (`W × H`, mm) | Visible spines | Primary data encoding | Label edge gaps (`X / Y / Z`, mm) | Legend default | Rasterization (`600 dpi`) |
| --- | --- | --- | --- | --- | --- | --- |
| **Boxplot** | `(6 × n, 25)` | L, B (`0.60 pt`) | NPG `30%` fill, `#333` `0.60 pt` box, median `0.70 pt` (`100%`), mean `1.00 pt` (`75%`), `s=4` outlined dots, paired `#777` `0.45 pt` `α=0.70` | `1.50 / 1.50 / —` | Inside box (or none if x-ticks suffice) | None (pure vector) |
| **Barplot** | `(6 × n, 25)` | L, B (`0.60 pt`) | NPG `75%` fill (`30%` w/ points), `#333` `0.60 pt` border, `#111` `0.60 pt` errorbar (`2.0 pt` cap) | `1.50 / 1.50 / —` | Inside box (when grouped) | None (pure vector) |
| **Lineplot — continuous X (ribbon)** | `(30, 25)` | L, B (`0.60 pt`) | Curve `1.00 pt` NPG + `30%` borderless ribbon + `band_shadows` | `1.50 / 1.50 / —` | Inside box | None (pure vector) |
| **Lineplot — discrete X (error bar)** | `(30, 25)` | L, B (`0.60 pt`) | Line `1.00 pt` NPG + `3.0 pt` outlined markers + `0.60 pt` errorbar (`2.0 pt` cap) | `1.50 / 1.50 / —` | Inside box | None (pure vector) |
| **Heatmap — continuous Y (e.g., TFR)** | `(30, 25)` | L, B, T, R (`0.60 pt`) | `pcolormesh`/`imshow` (`cm.vik` if bidirectional else `viridis`), colorbar `3.0 mm` w / `2.0 mm` pad | `1.50 / 1.50 / 1.50` | None (colorbar encodes Z) | **Heatmap mesh + `cbar.solids`** |
| **Heatmap — discrete Y** | `(30, 25)` | L, B, T, R (`0.60 pt`) | `pcolormesh`/`imshow` on centered row grid (`cm.vik` if bidirectional else `viridis`), colorbar `3.0 mm` w / `2.0 mm` pad | `1.50 / 1.50 / 1.50` | None (colorbar encodes Z) | **Heatmap mesh + `cbar.solids`** |

---

### 2.1 Boxplot

| Parameter | Fixed value |
| --- | --- |
| Plotting box (`boxsize`) | **`(6 × n, 25)` mm**, where `n` is the number of x-axis categories/boxes (e.g., `1 → 6×25`, `2 → 12×25`, `3 → 18×25`, `5 → 30×25` mm) |
| Box geometry | Width **`0.54`** data units, whisker cap width **`0.26`** data units, Tukey whiskers (`1.5 × IQR`), `showfliers = False` |
| Box fill (`zorder = 1`) | Ordered NPG group color, opacity **`0.30`** |
| Paired connecting lines (`zorder = 2`, paired data) | `#777777`, solid `-`, linewidth **`0.45 pt`**, opacity **`0.70`**; each paired unit uses one shared deterministic horizontal offset `dx_i ∈ [-0.14, +0.14]` across conditions so every segment connects exact dot centers with uniform horizontal run `Δx = 1.0` |
| Box outline, whiskers & caps (`zorder = 3`) | **`#333333`**, solid `-`, linewidth **`0.60 pt`** |
| Overlaid points (`zorder = 4`) | Filled circles **`s = 4.0 pt²`** (diameter **`2.0 pt`**), ordered NPG fill, outline **`#222222`** **`0.35 pt`**, opacity **`0.90`**; deterministic horizontal jitter **`±0.16`** (`jitter_width = 0.32`) when unpaired, or shared per-subject offset **`±0.14`** when paired |
| Median line (`zorder = 5`) | **`#111111`**, linewidth **`0.70 pt`**, length **`100%`** of box width (`0.54` data units), `solid_capstyle = "butt"` |
| Mean line (`zorder = 6`) | **`#111111`**, linewidth **`1.00 pt`**, length **`75%`** of box width (`0.405` data units, centered horizontally), `solid_capstyle = "butt"` |
| EMM overlay (when `emm` table provided, `zorder = 5.5–5.6`) | **`#111111`** connecting line **`0.75 pt`**, capless vertical 95% CI line **`1.00 pt`** (`error_bar_cap = 0.0 pt`), centered circular mean marker **`"o"`** (`2.0 pt`, `edgewidth = 0.0 pt`) |
| Statistical brackets (optional) | Flat horizontal bar without vertical legs (`bracket_height_frac = 0.0`), `#000000`, `0.60 pt`; stars `6.0 pt` (`* < 0.05`, `** < 0.01`, `*** < 0.001`), `hide_ns = True` |
| Spines, ticks & x-limits | Left + bottom `0.60 pt`; `xlim = (-0.55, n - 0.45)`; rotate long category tick labels **`30°`** (`ha = "right"`, `rotation_mode = "anchor"`) |
| Typography | `Arial Unicode MS`: axis title `7.0 pt`, strip `7.0 pt bold`, legend `7.0 pt`, ticks `6.0 pt` |
| Label edge gaps | X-title top → x-tick bottom **`1.50 mm`** (`1.40–1.60 mm`); Y-title right → y-tick left **`1.50 mm`** (`1.40–1.60 mm`) |
| Legend & export | Inside plotting box (`7.0 pt`) if secondary grouping exists, else `legend_loc = "none"`; pure vector transparent PDF (`600 dpi`) |

---

### 2.2 Barplot

| Parameter | Fixed value |
| --- | --- |
| Plotting box (`boxsize`) | **`(6 × n, 25)` mm**, where `n` is the total number of x-axis bars (`n = g × k` for `g` groups across `k` categories) |
| Bar geometry | Width **`0.60`** data units (single-series) or **`0.75 / g`** per bar (grouped) |
| Bar fill & strokes (`zorder = 1, 3`) | Ordered NPG fill (`zorder = 1`) at opacity **`0.75`** (**`0.30`** when individual points are overlaid); bar border (`zorder = 3`) **`#333333`** **`0.60 pt`** |
| Overlaid points & paired lines (optional, `zorder = 2, 4`) | Same Style 2 encoding as Boxplot: for paired overlays, connect exact dot centers (`zorder = 2`) with `#777777` **`0.45 pt`** solid lines at opacity **`0.70`** using shared per-subject offsets **`±0.12`**; filled circles (`zorder = 4`) **`s = 4.0 pt²`** (diameter **`2.0 pt`**), NPG fill, `#222222` `0.35 pt` outline, opacity **`0.90`**, deterministic horizontal jitter **`±0.12`** when unpaired |
| Error bars (`zorder = 5`) | Symmetric two-sided (`±`) SEM or 95% CI (stated in caption); **`#111111`**, linewidth **`0.60 pt`**, capsize **`2.0 pt`**, rendered on top |
| Statistical brackets (optional) | Flat horizontal bar without vertical legs (`bracket_height_frac = 0.0`), `#000000`, `0.60 pt`; stars `6.0 pt` (`* < 0.05`, `** < 0.01`, `*** < 0.001`), `hide_ns = True` |
| Baseline, spines, ticks & x-limits | Left + bottom `0.60 pt`; `xlim = (-0.55, n - 0.45)` (single-series centered on `0..n-1`); anchor y-axis at `0` for non-negative metrics, or draw dotted `#404040` `0.60 pt` (`alpha = 0.60`) zero line for signed deltas; rotate long category tick labels **`30°`** (`ha = "right"`, `rotation_mode = "anchor"`) |
| Typography | `Arial Unicode MS`: axis title `7.0 pt`, strip `7.0 pt bold`, legend `7.0 pt`, ticks `6.0 pt` |
| Label edge gaps | X-title top → x-tick bottom **`1.50 mm`** (`1.40–1.60 mm`); Y-title right → y-tick left **`1.50 mm`** (`1.40–1.60 mm`) |
| Legend & export | Inside plotting box (`7.0 pt`) when grouped, else `legend_loc = "none"`; pure vector transparent PDF (`600 dpi`) |

---

### 2.3 Lineplot — continuous x-axis (ribbon version)

| Parameter | Fixed value |
| --- | --- |
| Plotting box (`boxsize`) | **`(30, 25)` mm** |
| Data curves | Ordered NPG palette, linewidth **`1.00 pt`**, solid `-` primary (use dashed `--` / dotted `:` only when encoding a secondary state with the same color) |
| Uncertainty ribbon | SEM or IQR band (stated in caption), same group color at opacity **`0.30`**, `edgecolor = "none"`, drawn below curves (`zorder = 2`) |
| Background shading (`band_shadows` / `vertical_shadows`) | Borderless (`edgecolor = "none"`, `linewidth = 0`) full-height fills (`zorder = 0`): mandatory on spectral frequency axes (`#E5E5E540`..`#68686840`, Section 1.6, alpha `0x40`) and PD gait/turning phase traces + dotted `#404040` (`0.60 pt`, `alpha = 0.60`) guides; no band text overlaid inside shaded spans |
| Significance interval bars (optional) | Inside top of plotting box at axes `y = 0.96`, solid **`1.50 pt`**, `#000000` for single contrast (or stacked downward by **`Δy = 0.04`** in matching NPG colors for multiple contrasts); expand top y-limit headroom as needed and place inside-box legends clear of the top significance bar strip so legend frames never overlap significance bars |
| X-axis scale | Logarithmic frequency axis (`2–75 Hz` or `1–75 Hz`, ticks e.g., `2, 5, 10, 20, 50, 75 Hz`, minor ticks off) or linear continuous time/phase axis |
| Spines & ticks | Left + bottom `0.60 pt`, `grid = False` |
| Typography | `Arial Unicode MS`: axis title `7.0 pt`, strip `7.0 pt bold`, legend `7.0 pt`, ticks `6.0 pt` |
| Label edge gaps | X-title top → x-tick bottom **`1.50 mm`** (`1.40–1.60 mm`); Y-title right → y-tick left **`1.50 mm`** (`1.40–1.60 mm`) |
| Legend & export | Inside plotting box (`7.0 pt`, white `#CCCCCC` `0.60 pt` frame, `alpha = 0.90`) for condition/phase series; for `Region`-coded gait/turning traces, omit the inside-box legend (`legend_loc = "none"`) and display either the single-region top strip (`SNr-STN` / `SNr→STN`) or the horizontal pure-line top-strip legend (`— SNr | — STN`); pure vector transparent PDF (`600 dpi`) |

---

### 2.4 Lineplot — discrete x-axis (error bar version)

| Parameter | Fixed value |
| --- | --- |
| Plotting box (`boxsize`) | **`(30, 25)` mm** (fixed regardless of discrete category count `n`) |
| Connecting lines & markers | Ordered NPG palette; connecting line **`1.00 pt`**; markers `o` (`markersize = 3.0 pt`, `#222222` **`0.35 pt`** outline); use distinct marker shapes (`s`, `^`, `D`) only when distinguishing secondary groups sharing a hue |
| Error bars | SEM or 95% CI (stated in caption); matching series NPG color, linewidth **`0.60 pt`**, capsize **`2.0 pt`** |
| Multi-series overlap control | Apply symmetric horizontal dodge **`±0.08`** data units when multiple series share the same discrete x coordinate |
| Spines, ticks & x-limits | Left + bottom `0.60 pt`; integer tick positions `0, 1, ..., n - 1` with `xlim = (-0.45, n - 0.55)`; rotate long category tick labels **`30°`** (`ha = "right"`, `rotation_mode = "anchor"`); `grid = False` |
| Typography | `Arial Unicode MS`: axis title `7.0 pt`, strip `7.0 pt bold`, legend `7.0 pt`, ticks `6.0 pt` |
| Label edge gaps | X-title top → x-tick bottom **`1.50 mm`** (`1.40–1.60 mm`); Y-title right → y-tick left **`1.50 mm`** (`1.40–1.60 mm`) |
| Legend & export | Inside plotting box (`7.0 pt`, white `#CCCCCC` `0.60 pt` frame, `alpha = 0.90`); pure vector transparent PDF (`600 dpi`) |

---

### 2.5 Heatmap — continuous y-axis (e.g., TFR)

| Parameter | Fixed value |
| --- | --- |
| Plotting box (`boxsize`) | **`(30, 25)` mm** |
| Heatmap mesh & rasterization | `pcolormesh` (preferred for log/non-uniform grids) or `imshow` (uniform grids); **mandatory `mesh.set_rasterized(True)` at `600 dpi`** |
| Colormap & bad mask | Bidirectional (diverging): **`cmcrameri.cm.vik`** (`cm.vik`, `vmode = "sym"`); otherwise: **`viridis`** (`vmode = "auto"` / `"manual"`); `NaN`/masked: `#EFEFEF` |
| Overlays (vector) | Frequency/event reference guides: dotted `:` **`0.60 pt`** locked by colormap — **`#000000` (`alpha = 0.40`)** on `cm.vik`, **`#FFFFFF` (`alpha = 0.60`)** on `viridis`; contours: **`#FFFFFF` `0.60 pt`** (`#000000` `0.60 pt` on light `cm.vik` backgrounds); BAD spans/boundaries kept vector above rasterized mesh |
| Y-axis scale | Logarithmic frequency (`y_log = True`, minor ticks off, e.g., `2, 5, 10, 20, 50, 75 Hz`) or continuous linear axis |
| Colorbar geometry & rasterization | Placed right of rightmost panel (or right strip if present): width **`3.0 mm`**, pad **`2.0 mm`**, height matched to panel grid; **mandatory `cbar.solids.set_rasterized(True)` at `600 dpi`**; 4-spine frame `0.60 pt`, tick labels `6.0 pt`, title `7.0 pt` rotated `90°` |
| Spines & ticks | All four spines visible (`0.60 pt`) on both heatmap panels and colorbar |
| Typography | `Arial Unicode MS`: axis/colorbar titles `7.0 pt`, strips `7.0 pt bold`, axis/colorbar ticks `6.0 pt` |
| Label edge gaps | X-title top → x-tick bottom **`1.50 mm`**; Y-title right → y-tick left **`1.50 mm`**; Z-title left → colorbar-tick right **`1.50 mm`** (all `1.40–1.60 mm`) |
| Export | Transparent vector PDF (`600 dpi`) with rasterized heatmap mesh and colorbar solids and opaque strip backgrounds |

---

### 2.6 Heatmap — discrete y-axis (e.g., band × time or categorical matrix)

The representative medication Burst raster uses the compact colorbar label
`log10(A_burst/A_threshold)`. Both amplitude terms are in volts, so their
ratio is dimensionless. This label fits the existing panel at its native size.

| Parameter | Fixed value |
| --- | --- |
| Plotting box (`boxsize`) | **`(30, 25)` mm** |
| Heatmap mesh & rasterization | `pcolormesh` or `imshow` aligned to integer row centers `0, 1, ..., m - 1` (`ylim = (-0.5, m - 0.5)`, `y_log = False`); **mandatory `mesh.set_rasterized(True)` at `600 dpi`** |
| Colormap & bad mask | Bidirectional (diverging): **`cmcrameri.cm.vik`** (`cm.vik`, `vmode = "sym"`); otherwise: **`viridis`** (`vmode = "auto"` / `"manual"`); `NaN`/masked: `#EFEFEF` |
| Cell dividers, guides & annotations (optional) | Thin vector cell borders: **`#FFFFFF`** **`0.40 pt`** (when enabled); event/time reference guides follow the Section 2.5 colormap rule (`#000000` `0.60 pt` `:` `α = 0.40` on `cm.vik`; `#FFFFFF` `0.60 pt` `:` `α = 0.60` on `viridis`); vector numeric cell labels: **`6.0 pt`** (auto-contrasting `#000000` / `#FFFFFF`) |
| Colorbar geometry & rasterization | Placed right of rightmost panel (or right strip): width **`3.0 mm`**, pad **`2.0 mm`**, height matched to panel grid; **mandatory `cbar.solids.set_rasterized(True)` at `600 dpi`**; 4-spine frame `0.60 pt`, tick labels `6.0 pt`, title `7.0 pt` rotated `90°` |
| Spines & ticks | All four spines visible (`0.60 pt`); y-ticks centered on each discrete row (`0..m-1`), minor ticks off; rotate long x-tick labels **`30°`** (`ha = "right"`, `rotation_mode = "anchor"`) |
| Typography | `Arial Unicode MS`: axis/colorbar titles `7.0 pt`, strips `7.0 pt bold`, axis/colorbar ticks `6.0 pt` |
| Label edge gaps | X-title top → x-tick bottom **`1.50 mm`**; Y-title right → y-tick left **`1.50 mm`**; Z-title left → colorbar-tick right **`1.50 mm`** (all `1.40–1.60 mm`) |
| Export | Transparent vector PDF (`600 dpi`) with rasterized heatmap mesh and colorbar solids and opaque strip backgrounds |

---

## 3. Archived benchmark figure specifications

The frequency-resolved MAE overview uses the seed mean and sample SEM for every metric, including the two PSI bands. Each seed contributes one value after equally weighting Before and After. The SpecParam aperiodic overview uses seed-level median and quartiles after the same within-seed pairing, on the common QC support of the compared fits. Floor MAE is in µV²/Hz and offset MAE is in dB. The SpecParam pre-fit masking points compare contaminated and clean input power at identical frequencies and times. Mask OFF uses centers outside BAD and Mask ON uses retained centers. These three corrections affect their respective benchmark panels.

The sections below record exact replay parameters for previously generated historical benchmark exports so existing scripts and cross-references remain reproducible. All new or refreshed figures follow Sections 1–2 above.

### Alignment panel label spacing

Use a horizontal gap of **1.50 mm** from the right edge of the y-axis title's text box to the leftmost edge of the visible y-axis tick-label text boxes. Measure the gap in the exported PDF and accept **1.40–1.60 mm**. Place the title after laying out the tick labels so the gap accounts for their actual widths. For panels with one shared y-axis title, use the tick labels on the left panel.

### Alignment legends

Place a single shared 7 pt legend inside an open area of one plotting box. Check its rendered frame against the data curves and sample markers, and use shared y-axis limits for paired panels. Label the epoch durations in Line Up Key Events and Stack Trials with `s epoch`. Cue-response reaction times use `s RT`.

### Legacy `lfp_viz` spectral line preset

The archived F1 PSD panels used the M1-tDCS spectral line preset recorded below. (New PD figures replace the legacy palette and outside legend with the ordered NPG palette and inside-box legend in Section 1.)

| Setting | Legacy spectral preset |
| --- | --- |
| Typeface | Arial Unicode MS |
| Type size | Axis labels 7 pt, tick labels 6 pt, facet labels 7 pt, legend 7 pt |
| Stroke widths | Data curves 1.00 pt, axes and ticks 0.60 pt, frequency boundaries 0.60 pt |
| Legacy palette | `#F2000E`, `#0E6AAF`, `#0CA228`, `#E87000`, `#884392` |
| Geometry | 30 × 25 mm per panel, 3 mm gaps when faceted, x/y label offsets of 5/7 mm |
| Axes | Logarithmic frequency axis with a default range of 2–90 Hz, linear dB axis, left and bottom spines, `grid=False` |
| Facet strips | 4.5 mm top and right strips with 2 mm padding, top `#D7E3E0`, right `#E3DCCF`, bold black text |
| Frequency guides | Grey band shading and dotted `#404040` boundaries at 4, 8, 13, 20, 35 and 60 Hz, opacity 0.60 |
| Group summaries | SEM ribbon with opacity 0.30 |
| Legacy legend | Outside right, framed in white with a `#CCCCCC` edge and frame opacity 0.90 |
| Export | PDF, transparent background, 600 dpi for rasterized elements |

The archived historical replay preset above and [configs/viz/sync_validation.yaml](configs/viz/sync_validation.yaml#L36) predate the unified NPG / inside-legend / 1.50 mm edge-gap standard in Sections 1–2 (now implemented as the single source of truth in [viz/defaults.py](viz/defaults.py)).

### F1 PSD calculation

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

### F1 panel settings

Use `visualpaper.plot_double_interaction_series` with one panel level and `n_grid=None` to draw the native frequency bins. Use `boxsize=(30, 25)`, `title=None`, `font_family="Arial Unicode MS"`, `axis_label_fontsize=7` and `tick_label_fontsize=6`. Set the visible spines and major ticks to 0.60 pt, x/y label offsets to 5/7 mm, and data lines to 1.00 pt. Both panels use a logarithmic x-axis from 1 to 200 Hz with ticks at 1, 5, 20, 50 and 200 Hz. The x-axis label is `Frequency (Hz)`.

Use `grid=False`, `show_top_right_axes=False` and `show_ribbon=False`. Set the top strip size to zero and leave vertical guides and band shading unset. Place the 7 pt single-column legend inside the lower-left corner of the absolute PSD panel. Use compact spacing and the `lfp_viz` legend frame with a white face, a rounded `#CCCCCC` edge at 0.60 pt and opacity 0.90.

| Output file | Plotted values | Appearance |
| --- | --- | --- |
| `bandpass_psd.pdf` | Absolute PSD of each FIR output, expressed as `10 * log10(psd * 1e12)` relative to 1 µV²/Hz. | LFP-TensorPipe solid red `#F2000E` and FieldTrip FIR dashed blue `#0E6AAF`. Y label `PSD (dB)`. Limits −32 to 15 dB, ticks −30, −20, −10, 0 and 10. Legend entries `LFP-TensorPipe` and `FieldTrip FIR` use the corresponding line styles. |
| `bandpass_psd_ratio.pdf` | `10 * log10(psd_fieldtrip_fir / psd_tensorpipe)`. Zero dB indicates equal PSD at that frequency. | Solid blue `#0E6AAF` and a dotted 0 dB reference `#404040` at 0.60 pt and opacity 0.60. Center each line of the y label `PSD ratio (dB)\nFieldTrip FIR /\nLFP-TensorPipe` on the vertical midpoint of the plotting box. Set `legend_loc="none"`. Limits −0.01 to 0.06 dB, ticks 0, 0.02, 0.04 and 0.06. |

The caption gives the case, channel, shared analysis interval, multitaper bandwidth, method mapping and ratio direction (FieldTrip FIR divided by LFP-TensorPipe).

The archived mixed-input F1 case adds drift and noise above 200 Hz to evaluate out-of-band attenuation. These PSD panels illustrate agreement on the paired clean input. The replay files beside the panels record the calibrated input and the FieldTrip FIR output.

### F1 time-domain panels

Use the same clean `f1_08 / ch06` input and complete-record FIR outputs as the F1 PSD panels. Extract `[29.750, 30.250) s` on both outputs at 500 Hz. This gives 250 original samples at 2 ms spacing. Express amplitudes and differences in µV.

Use the F1 panel typography, line widths and 30 × 25 mm plotting box. Use `visualpaper.plot_double_interaction_series` with `n_grid=None`, `title=None` and a linear `Time in window (ms)` axis from 0 to 500 ms with ticks at 0, 250 and 500 ms. Export each panel as its own transparent vector PDF.

| Output file | Plotted values and appearance |
| --- | --- |
| `bandpass_waveforms.pdf` | Overlay LFP-TensorPipe in solid red `#F2000E` and FieldTrip FIR in dashed blue `#0E6AAF`. Label the y-axis `Amplitude (µV)`. Use limits −32 to 30 µV and ticks −30, −20, −10, 0, 10, 20 and 30 µV. Place the compact 7 pt legend inside the lower-right corner, using the F1 PSD legend frame. |
| `bandpass_waveform_difference.pdf` | Plot FieldTrip FIR minus LFP-TensorPipe sample by sample in solid blue `#0E6AAF`. Mark zero with a dotted `#404040` line at 0.60 pt and opacity 0.60. Center the three y-label lines `Difference (µV)\nFieldTrip FIR −\nLFP-TensorPipe` on the vertical midpoint of the plotting box. Set `legend_loc="none"`. Use limits −0.08 to +0.08 µV and ticks −0.08, −0.04, 0, 0.04 and 0.08 µV. |

The waveform replay script `plot_bandpass_waveform_panels.py` takes `--repo`, `--benchmark` and `--output`. It shares the FIR input and plot renderer with the PSD replay script.

### F1 frequency-response and sample-alignment panels

Use the F1 typography, 1.00 pt blue data lines (`#0E6AAF`) and 30 × 25 mm plotting box. Use `visualpaper.plot_double_interaction_series` with `n_grid=None`, `title=None` and `legend_loc="none"`. Center each y-label line on the plotting box and export each panel as a separate transparent vector PDF.

| Output file | Plotted values and appearance |
| --- | --- |
| `bandpass_response_error.pdf` | From `filter_f1_response.pkl`, plot the magnitude of the difference between the LFP-TensorPipe response to a centered unit impulse and the group-delay-compensated MNE theoretical response. Use the full 11,941 DFT bins in 1–200 Hz. Label the linear x-axis `Frequency (Hz)` with ticks at 1, 50, 100, 150 and 200 Hz. Label the logarithmic y-axis `Complex response\nerror` with limits `1e-17` to `3e-10` and ticks at `1e-16`, `1e-14`, `1e-12` and `1e-10`. Draw the acceptance threshold from `filter_acceptance.csv` as a dashed `#404040` line at 0.60 pt and opacity 0.60. |
| `bandpass_sample_alignment.pdf` | Compute demeaned normalized cross-correlation of FieldTrip FIR against LFP-TensorPipe over the 28,316-sample (56.632 s) common interior of the clean `f1_08 / ch06` pair. Locate the peak on the full correlation. Plot the 17 integer lags from −8 to +8 with 2 pt filled blue circles joined by a solid line. Label the x-axis `Lag (samples)` with limits −8.5 to 8.5 and ticks −8, −4, 0, 4 and 8. Label the y-axis `Normalized\ncross-correlation` with limits 0.55–1.05 and ticks 0.6, 0.7, 0.8, 0.9 and 1.0. Draw a dotted `#404040` line at zero lag, 0.60 pt and opacity 0.60. |

**Response error caption.** The measured complex response to a centered unit impulse is compared with the MNE theoretical FIR response after group-delay compensation. Across 1–200 Hz, the largest absolute complex error is \(5.54\times10^{-13}\) at 198.95 Hz. The dashed line marks the \(10^{-10}\) acceptance threshold.

**Sample alignment caption.** Demeaned normalized cross-correlation between FieldTrip FIR and LFP-TensorPipe for clean `f1_08 / ch06`. The maximum over the common interior occurs at zero lag. One sample equals 2 ms. In the archived mixed-input F1 tests, the zero-lag counts were 160/160 channel records for LFP-TensorPipe versus the independently centered band-pass of the clean signal, 160/160 for FieldTrip FIR versus that clean reference, and 160/160 for FieldTrip FIR versus LFP-TensorPipe.

The acceptance-panel replay script `plot_bandpass_acceptance_panels.py` takes `--repo`, `--benchmark` and `--output`. It reads the archived impulse response and shares the clean-case FIR input and plot renderer with the PSD and waveform panels.

### F2 input and line-noise removal panels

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

Draw the harmonic markers over all PSD curves in Clean, OFF, ON order. Use each signal's actual PSD at the three harmonic bins for the marker heights. Place the input legend inside the upper-right corner of `line_noise_input_psd.pdf`. Use one shared 7 pt method legend in a single row above the plotting box of `line_noise_sinusoidal_regression_psd.pdf`, with Input, Clean, OFF and ON in order. Show the marker styles alongside the matching line swatches. Export ten unnumbered transparent vector PDFs.

The replay script `plot_line_noise_panels.py` takes `--repo`, `--benchmark` and `--output`. It loads the source realization, recalibrates the background, applies the existing F2 methods and stores the plotted channel's complete waveforms, calibration and sample metadata in `line_noise_example.npz` alongside the PDFs. For styling changes, reuse the saved waveforms and calibration as the render input.

#### F2 combined time-domain and PSD figure (archived)

Export `line_noise_waveforms_psd.pdf` with `visualpaper.plot_triple_interaction_series`. Use two columns, **Time domain** and **PSD**, and five rows in the order Input, Sinusoidal regression, MNE spectrum fit, CleanLine and removePLI. The Input row shows Input and Clean. The four method rows show Input, Clean, OFF and ON. Read the saved `line_noise_example.npz` and use the same samples, spectra, limits, NPG colors, line widths and harmonic markers as the standalone panels.

Use a 30 × 25 mm plotting box in each cell with 12 mm horizontal and 3 mm vertical gaps. Share axes within each column, show x ticks and labels along the bottom row and put a single centered y label beside each column. Use the 4.5 mm top and right facet strips with a 2 mm pad, `#D7E3E0` top fill, `#E3DCCF` right fill and bold 7 pt labels. Use `title=None` and export one transparent vector PDF.

Place one compact 7 pt shared legend in a single horizontal row (`Input`, `Clean`, `OFF`, `ON`) centered below the bottom x-axis labels of the method grid, keeping all harmonic spikes unobstructed. Include the harmonic marker symbols and the line swatches.

Render with `plot_line_noise_grid.py` using `--repo`, `--example` and `--output`. The example path is the archived `line_noise_example.npz` and the output path is the combined PDF.

Export `line_noise_method_waveforms_psd.pdf` with `--methods-only` and `--removepli-waveforms removepli_entered_frequency_waveforms.npz`. Use four method rows with Input, Clean, OFF and ON in both the time-domain and PSD panels. Keep the 30 × 25 mm plotting boxes and the 2 × 2 legend inside the Sinusoidal regression PSD box. The companion file supplies the two removePLI outputs for the same example, generated on the complete eight-channel input with Start at entered frequency at 50 Hz. The five-row figure uses the original example file.

#### F2 descriptive statistics (archived)

Export `line_noise_statistics.pdf` with top strips **Signal RMSE** and **Line-band error** and the four method rows used in the waveform figure. Use the 20 archived 60 s stationary +20 dB realizations and calibrate each clean channel to 8 µV RMS over 1–100 Hz before adding its scaled line-noise waveform. Use `limit_over_subtraction` OFF and ON on each complete eight-channel record. For removePLI, use Start at entered frequency at 50 Hz. Reuse the paired `nominal` results from `removepli_start_frequency_comparison.csv` for the 20 seeds. Report descriptive statistics for these inputs.

| Metric column | Seed-level value |
| --- | --- |
| Subtraction RMSE | Compute the full-record RMS of `y − s` in µV in each channel and average the eight channel RMSEs. Here `s` is Clean and `y` is the plotted setting's output. For Input, the waveform error equals the injected line noise. |
| Line-band power error | For each channel at 50, 100 and 150 Hz, integrate the 1 Hz multitaper PSD of the plotted signal and its matched Clean waveform over ±1.5 Hz around the target. Compute `10 log10(P_signal / P_clean)`, take the absolute value, and average equally across the three targets and eight channels. Use the contaminated signal for Input. Zero dB indicates equal band power. Label the y-axis `Absolute error vs Clean (dB)`. |

Draw boxplots with median and interquartile range, Tukey whiskers and 20 horizontally jittered seed points per setting. Use the setting order **Input, OFF, ON** and the first three NPG colors `#E64B35`, `#4DBBD5` and `#00A087`. Use 25% box fill, 0.60 pt outlines and 2 pt seed markers. Each model has the same Input baseline. Use `visualpaper.plot_triple_interaction_scalar` for the fixed box geometry and facet strips. Use 18 × 25 mm plotting boxes for the statistics. Match the waveform figure's gaps, typography and shared column labels. Use common y limits within each metric column and print setting labels on the bottom row. Export one transparent vector PDF with the two metrics and their descriptive distributions.

The script `plot_line_noise_statistics.py` takes `--repo`, `--benchmark` and `--output`. It writes the seed-level values used to plot the figure to `line_noise_statistics.csv`.

### F4 implementation equivalence error

Export `implementation_error.pdf` using `visualpaper.plot_single_effect_scalar`, with one box and 20 seed points in the order **MNE**, **CleanLine**, **removePLI**. Generate 20 independent records at 500 Hz with 8 channels and 60 s per channel. Calibrate each clean channel to 8 µV RMS over 1–100 Hz before adding the F4 sinusoids at 50, 100 and 150 Hz with respective peak amplitudes of 30, 15 and 10 µV. Feed the same floating-point input to LFP-TensorPipe and its reference for each check. Use the original F4 reference modes and tolerances.

For each seed, pool all valid compared samples and channels by taking the maximum absolute difference in V. The MNE point takes the maximum across `bp_notch_continuous`, `isolated_no_annotations`, `isolated_segments` and `mne_spectrum_fit`. The CleanLine and removePLI points use their corresponding original MATLAB oracle rows. Record the selected checks and seed identifiers in `implementation_error_checks.csv`.

Use an **18 × 25 mm** plotting box, Arial Unicode MS, a 7 pt axis label, 6 pt ticks and 0.60 pt visible axes and ticks. Label the y-axis `Max. abs. error (V)`. Angle the method tick labels to fit the narrow box. Use Tukey whiskers, 25% box fill, 0.60 pt outlines and 2 pt points with horizontal jitter. Assign the NPG colors `#E64B35`, `#4DBBD5` and `#00A087`. Draw a symmetric logarithmic y-axis with a linear threshold of `1e-18 V` and ticks at 0 V and the relevant positive decades. Leave clearance around the zero value. Exact matches are plotted at 0 V. Use `title=None`, `legend_loc="none"` and export a transparent vector PDF.

**Caption.** Each point is the maximum absolute pointwise difference in a different 60 s, eight-channel simulation at 500 Hz. Direct MNE waveform comparisons require 0 V. The original MATLAB CleanLine and removePLI comparisons use a tolerance of \(10^{-13}\) V. CleanLine uses the upstream bin-rounded frequency mode and removePLI uses the original MATLAB initialization. The boxes summarize the distributions across seeds.

Use `run_implementation_equivalence.py` to prepare the 20 inputs and score the archived reference runner's outputs. Render with `plot_implementation_error.py` using `--repo`, `--results` and `--output`. The results path is `implementation_error_checks.csv`.

### Sync heatmap settings

The drift–duration heatmap and estimator comparison heatmap both use the publication heatmap layout in `visualpaper.py`. Read the archived S2 and T1 grids for a style refresh. These two heatmaps use the `style.heatmap` settings for typography, strip backgrounds and contour width. [Sync visualization configuration](configs/viz/sync_validation.yaml#L42)

| Setting | Parameter |
| --- | --- |
| Typography | Arial Unicode MS. Axis and facet labels 7 pt, ticks 6 pt. |
| Panel geometry | 30 × 25 mm plotting area per panel. Gaps 3 mm. Drift–duration grid 4 columns by 2 rows. Estimator comparison grid 3 columns by 2 rows. |
| Facet strips | 4.5 mm top and right strips, 2 mm padding. Top `#D7E3E0`, right `#E3DCCF`. |
| Axes and guides | Linear drift and duration axes, 0.60 pt panel lines and ticks. White 0.60 pt contours at 5, 20 and 100 ms. |
| Color encoding | Viridis with the logarithmic error scale and a shared colorbar in ms. |
| Export | One PDF per heatmap grid with rasterized heatmap mesh and colorbar solids (600 dpi). Render the tutorial PNG from its PDF on a white background at 300 dpi so the axis labels remain legible across tutorial themes. |

| Heatmap | Tutorial asset |
| --- | --- |
| Clock drift and recording duration | `docs/assets/app-tutorial/sync-drift-heatmap.png` |
| Estimator comparison | `docs/assets/app-tutorial/sync-estimator-comparison-heatmap.png` |

### Streamlined deduplicated benchmark panels (Main Fig. 5 & Supp. Figs. S5–S8, S10, S16–S18)

All newly added or refreshed panels below follow Sections 1–2 (`Arial Unicode MS`, `7.0 pt` titles/strips/legends, `6.0 pt` ticks, `0.60 pt` spines, `1.50 mm` edge-to-edge label gaps, ordered NPG palette, transparent vector PDF at `600 dpi`):

| Output file | Target figure | Specification |
| --- | --- | --- |
| `build_tensor/synthetic_overview/figures/fig5_fir_notch_compact.pdf` | Main Fig. 5B | 1×2 `30 × 25 mm` boxes (`12.5 mm` gap, matching Fig. 5A width) on archived `line_noise_example.npz` (`f2_60_stationary_20_00`, `ch01`, `500 Hz`), showing `Input`, `Clean`, and LFP-TensorPipe pure zero-phase FIR notch (`50/100/150 Hz`, `notch_widths = 1.0 Hz`) in `Time domain` (`0–100 ms`, `−20..20 µV`) and `PSD` (`1–200 Hz`, `−50..20 dB`) with harmonic markers at `50/100/150 Hz`. |
| `build_tensor/synthetic_overview/figures/fig5_representative_curves.pdf` | Main Fig. 5D | 2×4 `20.2 × 13.5 mm` boxes (`Before`/`After` × `Raw Power (dB)`, `Coherence`, `|ImCoh|`, `TRGC`) at `Multitaper 5 s, P = 6` (`Analytic truth`, `LFP-TensorPipe`, `FieldTrip`), eliminating overlap with Supp. Fig. S5A–B and Supp. Fig. S7A. Main Fig. 5 panel labels place the all-6-kernel MAE panel as `E` (adjacent to `D`) and the `Total power` BAD-masking heatmap as `F`. |
| `build_tensor/synthetic_overview/figures/synthetic_overview_steady_mt5s_p6_remaining6.pdf` | Supp. Fig. S5A | 2×6 `19.5 × 16.5 mm` boxes (`8.5 × 3.8 mm` gap, `~176 mm` wide matching Supp. Fig. S5B) showing `Before`/`After` steady-state values at `Multitaper 5 s, P = 6` for the six metrics omitted from Main Fig. 5D (`Periodic (dB)`, `PLV`, `ciPLV*`, `PLI*`, `wPLI`, `PSI`; `Analytic truth`, `LFP-TensorPipe`, `FieldTrip / Brainstorm*`). Paired with Supp. Fig. S5B (`synthetic_overview_steady_morlet_0p3s.pdf`, all 10 metrics at `Morlet 0.3 s`), replacing the redundant full-TFR seed MAE boxplots; Supp. Fig. S6 retains solely the single-panel frequency-resolved steady-state MAE grid (`synthetic_overview_frequency_mae_canonical.pdf`). |
| `build_tensor/synthetic_overview/figures/synthetic_overview_specparam_modes_periodic.pdf` | Supp. Fig. S7A | 2×2 `30.0 × 22.0 mm` boxes (`Before`/`After` × `knee`, `fixed_floor`) at `Multitaper 5 s, P = 6` (`Analytic truth`, `LFP-TensorPipe`, `FieldTrip`), omitting the duplicate `fixed` column already displayed as `Periodic (dB)` in Supp. Fig. S5A. |
| `build_tensor/synthetic_overview/figures/synthetic_overview_specparam_smoothing_psd.pdf` | Supp. Fig. S8A | 2×4 `27.0 × 20.0 mm` boxes (`Before`/`After` × `Morlet 0.3 s`, `Morlet 5.0 s`, `MT 0.3 s, P=4`, `MT 5.0 s, P=4`) comparing `Analytic truth` against `No smoothing`, `Frequency only`, `Time only`, and `Frequency + time` (`2–95 Hz` log axis with `band_shadows`, shared `−0.8..12.5 dB` y-axis). |
| `build_tensor/synthetic_overview/figures/synthetic_overview_specparam_smoothing_recovery.pdf` | Supp. Fig. S8B | 1×5 `23.0 × 23.0 mm` discrete-X `median ± IQR` errorbar grid across 20 seeds (`Within-seed prefit SD`, `Steady MAE`, `β MAE`, `Dual-peak hit`, `QC retained`) over `None / Freq / Time / Freq+Time` for the 4 kernels. |
| `build_tensor/synthetic_overview/figures/synthetic_overview_specparam_smoothing_tradeoff.pdf` | Supp. Fig. S8C | 1×4 `29.0 × 23.0 mm` discrete-X `median ± IQR` errorbar grid across 20 seeds (`Peak width bias`, `Valley depth loss`, `t₅₀ bias`, `10–90% broaden.`) with dotted zero reference lines and shared 4-kernel legend. |
| `build_tensor/masking/burst/figures/burst_<method>_bad_leakage.pdf` & `burst_<method>_edge_guard.pdf` | Supp. Fig. S10E–F | Distinct top facet strip labels (`BAD leakage (<method>)` and `Edge guard (<method>)`) replacing ambiguous identical `<method>` headers. |
| `rereference/figures/fig0a_case_ecg_examples.pdf` | Supp. Fig. S16A | 2×2 `68.0 × 26.0 mm` within-vendor SceneRay waveform grid (`Case Orig` vs `Case→Bip` × `ECG cancelled` [`sub-Sceneray1/r4_case`, `20–30 s`] and `ECG residual` [`sub-Sceneray2/r3_case`, pre-SVD `filter`, `20–30 s`]), plotting 4 representative channels (`1_C, 2_C, 3_C, 12_C` and `1_2, 2_3, 2_4, 10_12`) in ordered NPG colors with per-column µV scale bars (`200 µV` / `50 µV`). |
| `rereference/figures/fig0b_case_emg_waveforms.pdf` | Supp. Fig. S16B | 2×2 `68.0 × 24.0 mm` within-vendor SceneRay waveform grid (`Isolated EMG burst` [`sub-Sceneray1/r4_case`, `7–15 s`, burst `9–13 s`] and `Multi-burst EMG` [`sub-Sceneray3/r4_case`, `29–40 s`, burst `31–38 s`] × `Case Orig` and `Case→Bip`), plotting the same 4 representative channels with shaded EMG burst spans and per-row µV scale bars (`100 µV` / `50 µV`). |
| `rereference/figures/fig0c_case_emg_spectrograms.pdf` | Supp. Fig. S16C | 2×2 `68.0 × 20.0 mm` channel-mean `1–200 Hz` spectrogram grid (`viridis`, 600 dpi rasterized mesh and shared `3.0 mm` colorbar, white dotted burst-window guides at `9–13 s` and `31–38 s`), column-aligned beneath Supp. Fig. S16B for `Case Orig` and `Case→Bip`. |
| `rereference/figures/fig2_spectral_profiles_and_specparam.pdf` | Supp. Fig. S17A | 2×4 `28.0 × 22.0 mm` spectral profiles (`Raw Power` / `Periodic`) ordered `Sceneray1 (10_11)`, `Sceneray2 (2_4)`, `Sceneray3 (1_2)`, `PINS4 (5_7)` (PINS4 placed in the last column). |
| `rereference/figures/fig3_spectral_floor_and_agreement.pdf` | Supp. Fig. S17B–E | 1×4 `28.0 × 23.0 mm` deduplicated re-referencing quantitative row (`55–75 Hz noise floor` [B], `Raw PSD r (4–40 Hz)` [C], `Periodic r (4–40 Hz)` [D], `Raw β shift` [E]), omitting the 4 subpanels shown in Main Fig. 6B–E, with `30°` `rotation_mode = "anchor"` x-ticks on Panel B and independent panel labels `B–E`. |
| `rereference/figures/fig6_reref_spectral_summary.pdf` | Main Fig. 6B–E | 2×2 `28.0 × 22.0 mm` (`15.0 × 15.8 mm` gap) homogeneous re-referencing summary placed left of Fig. 6F: `BAD & ECG-SVD` [B] (`30°` `rotation_mode = "anchor"` x-ticks, top `SVD\n<k>/8` callouts at `y = 40.8%` over `−1.8..46.5%`), `55–75 Hz floor shift` [C], `Periodic β shift` [D], and `β contact ranking` [E] (`Top-1\n<k>/<n>` badges), with a shared 2-row bottom legend. |
| `rereference/figures/fig6_reref_connectivity_summary.pdf` | Main Fig. 6F | 2×2 `27.5 × 25.4 mm` (`11.0 × 5.5 mm` gap) connectivity summary placed right of Fig. 6B–E (`Coherence`, `|ImCoh|` columns × `Cross-Hemi`, `Within-Hemi` rows) with shared y-label `β connectivity`, bottom-row `30°` `rotation_mode = "anchor"` x-ticks, and a compact 2-row bottom legend. |
| `rereference/figures/fig5_connectivity_spectra.pdf` | Supp. Fig. S18A | 2×2 `44.0 × 22.0 mm` (`14.0 × 5.5 mm` gap) pooled all-4-subject (`n = 8` records/montage) frequency-resolved connectivity curves (`Coherence`, `|ImCoh|` columns × `Cross-Hemi`, `Within-Hemi` rows; 2–75 Hz log frequency axis with 6-band shading and Mean ± SEM ribbons). |
| `rereference/figures/fig4_connectivity_reference_and_zerolag.pdf` | Supp. Fig. S18B | 2×4 `26.0 × 22.0 mm` deduplicated undirected connectivity grid ordered `PLV`, `PLI`, `ciPLV`, `wPLI` × `Cross-Hemi`/`Within-Hemi` with shared y-label `β connectivity` and `30°` `rotation_mode = "anchor"` x-ticks (Supp. Fig. S18 omits PSI Panel C). |
| `rereference/figures/fig6_burst_stability.pdf` | Supp. Fig. S19 | 2×3 `28.0 × 23.0 mm` burst stability grid (`Burst rate (Hz)`, `Mean duration (ms)`, `Occupancy (%)` × `low-β`, `high-β` right strips without frequency ranges) with `30°` `rotation_mode = "anchor"` x-ticks. |
| `rereference/figures/fig5_trgc_directed.pdf` | Supp. Fig. S18D | 1×4 `28.0 × 23.0 mm` directed TRGC stability row (`Cross-Hemi |TRGC|`, `Within-Hemi |TRGC|`, `Within-Hemi TRGC MAE`, `Within-Hemi TRGC sign`) across the 6 canonical frequency bands (`Multitaper 5 s, P = 6`, `2–75 Hz @ 0.5 Hz`, `gc_lag_ms = 100`, `round_ms = 50`) matching `fig5_psi_directed.pdf` with `30°` `rotation_mode = "anchor"` x-ticks. |
| `build_tensor/clinical/figures/overview/clinical_overview_{beta_agreement,mae,frequency_mae}_{morlet_0p3s,multitaper_5s_p6}.pdf` | Main Fig. 6A & Supp. Figs. S13–S15 | Unified Brainstorm comparator asterisk convention matching Main Fig. 5E and Supp. Figs. S5–S6: top strips use `ciPLV*` / `PLI*` (and `ciPLV* (β)` / `PLI* (β)` in beta-agreement scatter grids), and scatter x-axis titles use `Comparator (FieldTrip / Brainstorm*)`, preserving identical panel geometry and PDF bounding boxes. |
