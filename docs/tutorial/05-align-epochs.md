---
---

# 05\. Align Epochs & Epoch Inspector (All 5 Paradigms)

[← 04. Build Tensor](04-build-tensor.md) · [Tutorial Index](../APP_TUTORIAL.md) · [Next: 06. Extract Features & Feature Showcase →](06-extract-features.md)

Click **Stages → Align Epochs**. This stage warps or segments all 12 tensor outputs (`raw_power`, `periodic`, `aperiodic`, `coherence`, `imcoh_abs`, `plv`, `ciplv`, `pli`, `wpli`, `trgc`, `psi`, `burst`) into trial-aligned epochs, lets you run automated and visual epoch quality control in **Epoch Inspector**, and merges anatomical labels from **Localize** upon **Finish**.

## 1. Create the Five Analysis Trials

Verify that the bottom-right status line reads **`Merge Location Info: Ready · Lead-DBS`** (green, confirming that Localize is up to date). Click **`+`** under **Trials** five times to create all five paradigms:

- `cycle-l`
- `turn`
- `turn-stack`
- `walk`
- `stand`

![Align Epochs pre-run window with 5 created trials and Merge Location Info Ready](../assets/app-tutorial/23-align-pre-run.png)

## 2. Configure Method & Parameters Across All 4 Warp Engines

Select each trial in **Trials**, pick its alignment method in **Method + Params**, and click **Params** to configure it. The four methods differ in how they cut the continuous tensors into trials and in what the trial's time axis means:

| Method | One trial is… | Time axis | Stretches time? | Typical use |
|---|---|---|---|---|
| **Line Up Key Events** (`linear_warper`) | One cycle from a start event to the next end event, with key events in between | `0–100%` | Yes, piece by piece between key events | Repeating movements with fixed phases, such as gait cycles |
| **Clip Around Event** (`pad_warper`) | A window around an event's start joined to a window around its end | Seconds | No | Activity at the start and end of events whose length varies |
| **Stack Trials** (`stack_warper`) | One whole event | `0–100%` | Yes, evenly from start to end | Comparing the course of whole events of different length |
| **Stitch Trials** (`concat_warper`) | All matching events joined into one long trial | `0–100%` of the joined trial | No (only the gaps are removed) | The average activity of a condition, such as walking or standing |

Some settings appear in several methods:
- **drop bad/edge** discards any trial that overlaps a `BAD` or `EDGE` annotation. For Stitch Trials it discards the overlapping segment.
- The **duration** limits skip events or cycles that are too short or too long.
- **sample rate** sets how many points each trial gets. It counts points per % for Line Up Key Events and Stack Trials, and points per second for Clip Around Event and Stitch Trials.

### Paradigm 1: `cycle-l` — Line Up Key Events (`linear_warper`)

**How it works:**
- Each trial runs from one `strike_L` to the next `strike_L`. The key events in between (`off_R`, `strike_R`, `off_L`) must each appear once, in this order.
- With **linear warp** checked, time is stretched piece by piece so that every key event lands exactly on its target percent. For example, `strike_R` is always at `50%`, which lines up the gait phases across faster and slower cycles. With it unchecked, the whole cycle is stretched evenly and key events fall where they naturally occur.
- **percent tolerance** rejects a cycle when a key event lies more than that many percentage points from its target. Here, `strike_R` must fall between `40%` and `60%`, which filters out stumbles and missed steps.
- **epoch duration** rejects cycles shorter than `0.6 s` or longer than `2.0 s`.

Settings: five anchors (`0% strike_L`, `18% off_R`, `50% strike_R`, `68% off_L`, `100% strike_L`), `sample rate = 5 n/%`, `epoch duration = 0.6–2.0 s`, `linear warp = checked`, `percent tolerance = 10`, and `drop bad/edge = checked` (cycles overlapping `BAD_motion` are excluded):

![Align Epochs Params for cycle-l using Line Up Key Events](../assets/app-tutorial/24a-align-params-cycle-l-linear.png)

### Paradigm 2: `turn` — Clip Around Event (`pad_warper`)

**How it works:**
- For each `turn_L`, the method takes two windows: one around the turn's start (from `pad left` before the onset to `anno left` after it), and one around its end (from `anno right` before the offset to `pad right` after it). It then joins them.
- Time is not stretched, so the axis stays in real seconds.
- With `0.5 s` for each setting, every trial is `2.0 s` long: `0–1 s` covers the turn onset and `1–2 s` covers the turn end. For turns longer than `1 s`, the middle of the turn is left out.
- `duration = 1–10 s` keeps only turns long enough that the two windows do not overlap.

Settings: `pad left = 0.5 s`, `anno left = 0.5 s`, `anno right = 0.5 s`, `pad right = 0.5 s`, `duration = 1–10 s`, `sample rate = 50 Hz`, `drop bad/edge = checked`. Because the axis is in real seconds (`0.0–2.0 s`), Chapter 06 configures the **Extract Features** phases directly in **Absolute time (s)**:

![Align Epochs Params for turn using Clip Around Event](../assets/app-tutorial/24b-align-params-turn-pad.png)

### Paradigm 3: `turn-stack` — Stack Trials (`stack_warper`)

**How it works:** each `turn_L` becomes one trial, stretched evenly from its start (`0%`) to its end (`100%`). A 1.2 s turn and a 6 s turn therefore fill the same axis. This is Line Up Key Events with only a start and an end event.

Settings: `duration = 1–10 s`, `sample rate = 5 n/%`, `drop bad/edge = checked`:

![Align Epochs Params for turn-stack using Stack Trials](../assets/app-tutorial/24c-align-params-turn-stack.png)

### Paradigm 4: `walk` — Stitch Trials (`concat_warper`)

**How it works:**
- All `walk` segments are joined end to end into a single trial (`74.036 s` here), and the time between them is removed.
- Time is not stretched, and values are never blended across a join.
- With **drop bad/edge** checked, any lap that overlaps `BAD`/`EDGE` is removed whole. With it unchecked, the lap is kept and only its masked values stay empty (NaN).

Settings: `sample rate = 50 Hz`, `drop bad/edge = unchecked`, so the lap containing `BAD_motion` is kept with that span masked:

![Align Epochs Params for walk using Stitch Trials](../assets/app-tutorial/24d-align-params-walk-concat.png)

### Paradigm 5: `stand` — Stitch Trials (`concat_warper`)

Stitches the pre-walk and post-walk quiet standing segments into one trial, the same way as `walk` (`annotations = stand`, `sample rate = 50 Hz`, `drop bad/edge = unchecked`):

![Align Epochs Params for stand using Stitch Trials](../assets/app-tutorial/24e-align-params-stand-concat.png)

### Not Used in This Demo: Line Up Key Events — Cue-Response Mode

**Line Up Key Events** has a second **Alignment mode**, `Cue-response`, for tasks where each trial is a stimulus followed by a reaction. Examples are a reaction-time task (a go signal, then a button press) or a cued movement (a cue, then movement onset). The demo's gait recording has no such pairs, so it is not used here.

**How it works:**
- In the Params dialog, set **Alignment mode** = `Cue-response`.
- Build the pair table:
  - Each row pairs one cue annotation with one response annotation, chosen with **Cue label** and **Response label**, using **Add pair**, **Update selected**, and **Remove selected**.
  - Each label must identify exactly one annotation in the record, so every trial needs its own labels (for example `cue_01` / `resp_01`, `cue_02` / `resp_02`).
  - The table shows each pair's **Cue (s)**, **Response (s)**, and reaction time **RT (s)**.
  - If a label matches more than one annotation, or a response comes before its cue, the run stops with an error.
- Each trial runs from **Pre-cue duration** before the cue to **Post-response duration** after the response.
- Real time is kept before the cue and after the response. Only the stretch from cue to response is compressed or stretched to **Target response time**, so every response lands at the same point on the trial's time axis.
- **Response-time tolerance** (optional) excludes trials whose reaction time differs from the target by more than this amount. Leave it blank to keep every trial.
- The time axis is in seconds, from `0` to pre-cue + target response + post-response, and **sample rate** is in aligned Hz. **Extract Features** can therefore use **Absolute time (s)**.
- **drop bad/edge** discards a trial when any part of its window overlaps a `BAD` or `EDGE` annotation.

**Example:**
- Settings: `Pre-cue duration = 1.0 s`, `Target response time = 0.5 s`, `Response-time tolerance = 0.2 s`, and `Post-response duration = 1.0 s`.
- Every trial is then `2.5 s` long, with the cue at `1.0 s` and the response at `1.5 s`.
- Trials with reaction times from `0.3` to `0.7 s` are kept, and their cue-to-response stretch is scaled to `0.5 s`.

**How it differs from Clip Around Event:** both give a time axis in seconds. Clip Around Event uses the start and end of one annotation and never stretches time. Cue-response uses two separate annotations and lines up the response.

## 3. Run, Inspect QC, Preview & Finish (`cycle-l`)

With `cycle-l` selected:

1. Click **Method + Params → Align Epochs**.
   - **Observed result**: `58` left-initiated gait cycles are generated, ranging from `1.008` to `1.412 s`. Cycles overlapping the `1.8 s` `BAD_motion` stumble are excluded automatically.
   - **Indicator transition**: **Method + Params** turns **green**, while **Epoch Inspector** and the **Align Epochs** stage button turn **yellow** to show that aligned candidate epochs exist and are awaiting inspection + **Finish**:

![cycle-l post-run state with Method green and Epoch Inspector yellow](../assets/app-tutorial/25a-align-cycle-l-post-run-pending.png)

2. Click **Epoch Inspector → Advance** to review or customize automated QC rules. The default scheme flags any epoch violating either **Rule A** (`Preprocessed Signal`, `MAD > 6`) or **Rule B** (`Preprocessed Signal`, `Valid coverage < 80%`) via `A OR B`:

![Epoch Inspector QC Advance dialog](../assets/app-tutorial/25b-align-epoch-qc-dialog.png)

3. Close QC Advance and click **Run QC**. On `sub-001 / gait`, QC evaluates all 58 cycles and reports **`4/58 flagged, 0 not assessable`**.
4. Click **View: flagged** to mark the 4 flagged epochs in the **View** column (without altering **Include**), then click **Preview** to open the 4-panel **Epoch Inspector · Preview** dialog:
   - Top-left: mean of **View unchecked** (`54` epochs)
   - Top-right: mean of **View checked** (`4` flagged epochs)
   - Bottom-left: **Unchecked − checked** difference curve
   - Bottom-right: scrollable per-epoch **Epoch deviation** heatmap (double-click any epoch row to inspect its native waveform)

![Epoch Inspector 4-panel Preview comparing unchecked vs flagged epochs](../assets/app-tutorial/25c-align-epoch-preview-dialog.png)

5. Close **Preview** and click **Epoch Inspector → Finish** (optionally clicking **Exclude flagged** first if you want to drop flagged cycles from **Include**).
   - **Stage unlock**: **Epoch Inspector** turns **green**, **Align Epochs** turns **green**, **Extract Features** unlocks, and the status bar confirms **`Finish OK: Finish completed. Saved 12 raw table(s). Merge Location Info: Ready.`**

![cycle-l finished green unlocking Extract Features](../assets/app-tutorial/25d-align-cycle-l-finish-green.png)

6. Export `cycle-l`'s alignment config via **Method + Params → Configs → Export Configs...** (`/Volumes/Data/demo/dataset/configs/align/lfptensorpipe_alignment_cycle-l_config.json`).

## 4. Run & Finish the Remaining 4 Paradigms

Repeat **Align Epochs** → **Finish** → **Configs → Export Configs...** for `turn`, `turn-stack`, `walk`, and `stand`. Every paradigm merges Lead-DBS region metadata and writes 12 raw tables (`raw_power`, `periodic`, `aperiodic`, 6 undirected connectivity metrics, `trgc`, `psi`, `burst`):

- **`turn`** (`3` epochs, fixed `2.000 s` duration via Clip Around Event):

![turn finished green showing 3 fixed 2.000 s epochs](../assets/app-tutorial/26a-align-turn-finish-green.png)

- **`turn-stack`** (`3` epochs, `4.053 s`, `3.881 s`, `3.076 s` stacked via Stack Trials):

![turn-stack finished green showing 3 stacked turn epochs](../assets/app-tutorial/26b-align-turn-stack-finish-green.png)

- **`walk`** (`1` stitched epoch, `74.036 s` total duration via Stitch Trials):

![walk finished green showing 74.036 s continuous walk epoch](../assets/app-tutorial/26c-align-walk-finish-green.png)

- **`stand`** (`1` stitched epoch, `21.681 s` total duration via Stitch Trials):

![stand finished green showing 21.681 s continuous stand epoch](../assets/app-tutorial/26d-align-stand-finish-green.png)

---

[← 04. Build Tensor (All 11 Metrics)](04-build-tensor.md) · [Next: 06. Extract Features & Feature Showcase →](06-extract-features.md)
