---
---

# 05\. Align Epochs & Epoch Inspector Controls

[← 04. Build Tensor](04-build-tensor.md) · [Control Reference Index](../APP_CONTROL_REFERENCE.md) · [Next: 06. Extract Features & Plotting →](06-extract-features.md)

Align Epochs cuts the Build Tensor results into epochs (for example one gait cycle, one turn, or one cue and response) and puts every epoch on the same time axis. The epochs are defined by the annotations you made in Preprocess. Each **trial** is one named way of cutting the record, with its own method and settings. You then review the epochs in the **Epoch Inspector**, choose which ones to keep, and click **Finish** to build the tables that Extract Features uses.

Values in parentheses in the tables below are the built-in defaults.

## 1. Align Epochs Panel

![Align Epochs panel](../assets/app-control-reference/controlref-basic-align-epochs.png)

### Trials

| Control | Values (default) | What it does |
|---|---|---|
| **Trials** list | The record's trials | Selects the trial shown in this panel. The same trial is selected in **Extract Features** |
| **+** | Trial name | Creates a trial. Its folder name is the name in lower case, with spaces and other symbols changed to `-` (for example `Turn Left` → `turn-left`); `-2`, `-3`, … is added if the name is taken. A new trial starts with **Stack Trials** |
| **-** | — | Deletes the selected trial, after a confirmation, together with its Align Epochs and Extract Features results for this record |

### Method + Params

| Control | Values (default) | What it does |
|---|---|---|
| Indicator light | `gray` / `yellow` / `green` | `gray` = not run with the current settings; `yellow` = the result is out of date or the last run failed; `green` = the result matches the current settings |
| Method | `Line Up Key Events`, `Clip Around Event`, `Stack Trials`, `Stitch Trials` | How epochs are cut (section 2). Hover over a method for a short description. Each method keeps its own settings, so switching back and forth loses nothing |
| **Params** | — | Opens **Align Epochs Params** for the selected method (section 2) |
| **Configs** → **Import Configs…** / **Export Configs…** | JSON file | Loads / saves this trial's method and settings. Before an import is applied, a message lists anything that had to be adjusted for this record (for example labels it does not have) and asks you to confirm |
| **Align Epochs** | — | Cuts and aligns the epochs for every Build Tensor metric that is up to date. Requires a green Build Tensor |

When you run **Align Epochs**, the new result files are first written under short temporary names in the same folder, and the previous results are replaced only when the complete new set is ready. The temporary names are kept short because Windows limits how long a file path can be.

### Epoch Inspector

| Control | Values (default) | What it does |
|---|---|---|
| Indicator light | `gray` / `yellow` / `green` | `gray` = not finished; `yellow` = the finished tables are out of date, the last **Finish** failed, or **Include** changed since then; `green` = the tables match the current **Include** selection |
| **Run QC** | — | Checks every epoch with the QC rules (section 3). Flagged epochs turn red in the **Epoch list**; hover over a red row to see which rule flagged it and where. The status bar shows how many epochs were flagged and how many could not be checked. Hover over the button to see whether the QC result is current |
| **Advance** | — | Opens **QC Advance** to edit the QC rules (section 3) |
| **Import Configs…** / **Export Configs…** | JSON file (`epoch_qc.json`) | Loads / saves the QC rules. An imported file opens in **QC Advance** for review before it is used |
| **View: flagged** | — | Checks **View** for exactly the flagged epochs. Available after **Run QC** |
| **Exclude flagged** | — | Unchecks **Include** for the flagged epochs and keeps the QC result as the reason. Available after **Run QC** |
| **Select all Include** / **Clear all Include** | — | Checks / unchecks **Include** for every epoch |
| **Select all View** / **Clear all View** | — | Checks / unchecks **View** for every epoch |
| **Preview** | — | Opens **Preview**, which compares the epochs with **View** checked against those without (section 4) |
| **Finish** | — | Builds the trial tables from the epochs with **Include** checked. Needs a green **Method + Params** and at least one included epoch. If **Merge Location Info** is `Ready`, the region columns from Localize are added |

### Epoch List

| Column / Control | Values (default) | What it does |
|---|---|---|
| **Include** | Checked / unchecked (checked) | The epoch is used by **Finish** |
| **Epoch** | `<number> · <label>` | The epoch number and the annotation it came from. Double-click to see its preprocessed signal |
| **Duration** | Seconds | The epoch's real length before alignment. Double-click to see its signal |
| **View** | Checked / unchecked (unchecked) | Puts the epoch in the "checked" group of **Preview**. It does not affect **Finish** |
| **Notes** | Text | Double-click to write a note for the epoch (saved with the trial) |
| **Merge Location Info** | `Ready · Lead-DBS`, `Ready · User Labels`, `Not Ready` | `Ready` (green) when Localize is green: **Finish** adds region columns. `Not Ready` (gray): the tables are built without them |

## 2. Align Epochs Params Dialog

Opens from **Params**. The controls depend on the method.

**Settings shared by all methods:**

| Control | Values (default) | What it does |
|---|---|---|
| **sample rate** | Number > 0 (`5` for Line Up Key Events and Stack Trials; `50` for Clip Around Event and Stitch Trials) | How many points the aligned time axis has. With a `0–100%` axis (label `n/%`) it is points per percent, so `5` gives 500 points. With a seconds axis (label `Hz` or `aligned Hz`) it is points per second |
| **drop bad/edge** | Checked / unchecked (checked) | Drops every epoch that overlaps an annotation whose name contains `bad` or `edge` (any case). Labels containing these words are also hidden from the label lists. Unchecked, those epochs are kept |
| **annotations** + **Select All** / **Clear** | Label checklist (none) | (Clip Around Event, Stack Trials, Stitch Trials) The annotation labels to cut epochs from. At least one is needed. Labels must match exactly (any case) |
| **Set as Default** | — | Saves the settings as your default for this method, on this computer |
| **Restore Default** | — | Loads your default for this method (else the built-in one). Labels that this record does not have are removed |
| **Save** / **Cancel** | — | Keeps the settings for this trial / closes without changes. Click **Align Epochs** afterwards to use them |

### Line Up Key Events — Percent Anchors Mode

![Line Up Key Events in Percent anchors mode](../assets/app-control-reference/controlref-advance-align-line-up-key-events-dialog.png)

Each epoch runs from one event to the next matching event (for example heel strike to the next heel strike). Events in between (for example toe off) are moved to fixed positions on a `0–100%` axis, so the phases of all epochs line up.

| Control | Values (default) | What it does |
|---|---|---|
| **Alignment mode** | `Percent anchors`, `Cue-response` (`Percent anchors`) | Switches between this mode and **Cue-response** (below). Each mode keeps its own draft while the dialog is open |
| **anchors percent** table (**event name**, **target percent**, **action**) | Rows of label + percent (none) | The anchors. You need a `0` row (the event that starts an epoch) and a `100` row (the event that ends it); the two can be the same label. Rows in between are optional. Percents must lie in `0–100` and increase. Click **Del** to remove a row; bad cells turn red |
| **event name** + **target percent** + **Add Anchor** | Label, number (`50`) | Adds an anchor row |
| **epoch duration min** / **epoch duration max** | Seconds, or blank (blank) | The allowed real length of an epoch. If the next end event comes too early, a later one is tried; if it comes too late, no epoch starts at that event |
| **linear warp** | Checked / unchecked (checked) | Checked: the time between each pair of neighbouring anchors is stretched separately, so every anchor lands exactly on its target percent. Unchecked: the whole epoch is stretched evenly from 0% to 100%, and the middle anchors stay where they fell |
| **percent tolerance** | Number ≥ 0, or blank (blank) | Only accepts a middle event if it falls within this many percent of its target (for example `10` accepts toe off at 50 ± 10%). Blank: any position between start and end is accepted |

How epochs are formed: every occurrence of the `0%` event starts a candidate epoch, which ends at the next `100%` event not already used by an earlier epoch. The middle events must occur once each, in order, inside that span. If none fits, or more than one combination fits, the candidate is skipped.

If the trial's settings were imported with a list of explicit event groups, the table shows only the first group and cannot be edited here; edit the groups in the exported file.

### Line Up Key Events — Cue-Response Mode

![Line Up Key Events in Cue-response mode](../assets/app-control-reference/controlref-advance-align-cue-response-dialog.png)

For tasks where each cue (for example a go signal) has its own response (for example movement onset), and each cue and response is a separately named annotation. Each pair gives one epoch: the time before the cue and after the response stays real time, and only the cue → response interval is stretched or compressed to the target response time. The time axis is in seconds, starting at `0` at the beginning of the epoch.

| Control | Values (default) | What it does |
|---|---|---|
| **Pre-cue duration (s)** | Number > 0 (blank; required) | Seconds kept before the cue |
| **Target response time (s)** | Number > 0 (blank; required) | The length every cue → response interval is stretched or compressed to |
| **Response-time tolerance (s)** | Number ≥ 0, or blank (blank) | Skips pairs whose real response time differs from the target by more than this. Blank: no pair is skipped for this reason |
| **Post-response duration (s)** | Number > 0 (blank; required) | Seconds kept after the response |
| **sample rate (aligned Hz)** | Number > 0 (blank; required) | Points per second on the aligned axis. The whole epoch must get at least 4 points |
| Pairs table (**Cue label**, **Response label**, **Cue (s)**, **Response (s)**, **RT (s)**) | — | The pairs, with the times found in the record and the real response time (RT). Click a row to select it |
| **Cue label** / **Response label** | Labels that occur exactly once in the record | The two annotations of a new pair. The response must come after the cue. Each label can be used in only one pair |
| **Add pair** / **Update selected** / **Remove selected** | — | Adds the pair / replaces the selected row / removes the selected row |

**Set as Default** and **Restore Default** are not available in this mode.

### Clip Around Event

![Clip Around Event dialog](../assets/app-control-reference/controlref-advance-align-clip-around-event-dialog.png)

Cuts a window around the start of each selected annotation and a window around its end, and joins the two. Nothing is stretched, so the time axis is in real seconds. With the defaults, each epoch is 2 s long: 1 s around the start and 1 s around the end.

| Control | Values (default) | What it does |
|---|---|---|
| **pad left** | Seconds ≥ 0 (`0.5`) | Seconds kept before the annotation start |
| **anno left** | Seconds ≥ 0 (`0.5`) | Seconds kept after the annotation start |
| **anno right** | Seconds ≥ 0 (`0.5`) | Seconds kept before the annotation end |
| **pad right** | Seconds ≥ 0 (`0.5`) | Seconds kept after the annotation end |
| **duration min** / **duration max** | Seconds, or blank (blank) | Only uses annotations whose own length is within this range |

The four values must add up to more than 0. Parts of a window that fall outside the recording are left empty.

### Stack Trials

![Stack Trials dialog](../assets/app-control-reference/controlref-advance-align-stack-trials-dialog.png)

Each occurrence of a selected annotation becomes one epoch, stretched evenly to a `0–100%` axis. Annotations with zero length are skipped.

| Control | Values (default) | What it does |
|---|---|---|
| **duration min** / **duration max** | Seconds, or blank (blank) | Only uses annotations whose length is within this range |

### Stitch Trials

![Stitch Trials dialog](../assets/app-control-reference/controlref-advance-align-stitch-trials-dialog.png)

Joins all occurrences of the selected annotations, in time order, into **one** long epoch (overlapping spans are merged). Nothing is stretched; the time axis is in seconds. It has no settings beyond the shared ones. With **drop bad/edge** checked, only the pieces that overlap a `bad` or `edge` annotation are left out, not the whole epoch.

## 3. Epoch Inspector QC Advance Dialog

QC marks epochs that look unlike the others or have too much missing data. You set up to 26 **rules** (lettered `A`, `B`, `C`, …) and combine them in a **Final expression**. The built-in rules are:

- `A`: **Preprocessed Signal**, **MAD**, threshold `6`
- `B`: **Preprocessed Signal**, **Valid coverage** below `80`%
- Final expression: `A OR B`

![Epoch Inspector QC Advance dialog](../assets/app-control-reference/controlref-advance-align-epoch-qc-dialog.png)

### Rule Configuration

| Control | Values (default) | What it does |
|---|---|---|
| **Metric** | `Preprocessed Signal` or an aligned Build Tensor metric (`Preprocessed Signal`) | What the rule checks. `Preprocessed Signal` is the signal itself; the others are the aligned tensors |
| **Channels** | `All`, or a checklist (`All`) | The channels or channel pairs the rule checks. The menu has **Select all** / **Clear all** |
| **Channel match** | `Any`, `All` (`Any`) | `Any`: the epoch is flagged when one selected channel meets the rule. `All`: only when every selected channel meets it. Available when more than one channel is selected |
| **Time window** | `All`, `Custom` + from/to (`All`) | The part of the epoch time axis (`%` or seconds) the rule looks at |
| **Frequency** | `All`, your default bands from Build Tensor's **Bands** dialog, `Custom (Hz)` + low/high (`All`) | The frequencies the rule looks at. For metrics with named bands (PSI, Burst), the list shows those bands. Not used for `Preprocessed Signal` |
| **Method** | `MAD`, `Valid coverage` (`MAD`) | `MAD`: flags values far from the other epochs. `Valid coverage`: flags epochs with too little usable data |

### Parameters

`MAD` compares each epoch with all epochs at the same aligned position. At each position it takes the median across epochs and a robust spread (the median absolute deviation, scaled to match a standard deviation). A value's distance from the median, in spread units, is its score. Aligned tensor metrics are scored in their reduction transform domain (`dB` for Raw power and Periodic, `log10` for Burst, and native scale for other metrics), matching **Preview**.

| Control | Values (default) | What it does |
|---|---|---|
| **MAD threshold** | Number ≥ 0 (`6` for Preprocessed Signal, `4` for other metrics) | A score above this counts as a deviation |
| **Baseline window** | Number ≥ 0, in axis units (`0`) | (Preprocessed Signal only) First removes slow drifts by subtracting a moving median of this width. `0` turns it off |
| **Min. valid epochs** | Whole number ≥ 1 (`3`) | Positions where fewer epochs have data are not scored |
| **Min. excursion duration** | Number ≥ 0, in axis units (blank) | (Preprocessed Signal only) A deviation must last at least this long to count. Blank: any length counts |
| **Min. cluster area (%)** | `0`–`100` (`5`) | (Other metrics only) Neighbouring time-frequency cells that deviate in the same direction form a cluster. It counts only if it covers at least this share of the selected time and frequency range |
| **Min. valid coverage (%)** | `0`–`100` (`80`) | (`Valid coverage` only) Flags the epoch if less than this share of the selected window has data. Data is missing where a BAD span was masked or the window ran past the recording |

Changing **Metric** or **Method** resets these values to their defaults.

### Rules and Expression

| Control | Values (default) | What it does |
|---|---|---|
| **Configured rules** table (**ID**, **Metric**, **Method**, **Channels**) | — | The rules. Click a row to load it into the editor; click its **ID** to add that letter to the expression |
| **Add** | — | Adds the editor settings as a new rule |
| **Update** | — | Replaces the selected rule with the editor settings |
| **Remove** | — | Removes the selected rule. Remove its letter from the expression first; later letters move up by one |
| **Final expression** | Text, such as `A OR (B AND C)` | Which rule combination flags an epoch. `AND` is evaluated before `OR`. An epoch that a rule cannot check (no data) is shown as "not assessable" rather than flagged |
| **AND**, **OR**, **(**, **)**, **⌫** | — | Insert that word or bracket into the expression; **⌫** removes the last one |
| Message line (red) | — | Shows what is wrong with the rules or the expression |
| **Set as Default** | — | Saves the rules and expression as your default on this computer |
| **Restore Default** | — | Loads your default (else the built-in rules) |
| **Cancel** / **Save** | — | Closes without changes / keeps the rules for this trial. Apply editor changes with **Add** or **Update** before **Save**. If the rules changed, the old QC result is cleared; click **Run QC** again |

## 4. Epoch Inspector Preview Dialog

Compares two groups of epochs: those with **View** checked in the **Epoch list** and those without. Use it to see whether flagged or suspicious epochs really differ from the rest.

![Epoch Inspector Preview dialog](../assets/app-control-reference/controlref-advance-align-epoch-preview-dialog.png)

| Control / Panel | Values (default) | What it does |
|---|---|---|
| **Metric** | `Preprocessed Signal` or an aligned metric (the one used last) | The data to show |
| **Channels** | Checklist (the selection used last, else `All`) | The channels or pairs to show. With several, their mean is shown |
| **Frequency band** | `All`, your default bands from Build Tensor's **Bands** dialog, `Custom (Hz)` (`All`) | Limits the frequency range shown. Not used for `Preprocessed Signal` |
| **View unchecked** / **View checked** | — | The mean of each group over the epoch time axis. Raw power and Periodic are shown in dB, Burst on a log scale, and Aperiodic as z-scores |
| **Unchecked − checked** | — | The difference between the two groups |
| **Epoch deviation** | One row per epoch | How far each epoch is from the median of all epochs at each time point (brighter = further). Double-click a row or its number to open that epoch |

The choices are remembered for the next time you open **Preview**.

---

[← 04. Build Tensor](04-build-tensor.md) · [Next: 06. Extract Features & Plotting →](06-extract-features.md)
