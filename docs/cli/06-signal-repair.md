---
---

# 06\. `lfptp signal-repair`

[← 05. `lfptp repair-sceneray-csv`](05-repair-sceneray-csv.md) · [CLI Index](../CLI.md) · [Next: 07. `lfptp filter` →](07-filter.md)

## 1. When to Use This Command

Use `lfptp signal-repair` when you want to configure and run **Preprocess → Signal Repair** from the command line, inspect the detected gap/peak repair candidates, and apply reversible accept/reject QC decisions—mirroring the desktop GUI **Apply** and **Plot → Repair review** checkbox workflow without opening the Qt browser.

Every successful `apply` or `review-apply` call updates:

- `preproc/signal_repair/raw.fif` (double precision) and `config.yml`,
- `preproc/signal_repair/lfptensorpipe_log.json` (recording each candidate interval's accept/reject decision and summary),
- downstream preprocessing status updates (identical to desktop Apply and Plot save), and
- the Signal Repair settings in `lfptensorpipe_ui_state.json` so refreshing or reopening the record in the desktop GUI displays the exact CLI settings and checkbox states.

## 2. Subcommands & Workflow

### Step 1: Configure and Run (`apply`)

Pass a settings JSON (`--settings`) and/or explicit parameter flags to run Signal Repair on one imported record:

```bash
conda run -n lfptp lfptp signal-repair apply \
  --subject-path /data/project/derivatives/lfptensorpipe/sub-001 \
  --record gait \
  --gaps-enabled --gaps-method ar_conditional --gaps-max-samples 5 \
  --peaks-enabled --peaks-detector amplitude_mad --peaks-method linear \
  --peaks-max-samples 3 --mad-threshold 7.0
```

| Argument | Requirement & Meaning |
|---|---|
| `--subject-path` | Required. Existing `<project>/derivatives/lfptensorpipe/<subject>` directory |
| `--record` | Required. Existing imported record name |
| `--settings` | Optional JSON file providing a full or partial `signal_repair` settings object (`{"gaps": {...}, "peaks": {...}}`); explicit CLI flags override values loaded from `--settings` |
| `--gaps-enabled` / `--no-gaps` | Enable or disable gap interpolation |
| `--gaps-method` | Gap interpolation kernel: `linear`, `pchip`, `empirical_residual`, or `ar_conditional` |
| `--gaps-max-samples` | Maximum consecutive missing samples to interpolate (`>= 1`) |
| `--gaps-per-channel` / `--no-gaps-per-channel` | Evaluate and review gaps independently per channel or jointly across eligible channels |
| `--gaps-context-samples` | Surrounding samples per side for `pchip` gap interpolation (`>= 2`) |
| `--peaks-enabled` / `--no-peaks` | Enable or disable transient peak interpolation |
| `--peaks-detector` | Peak detector: `amplitude_mad`, `local_discontinuity`, or `local_zscore` |
| `--peaks-method` | Peak interpolation kernel: `linear`, `pchip`, `empirical_residual`, or `ar_conditional` |
| `--peaks-max-samples` | Maximum consecutive peak samples to interpolate (for `amplitude_mad` / `local_zscore`; `local_discontinuity` always repairs isolated single samples) |
| `--peaks-context-samples` | Surrounding samples per side for `pchip` peak interpolation (`>= 2`) |
| `--baseline-window-s` | Rolling-median baseline window in seconds (`amplitude_mad` / `local_zscore`) |
| `--detection-window-s` | Local dispersion window in seconds (`amplitude_mad` / `local_zscore`) |
| `--mad-threshold` | Robust `1.4826 × MAD` threshold (`amplitude_mad`) |
| `--zscore-threshold` | Local standard-deviation threshold (`local_zscore`) |
| `--background-window-s` | Total left+right background window in seconds (`local_discontinuity`) |
| `--guard-interval-ms` | Excluded guard margin per side in milliseconds (`local_discontinuity`) |
| `--prediction-threshold` | Strict robust-z threshold on the 1-sample midpoint prediction residual (`local_discontinuity`) |
| `--slope-threshold` | Strict robust-z threshold on both boundary slopes (`local_discontinuity`) |
| `--decisions` | Optional JSON file of interval accept/reject decisions applied immediately during `apply` |

When neither `--settings` nor a toggle flag is given for `gaps` or `peaks`, that section stays disabled (matching factory defaults). Step 0 (`preproc/raw`) must already be accepted; if not, accept it in the desktop GUI (**0. Raw → Plot**) or run a preprocessing recipe with `lfptp run` first.

### Step 2: Inspect Candidates & Render QC Plots (`review-list`)

Export the exact reviewable interval table shown in the desktop GUI **Repair review** dock, and optionally save a waveform QC contact sheet comparing original vs. repaired samples for every candidate:

```bash
conda run -n lfptp lfptp signal-repair review-list \
  --subject-path /data/project/derivatives/lfptensorpipe/sub-001 \
  --record gait \
  --output /results/gait_repair_review.json \
  --qc-plot /results/gait_repair_qc.png
```

| Argument | Requirement & Meaning |
|---|---|
| `--subject-path`, `--record` | Required target record with an accepted `signal_repair` result |
| `--output` | Optional output path for a review JSON (`schema: "lfptensorpipe.signal-repair-review"`) containing `settings`, `summary`, and `decisions` |
| `--qc-plot` | Optional output PNG path rendering local original-vs-repaired waveform overlays numbered `#0, #1, ...` to match the `index` column |
| `--max-plots` | Optional positive integer (default `60`) bounding how many candidate panels are rendered in `--qc-plot` |
| `--json` | Optional flag to print the structured review JSON directly to stdout instead of a text table |

Each entry in `decisions` contains the candidate identity (`channel`, `kind`, `start_sample`, `stop_sample`), its current `accepted` boolean (matching the GUI checkbox state), timing (`start_s`, `end_s`, `samples`), and `max_abs_delta_uv`.

### Step 3: Apply Accept/Reject QC Decisions (`review-apply`)

Toggle candidate decisions just like checking or unchecking rows in the GUI **Plot → Repair review** dock:

```bash
# Replay an edited review JSON (or exported preprocess recipe)
conda run -n lfptp lfptp signal-repair review-apply \
  --subject-path /data/project/derivatives/lfptensorpipe/sub-001 \
  --record gait \
  --decisions /results/gait_repair_review.json

# Or toggle specific row indices / channels directly on top of saved decisions
conda run -n lfptp lfptp signal-repair review-apply \
  --subject-path /data/project/derivatives/lfptensorpipe/sub-001 \
  --record gait \
  --reject-index 2 5 \
  --reject-channel 0_1 --kind peaks
```

| Argument | Requirement & Meaning |
|---|---|
| `--subject-path`, `--record` | Required target record with a current accepted `signal_repair` result |
| `--decisions` | Optional JSON path providing base decisions: accepts a `review-list` JSON (`{"decisions": [...]}`), an exported `preprocess-config` JSON, or a bare decision list |
| `--accept-all` / `--reject-all` | Optional bulk toggle applied across all reviewable candidates (optionally scoped by `--kind`) |
| `--accept-index` / `--reject-index` | Optional zero-based row indices from `review-list` to accept or reject |
| `--accept-channel` / `--reject-channel` | Optional channel names whose candidates should be accepted or rejected (optionally scoped by `--kind`) |
| `--kind` | Optional filter (`gaps` or `peaks`) scoping `--accept-all`, `--reject-all`, `--accept-channel`, and `--reject-channel` |

When a candidate is rejected (`accepted: false`), its original uninterpolated samples are restored and its managed annotation switches back cleanly (`INTERPOLATED_peak` is removed; `INTERPOLATED_gap` reverts to the original `BAD_gap` annotation). Downstream steps (`Filter`, `ECG`, `Annotations`, `Finish`) are invalidated automatically so you can re-run them via `lfptp run` or the desktop GUI.

## 3. Consistency With Desktop GUI Reload & `lfptp run`

- **Desktop GUI reload**: Reopening or refreshing a record in the desktop GUI reads `lfptensorpipe_ui_state.json` together with `preproc/signal_repair/lfptensorpipe_log.json`. Both `lfptp signal-repair` and `lfptp run` (for `lfptensorpipe.preprocess-config`) update `lfptensorpipe_ui_state.json` safely so GUI panels, indicators, and **Plot → Repair review** checkboxes match CLI runs identically.
- **Full preprocessing replay**: Once Signal Repair QC is finalized, `lfptp export --page preprocess` captures the exact `settings` and `decisions` for full-pipeline replay with `lfptp run`.

## 4. Exit Codes

| Exit Code | Meaning |
|---|---|
| `0` | Command succeeded |
| `1` | Missing upstream `raw`/`signal_repair` output or execution failure |
| `2` | Invalid arguments, settings, indices, or mismatched decision candidates |
| `130` | User interruption (`Ctrl+C`) |

---

[← 05. `lfptp repair-sceneray-csv`](05-repair-sceneray-csv.md) · [CLI Index](../CLI.md) · [Next: 07. `lfptp filter` →](07-filter.md)
