---
---

# 07\. `lfptp filter`

[← 06. `lfptp signal-repair`](06-signal-repair.md) · [CLI Index](../CLI.md) · [Next: 08. `lfptp localize` →](08-localize.md)

## 1. When to Use This Command

Use `lfptp filter` when you want to configure and run **Preprocess → Filter** from the command line, inspect auto-detected bad segments and QC diagnostics, and apply manual or scripted QC edits—including adding, removing, or scoping **channel-specific and global time-interval `BAD` annotations** and marking bad channels (`info["bads"]`)—without opening the desktop GUI.

Every finalized `apply` or `review-apply` call runs the same filtering and saving workflow as the desktop GUI, updating:

- `preproc/filter/raw.fif`, `config.yml`, `qc/reject.png`, and `lfptensorpipe_log.json` (recording portable `review_edits`),
- downstream preprocessing status updates (`ECG`, `Annotations`, `Finish`), and
- the Filter settings in `lfptensorpipe_ui_state.json` so refreshing or reopening the record in the desktop GUI displays the exact CLI parameters and reviewed annotations.

## 2. Subcommands & Workflow

### Step 1: Configure and Run (`apply`)

Run Filter detection and either leave a pending preview (`--preview-only`, mirroring GUI **Apply** before closing **Plot**) or finalize immediately (default, mirroring accepting auto-detected `BAD` segments or applying `--edits`):

```bash
conda run -n lfptp lfptp filter apply \
  --subject-path /data/project/derivatives/lfptensorpipe/sub-001 \
  --record gait \
  --low-freq 1.0 \
  --no-high-freq \
  --no-notches \
  --epoch-dur 1.0 \
  --p2p-thresh 1e-6 1e-3 \
  --autoreject-factor 1.5 \
  --isolate-bad-boundaries \
  --no-mark-filter-edges
```

| Argument | Requirement & Meaning |
|---|---|
| `--subject-path` | Required. Existing `<project>/derivatives/lfptensorpipe/<subject>` directory |
| `--record` | Required. Existing imported record name with a current upstream `raw` or `signal_repair` step |
| `--low-freq` / `--no-low-freq` | High-pass cutoff frequency in Hz (default `1.0`), or disable high-pass filtering |
| `--high-freq` / `--no-high-freq` | Low-pass cutoff frequency in Hz, or disable low-pass filtering (`--no-high-freq`) |
| `--notches` / `--no-notches` | Space-separated notch center frequencies in Hz, or disable notch filtering (`--no-notches`) |
| `--advance` | Optional JSON file supplying a full or partial `filter.advance` object (`notch_widths`, `epoch_dur`, `p2p_thresh`, `autoreject_correct_factor`, `isolate_bad_boundaries`, `mark_filter_edges`, `notch_model`); explicit CLI flags override values from `--advance` |
| `--notch-widths` | One or more positive notch bandwidths in Hz (used when `notch_model.enabled` is false) |
| `--epoch-dur` | Detection epoch length in seconds (default `1.0`) |
| `--p2p-thresh MIN MAX` / `--no-p2p-thresh` | Fixed peak-to-peak amplitude bounds in Volts (`0 <= min < max`, default `1e-6 1e-3`), or disable fixed peak-to-peak rejection while keeping AutoReject active |
| `--autoreject-factor` | AutoReject threshold multiplier (`> 0`, default `1.5`) |
| `--isolate-bad-boundaries` / `--no-isolate-bad-boundaries` | Filter each valid interval between `BAD`/`EDGE` boundaries independently (default on) or filter continuously |
| `--mark-filter-edges` / `--no-mark-filter-edges` | Optionally mark finite-support filter edge margins as `EDGE_filter` (requires `--isolate-bad-boundaries`, default off) |
| `--preview-only` | Stop after generating the Filter preview (`preproc/filter/qc/preview_raw.fif`) for inspection before calling `review-apply` |
| `--edits` | Optional JSON path of review edits applied immediately before finalization (cannot be combined with `--preview-only`) |

During automated bad-segment detection, samples already covered by upstream `BAD*` annotations (including `BAD_gap`, `BAD_sync_padding`, and pre-existing `BAD` intervals) are excluded from both fixed peak-to-peak checks and AutoReject training/evaluation so isolated gaps do not expand into surrounding clean epochs.

### Step 2: Inspect Annotations & Render QC Plots (`review-list`)

Inspect the pending Filter preview (if present) or the accepted `preproc/filter/raw.fif`, print/export all annotations with zero-based row indices and channel scopes, and optionally generate a multi-panel QC PNG:

```bash
conda run -n lfptp lfptp filter review-list \
  --subject-path /data/project/derivatives/lfptensorpipe/sub-001 \
  --record gait \
  --bad-only \
  --output /results/gait_filter_review.json \
  --qc-plot /results/gait_filter_qc.png
```

| Argument | Requirement & Meaning |
|---|---|
| `--subject-path`, `--record` | Required target record with a pending Filter preview or accepted Filter result |
| `--bad-only` | Restrict table/JSON output to `BAD`/`EDGE` annotations (indices remain the original zero-based annotation indices usable with `review-apply`) |
| `--output` | Optional JSON path writing `schema: "lfptensorpipe.filter-review"`, `source_role` (`"preview"` or `"finalized"`), `channels`, `bads`, `annotations`, and per-channel `bad_pct` |
| `--qc-plot` | Optional PNG path rendering a 4-channel overview with `BAD` intervals, zoomed local waveforms around flagged intervals and top valid-region excursions, and valid-segment PSDs |
| `--max-plots` | Optional positive integer (default `16`) bounding how many zoomed panels are rendered in `--qc-plot` |
| `--json` | Print the structured review JSON to stdout instead of a text table |

### Step 3: Apply Channel-Specific & Time-Interval BAD Edits (`review-apply`)

Add or remove global or channel-specific `BAD` time intervals, narrow a global `BAD` interval to specific channel(s), or toggle whole bad channels (`info["bads"]`), then re-filter and save the finalized result:

```bash
# Add a channel-specific BAD interval on 0_1, narrow global BAD #3 to 9_10, and release over-rejected BAD #7
conda run -n lfptp lfptp filter review-apply \
  --subject-path /data/project/derivatives/lfptensorpipe/sub-001 \
  --record gait \
  --add-bad 42.5,2.0,0_1 \
  --scope-index 3:9_10 \
  --remove-index 7

# Or replay a portable review_edits JSON file (or exported preprocess recipe)
conda run -n lfptp lfptp filter review-apply \
  --subject-path /data/project/derivatives/lfptensorpipe/sub-001 \
  --record gait \
  --edits /results/gait_filter_edits.json
```

| Argument | Requirement & Meaning |
|---|---|
| `--subject-path`, `--record` | Required target record with a pending Filter preview or accepted Filter result |
| `--edits` | Optional JSON path containing a `review_edits` change list (`[{"add_annotations": ..., "remove_annotations": ..., "add_bads": ..., "remove_bads": ...}]`) or an exported `preprocess-config` JSON |
| `--add-bad SPEC` | Repeatable. Add a time-interval `BAD` annotation using `ONSET,DURATION[,CH1;CH2[,DESCRIPTION]]` (seconds relative to recording start; omit channels for a global `BAD`, specify semicolon-separated channel names such as `0_1` or `0_1;8_9` for channel-specific `BAD`; default description `BAD`) |
| `--remove-index IDX ...` | Remove one or more existing annotation rows by zero-based index from `review-list` |
| `--scope-index IDX:CH1[,CH2...] ...` | Convert an existing annotation row at zero-based index `IDX` to a channel-specific annotation scoped to the listed channel(s) (or `IDX:global` to make it global) |
| `--add-bad-channel CH ...` | Mark one or more channel names in `raw.info["bads"]` |
| `--remove-bad-channel CH ...` | Clear one or more channel names from `raw.info["bads"]` |

When `--isolate-bad-boundaries` is enabled (default), `review-apply` re-filters every valid segment cleanly from the upstream source (`signal_repair` or `raw`) using the updated global and per-channel `BAD` boundaries, records portable `review_edits` in `preproc/filter/lfptensorpipe_log.json`, invalidates downstream steps, and updates `lfptensorpipe_ui_state.json`.

## 3. Consistency With Desktop GUI Reload & `lfptp run`

- **Desktop GUI reload**: Reopening or refreshing a record in the desktop GUI loads the synchronized `preproc.filter` settings from `lfptensorpipe_ui_state.json`, and opening **Filter → Plot** displays every global and channel-specific `BAD` interval and bad-channel flag applied via CLI.
- **Full preprocessing replay**: `lfptp export --page preprocess` exports the finalized Filter parameters and accumulated `review_edits` for reproducible replay with `lfptp run`.

## 4. Exit Codes

| Exit Code | Meaning |
|---|---|
| `0` | Command succeeded |
| `1` | Missing upstream `raw`/`signal_repair`/`filter` result or execution failure |
| `2` | Invalid arguments, channel names, annotation specs, indices, or mismatched review edits |
| `130` | User interruption (`Ctrl+C`) |

---

[← 06. `lfptp signal-repair`](06-signal-repair.md) · [CLI Index](../CLI.md) · [Next: 08. `lfptp localize` →](08-localize.md)
