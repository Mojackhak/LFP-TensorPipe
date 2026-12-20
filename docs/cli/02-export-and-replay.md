---
---

# 02\. `lfptp export` & Replaying Accepted Analyses

[← 01. `lfptp run` & Schemas](01-run-and-schemas.md) · [CLI Index](../CLI.md) · [Next: 03. Named Variant Plans →](03-variant-plans.md)

## 1. Exporting Accepted Results (`lfptp export`)

`lfptp export` extracts reproducible JSON configurations and confirmed epoch-selection decisions from accepted results on disk:

```bash
conda run -n lfptp lfptp export \
  --subject-path /study/derivatives/lfptensorpipe/sub-001 \
  --record gait \
  --trial cycle-l \
  --page epoch-selection \
  --output decisions/include.json
```

Supported `--page` targets: `preprocess`, `epoch-selection`, `alignment`, `features` (supply `--trial` for the last three).

## 2. Preprocessing Recipes (`lfptensorpipe.preprocess-config`)

A preprocessing JSON contains a `preprocess` object with explicit `"action": "apply"` or `"skip"` for each of `signal_repair`, `filter`, `ecg_artifact_removal`, and `annotations` (`raw` and `finish` are implicit).

```json
{
  "schema": "lfptensorpipe.preprocess-config",
  "preprocess": {
    "signal_repair": {"action": "skip"},
    "filter": {"action": "skip"},
    "ecg_artifact_removal": {"action": "apply", "method": "svd", "picks": ["0_1", "1_2"]},
    "annotations": {"action": "skip"}
  }
}
```

### Step-Specific Replay Semantics

- **Signal Repair**: Takes `settings` and optional source-matched interval decisions. Publishes reviewed FIF, settings, and run log atomically; mismatched saved edits fail cleanly without corrupting prior accepted outputs. For standalone Signal Repair parameter setup, candidate inspection, QC plotting, and reversible accept/reject decisions, see [06. `lfptp signal-repair`](06-signal-repair.md).
- **GUI State Synchronization**: Successful `lfptp run` preprocessing executions patch the applied step sections under `preproc` in `lfptensorpipe_ui_state.json` (preserving unrelated draft fields such as `preproc.viz` and other pages), so refreshing or reopening the record in the desktop GUI reflects the CLI parameters immediately.
- **Filter**: Takes `low_freq`, `high_freq`, `notches`, `advance`, and a `review` policy (`"detected"` to accept automated detections, or exported human review edits). For standalone Filter configuration, BAD inspection, QC plotting, and channel-specific or global `BAD` review edits, see [07. `lfptp filter`](07-filter.md).
  - All four notch models (`cleanline`, `sinusoidal_regression`, `mne_spectrum_fit`, `removepli`) support `limit_over_subtraction` (default `false`, with `background_radius_hz = 10`, `background_bandwidth_hz = 1`).
  - `removepli` accepts `frequency_initialization` = `"nominal"` (factory default) or `"matlab"` (legacy replay default when omitted).
  - `mark_filter_edges: true` is permitted only for eligible finite-support Filter configurations (not CleanLine, removePLI, or background-scaled models).
  - Human review edits replay onto a private detection preview and publish accepted data + QC together; exact FIF writer timestamps are preserved across successive reviews.
- **ECG Artifact Removal**: Takes `method` (`svd`, `template`, `perceive`), `picks`, `method_kwargs`, and boolean `mark_filter_edges`.
- **Annotations & Video Revisions**: Takes `rows` or `csv` and boolean `mark_filter_edges`. Video-sourced rows retain `source_ref` (`revision/event`), and `lfptp export` writes the referenced immutable JSON snapshots beside the recipe (e.g., `gait.json` + `gait.revisions/`). Keep the recipe and `.revisions/` directory together when relocating to another copy of the record; replay installs missing snapshots into `video/revisions/` and works even when raw video files are offline.

## 3. Confirmed Epoch-Selection Replay

Alignment configs accept `epoch_selection` as an exported decision JSON path, an embedded selection (written automatically by `alignment` page exports), or `"accepted"` (to reuse the latest accepted Finish picks). Matching verifies epoch labels, original event coordinates, and source intervals, writing decision match diagnostics to `<trial>/epoch_replay.json`. Ambiguous matches stop Finish; exact replay requires matching candidate sets, while sensitivity variants report missing/extra candidates and finish uniquely matched epochs.

## 4. Exported Execution Metadata & Output Domains

Features exports include an `execution` block capturing output types, reducers, and numerical domains. For non-Burst metrics, `occupation` is a proportion in `[0, 1]`; Burst `occupancy` is a percentage in `[0, 100]`. Raw, mean, and median use each metric's transform policy, while count, occupation, rate, duration, and Burst occupancy use the identity transform.

---

[← 01. `lfptp run` & Schemas](01-run-and-schemas.md) · [Next: 03. Named Variant Plans →](03-variant-plans.md)
