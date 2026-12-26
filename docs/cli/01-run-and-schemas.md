---
---

# 01\. `lfptp run`, Page Schemas & Validation

[← CLI Index](../CLI.md) · [Next: 02. `lfptp export` & Replay →](02-export-and-replay.md)

## 1. Command Syntax & Arguments

```bash
conda run -n lfptp lfptp run \
  --subject-path /data/project/derivatives/lfptensorpipe/sub-001 \
  --record gait \
  --trial cycle-l \
  --config /data/configs/lfptensorpipe_alignment_cycle-l_config.json
```

| Argument | Requirement & Meaning |
|---|---|
| `--subject-path` | Required. Existing `<project>/derivatives/lfptensorpipe/<subject>` directory; project root and subject are resolved from this layout |
| `--record` | Required. Name of an imported record |
| `--config` | Required. Path to an exported page JSON, a preprocessing recipe, or a named variant plan |
| `--trial` | Required for Align, Features, and variant plans. Exact canonical trial slug (e.g., `cycle-l`, `turn`) |
| `--output-root` | Required for a named variant plan. Output root holding independent per-run projects |

Shell arguments resolve relative to the current working directory. File paths declared inside JSON configs resolve relative to the declaring JSON file. `lfptp run --help` exits cleanly without opening Qt, MATLAB, or scientific runtimes.

## 2. Supported Page Schemas

| Exported Schema | Action | Required Upstream Input |
|---|---|---|
| `lfptensorpipe.preprocess-config` | Execute the four optional preprocessing steps (`signal_repair`, `filter`, `ecg_artifact_removal`, `annotations`) and `finish` | Imported or accepted Raw |
| `lfptensorpipe.localize-config` | Apply Lead-DBS atlas localization or MATLAB-free User Labels | Imported channels (`rawdata/` FIF or Preprocess Raw FIF) plus label CSV or Lead-DBS reconstruction + MATLAB runtime |
| `lfptensorpipe.tensor-config` | Build all metrics listed in `selected_metrics` | Current Preprocess Finish |
| `lfptensorpipe.alignment-config` | Run Align Epochs, then Finish with all generated epochs or a source-matched selection | Current Tensor metrics |
| `lfptensorpipe.features-config` | Extract Features for the selected trial | Current Align Finish |

Each invocation processes one record (and one trial when required). Source data must first be imported through the GUI.

## 3. Scope, Validation & Localization Rules

- **Validation**: `lfptp run` validates all consumed fields upfront (channels, pairs, annotations, leads, axes, numeric bounds). Unsupported Tensor parameter names, booleans in numeric Filter fields, missing required fields, or incompatible values fail with exit code `2` before execution starts.
- **Tensor / Align / Features scope**: Tensor computes `selected_metrics` (`active_metric` only controls the GUI editor). Align processes all current Tensor metrics. Features processes all metrics in the accepted Align Finish and requires non-empty bands/phases for every consumed axis (unused axes may be `[]`).
- **Build Tensor acceleration**: `lfptp run` automatically uses compiled native CPU accelerators (`tensor_cpu.*`) when present. To enable GPU acceleration for `lfptensorpipe.tensor-config` runs, set `LFPTENSORPIPE_USE_METAL=1` on Apple Silicon or `LFPTENSORPIPE_USE_CUDA=1` on Windows / Linux x86-64 (see [Installation Guide → Optional Native CPU and GPU Accelerators](../INSTALL.md#43-optional-native-cpu-and-gpu-accelerators-build-tensor)); unset the variable to run on CPU.
- **SpecParam Spectral Fit QC (`fit_qc`)**: Optional `tensor.metric_params.periodic_aperiodic.fit_qc` accepts per-mode post-fit rules keyed by `fixed`, `knee`, and `fixed_floor` (`exponent_range: [min, max]`, `offset_range: [min, max]`, `knee_frequency_range_hz: "fit_range" | [min, max]` for `knee`, and `min_power_law_contribution_pct: 0..100` for `fixed_floor`; any rule may be `null` to disable). Omitting `fit_qc` (or leaving all rules for the active `aperiodic_mode` as `null`) enforces `fit_qc_threshold` (`R²`) only, preserving compatibility with historical configs. Only active rules for the selected `aperiodic_mode` participate in freshness/invalidation checks.
- **Time units**: Features configs accept `"time_unit": "percent"` or `"s"` alongside each metric's `times` list (`"s"` uses the accepted Clip, Stitch, or cue-response epoch start as `0.0 s` up to the full aligned duration; omitting `time_unit` defaults to `"percent"`).
- **Cue-response alignment**: Optional `alignment.method_params.cue_response.response_tolerance_s` accepts a finite nonnegative float (seconds, inclusive bounds) or `null`/omitted to disable reaction-time screening.
- **Localize**: Atlas configs verify their `lead_signature` against the current reconstruction and electrode model; reactivating a verified result needs no MATLAB session. User Labels configs specify `"source": "user_labels"` and `"labels_csv": "labels.csv"` (`channel`, optional `assignment_method`, and `<region>_in` columns; all-zero rows are assessed outside regions, all-blank/omitted rows are unassessed).
- **Lead-DBS region assignment**: Set `localize.region_assignment` to `representative_point` (default) to use each channel's `rep_coord`, or `contact_geometry_overlap` to test both contacts against each entry in `selected_regions`. Geometry mode writes `contact_region_overlap.csv` and `.pkl`. Check `orientation_status` for `unconfirmed` directions. For direct CLI atlas/mode switching, batch execution across records, and overlap inspection without per-record JSON recipes, see [08. `lfptp localize`](08-localize.md).
- **Align Finish merge**: Mirrors GUI readiness—merges the latest applied localization source (`Lead-DBS` or `User Labels`) when green, or omits localization cleanly when not ready.

## 4. Incremental Invalidation & Concurrency

Use **one writer per record at a time**: close active GUI editing workflows before running CLI writes against that record. Formatting, whitespace, and key ordering in JSON never change semantic parameters or invalidate downstream stages.

| Accepted Result Change | Downstream Scope Invalidated |
|---|---|
| Tensor metrics | Trials consuming those metrics and their Features |
| Align Run | That trial's Align Finish and Features |
| Align Finish | That trial's Features |
| Localize Apply | That record's Align Finish and Features |
| Features | That trial's feature outputs only |

## 5. Exit Codes & Interruption

| Exit Code | Meaning |
|---|---|
| `0` | All required actions completed |
| `1` | Required upstream result unavailable, execution failure, or partial failure (completed metrics/steps are preserved; no automatic retries) |
| `2` | Invalid arguments, target, or configuration |
| `130` | User interruption (`Ctrl+C`) after cleanup of worker processes, pending atomic writes, and owned MATLAB runtime |

---

[← CLI Index](../CLI.md) · [Next: 02. `lfptp export` & Replaying Accepted Analyses →](02-export-and-replay.md)
