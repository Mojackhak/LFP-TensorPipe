---
---

# 08\. `lfptp localize`

[← 07. `lfptp filter`](07-filter.md) · [CLI Index](../CLI.md)

## 1. When to Use This Command

Use `lfptp localize` when you want to configure and run **Lead-DBS Atlas Localization** from the command line—either for a single record or in batch across a subject or project—while reusing each record's existing contact match pairings, updating `lfptensorpipe_ui_state.json` for desktop GUI consistency, and inspecting contact-level region overlaps without opening the desktop GUI.

Compared with replaying a single-record exported recipe via `lfptp run --config <localize.json>`, `lfptp localize`:

- lets you switch `--atlas`, `--region-assignment` (`representative_point` or `contact_geometry_overlap`), `--regions`, and `--rep-coord` directly from flags without crafting per-record `lead_signature` JSON files,
- reuses each record's saved channel-to-contact match pairings from `lfptensorpipe_ui_state.json` (or an explicit `--match` JSON override),
- shares a single warm MATLAB Engine session and caches per-subject Lead-DBS reconstruction contacts across all target records in a batch invocation before shutting down MATLAB cleanly on exit.

## 2. Subcommands & Workflow

### Step 1: Configure and Apply Lead-DBS Localization (`apply`)

Apply Lead-DBS atlas localization to one record, all records of one subject (`--all-records`), or all subjects and records under a project (`--project-root ... --all-subjects --all-records`):

```bash
# Single record
conda run -n lfptp lfptp localize apply \
  --subject-path /data/project/derivatives/lfptensorpipe/sub-001 \
  --record gait \
  --atlas "Custom_Ewert_Zhang_Middlebrooks" \
  --region-assignment contact_geometry_overlap \
  --regions STN SNr \
  --rep-coord Mid

# Batch across every subject and record in a project (reusing one MATLAB session)
conda run -n lfptp lfptp localize apply \
  --project-root /data/project \
  --all-subjects \
  --all-records \
  --atlas "Custom_Ewert_Zhang_Middlebrooks" \
  --region-assignment contact_geometry_overlap \
  --regions STN SNr \
  --rep-coord Mid
```

| Argument | Requirement & Meaning |
|---|---|
| `--subject-path` | Existing `<project>/derivatives/lfptensorpipe/<subject>` directory (required unless `--project-root` with `--all-subjects` is provided) |
| `--project-root` | Project root containing `derivatives/lfptensorpipe/` (used with `--all-subjects` or `--subject`) |
| `--subject` | One or more subject IDs under `--project-root` (mutually exclusive with `--subject-path` and `--all-subjects`) |
| `--all-subjects` | Discover and process every subject under `--project-root/derivatives/lfptensorpipe` |
| `--record` | One or more imported record names (mutually exclusive with `--all-records`) |
| `--all-records` | Discover and process every imported record with a canonical `preproc/raw/raw.fif` or `rawdata/.../raw.fif` under each selected subject |
| `--atlas` | Required. Exact Lead-DBS atlas folder name in the subject's MNI space (e.g., `"Custom_Ewert_Zhang_Middlebrooks"`) |
| `--region-assignment` | Region assignment mode: `contact_geometry_overlap` or `representative_point` (default `representative_point`) |
| `--regions` | Required. One or more interested region names available in `--atlas` (e.g., `STN SNr`) |
| `--rep-coord` | Optional representative coordinate override applied to every channel mapping (`Anode`, `Cathode`, or `Mid`). When omitted, each channel keeps its saved `rep_coord` |
| `--match` | Optional JSON file supplying a `match` object (`{"mappings": [...]}`) or an exported `lfptensorpipe.localize-config` JSON to override saved channel-to-contact pairings (valid for single-record runs) |

#### Output & Invalidation Semantics

For every target record, `lfptp localize apply`:

1. Validates the atlas, region names, channel inventory, and contact tokens against the current Lead-DBS reconstruction before overwriting outputs.
2. Runs the same localization workflow as GUI **Localize → Apply** (`channel_representative_coords`, `channel_pair_ordered_representative_coords`, `channel_pair_undirected_representative_coords`, plus `contact_region_overlap.{csv,pkl}` when `--region-assignment contact_geometry_overlap` is active, and `localize/lfptensorpipe_log.json`).
3. Updates the saved Localize settings (`atlas`, `region_assignment`, `selected_regions`, `match`, and Lead-DBS source) in `lfptensorpipe_ui_state.json`, keeping desktop GUI indicators green on reload.
4. Preserves all accepted `Preprocess` and `Tensor` outputs; downstream `Align Finish` and `Features` turn `yellow` so you know to refresh them with the updated region labels. If a record is already up to date for the requested atlas, assignment mode, regions, and match, no unnecessary recomputation is performed.

### Step 2: Inspect Localization Outputs & Contact Overlap QC (`inspect`)

Inspect applied localization indicator states, per-channel region assignments, contact geometry overlap fractions, and any `orientation_status == "unconfirmed"` directional-lead warnings across one record or an entire project:

```bash
conda run -n lfptp lfptp localize inspect \
  --project-root /data/project \
  --all-subjects \
  --all-records \
  --output /results/localize_summary.json
```

| Argument | Requirement & Meaning |
|---|---|
| Target flags | Same targeting options as `apply` (`--subject-path` / `--project-root`, `--subject` / `--all-subjects`, `--record` / `--all-records`) |
| `--output` | Optional JSON path writing `schema: "lfptensorpipe.localize-inspect"` with per-record states, active atlas/mode/regions, channel assignments, contact overlap rows, and `unconfirmed_orientation` flags |
| `--json` | Print the full JSON summary to stdout instead of a compact text table |

## 3. Exit Codes

| Exit Code | Meaning |
|---|---|
| `0` | All target records succeeded |
| `1` | Execution or runtime failure on one or more target records (completed records are preserved; MATLAB runtime is shut down cleanly) |
| `2` | Invalid arguments, target selection, unavailable atlas/regions, or invalid/missing contact match |
| `130` | User interruption (`Ctrl+C`) after shutting down the owned MATLAB runtime |

---

[← 07. `lfptp filter`](07-filter.md) · [Back to CLI Index](../CLI.md)
