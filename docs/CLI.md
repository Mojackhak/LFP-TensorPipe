---
---

# LFP-TensorPipe Command-Line Interface (CLI)

Use `lfptp` (or `lfptensorpipe`) from the `lfptp` Conda environment to run exported page configurations, export accepted preprocessing recipes and epoch selections, execute named preprocessing sensitivity or repeat plans, compare extracted features numerically, repair raw SceneRay source CSV files, configure or QC-review Signal Repair and Filter, and run or inspect Lead-DBS Localize—without opening the desktop GUI. Running `lfptp` without arguments launches the desktop application.

## Chapters

| Chapter | Scope |
|---|---|
| [01. `lfptp run`, Page Schemas & Validation](cli/01-run-and-schemas.md) | CLI arguments, supported JSON schemas (`preprocess`, `localize`, `tensor`, `alignment`, `features`), dependency invalidation, exit codes, Ctrl+C handling |
| [02. `lfptp export` & Replaying Accepted Analyses](cli/02-export-and-replay.md) | Exporting accepted recipes, video revisions, Filter/Signal Repair/ECG review replay, User Labels CSV, and epoch-selection replay |
| [03. Named Variant Plans](cli/03-variant-plans.md) | Multi-variant sensitivity & repeat plans (`--output-root`), frozen snapshots, incremental stage reuse, software manifests |
| [04. `lfptp compare-features` & Python PSI](cli/04-compare-features.md) | Numerical agreement (`repeat` vs `sensitivity`), tolerances, coverage reports, and Python PSI worker semantics |
| [05. `lfptp repair-sceneray-csv`](cli/05-repair-sceneray-csv.md) | CLI-only SceneRay `_uv.csv` / `_uv_reorg.csv` hardware-artifact repair, `.orig.csv` backup naming, and paired CSV output |
| [06. `lfptp signal-repair`](cli/06-signal-repair.md) | Standalone Signal Repair parameter configuration (`apply`), candidate inspection & QC plotting (`review-list`), and reversible accept/reject review (`review-apply`) synchronized with GUI state |
| [07. `lfptp filter`](cli/07-filter.md) | Standalone Filter parameter configuration (`apply`), BAD annotation inspection & QC plotting (`review-list`), and channel-specific/global BAD review (`review-apply`) synchronized with GUI state |
| [08. `lfptp localize`](cli/08-localize.md) | Standalone single-record and batch Lead-DBS Localize configuration (`apply`) with shared MATLAB session & UI sync, plus contact-overlap QC inspection (`inspect`) |

## Quick Example

> Replace `/Volumes/Data/demo` with the real local path to your project root on your machine.

```bash
conda run -n lfptp lfptp run \
  --subject-path /Volumes/Data/demo/derivatives/lfptensorpipe/sub-001 \
  --record gait \
  --trial cycle-l \
  --config /Volumes/Data/demo/dataset/configs/align/lfptensorpipe_alignment_cycle-l_config.json
```

## Related Documentation

- [Desktop App Tutorial](APP_TUTORIAL.md) (see [Chapter 07](tutorial/07-reproduction-and-configs.md) for a full demo replay script)
- [Desktop App Control Reference](APP_CONTROL_REFERENCE.md)
- [Installation Guide](INSTALL.md)
