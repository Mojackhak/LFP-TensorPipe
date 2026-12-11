---
---

# 03\. Named Variant Plans

[← 02. `lfptp export` & Replay](02-export-and-replay.md) · [CLI Index](../CLI.md) · [Next: 04. `lfptp compare-features` →](04-compare-features.md)

## 1. Plan Structure & Execution

Named variant plans execute reproducible preprocessing ablations, parameter sensitivity sweeps, and independent computational repeats from a single frozen Raw snapshot while leaving the original project completely read-only.

```json
{
  "base": {
    "preprocess": "configs/preprocess.json",
    "tensor": "configs/tensor.json",
    "alignment": "configs/align.json",
    "features": "configs/features.json",
    "epoch_selection": "decisions/include.json"
  },
  "variants": [
    {"name": "baseline", "repeats": 2},
    {"name": "skip_ecg", "overrides": {"preprocess": {"ecg_artifact_removal": {"action": "skip"}}}}
  ]
}
```

Run the plan with `--output-root`:

```bash
conda run -n lfptp lfptp run \
  --subject-path /study/derivatives/lfptensorpipe/sub-001 \
  --record gait \
  --trial cycle-l \
  --config plan.json \
  --output-root /results/gait_ecg
```

The output root stores the frozen input snapshot and isolated per-run derivative trees (`baseline/run-01`, `baseline/run-02`, `skip_ecg/run-01`, etc.), each with a `run.json` manifest recording effective configs, software identity, stage outcomes, and accepted result generation IDs. Re-invoking against the same `--output-root` allocates new run directories without overwriting earlier runs.

## 2. Override & Stage-Reuse Semantics

- **Baseline & independent repeats**: The first variant defines the baseline. Additional `repeats` always recompute every numerical stage independently from the frozen Raw snapshot.
- **Scoped stage reuse for changed variants**:
  - Preprocessing steps before the first changed choice can be reused from the baseline.
  - Tensor metrics are reused when their effective parameters and consumed Finish inputs match (Burst also verifies baseline annotations).
  - Align reuses compatible trial generations and source-event selections; Features retains prior numerical outputs when only unrelated phases change, recording computed/retained/relabeled counts in its log.
  - Partial overrides inside Model Notch preserve unspecified settings for that method; switching ECG method adopts the new method's defaults; replacing anchor tables, per-channel CleanLine thresholds, or embedded epoch selections supplies the complete replacement.
  - Explicit `base.epoch_selection` overrides any epoch selection embedded inside `base.alignment`.
- **Epoch matching policy**: Set `alignment.epoch_match` to `"exact"` (require identical candidate sets) or `"common"` (permit missing/extra candidates across sensitivity variants). By default, sensitivity variants use `"common"` and independent repeats use `"exact"`.
- **Fault isolation**: If one variant fails, its stage and error are recorded in `run.json` and independent remaining variants continue.

## 3. Software Identity Provenance

Every `run.json` and exported config records `software` identity collected once per process: distribution version, `git_commit` / `git_describe` (in source checkouts), installed package versions, source modification status, or desktop build metadata. Changing only exporter metadata never invalidates comparison settings or stage reuse.

---

[← 02. `lfptp export` & Replay](02-export-and-replay.md) · [Next: 04. `lfptp compare-features` & Python PSI →](04-compare-features.md)
