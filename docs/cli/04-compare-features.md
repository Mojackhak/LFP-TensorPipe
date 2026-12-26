---
---

# 04\. `lfptp compare-features` & Python PSI Execution

[← 03. Named Variant Plans](03-variant-plans.md) · [CLI Index](../CLI.md) · [Next: 05. `lfptp repair-sceneray-csv` →](05-repair-sceneray-csv.md)

## 1. Comparing Published Feature Runs (`lfptp compare-features`)

Compare two extracted feature runs numerically for computational repeatability (`--mode repeat`) or preprocessing sensitivity (`--mode sensitivity`):

```bash
conda run -n lfptp lfptp compare-features \
  --reference /results/gait_ecg/baseline/run-01 \
  --candidate /results/gait_ecg/baseline/run-02 \
  --mode repeat \
  --atol 1e-9 \
  --rtol 1e-7 \
  --output /results/repeat
```

Use `--mode sensitivity` when comparing a variant run (e.g., `skip_ecg/run-01`) against the baseline. Always pass a fresh `--output` directory for each comparison.

### Output Report Files

| File | Contents |
|---|---|
| `paired.csv` | Matched reference/candidate values and signed difference (`candidate - reference`) in the recorded domain |
| `unmatched.csv` | Unmatched, ambiguous, or differently defined keys (e.g., `different_definition` when `mask_edge_effects` or numerical definitions differ) |
| `coverage.csv` | Per-event finite time–frequency cell counts, valid time durations (in `s` or `%`), and common valid support across both runs |
| `summary.json` | Effective configs, retention counts, missingness breakdown, and overall numerical agreement summary |

### Matching, Independence & Tolerance Rules

- **Join keys**: Observations are paired by `(subject, record, trial, original event, channel or ordered pair, metric, output type, reducer, band, phase)` plus frequency/time coordinates for spectra and traces.
- **Repeat mode (`--mode repeat`)**:
  - Requires distinct `result_generation_id` values for every shared numerical stage (`Finish`, selected Tensor metrics, `Align Run`, `Align Finish`, `Features`) to prove run independence (frozen Raw and skipped preprocessing steps are excluded).
  - Requires equivalent inputs/settings, matching decisions/missingness, at least one finite pair, and `abs(candidate - reference) <= atol + rtol * abs(reference)` (both tolerances default to `0`). Tolerance failures preserve the report and exit with code `1`.
- **Sensitivity mode (`--mode sensitivity`)**: Reports measured differences without enforcing zero-tolerance equivalence; exits with code `1` only if zero finite pairs exist.
- **Phase units & unions**: Phase windows convert between `%` and `s` using accepted epoch duration. Duplicate phase names are compared by their interval union. Native Burst scalar tables always resolve `Band`, `Phase`, and `Value`.
- **Interruption**: `Ctrl+C` during export or comparison exits cleanly with code `130`.

## 2. Python PSI Execution Note

When calling the Python PSI grid directly from scripts, `outer_n_jobs > 1` distributes time blocks across worker processes. Raw arrays are serialized without joblib automatic memmapping, so increasing outer workers raises memory consumption without changing PSI values, masks, or freshness hashes. Standard GUI and CLI orchestration uses one outer PSI worker; `outer_n_jobs` is a Python-only argument and not a JSON config field.

---

[← 03. Named Variant Plans](03-variant-plans.md) · [CLI Index](../CLI.md) · [Next: 05. `lfptp repair-sceneray-csv` →](05-repair-sceneray-csv.md)
