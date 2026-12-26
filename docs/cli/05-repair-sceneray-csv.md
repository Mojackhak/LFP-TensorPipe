---
---

# 05\. `lfptp repair-sceneray-csv`

[← 04. `lfptp compare-features` & Python PSI](04-compare-features.md) · [CLI Index](../CLI.md) · [Next: 06. `lfptp signal-repair` →](06-signal-repair.md)

## 1. When to Use This Command

Use `lfptp repair-sceneray-csv` (or `python -m lfptensorpipe.io.sceneray.repair`) before importing SceneRay recordings when raw CSV files show hardware packet-clock interference—such as narrow peaks at `fs / 10` (`~41.84 Hz`) and its harmonics, periodic comb lines (`~1.67 Hz` spacing), broadband high-frequency humps, or periodic `~2 s` transient glitches.

This command is CLI-only (it does not modify or open the desktop GUI) and preserves physiological low-frequency activity—including neural rhythms, ECG, and respiratory components—for downstream preprocessing.

## 2. Quick Start & Arguments

```bash
# Repair a single SceneRay recording and generate a PSD QC plot
conda run -n lfptp lfptp repair-sceneray-csv \
  --input /data/project/sourcedata/sub-001/lfp/foot/raw/SCENERAY001_20000101000000_uv.csv \
  --skip-initial-s 5.0 \
  --qc-plot \
  --report /results/repair_report.json

# Batch-repair an entire sourcedata folder recursively
conda run -n lfptp lfptp repair-sceneray-csv \
  --input-root /data/project/sourcedata/sub-001 \
  --skip-initial-s 5.0 \
  --qc-plot \
  --report /results/sub001_repair_report.json
```

| Argument | Requirement & Meaning |
|---|---|
| `--input` | Path to one SceneRay `*_uv.csv` or `*_uv_reorg.csv` file (mutually exclusive with `--input-root`) |
| `--input-root` | Directory scanned recursively for `*_uv.csv` and `*_uv_reorg.csv` files, automatically skipping hidden `._*` files and `*.orig.csv` backups (mutually exclusive with `--input`) |
| `--sigma-g` | Optional positive float (default `0.60`). Smoothing scale in seconds for tracking slow clock-artifact amplitude drift |
| `--ar-order` | Optional integer `1–120` (default `40`). Spectral whitening order used to separate narrowband neural peaks from hardware clock ripples |
| `--drift-sigma-s` | Optional float `>= 1.5` (default `12.0`). Smoothing scale in seconds for tracking slow clock-harmonic drift (smaller values track faster drift) |
| `--narrow-df-hz` | Optional float `0.0–2.5` (default `0.60`). Half-bandwidth in Hz around each clock harmonic for cleaning residual exact-harmonic peaks (`0` disables) |
| `--pol-max-df-hz` | Optional float `0.0–12.0` (default `10.0`). Maximum sideband offset in Hz for cleaning modulated clock sidebands (`0` disables) |
| `--sideband-sensitivity` | Optional float `0.5–2.0` (default `1.0`). Threshold multiplier for residual sideband cleaning (values `< 1.0` clean stubborn subtle skirts more actively; values `> 1.0` are more conservative) |
| `--auto-tune` | Optional flag. Automatically runs a fast parameter sweep only on hard-to-recover recordings that still show residual clock peaks, comb lines, or over-subtraction dips under default settings, converging to the best dip-free parameter combination and recording the result in `--report` |
| `--skip-initial-s` | Optional non-negative float (default `0.0`). Initial acquisition duration in seconds (on the raw recording timeline) to exclude from estimation, repair, and QC PSD plots when the start of recording is still settling; those initial samples remain unmodified in the CSVs |
| `--reprocess-from-orig` | Optional flag. When `*.orig.csv` backups already exist, re-read the untouched backups and regenerate repaired outputs without touching any backup |
| `--dry-run` | Optional flag. Preview which recordings would be processed without renaming or writing files |
| `--qc-plot` | Optional flag. Save a before/after PSD comparison PNG (`<stem>_repair_psd_qc.png`) next to each CSV showing every source channel and derived adjacent bipolar pair |
| `--report` | Optional output path for a JSON summary report |

### Fine-Tuning Hard-to-Recover Recordings

Default settings clean most recordings cleanly in a single pass. If a recording still shows residual clock peaks or subtle sidebands in its QC PNG, add `--auto-tune` to automatically sweep the fine-tuning parameters only when needed, or override individual flags manually:

```bash
# Reprocess a batch with automatic parameter convergence on stubborn recordings
conda run -n lfptp lfptp repair-sceneray-csv \
  --input-root /data/project/sourcedata \
  --reprocess-from-orig \
  --skip-initial-s 5.0 \
  --auto-tune \
  --qc-plot \
  --report /results/repair_autotune_report.json

# Or manually adjust specific parameters on one stubborn recording
conda run -n lfptp lfptp repair-sceneray-csv \
  --input /data/project/sourcedata/sub-001/lfp/hand/raw/SCENERAY001_20000101000000_uv.csv \
  --reprocess-from-orig \
  --skip-initial-s 5.0 \
  --drift-sigma-s 6.0 \
  --sideband-sensitivity 0.85 \
  --qc-plot
```

## 3. Backup Safety & Output Files

- **Original files are never lost**: Before writing repaired outputs, `foo_uv.csv` is renamed to `foo_uv.orig.csv` and an existing `foo_uv_reorg.csv` is renamed to `foo_uv_reorg.orig.csv`. Standard SceneRay importers ignore `.orig.csv` backups while continuing to match the companion `foo.txt` sidecar to the repaired filenames.
- **Equivalent `_uv.csv` and `_uv_reorg.csv` outputs**: When repairing `foo_uv.csv`, both the repaired `foo_uv.csv` and an equivalent repaired `foo_uv_reorg.csv` are written safely (use `foo_uv_reorg.csv` for downstream import). Standalone `foo_uv_reorg.csv` files are also supported directly.
- **Safe re-runs**: If `*.orig.csv` already exists and `--reprocess-from-orig` is not passed, the recording is skipped so backups are never overwritten by already-repaired data.
- **Format integrity**: Metadata header rows, `Packet Index`, `Tag Index`, `Tag Code`, `Time (s)`, channel DC means (on valid post-skip samples), and packet-loss gaps are preserved without fabricating missing rows.

## 4. What the Repair Cleans (and Preserves)

All channels are aligned on the hardware packet timeline so missing packets never disrupt artifact phase:

- **Packet-clock harmonics & super-frame comb lines**: Removes static `fs / 10` harmonic ripples, static and time-varying `50`-packet super-frame comb patterns, and slow harmonic amplitude drift, as well as residual sidebands and Nyquist (`fs / 2`) skirts, while preserving physiological rhythms (such as `~40 Hz` gamma) and avoiding over-subtraction dips.
- **Broadband switching humps & radio bursts**: Detects and removes discrete packet-level state switching, residual slot-locked jitter, and super-frame radio-burst excess to restore a flat high-frequency noise floor (`>= ~75 Hz`) while leaving stationary neural signals untouched.
- **Monopolar and derived bipolar consistency**: Cleans both differential (adjacent same-reference bipolar) and common-mode clock sidebands and differential slot-locked jitter so derived bipolar pairs neither retain residual clock peaks nor suffer common-mode over-subtraction dips.
- **Drifting non-clock harmonic interference**: When multiple channels share a strong frequency-drifting harmonic interference above `55 Hz` (fundamental plus exact second harmonic), removes the tracked interference cleanly without carving a broad notch or altering lower-frequency activity.
- **Periodic `~2 s` transient glitches**: When a recording exhibits a periodic `~2 s` impulse train, repairs only isolated short spikes inside that narrow periodic time window and leaves the rest of the trace untouched.
- **Recommended workflow with `--skip-initial-s`**: If you exclude an unstable startup window (for example `--skip-initial-s 5.0`), inspect `<stem>_repair_psd_qc.png` before importing and mark the same raw-timeline initial window as `BAD` during import/preprocessing.

## 5. Exit Codes

| Exit Code | Meaning |
|---|---|
| `0` | All requested files completed (or dry-run / skip completed cleanly) |
| `1` | Parsing or processing failure on one or more files |
| `2` | Invalid arguments or missing input path |
| `130` | User interruption (`Ctrl+C`) |

---

[← 04. `lfptp compare-features` & Python PSI](04-compare-features.md) · [CLI Index](../CLI.md) · [Next: 06. `lfptp signal-repair` →](06-signal-repair.md)
