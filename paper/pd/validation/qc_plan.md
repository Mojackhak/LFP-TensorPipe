# Quality-control plan for the manuscript revision

Status: plan, 2026-12-04. The revision is due on 2026-12-11.

## Scope

Reviewer 1, comment 7, asks for two things:

- the recommended criteria for the manual review that follows automatic bad-segment detection;
- how subjective decisions affect reproducibility across users.

Two workflow stages involve manual QC decisions:

1. **Bad-span QC** in Preprocess Signal, at the Filter step: an automatic proposal, followed by manual review.
2. **Epoch QC** in Align Epochs: fixed eligibility rules, then rule-based flags in the Epoch Inspector, then manual inclusion decisions.

Decisions made on 2026-12-04:

- No ground-truth benchmark for the automatic detector. It only proposes spans; the reviewer decides what is retained.
- No comparison between automatic-only and reviewed annotations. The workflow always includes a review, so an automatic-only run is not a scenario that users run.
- Cross-user reproducibility will be measured with an independent second reviewer.

## Current procedure

### Bad-span QC

The automatic proposal is `mark_lfp_bad_segments` in
[filter.py](../../../src/lfptensorpipe/preproc/filter.py). Its defaults are in
`BadAnnotationConfig`.

- **Input:** detection runs on a copy filtered with the Filter step's high-pass and line-noise settings. Channels already listed in `raw.info["bads"]` are excluded.
- **Epochs:** the record is cut into non-overlapping 1 s epochs, plus one end-aligned epoch that covers the tail.
- **Range rule:** an epoch is bad when the peak-to-peak amplitude of any channel is below 1 µV or above 1 mV.
- **Autoreject rule:** autoreject `compute_thresholds` estimates a peak-to-peak threshold for each channel from the epochs that pass the range rule. It uses random search with `random_state = 42`. Each threshold is multiplied by 1.5. An epoch is bad when any channel exceeds its threshold.
- **Gap rule:** clean runs shorter than 3 s are marked bad.
- **Merging:** spans within 0.5 s of each other are merged into `BAD` blocks.
- **Channel scope:** the resulting spans apply to all channels.
- **Determinism:** for a given input, parameter set and software version, the proposal is deterministic.

Manual review takes place in the Filter plot. The reviewer accepts, removes, adjusts or adds spans, and marks bad channels.

- The Filter run log stores the review in `params.review_edits`: an ordered list of changes relative to the proposal (`remove_annotations`, `add_annotations`, `remove_bads`, `add_bads`).
  - Each annotation row holds the onset in seconds from the record start, the duration, the description, the channels and the extras.
  - A boundary change is stored as one removal plus one addition; see `review_delta` in [review_edits.py](../../../src/lfptensorpipe/app/preproc/review_edits.py).
- The proposal itself is not stored as a list. The `summary` block of the Filter `config.yml` keeps only the parameters and epoch counts (`n_bad_p2p`, `n_bad_autoreject`).
  - The proposal equals the final annotations minus the added rows plus the removed rows.
  - It can also be regenerated with a preprocessing configuration whose Filter step uses `"review": "detected"`; see [CLI](../../../docs/CLI.md).
- The log does not record whether a removed span came from the detector or was inherited from upstream steps. To tell them apart, compare with the Filter input FIF.

### Epoch QC

Fixed eligibility rules run before QC. They are covered by the
[alignment benchmarks](alignment_features_benchmark.md).

- Epochs that overlap BAD or EDGE annotations are dropped.
- Paradigm limits: gait cycles last 0.6–2.0 s and use a ±10 percentage-point anchor tolerance; turns last 1.0–10.0 s.

Rule-based flags use the factory scheme `A OR B`, extended in the revised PD multi-epoch analysis (`cycle-l`, `turn`, `turn-stack`) to `A OR B OR C`. Epoch Inspector QC is not applied to single-epoch `concat_warper` state trials (`gait/stand`, `gait/walk`, `standing/stand`, `sit/off`, `sit_medon/on`). The rules are implemented in
[inspector_qc.py](../../../src/lfptensorpipe/app/alignment/inspector_qc.py) and
documented in the [control reference](../../../docs/APP_CONTROL_REFERENCE.md).

- **Rule A:** a robust z-score of the preprocessed signal is computed at each aligned position across all candidate epochs, z = (x − median) / (1.4826 × MAD). Positions with fewer than 3 finite epochs or zero MAD are skipped. An epoch is flagged when |z| > 6 persists for at least the minimum excursion duration (`1.0%` of the epoch on `percent`-axis trials `cycle-l` and `turn-stack`; `0.02 s` on `epoch_seconds`-axis trial `turn`) on any channel, with no baseline subtraction. Requiring a minimum duration prevents false flags from single-sample small-sample MAD collapses in non-phase-locked LFP oscillations while retaining sensitivity to sustained amplitude transients.
- **Rule B:** an epoch is flagged when valid signal coverage is below 80% of the epoch window.
- **Rule C:** a robust z-score of `raw_power` is computed across candidate epochs at each aligned time–frequency cell (requiring at least 3 finite epochs and positive MAD). An epoch is flagged when any channel contains a contiguous high or low cluster with |z| > 4 covering at least 5% of the evaluated log-frequency × time area.
- Rules and thresholds are configurable and exported as JSON (`lfptensorpipe_epoch_qc_percent_config.json` for `percent`-axis trials and `lfptensorpipe_epoch_qc_seconds_config.json` for `epoch_seconds`-axis trials).

Manual decisions use the Include column, Exclude flagged, the Preview of flagged versus retained epochs, and Notes.

- Finish stores, for each epoch, the include decision, the notes, the automatic-exclusion evidence and the QC result; see `finish_review_snapshot` in [epoch_view.py](../../../src/lfptensorpipe/app/alignment/epoch_view.py).
- The run log keeps `picked_epoch_indices`.

## Cohort facts

### Submitted analysis

The submitted analysis used the March 2026 records (`sit`, `sit_medon`, `gait`).

- **Bad spans:** they were cut out and the retained segments stitched, marked by `EDGE_concat` (Fig. 4 legend). Proposals and manual changes were not stored separately, so the March review cannot be decomposed into the two.
- **Epochs:** review was visual. Rule-based epoch QC did not exist yet.

The counts below are the last `picked_epoch_indices` after the last run in each alignment log under `/Volumes/VAL/pd/derivatives/lfptensorpipe`.

| Trial | Method | Subjects | Epochs | Excluded |
| --- | --- | ---: | ---: | ---: |
| gait `cycle-l` | Line Up Key Events | 13 | 111 | 1 |
| gait `turn` | Clip Around Event | 6 | 18 | 0 |
| gait `turn-stack` | Stack Trials | 6 | 20 | 0 |
| gait `stand`, `walk` | Stitch Trials | 14, 14 | 1 per record | 0 |
| `sit` `off`, `sit_medon` `on` | Stitch Trials | 14, 7 | 1 per record | 0 |

This tree does not hold every trial behind the figures. For example, it contains the medication-ON trials of only 7 of the 14 medication subjects.

### Re-processed records

The `*0` records were re-processed on 2026-11-29. So far only Raw, Signal Repair and Filter have been run. Forty-five records have a finalized Filter review, covering 122.6 min of 6-channel signal.

| Records | n | Signal (min) | Edited | Removed spans | Added spans |
| --- | ---: | ---: | ---: | --- | --- |
| `sit0` | 15 | 51.7 | 9 | 19 (42.5 s) | 7 (133.7 s) |
| `sit_medon0` | 9 | 27.8 | 6 | 22 (25.1 s) | 10 (9.0 s) |
| `gait0` | 14 | 28.4 | 11 | 54 (204.5 s) | 51 (177.0 s) |
| `standing0` | 7 | 14.6 | 4 | 6 (10.1 s) | 5 (32.3 s) |

- Of the 101 removed spans, 92 were automatic proposals. The other 9 were inherited from the Filter input: one each in sub-002, sub-006 and sub-012 `sit0`, five in sub-015 `gait0`, and one in sub-015 `standing0`.
- In sub-002 `sit0` alone, BAD grows from 24.8 s in the proposal to 119.8 s after review.
- Some subjects have no separate `sit_medon` record, so `sit0` is not purely medication-OFF.
- sub-001 `gait0` has no finalized review yet.

## Manuscript additions

| Location | Addition |
| --- | --- |
| Participants, "prespecified quality criteria" | Define the recording-level criteria: missing synchronization tags or zero eligible epochs for a paradigm (no post-hoc minimum retained duration cutoff). |
| Methods, LFP preprocessing | Replace the two bad-span sentences with Draft 1. |
| Methods, alignment | Add Draft 2 after the sentence on discarding epochs that overlap bad spans. |
| Discussion, reproducibility | State that manual decisions are stored relative to deterministic proposals and can be replayed. Report the second-reviewer results as the remaining user-dependent variability. |
| Supplementary Table SX | QC criteria (below). |
| Supplementary results | Second-reviewer agreement and feature-level agreement. |
| Response to R1.7 | Draft 3. |

Draft 2 describes rule-based epoch QC. Use it only if the revised results are produced with that QC. Otherwise, describe the original visual review and present rule-based QC as the current default.

## Second-reviewer study

The study uses all 45 re-processed records.

1. Finalize Supplementary Table SX so that it states the criteria reviewer A actually applied.
2. Prepare a separate project copy for reviewer B. It contains the Raw and Signal Repair outputs but no Filter review. Rename the records so that the medication state is hidden.
3. Run Filter detection in the copy. Confirm that each proposal equals reviewer A's reconstructed proposal.
4. Reviewer B reviews independently using Table SX, without access to reviewer A's decisions. If epoch decisions remain manual in the revised analysis, B also makes those decisions.
5. Export B's review decisions and run the downstream steps as a variant. Compare the feature tables with A's using `lfptp compare-features`.

Metrics:

- **Bad spans:**
  - Report the Dice coefficient of the A and B BAD masks, per record and pooled, and the per-record difference in BAD duration.
  - Report Cohen's κ only as a secondary measure, because BAD prevalence is low and varies across records.
  - Spans inherited from upstream are shared by both reviewers, so report agreement both with and without them.
- **Epochs:** report percent agreement and list the discordant epochs. κ is not informative when exclusions are rare.
- **Features:**
  - Report ICC(A,1) and a Bland–Altman analysis for each reported feature.
  - Report the direction and significance of each reported contrast under A and under B.

## Open decisions

- Resolved on 2026-12-05:
  - Revised figures and statistics use the finalized re-processed cohort records (`sub-001`–`sub-015`, 46 records) with rule-based Epoch Inspector QC (`A OR B OR C`) applied to multi-epoch trials (`cycle-l`, `turn`, `turn-stack`) and disabled on single-epoch `concat_warper` trials.
  - No post-hoc minimum retained recording duration (`[Y]`) cutoff is applied; subjects with zero eligible epochs for a paradigm are skipped for that paradigm.
- Remaining placeholders / decisions:
  - [X]: the duration threshold for a persistent abnormality confined to one channel;
  - the boundary rule for adjusting proposed spans;
  - the condition for overriding an epoch flag;
  - who reviewer B is, and when they can do the review.

## Proposed schedule

| Date | Task |
| --- | --- |
| Dec 5 | Finalize Table SX. Prepare and verify reviewer B's copy. |
| Dec 5–7 | Reviewer B reviews 45 records (122.6 min of signal). |
| Dec 5–8 | Run the remaining steps for reviewer A's records. |
| Dec 8–9 | Run B's variant. Compute agreement and compare features. |
| Dec 10 | Fill the placeholders and finalize the text. |

## Text drafts

### Draft 1: Methods, bad-span QC

> Bad-span quality control combined an automatic proposal with manual review. The proposal was computed on a filtered copy of each recording, excluding channels already marked as bad. The recording was divided into non-overlapping 1-s epochs, plus one end-aligned epoch covering the remainder. An epoch was proposed as bad when the peak-to-peak amplitude of any channel was below 1 µV or above 1 mV, or exceeded a channel-specific threshold estimated with autoreject [20] from the remaining epochs (random search with a fixed seed; thresholds multiplied by 1.5). Clean intervals shorter than 3 s were added to the bad spans, and spans within 0.5 s of each other were merged. Proposed spans applied to all channels. For a given recording, parameter set and software version, the proposal is deterministic.
>
> The reviewer then inspected the time series together with the PSD and TFR views and accepted, removed, adjusted or added spans, or marked channels as bad, following Supplementary Table SX. Spans were kept or added for clipping or saturation, flat or missing signal, step discontinuities and abrupt broadband transients. Proposals containing only narrowband physiological activity, such as high-amplitude beta bursts, were removed. An abnormality confined to one channel for more than [X]% of the recording led to marking that channel as bad instead of annotating spans. Accepted bad spans and recording edges were propagated forward and excluded or masked in the tensor and alignment analyses. Each review is stored as an ordered list of annotation and bad-channel changes relative to the automatic proposal, so it can be replayed exactly or replaced by another reviewer's decisions.

### Draft 2: Methods, epoch QC

> Eligible multi-epoch trials (`cycle-l`, `turn`, and `turn-stack`) were screened in the Epoch Inspector with three rules combined as `A OR B OR C` across every channel; single-epoch stitched state trials (`concat_warper`) were not screened with cross-epoch rules. Rule A flagged a sustained amplitude excursion in the preprocessed time series, defined as an absolute robust z-score above 6 persisting for at least `1.0%` of the epoch on `percent`-axis trials (`cycle-l`, `turn-stack`) or `0.02 s` on `epoch_seconds`-axis trials (`turn`), where z was computed across all candidate epochs from the median and scaled median absolute deviation (1.4826 × MAD), skipping points with fewer than three finite epochs or zero MAD. Rule B flagged valid preprocessed signal coverage below 80% of the epoch window. Rule C flagged a time–frequency power excursion in `raw_power`, defined as a contiguous cluster of |z| > 4 (computed across candidate epochs with at least three finite epochs and positive MAD) covering at least 5% of the evaluated log-frequency × time area on any channel. Epochs meeting A, B, or C were compared with the retained epochs in the preview. Flagged epochs were excluded unless [e.g., the excursion was confined to a channel not used in the analysis], and unflagged epochs were excluded only for a reason recorded in the epoch notes. The inclusion decision, the rule evidence for each automatic exclusion and the notes are saved with the exported tables.

### Supplementary Table SX: QC criteria

| Stage | Finding | Typical appearance | Action |
| --- | --- | --- | --- |
| Bad span | Clipping or saturation | Flattened peaks at the amplitude limit | Keep or add BAD |
| Bad span | Flat or missing signal | Near-zero amplitude or a packet-loss gap | Keep or add BAD |
| Bad span | Step discontinuity | Abrupt baseline shift | Mark BAD across the transition |
| Bad span | Broadband transient | Abrupt high-amplitude event, broadband in the TFR | Keep or add BAD |
| Bad span | Physiological oscillation | Narrowband TFR peak with a smooth envelope | Remove the proposal |
| Bad span | Boundary | — | [e.g., keep the 1-s proposal boundaries unless the artifact fills less than half of the block] |
| Channel | Persistent single-channel abnormality | One channel abnormal for more than [X]% of the recording | Mark the channel bad instead of annotating spans |
| Recording | Insufficient data | Missing synchronization tags or zero eligible epochs for a paradigm (no minimum duration cutoff) | Skip that paradigm for that subject |
| Epoch | Rule A, B, or C flag (multi-epoch trials only; disabled on `concat_warper`) | Signal \|z\| > 6 for ≥ 1.0% (`percent` axis) or ≥ 0.02 s (`epoch_seconds` axis), valid signal coverage < 80%, or `raw_power` \|z\| > 4 contiguous cluster ≥ 5% area | Exclude unless [override condition]; record the reason |
| Epoch | Other exclusion | e.g., an event-annotation error found on review | Exclude only with a note |

### Draft 3: Response to Reviewer 1, comment 7

> We agree and have expanded the description of both quality-control stages. First, the Methods now specify the automatic rules and parameters for bad-span detection and for epoch screening. Second, Supplementary Table SX lists the manual-review criteria: what to annotate, what not to annotate, when to mark a channel as bad, and when an epoch flag may be overridden. Third, every manual decision is stored relative to the deterministic automatic proposal (annotation and bad-channel changes for bad spans; inclusion, rule evidence and notes for epochs), so a review can be replayed exactly or replaced by another reviewer's decisions. Fourth, to quantify how subjective decisions affect reproducibility across users, a second reviewer, blind to medication state, independently reviewed all [45] recordings from the same automatic proposals using these criteria. Agreement was [Dice] for bad spans and [percent agreement] for epoch inclusion; the reported features showed ICC(A,1) of [ ], and all reported contrasts retained their direction and significance [confirm]. In the original analysis, epoch-level review excluded 1 of 111 gait cycles and no turn epochs, and the state comparisons used one stitched epoch per recording, so epoch-level judgment had little influence on the reported results.
