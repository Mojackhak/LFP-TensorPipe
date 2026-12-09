# Alignment and Extract Features benchmarks

## Align Epochs

Synthetic annotation times use a 500 Hz source clock. The input tensor retains
every twelfth source sample, with a 24 ms step. Each archive contains the input
tensor, annotations, expected and observed outputs, a case table, and a figure.
Compare epoch eligibility, epoch order, output axes and the NaN mask with the
fixture. Compute the maximum absolute error over samples that are finite in
both the reference and measured output.

When an aligned coordinate lands on a native sample center, its mask and value
come from that sample alone. Treat indices within 1e-12 samples or four times
the float64 spacing at their nearest integer, whichever is larger, as roundoff.
A genuinely fractional coordinate uses the two bracketing source samples
and propagates missingness from either one.

| Method | Construction and scored behavior | Archived result |
| --- | --- | --- |
| Line Up Key Events | Assign 1, 4, 2, 5 and 1 to the five gait anchors and interpolate between them. Use the 0.600–2.000 s duration gate, 10 percentage points of anchor tolerance, BAD exclusion and 101 output points. Compare retained interval pairs and the aligned template. | The baseline matched 17/17 decisions and retained nine cycles. The maximum finite error was 2.602e-13 a.u. [Cases](/Volumes/VAL/pd/summary/benchmarks/alignment/line_up_key_events/tables/line_up_key_events_cases.md) |
| Stack Trials | Use ramps from 1 to 5 between the first and last retained tensor columns of each nonzero annotation. Compare interval eligibility and the full ramp over 0–100%, including both endpoints. | The baseline matched 11/11 decisions and retained five epochs. The maximum finite error was 1.776e-15 a.u. [Cases](/Volumes/VAL/pd/summary/benchmarks/alignment/stack_trials/tables/stack_trials_cases.md) |
| Clip Around Event | Encode the zero-based tensor column index divided by 8192 and score the source samples recovered in the left and right windows. Check duration and BAD gates, padding, point onsets and support at both record boundaries. | The interval baseline matched 9/9 decisions, with zero mask mismatches and maximum finite error of 5.551e-17 a.u. The onset-only run retained all three point cases. [Cases](/Volumes/VAL/pd/summary/benchmarks/alignment/clip_around_event/tables/clip_around_event_cases.md) |
| Stitch Trials | Use plateaus of 2 and 8 in the retained spans, with a known missing sample in the second span. Score interval unions, rejection, the 0.720 s seam, and interpolation confined to each retained segment. | The replay matched all four reference masks, with zero finite error. [Cases](/Volumes/VAL/pd/summary/benchmarks/alignment/stitch_trials/tables/stitch_trials_cases.md) · [Interpolation mask replay](/Volumes/VAL/pd/summary/benchmarks/alignment/stitch_trials/data/interpolation_mask_validation.json) |
| Cue-response | Assign 1, 4, 2 and 5 to the pre-cue, cue, response and post-response anchors. Use explicit cue-response pairs and an inclusive 0.480 ± 0.240 s reaction-time band. Check pairing, BAD exclusion, boundary coverage and the two tolerance endpoints. | All eight baseline pairing decisions and all six tolerance-band decisions agreed with the reference. The tolerance run retained four pairs, including both endpoints. All 12 replayed configurations matched the reference masks, with maximum finite error of 1.323e-13 a.u. [Cases](/Volumes/VAL/pd/summary/benchmarks/alignment/cue_response/tables/cue_response_cases.md) · [Interpolation mask replay](/Volumes/VAL/pd/summary/benchmarks/alignment/cue_response/data/interpolation_mask_validation.json) |

The original tables recorded extra NaNs at zero-based Stitch output columns
44 in the baseline and 46 with BAD exclusion disabled, and at Cue-response
column 34 in both affected runs. The Stitch queries should select native
columns 3694 and 3696, both with value 8 a.u. The Cue-response query should
select native column 2774 with value 3 a.u. Floating-point arithmetic placed
the Stitch queries at 14.000000000000036 and 15.999999999999714 within the
second piece and placed the Cue-response query at 2774.0000000000005. The
former exact-index check interpolated these coordinates with the adjacent
missing sample. The replay recovered 8, 8 and 3 a.u. at the affected
columns and retained the true NaN at Stitch column 45 and Cue-response
column 35 in the affected runs.

In the synthetic A7 fixed-window comparisons, TensorPipe, FieldTrip and
MNE-Python selected the same 25 Stack columns and 15 Clip columns. The archived
sample-value and event-relative time-axis errors were zero for the tested
windows. The comparison used FieldTrip commit `f4be6fca9` and MATLAB R2024b.

Use 30 × 25 mm plotting boxes with `Original timing` and `Aligned timing` strips.
Measure a 1.50 mm gap between the y-axis title and the tick labels in the
exported PDF. Place a single shared legend inside one plotting box.
[Publication plot parameters](../PLOT_PARAMETERS.md#alignment-panel-label-spacing)

Run the [alignment replay](alignment_replay.py) from the repository root:

```sh
python -m paper.pd.validation.alignment_replay --archive "$BENCH/alignment"
```

Set `BENCH` to the study benchmark directory. For each of the five methods,
the replay reads `data/fixture_manifest.json`, `data/annotations.csv`,
`data/input_tensor.npz`, `data/validation.json` and `data/alignment_outputs.npz`
from the archive. It compares the production output with the saved analytic
reference arrays and prints the outcome. Source-sample boundaries are half-open. A BAD
annotation whose last boundary is the first sample of the next epoch has
zero overlap, including when its end is reconstructed from onset and duration.
Each of the 39 configurations is also replayed with the Raw starting at
sample 500,003. Sample-aligned annotations must give the same epoch
decisions and numerical outputs at both origins. Onsets between samples
retain their stored timing.

## Extract Features

The checks use seeds 42–61. Compare the saved feature labels with the
configured bands and phases. Every value must be finite and within an
absolute error of 1e-12 of its analytic reference in the stated units.

### Ordinary band-by-phase Mean

Use a 120 s aligned tensor of shape `(1, 1, 23, 5000)` with 1 Hz steps from
13 to 35 Hz and 5,000 equally spaced phase coordinates from 0 to 100%.
The bands are Low beta [13, 20) Hz and High beta [20, 35) Hz. Phase A
covers [0, 60) s and phase B covers [60, 120) s.

At phase percentage p, the prescribed log2-power band means are
`L(p) = 0.5 + p / 50` and `H(p) = 4.5 - p / 50`. Interpolate across
frequency from `2L(p) - 2.5` at 13 Hz to 2.5 at 20 Hz and `2H(p) - 2.5`
at 35 Hz. Add opposite uniform perturbations on [−0.25, 0.25] to
mirrored interior frequency pairs. Each pair cancels in the band integral.
Evaluate the linear mean functions at 25% and 75% to obtain the phase
references. For Raw Power, use `P = 2**Y` for this log2-power profile Y
and compare the dB-domain Mean returned to linear power. For Coherence,
use `C = (Y + 2) / 10` and compare the Mean directly in the native domain.

| Metric and reduction domain | Low beta A, B | High beta A, B | Passed | Maximum absolute error |
| --- | --- | --- | ---: | ---: |
| Raw Power, dB | 2, 4 | 16, 8 | 80/80 | 7.11e-15 a.u. |
| Coherence, native | 0.30, 0.40 | 0.60, 0.50 | 80/80 | 0 |

[Summary](/Volumes/VAL/pd/summary/benchmarks/alignment/extract_features/tables/beta_mean_scalar_summary.md) · [Raw Power recipe and observations](/Volumes/VAL/pd/summary/benchmarks/alignment/extract_features/data/beta_mean_scalar_validation.json) · [Coherence recipe and observations](/Volumes/VAL/pd/summary/benchmarks/alignment/extract_features/data/coherence_mean_scalar_validation.json)

### Clip and Stitch native Mean

Use the same frequency grid on a 120 s source tensor with a 24 ms time
step. The baselines on [12, 18) and [24, 36) s are `2 + g(f)` and
`8 + g(f)`, where `g(f) = (f - 16.5) / 10`. Fill the rest with 10. Add
opposite uniform perturbations to adjacent pairs of interior time samples
at each frequency, with a range of [−0.25, 0.25]. Hold the first and last
samples of each retained segment at baseline. Clip retains the first 6 s
and last 12 s of [12, 36) s. Stitch selects the two retained intervals
directly. Both use native-domain reduction in this fixture.

| Elapsed phase | Low beta mean-scalar | Mean-spectral at frequency f |
| --- | ---: | --- |
| [0, 18) s | 6 | `6 + g(f)` |
| [5.976, 6) s | 2 | `2 + g(f)` |

All 80 scalar and 1,840 frequency-wise spectral comparisons passed. Their
maximum absolute errors were 0 and 1.78e-15 a.u., respectively.
[Summary](/Volumes/VAL/pd/summary/benchmarks/alignment/extract_features/tables/clip_stitch_piecewise_mean_summary.md) · [Seed observations](/Volumes/VAL/pd/summary/benchmarks/alignment/extract_features/data/clip_stitch_piecewise_mean_validation.json)

### Native Burst phase scalars

Encode three threshold-normalized events on a 120 s, 500 Hz Low beta tensor
with valid zero background. Place the first event at [11, 14) s with base
amplitude 2. Draw the second onset from the native samples in [15, 16] s
with a 1 s duration and base amplitude 32. Draw the third onset from
[22, 24] s with a 5 s duration and base amplitude 9. Add opposite
uniform perturbations on [−0.25, 0.25] to adjacent pairs in log2 amplitude,
splitting the first event at 13 s for pairing. Stack the source epoch
[10, 30) s using a 20 Hz aligned display axis.

| Elapsed phase | Occupancy (%) | Rate (events/s) | Mean duration (s) | Geometric mean amplitude (threshold multiples) |
| --- | ---: | ---: | ---: | ---: |
| [0, 10) s | 40 | 0.2 | 2 | 4 |
| [10, 20) s | 50 | 0.1 | 5 | 9 |
| [3, 7) s | 50 | 0.5 | 1 | 8 |

All 240 comparisons passed. The maximum errors were 4.26e-14 percentage
points for occupancy, 0 events/s for rate, 8.88e-16 s for mean duration,
and 4.44e-14 threshold multiples for amplitude.
[Summary](/Volumes/VAL/pd/summary/benchmarks/alignment/extract_features/tables/native_burst_scalar_summary.md) · [Seed observations](/Volumes/VAL/pd/summary/benchmarks/alignment/extract_features/data/native_burst_scalar_validation.json)

### Reproduce Table S10

From the repository root, run the [benchmark runner](extract_features_benchmark.py)
with a fresh output directory for the ordinary band/phase CSV, native tables and
JSON observations. The ordinary means use the feature extraction operator on
aligned tensors. The two native checks stage synthetic
Tensor inputs in temporary records and runs Align Epochs, Finish, and
Extract Features through the application services.

```sh
conda run -n lfptp python -m paper.pd.validation.extract_features_benchmark /path/to/results
```
