# Alignment and Extract Features benchmarks

## Align Epochs

Synthetic annotation times use a 500 Hz source clock. The input tensor retains
every twelfth source sample, with a 24 ms step. Each archive contains the input
tensor, annotations, expected and observed outputs, a case table, and a figure.
Compare epoch eligibility, epoch order, output axes and the NaN mask with the
fixture. Compute the maximum absolute error over samples that are finite in
both the reference and measured output.

| Method | Construction and scored behavior | Archived result |
| --- | --- | --- |
| Line Up Key Events | Assign 1, 4, 2, 5 and 1 to the five gait anchors and interpolate between them. Use the 0.600–2.000 s duration gate, 10 percentage points of anchor tolerance, BAD exclusion and 101 output points. Compare retained interval pairs and the aligned template. | The baseline matched 17/17 decisions and retained nine cycles. The maximum finite error was 2.602e-13 a.u. [Cases](/Volumes/VAL/pd/summary/benchmarks/alignment/line_up_key_events/tables/line_up_key_events_cases.md) |
| Stack Trials | Use ramps from 1 to 5 between the first and last retained tensor columns of each nonzero annotation. Compare interval eligibility and the full ramp over 0–100%, including both endpoints. | The baseline matched 11/11 decisions and retained five epochs. The maximum finite error was 1.776e-15 a.u. [Cases](/Volumes/VAL/pd/summary/benchmarks/alignment/stack_trials/tables/stack_trials_cases.md) |
| Clip Around Event | Encode the zero-based tensor column index divided by 8192 and score the source samples recovered in the left and right windows. Check duration and BAD gates, padding, point onsets and support at both record boundaries. | The interval baseline matched 9/9 decisions, with zero mask mismatches and maximum finite error of 5.551e-17 a.u. The onset-only run retained all three point cases. [Cases](/Volumes/VAL/pd/summary/benchmarks/alignment/clip_around_event/tables/clip_around_event_cases.md) |
| Stitch Trials | Use plateaus of 2 and 8 in the retained spans, with a known missing sample in the second span. Score interval unions, rejection, the 0.720 s seam, and interpolation confined to each retained segment. | The native copy and 20 Hz runs passed. The baseline and BAD-disabled runs had one extra NaN each. The maximum finite error was zero. [Cases](/Volumes/VAL/pd/summary/benchmarks/alignment/stitch_trials/tables/stitch_trials_cases.md) |
| Cue-response | Assign 1, 4, 2 and 5 to the pre-cue, cue, response and post-response anchors. Use explicit cue-response pairs and an inclusive 0.480 ± 0.240 s reaction-time band. Check pairing, BAD exclusion, boundary coverage and the two tolerance endpoints. | All eight baseline pairing decisions and all six tolerance-band decisions agreed with the reference. The tolerance run retained four pairs, including both endpoints. The baseline and BAD-disabled runs each had one extra NaN. The baseline maximum finite error was 2.729e-13 a.u. [Cases](/Volumes/VAL/pd/summary/benchmarks/alignment/cue_response/tables/cue_response_cases.md) |

The Stitch mismatches occurred at zero-based output columns 44 in the baseline
and 46 with BAD exclusion disabled. Cue-response produced an extra NaN at
column 34 in both affected runs. The case tables record these as mask failures
independent of the finite-value comparisons.

In the synthetic A7 fixed-window comparisons, TensorPipe, FieldTrip and
MNE-Python selected the same 25 Stack columns and 15 Clip columns. The archived
sample-value and event-relative time-axis errors were zero for the tested
windows. The comparison used FieldTrip commit `f4be6fca9` and MATLAB R2024b.

Use 30 × 25 mm plotting boxes with `Original timing` and `Aligned timing` strips.
Measure a 1.50 mm gap between the y-axis title and the tick labels in the
exported PDF. Place a single shared legend inside one plotting box.
[Publication plot parameters](../PLOT_PARAMETERS.md#alignment-panel-label-spacing)
