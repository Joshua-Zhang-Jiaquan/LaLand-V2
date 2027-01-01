# Can the frozen neural readout survive offset or ID changes?

The [original frozen exercise](../neural_pairs/DESIGN.md) identified a
difference between aligned and pooled learned features in the small plain
P2 reader. The [collision control](../pair_kernel/TABLES.md) used two sets
of layout generators to study simple features of the raw tokens. All of
these cases are development diagnostics. The generator is familiar and no
new sample is a sealed test.

Reconstruct the same eight 96-way fits from the 768 original examples.
Require the private capture digest, the original public readout digest and
identical final coefficients and whitening fingerprints. Never use any
transfer rows to estimate scales, features, thresholds or vocabulary weights.
Use the neural activations from [the transfer archive](../frozen_transfer/DESIGN.md)
in their native retrieved order. Use only frozen activation pairs and the
original transforms at prediction. Check permutation and single-row
independence in each transfer panel. Use whole assignments and questions
in canonical order for scoring only.

## Matched checks

Each namespace gives 12 layouts of 16 rows, with five correlated views
of each layout. Keep the reported namespaces separate. Use the replica
namespace for the primary check, with reused layouts as a consistency
comparison. The five views are fresh, common shift of the two values,
different shifts on each page, unfamiliar value IDs, and familiar distractors.
Each readout sees all 1,920 inputs.

Primary contrast is the aligned readout's NLL after different shifts
minus its NLL after a common shift. Also report unfamiliar IDs minus fresh
and distractors minus fresh. Positive denotes deterioration. For each
of the five views report pooled pair minus aligned and the remaining
matched controls minus aligned, using the full 96-way NLL. Positive favors
aligned for these between-head comparisons. Include strict and greedy
scores, whole layouts, and counts for one- and two-name changes. Resample
the 12 whole layouts, 10,000 draws with NumPy PCG64 seed 42 shared across
all comparisons. Show paired percentile intervals and signs and retain
negative effects. These are descriptive intervals with no adjustment for
multiple comparisons or variability across training runs.

## Interpretation

The fixed aligned readout shows evidence of offset sensitivity if the
primary lower bound is positive. An interval including zero remains
inconclusive. An improvement over pooled is insufficient evidence of
transfer on a view where greedy accuracy is at most half or the readout
fails to beat the uniform binary limit of ln(2) nats. Report those two
checks separately for every view, including the replication. Independent
greedy equality and full-vocabulary scoring take priority over rank-only
success. These rules cannot establish multi-step inference, benefit to the
trained decoder, or effectiveness on a natural-language benchmark.
