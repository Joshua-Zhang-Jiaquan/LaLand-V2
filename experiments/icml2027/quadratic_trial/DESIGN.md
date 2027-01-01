# Can a small end-to-end reader learn the page comparison?

Register after the [full-vector](../value_geometry/TABLES.md) and
[ungrouped](../value_plain/TABLES.md) classifier results and before fitting
either new student. The previous studies used the same generated development
layouts. Their trained classifiers and statistics never enter the new
students. The purpose is to test the cross-page term under the original
tiny model’s next-token objective. No training credit or scaling decision.

## Intervention

Retain the P2 causal reader, fixed prefix, two state transitions, latest
page and two retrieved historical pages. The extra branch reads only the
two historical pages. It ignores the latest page. It contributes zero
unless both historical pages are complete. No direct copying, task
vocabulary mask, auxiliary targets, quartet statistics, token IDs,
question role, answer positions, teacher, covariance fitting or learned
archive update enters the comparison head.

For each of the two retrieved pages independently, RMS-normalize each
16-dimensional value vector. Average the centered outer products over
the 16 slots. Keep the upper triangle and scale the off-diagonals by
√2. Apply a common 136 to 16 bias-free linear map. Call the resulting
two vectors x and y.

* Distance uses (68/5)(x − y)² element by element.
* Additive uses (68/5)(x² + y²). It removes the cross term at fixed
  parameter count and input size.

Append the mean of the 16 outputs and project the resulting 17 features
through a zero-initialized matrix into 32 hidden dimensions. Add the
same residual to each prediction slot before tied vocabulary projection.
The new path has 2,720 parameters beyond the 58,851-parameter native
model. At initialization all three models must produce identical logits
on the first training quartet. The two augmented students must start
with identical parameters and remain differentiable through the writer.

## Training and comparison

Use exactly the [scattered](../scattered_values/README.md) training and
evaluation recipe of [soft pairs](../soft_pairs/DESIGN.md). Reuse the
authenticated private P2 native archive with index SHA-256
`15a1523d27be900616a0d3d5df405ddc820582edc7c3fd6298d3fbddc6b7d85b`
and require that all public P2 native scores and fit receipts reproduce.
Each new model sees 192 AdamW updates at seed 42 on one CPU thread.
Each update is a balanced quartet of 640-position sequences predicting
one target each in the 96-token vocabulary. Only the next-token loss
trains the model. The batch construction supplies structure to all arms.

The primary panel is **split**, where values move to different
within-page offsets. Use all 192 answers in 12 layouts. Require both
native minus distance and additive minus distance to have strictly
positive 95% lower bounds on mean loss, and distance to solve strictly
more whole layouts than either. Each whole layout requires all 16
greedy answers correct. Reuse the shared 10,000 PCG64 layout draws at
seed 42. Intervals are pointwise. No favorable subgroup may replace this
joint criterion.

Report all five panels including unfamiliar IDs and distractors, plus
fixed-weight interventions at split offsets. Remove all memory, remove
state feedback, turn the new head off, and replace the trained distance
with additive at inference. Verify future-token and row-order invariance
and exact retrieval agreement against the reused control. Preserve the
prior 0.00002 logit tolerance. Authenticate every file after any restart.

Even a positive result would concern supervised training on one generated
template at short lengths. These data cannot establish natural-language
quality, long-range reasoning, a loop advantage or lower latency.
