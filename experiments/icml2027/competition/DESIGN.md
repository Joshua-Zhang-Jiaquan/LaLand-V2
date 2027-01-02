# Can the posterior improve a second state update without another lookup?

[Bounded search](../sketch_trial/DESIGN.md) · [Original results](../sketch_trial/README.md) · [Frozen fits](../sketch_fit/README.md) · [Single neural query](../query_blend/README.md)

## Why change the scorer?

On familiar development histories the single sparse lookup S gained
0.041781 nats over lexical lookup. Its 7,586 correct predictions exceeded
both two-search readers. Revising the second address instead of reusing
the original one gained only 0.000318 nats with an interval spanning
zero. The full contextual reader remains substantially better on loss.
The single-query mixture also works with the second internal neural
query disabled. Those observations motivate testing an update to the
distribution over **the same candidates**. This is a separate problem
from changing which evidence is available.

Register this design after those results and before fitting any of the
three new scorers. The more detailed split by repeated target membership
is pending. No outcome of that split can change these comparisons.
Treat all results as development on familiar data.

## Fixed inputs

- Freeze the original flat F2 checkpoint at step 11,778, seed 42,
  including its pointer and both internal queries. Keep the existing
  projection, index, 40 features, S coefficients and all handoffs.
- Use the same 240 ordinary training histories, 16,384 positions each,
  as the [S study](../sketch_trial/DESIGN.md). The little-endian uint32
  block hash is `c40cdcb5c68ea16a5e937cff71474252b2d09bce843aa3fffea035f9034622ef`.
  Fit on the first 192 × 256 suffix labels and report the remaining
  48 × 256 as training validation. Use no validation labels for updates,
  schedules, feature scaling or restart decisions. The underlying S
  coefficients were themselves fitted on those first 192 histories.
- Each forecast sees one 64-slot search, including at most 32 lexical
  and 32 semantic postings. Reuse the unique IDs and reserved native
  competitor of S. There are at most 79 listed words after adding the
  native top 15. Revisiting a state cannot add postings or change the
  list. Never condition on accepted IDs at or after the query.
- Score all 64 ordinary development histories only after freezing all
  three fits. Verify their order, the full ID and target checksums,
  the existing external reference and the exact S counts and decisions.
  Retain every suffix prediction including unlisted and unseen words.
  Do not open any confirmation or test cases.

## Model

Let X be the original matrix of features on listed words. For each
query, S adds the bounded correction 12 tanh(Xθ / 12) to native log
probabilities. The [normalizer](../sketch_law/README.md) includes
the remaining vocabulary. Call the resulting listed probabilities
p₀. They can sum to less than one. Never renormalize just the list.

Use four shared arrays A (40 × 16), W and V (16 × 16 each), and v (16),
or **1,168 new scalar parameters**. The same arrays serve both updates.
Compute h = tanh(XA) once and initialize u₀ = h. For each update t use

~~~text
m     = sum_i p[t−1,i] h[i]
u[t]  = tanh(h + u[t−1] W + broadcast(m V))
d[t]  = 12 tanh((Xθ + u[t] v) / 12)
p[t]  = listed probabilities after applying d[t] to the native scores
~~~

The sum is over candidates of just this query. Unlisted words contribute
a zero vector and keep their native conditional distribution. Each
correction starts from the same frozen linear predictor. Score only the
final update. Differentiate through the posterior and both occurrences
of the shared state transition wherever used.

| Fit | Updates | Pool for update 1 | Pool for update 2 |
|---|---:|---|---|
| O | 1 | p₀ | none |
| F | 2 | p₀ | p₀ again |
| U | 2 | p₀ | p₁ |

F in this document is the **fixed pooling** control. The earlier
two-address control with the same letter is outside this panel. F and
U perform the same forward work, including construction of p₁ and both
weighted sums. Their backward work can differ. O isolates the cost of
one fewer update with the same capacity. Also evaluate U's weights once
(A) and with fixed pooling (B). A and B are interventions without refits.

## Optimization and replay

- Use one CPU thread, deterministic FP64 arithmetic on the original FP32
  features and the existing mass adjustment, reserved competitor and tie
  rules. Preserve the S objective's raw mean negative log likelihood in
  training. Preserve its rounding safeguards for reported forecasts.
- Use NumPy PCG64 seed 42. Draw A, W and V in that order in row-major
  order from standard normal arrays divided by the square root of the
  input dimension. Initialize v to zero. Verify agreement with S at
  initialization. All arms start from identical parameter bytes.
- A separate PCG64 generator with seed 42 produces one permutation of
  the 192 fitting documents per epoch in order. Preserve suffix order.
  Average the objective and derivatives over 4 documents per update.
  Run 32 epochs, 48 updates each, for 1,536 updates per fit. This is
  repeated use of 49,152 labels, separate from backbone training.
- Clip the global gradient norm at 1. Apply bias-corrected AdamW with
  β₁ = 0.9, β₂ = 0.99, ε = 1e−8 outside the square root and decoupled
  decay 0.01 on every parameter. For one-based update j, use
  0.01 × j / 48 through j = 48, then
  0.001 + 0.0045 × (1 + cos(π (j − 48) / 1,488)).
  No tuning, early selection or substitution of an earlier result.
- Persist parameter, optimizer and permutation identity at epoch
  boundaries with loss, gradient norm, work and CPU clocks. Resume only
  from a complete authenticated boundary. Check an independent replay
  of at least the last full epoch per fit. Verify all finite values,
  final losses and checksums before applying weights to development.
- On generated inputs check independent numerical gradients, empty
  lists, residual mass, ties, row isolation and the zero-vector control.
  On real inputs check that the candidate support is unchanged across
  paths. Change later inputs and test the preceding predictions.
  Require exact discrete decisions and absolute continuous agreement
  within 1e−12 on replay. Stop and describe an exception before using
  results if parity or data provenance fails.

## Estimates and decisions

Use the same 64 histories interleaved English, Chinese, math and QA,
scoring 256 targets per history. Let R be the old 96-posting reader
with an updated address and X the full contextual reference. Compare
**S → O, S → F, S → U, O → F, O → U, F → U, A → U, B → U, R → U and
X → U**, in that order. Positive loss reduction and positive hit change
favor the right-hand side.

Report mean loss, total hits, document and domain differences and
paired hit transitions. For each metric, use 20,000 paired resamples
of documents stratified by domain, PCG64 seed 177313. Use the
[width study](../width_trial/README.md) simultaneous interval over all
ten contrasts per metric and also report pointwise intervals. Mark
within-domain constant effects descriptive. There is no adjustment
across earlier studies, panels or training runs.

A material result requires at least 0.01 nats mean loss reduction with
a strictly positive simultaneous lower limit on a nonconstant contrast.
Reject a resolved accuracy loss (negative upper limit on a nonconstant
hit contrast). Advance refreshed pooling only if S → U, O → U, F → U,
A → U and B → U all pass. If that fails and S → O passes, prioritize
the cheaper one-step scorer. Report S → F and R → U separately. Otherwise
retain S unless a future design is registered. A missed threshold does
not imply equivalence. No result here proves cheaper neural decoding,
causal use of distant text, 524K quality or readiness for scale transfer.
