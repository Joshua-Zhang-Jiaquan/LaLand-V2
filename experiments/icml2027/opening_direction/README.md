# Opening direction and vocabulary movement

This numerical helper accepts three aligned **pointer-disabled** predictions
on the same vocabulary, targets and visible recipient history. The intended
first application is the two [training sources](../source_262/DESIGN.md)
before their scheduled exposure, using F2 at 11,650. It does not load,
select or authenticate examples or checkpoints. The caller must verify the
actual exchanged spans, recent pages, controls, masks and causal score path.

Use one vocabulary tile at a time. Pass disjoint NumPy arrays without padding
columns. The three finite logit matrices must be float32 with shape (n, v).
Labels must be int64 with shape (n,). The boolean vector absent has length v.
Build it from the complement of the union of token IDs in the two exchanged
openings, independent of current and future labels. At least one entry must
be true. All active IDs must have positive representable probability after
FP64 normalization. The helper rejects underflow to zero, overlapping
inputs, empty shapes and malformed fields.

~~~python
from opening_direction import terms

out = terms(r, intact, donor, labels, absent)
~~~

The read-only FP64 array has shape (n, 2, 2, 3).

| Axis | Order |
|---|---|
| Position | Same order as the inputs |
| Condition | Intact, donor |
| Vocabulary | All IDs, conditional on absence from both openings |
| Metric | NLL gain, initial derivative, KL from recent to condition |

Let p be the recent prediction, q the intervention and δ the change in
logits. Use natural logs. The gain at label y is log q(y) − log p(y).
For logits interpolated from recent to the intervention, the initial
derivative A is δ(y) − Eₚδ. Subtracting the normalization term yields

    gain = A − KL(p || q).

The log likelihood is concave in that interpolation. Its second derivative
is the negative variance of δ under the interpolated distribution. Check
that the endpoint derivatives bracket the observed gain. At a fixed
aggregation with common weights, positive mean A and negative mean gain
indicate that a sufficiently small positive logit shift would help while
the full shift hurts. This does not show how modifying an internal state
weight affects the output.

For absent targets, both probabilities are **renormalized** within the
absent vocabulary before computing all three terms. Targets outside that
set contribute three zeros in that channel. Sum over tiles and divide by
the total number of positions, retaining the zeros. Report coverage
separately. This contribution measures relative odds among unseen IDs
and excludes changes in total mass on that set. It cannot establish
semantic reasoning. The two source means do not yield population precision.

The implementation centers logits separately and evaluates KL using
p times expm1(t) minus p times t, where t is log(q/p). Large positive t
uses q directly to prevent overflow. FP64 scratch grows with one vocabulary
row. Generated checks include independent Decimal probabilities, translation
invariance, small and extreme shifts, subset normalization, a finite
difference derivative and rejection of malformed inputs.

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m unittest discover -s opening_direction/tests -q
~~~
