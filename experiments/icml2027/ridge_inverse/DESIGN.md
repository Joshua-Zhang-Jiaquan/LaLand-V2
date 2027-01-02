# One inverse state and a correction for elapsed history

[Exact solve and calibration](../prefix_ridge/README.md) · [Iteration depth](../ridge_binding/README.md) · [Measured CPU costs](../ridge_cost/README.md)

Four conjugate-gradient steps nearly matched the exact solution but
took more time on one CPU thread. Two steps were cheaper but had
higher loss. Can the memory carry forward an inverse and spend just
one extra matrix-vector product per word to correct for its age?

This is a fixed-head development experiment. Reuse all 64 histories
and scores from the binding study with the original flat F2 step
11,778, seed 42, 16,128 prompt IDs and 256 supplied continuation IDs.
Do not train, change a candidate, select a head, open a new panel or
use a standalone long-context job. C2, C4 and E have known results.
Publish this design before reading outputs of I0 and I1 on those
inputs.

## Matrix held in memory

Write n₀ = 16,128, d = 64 and n = n₀ + t before predicting suffix
word t, starting at t = 0. Let Gₜ be the sum of outer products of all
committed keys, including the prompt. Keep their per-word sums, last
keys and counts as in the earlier read. The new memory stores one
symmetric matrix Bₜ in the space formerly occupied by Gₜ. The
regularizer a = n₀/(4d) = 63 remains fixed throughout the suffix.

```
Bₜ = (Gₜ + aI)⁻¹                 δ = t/(4d)
E  = (n/d) (Gₜ + (a + δ)I)⁻¹ q
p  = Bₜ q
I0 = (n/d) p
I1 = (n/d) (p − δ Bₜ p)
```

E is the exact earlier direction using the current length.
I0 freezes only the matrix regularization. It still uses the actual
n in the outer scaling. I1 corrects that approximation once. Both
read the same keys, candidate lists and words. Score each proposed
word with the same three features using its sum divided by the square
root of its count, its mean and its last key. Each vector is dotted
with the direction of the selected reader. Unseen words receive three
zeros. Apply the original E head to all five paths and form the
normalized forecast before accepting a word.

The pre-emission key q becomes the next committed key. After the read,
use the uncorrected p for both writes. By the Sherman–Morrison identity,

```
Bₜ₊₁ = Bₜ − p pᵀ / (1 + qᵀ p).
```

Initialize B₀ once by solving the prompt system against the identity
and symmetrizing the result in FP64. Never use the next accepted word
in that computation. A zero key has no effect on the matrix, but n
still increases. Require a positive update denominator. The candidate
associations update after reading. Inference keeps one inverse,
regardless of which read is used.

## Bound with the same conditioning

Write z for E. In exact arithmetic I0 = (I + δ Bₜ) z, which gives
I1 = (I − δ² Bₜ²) z. Every eigenvalue of Gₜ is nonnegative. The
spectral norm of Bₜ is therefore at most 1/a. Consequently

```
||I0 − z||₂ ≤ (t/n₀)   ||z||₂
||I1 − z||₂ ≤ (t/n₀)²  ||z||₂ .
```

At t = 255 the respective relative factors are below 0.01582 and
0.000251. Both errors are zero for z = 0. A generated null direction
can attain the two bounds. These are direction bounds. The scoring
head, candidate counts and decision margins can still change the
likelihood and greedy word. A long continuation with a short initial
prefix would weaken the bound. No extrapolation to such ratios
is part of this test.

With C distinct-word slots and V vocabulary entries the persistent
storage remains 4V + 8d² + (4 + 16d)C bytes. The prompt solve costs
order d³ once after forming the Gram matrix. Each subsequent update
and read costs order d² plus order d per listed word. Implementation
checks, memory accesses and temporary matrices have a real cost.
There is no speed claim from the operation count.

## Verification and paired questions

Require byte agreement of C2, C4 and E with the prior loss and hit
records. Compare all 16,384 directions per inverse path to a direct
solve of the current system. Independently rebuild the fixed-scale
solve and the correction from the committed Gram. Require the bounds
above with additive relative rounding slack of 10⁻¹⁰ on nonzero
directions. Require exact zeros otherwise. Require maximum absolute
direction and listed-feature differences from the fixed-scale
reference at most 10⁻¹⁰. Check the per-word statistics against an
independent chronological implementation. For both I0 and I1
require equality of diagnostic and standalone outputs.
Verify 70 prefix interventions using the binding study's seven edits
on the first document and one on every other document. Verify exact
greedy words, proposed IDs and losses within 10⁻¹² through the altered
prediction. Require full replay and two equal aggregate reductions.

Use the original [full-history groups](../history_profile/DESIGN.md)
and paired, stratified procedure over all five loss reductions jointly.
Each of 20,000 draws with PCG64 seed 177313 resamples 16 histories
within each of the four domains. Use the earlier simultaneous
95% construction and recompute all intervals independently.

1. C2 minus I1
2. C4 minus I1
3. I1 minus E
4. I0 minus I1
5. I0 minus E

I1 is the designated candidate. Require a mean loss reduction over C2
of at least 0.003 nats with simultaneous lower limit above zero, an
upper limit for I1 minus E strictly below 0.0001 nats and a difference
in total greedy hits from E of at most two in absolute value. Constant
effects cannot pass interval criteria. Separately require the simultaneous
lower limit of I0 minus I1 to exceed zero before claiming that the
correction improves loss. Passing a numerical approximation criterion
would not prove that the correction improves language modeling.

Only after numerical admission consider a new matched CPU timing with
C2 and E. Freeze its implementation and thresholds before measurement.
Keep all results regardless of the decision. No confirmation, scale
or deployment decision is implied.
