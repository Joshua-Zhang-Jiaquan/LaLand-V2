# One or two steps to read a causal linear memory

[One-update comparison](../competition/README.md) · [Truncated lists](../list_projection/README.md) · [Native alignment](../sketch_trial/DESIGN.md)

## What to test

Repeated text can produce similar keys for unrelated successors. A raw
dot product rewards variation along directions that recur often even
if they say little about the current word. Can one extra step remove
enough of this correlation to improve a bounded causal reader?

Use the same flat F2 model, seed 42, step 11,778. Keep both internal
queries. Use the original one-search S proposals and the frozen O
one-update scorer. This experiment cannot change which words enter
the list, increase the posting budget, or modify neural states. It tests
a linear association between earlier prediction states and the tokens
that actually followed. It makes no use of teacher probabilities for
learning.

## Predict first, then update

Let d be 64. At position t, before accepting word w[t], take the original
[dense address](../sketch_trial/projection.py) of S, including its
training-only standardization and clipping to ±4. Divide by its Euclidean
norm to obtain q[t]. A zero key remains zero. Use FP64. For each prefix
carry only these additional statistics.

~~~text
M       = sum over j < t of q[j] q[j]^T
b[i]    = sum of the q[j] preceding accepted instances of i
last[i] = q[j] at the most recent accepted instance of i
c[i]    = the number of accepted instances of i
~~~

A write adds one outer product, increments one count, adds the key
to one row and replaces the last key for that word. Neither a future
word nor the current key contributes to M at prediction. Never read
the accepted word to decide whether to update the forecast.

## Refine the query against earlier keys

Define G = 0.25 I + d M / max(d,t), with t starting at zero, and
minimize 0.5 vᵀGv − q[t]ᵀv. The factor d makes the mean eigenvalue
of the data term one after at least d unit keys. Zero keys still count
in t. The ridge term bounds the inverse operator norm by four. The
matrix of raw values has one column b[i] per observed word. It is
never necessary to multiply by all columns.

Start at v = 0 and use conjugate gradients. One step takes the best
scalar multiple of q[t]. Two steps allow a correction in the direction
of Gq[t]. Stop on numerical convergence if the squared residual is
at most (16 machine epsilons)² times the squared query norm. Return
zero on a zero query. The exact control uses a dense positive-definite
system solved directly. Test both iterative approximations against
independent QR projections onto their respective subspaces.

On the listed words extract three scalars, all zero when c[i] is zero.

~~~text
r1 = vᵀb[i] / sqrt(c[i])
r2 = vᵀb[i] / c[i]
r3 = vᵀlast[i]
~~~

These scores can be negative. They never stand for probabilities.
The existing list has at most 79 candidates, comprising up to 64
postings and 15 native candidates before duplicates and exclusions.
Do not add indices or remap the reserved competitor.

## Fit a second, small correction

Keep O fixed, including the S weights underneath it. On each listed
candidate use the following outer product in the indicated order.

- Seven terms from 1, the three inverse hyperbolic sines of r, and
  the three squares of those transformed features.
- Eight terms from S's intercept, native surprise, entropy, training
  frequency, prefix frequency, recency and inverse rank, followed by O's log tilt
  against the native model divided by 12.

Flatten in row-major order and store 56 features in FP32. Compute
a further 4 tanh(xᵀθ/4) in FP64, multiply O's listed probabilities
by the exponentials and renormalize with the **entire** remaining
mass. The total allowed tilt relative to the adjusted native distribution
is now ±16. Retain O's unlisted conditional, exact best unlisted
competitor, native mass adjustment and tie breaking. Every new fit has
the same number of coefficients and the same limits. The feature
covariance and effective capacities may still differ. Use squares to
avoid duplicating nonnegative transformed features and report the
rank of the training design at relative singular cutoff 1e−7.
The calibration
control D sets r to S's scaled posting count, scaled suffix length and
best agreement, columns 14, 16 and 23 counting from zero.

| Path | Coefficients | Source of three additional features |
|---|---|---|
| O | Frozen one-update model | No new correction |
| D | Fit D | Existing features only |
| K | Fit K | One conjugate gradient step |
| T | Fit T | Two conjugate gradient steps |
| E | Fit E | Direct solve |
| A | Reuse T | One step at inference |
| P | Reuse T | Two steps, starting the new memory at position 12,288 |
| X | Frozen teacher | Separate full contextual reference |

The P intervention resets the new Gram matrix, counts, sums and
last keys at the start of the final 4K, and uses the local t in G.
All neural inputs, the original S search, O features and earlier
influence on the neural states remain unchanged. P tests incremental
history in this memory alone. X plays no role in fitting or selection.

## Data, optimization and checks

Reuse the [registered training split](../competition/DESIGN.md),
with input digest
`c40cdcb5c68ea16a5e937cff71474252b2d09bce843aa3fffea035f9034622ef`.
Each of D, K, T and E uses the same 192 training sequences of length
16,384, scoring their final 256 targets. The 48 training-validation
histories are descriptive. Do not use them to choose features,
penalties, stopping points or restarts. Use no new sources. These
training histories also contributed to the earlier O and S fits.

Fit on one CPU thread by L-BFGS-B from zero, minimizing the mean raw
negative log likelihood plus 0.00005 times the squared coefficient
norm. Use ftol 1e−12, gtol 1e−8 and at most 500 iterations. Reject
a failed fit. Fit twice and verify the parameters, inputs and outputs
before freezing. Preserve any negative rounding residuals for fitting
and retain the existing reporting guard on observed losses.

Check generated and real inputs. Require prediction before a write,
correct behavior on zero and repeated keys, no access to uncommitted
tokens, identical candidate support across D, K, T, E, A and P, recovery
of O at zero parameters, and agreement with explicitly normalized
small vocabularies and numerical gradients. Compare the streaming
formula with a direct subspace solution on real prefix samples. Allow
1e−10 absolute error in the three association scores. Verify all
weights, predictions, target checksums and ordering on replay. Require
identical discrete decisions, at most 1e−12 error in probabilities
and losses and no post-hoc exclusions.

## Development decisions

Only after the four fits and training-validation summaries are frozen,
score all 64 ordinary development histories in the previously registered
order and check the original results for O and X. These histories have
already been used to choose the research direction. No confirmation or
test data enter this work.

Form the following ordered contrasts, with positive changes favoring
the second reader. Use the same whole-document bootstrap as the
[one-update study](../competition/DESIGN.md), stratified over four
domains with PCG64 seed 177313, 20,000 common draws. Joint intervals
cover the 12 differences within each metric. Report both loss and hits,
including greedy transitions and domain means. There is no adjustment
across studies.

~~~text
O→D   O→K   O→T   O→E   D→K   D→T
D→E   K→T   A→T   P→T   T→E   X→T
~~~

A material contrast reduces loss by at least 0.01 nats per target
with a positive simultaneous lower limit. For a nonconstant accuracy
change, reject a simultaneous upper limit below zero. A constant loss
change cannot pass. Prioritize T only when O→T, D→T, K→T and A→T all
pass. Otherwise prioritize K when O→K and D→K pass, retaining O in all
other cases. Report P→T separately using the same criterion. An E or X
result cannot promote a candidate. None of these comparisons suffices
for an efficiency claim, a claim of precise distant recall, or a
decision to scale training.
