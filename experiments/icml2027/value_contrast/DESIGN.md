# Can a training contrast replace slot alignment?

This is a follow-up to the [observed split-offset failure](../neural_views/README.md)
on generated development layouts. All panels have been studied before. Freeze this
comparison before fitting the new heads. There is one frozen tiny P2 writer and
one training seed. No model change, promotion or training credit follows.

## Data and restrictions

Use the original authenticated captures and all rows in their original order.
The SHA-256 commitments are

| Source | SHA-256 |
|---|---|
| Training manifest | 654c4809cff6df945b616b9e198116e3562693407743cb441d5d05409e7dafa9 |
| Transfer manifest | dea0ae7c7956d625683b95c34f19929f13154c7c941c3bc7b937a730fca85d87 |
| [Original readouts](../neural_pairs/result.json) | 12d0e39e799c339aa1256ed103c56eae3d3c3713eb076cd5c4d1136246fcd369 |
| [Original transfer](../neural_views/result.json) | c8dde502007f9a7550ccebaf0f1dad3edf7de78340b6ec8152a2cbd682ad0da4 |

Fit only on the 192 training quartets of two unpooled 16 × 16 value pages.
Allow quartet membership as extra training structure. The transform sees no
labels, bits, IDs, positions or row roles. Only the final vocabulary fit sees
training answer labels. A prediction takes a single pair of pages. Never
use grouping or fit constants during transfer. Verify all earlier aligned and
cross fingerprints and transfer scores before interpreting the contrasts.

## Fixed readouts

Use FP64 and the exact shared training-slot normalization of
[neural_pairs](../neural_pairs/DESIGN.md). For a normalized slot vector v,
take the upper triangle of vvᵀ with off-diagonal entries scaled by √2.
This preserves the full Frobenius inner product in 136 coordinates.
Average the 16 mapped slots within each page. Canonicalize summation
order by sorting on vector content for exact permutation checks.

For each quartet and native page side, subtract its four-row centroid.
Let W be the mean outer product of those residuals over 1,536 pages.
Let B be the population covariance of the 384 centroids about their grand
mean μ. Set A = B + 0.0001 trace(B)/dim(B) I. Choose the leading generalized
direction Wu = λAu via the symmetric inverse square root of A. Require a
positive isolated leading eigenvalue. Normalize u to Euclidean length one
and make its largest absolute coordinate positive. Score a page mean m by
s = (m − μ)ᵀu. The same scalar map applies to both sides.

| Head | Single feature |
|---|---|
| contrast | Product of page scores |
| within | Product using the leading direction of W alone, omitting between-centroid whitening |
| linear | Product using the same generalized method with v in place of the quadratic map |
| additive | Average of the two contrast scores, sharing the identical fitted direction |

Center and divide each feature by its fitting RMS after centering. Reuse
the original zero-initialized 96-way softmax SGD with bias, learning rate
4, mean cross entropy and 192 ordered quartet updates. No hyperparameter
search or early exit. Also replay the original aligned and cross heads.
These have more output weights. The new heads have an additional fitted
encoder and use quartet membership. This comparison cannot isolate parameter
count or establish an equal-cost advantage.

## Decision and limits

Primary outcome is full-vocabulary NLL on **replica split**. Compute aligned
minus contrast and cross minus contrast. Require both lower 2.5th percentiles
strictly positive to claim a loss advantage on this panel. Separately flag
whether greedy accuracy exceeds 96/192 and loss is below log(2). Superiority
over weak controls alone does not establish useful performance.

Report all six scores on fresh, common, split, unseen and distractors in each
namespace separately. Include strict two-answer preferences, near ties,
complete layouts and all five control-minus-contrast loss differences.
Also report changes in contrast loss for split minus common, unseen minus
fresh and distractors minus fresh. Use 10,000 shared PCG64(42) draws of
12 whole layouts with replacement, keeping each layout's 16 rows together.
Report linear percentile 95% intervals and layout directions. These pointwise
intervals omit refitting and panel-selection uncertainty. Never pool namespaces.

Check identical logits under row permutation and singleton evaluation. Also
check page exchange and independent within-page permutations on all four
new readouts. Shuffling captured vectors tests the readout alone. Moving
input symbols can change the original contextualized vectors. Within-quartet
changes may include context or native retrieval order. Failure on new IDs or
distractors remains evidence against a general comparison rule even if split
loss improves. These generated cases cannot demonstrate language-model gains.
