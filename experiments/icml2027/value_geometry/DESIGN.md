# Is one contrast direction too narrow for unfamiliar values?

Register this generated development follow-up before any new measurements.
The [previous scalar distance](../value_difference/DESIGN.md) already failed
on the unseen pair after solving the replica split and distractor layouts.
Pin its aggregate to SHA-256
`97579341a0f2814df9a675b7318a12ce7c97cc95467196e0bb4a8ce5d393db2e`.
Require the same two P2 captures, inherited source checks and exact replay
of the previous squared fit and every corresponding transfer score.

## Fixed comparison

Use only the original 192 training quartets. Preserve the [whitened quadratic
page means](../value_contrast/DESIGN.md) m with 136 coordinates, native page
sides, training centroid μ, between-centroid covariance B and ridge
0.0001 trace(B)/136. Let R be the symmetric inverse square root of B plus
the diagonal ridge and z = R(m − μ). Work in FP64.

* **Full** is the single candidate. Use squared Euclidean distance of the
  two z vectors, retaining every direction. Equivalently this is the
  regularized Mahalanobis distance squared between the page means.
* **Axis** replays squared distance on the earlier single generalized direction.
* **Null** uses zero input and learns only the 96 intercepts.
* **Novelty** is a descriptive shortcut. In each training quartet intersect
  the four sets of raw FP32 neural slot vectors, pooling both sides within
  each row. Union these intersections over the training quartets. Suppress
  slots in this exact byte dictionary, sum the remaining whitened 16-D
  vectors on each page and take their squared Euclidean distance. Report
  dictionary size, surviving slots and rows with one survivor on each page.
  Keep the dictionary private. Use a zero feature if the shortcut is constant
  in training.

Center each scalar and divide by its fitting RMS after centering except for
constant inputs. Use zero-initialized 96-way softmax with bias, 192 ordered
simultaneous quartet SGD steps at rate four on mean cross entropy. Only
classifier fitting uses training answers. Prediction receives a single
frozen page pair without token IDs, bit labels, addresses, positions,
transfer fitting or test-time groups. Check exact logits on singletons,
reordered batches, page swaps and independent permutations of both pages.
Check the null is constant. No tuning, training credit or model change.

## Outcomes and limits

Primary is **replica unseen**. Require strictly positive lower 2.5th
percentile of both axis minus full and null minus full NLL. Also require
full NLL below log(2) and more than 96 of 192 greedy answers correct.
Both conditions matter because a badly calibrated control can lose to
an uninformative reader. A novelty result cannot satisfy this test.
Report all scores including complete 16-answer layouts in both namespaces
across fresh, common, split, unseen and distractors. Include the same two
NLL effects plus axis minus novelty on every panel. Share 10,000 PCG64(42)
draws of 12 whole layouts with replacement. Linear percentile 95% intervals
are pointwise and conditional on this fixed fit and reused panels.

After prediction, pool the two z vectors by addition per row. Report
mean squared variation about each four-row query centroid and its component
along the unit vector proportional to R⁻¹u for the frozen axis u. This
order-independent check measures edit sensitivity in retained and discarded
coordinates. Variation alone does not imply decodable answers. Cancellation
in the pooled sum cannot establish writer information loss.

The [flat P2 writer](../state_loop/model.py) can preserve reproducible
token-specific neural vectors. Exact novelty can exploit the generator's
disjoint filler and value alphabets. A fresh falsification panel should mix
answer symbols into unrelated stable contexts and add unfamiliar fillers
to both equal and unequal cases, balancing frequencies and matching retrieval.
A shortcut may then remove the answers or retain irrelevant vectors. None
of these synthetic comparisons establishes natural language performance.
