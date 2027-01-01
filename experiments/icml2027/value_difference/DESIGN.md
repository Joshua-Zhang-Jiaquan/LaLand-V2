# Can distance cancel a shared shift on two retrieved pages?

This synthetic follow-up uses the [frozen P2 contrast axis](../value_contrast/DESIGN.md).
The product readout already failed on distractors and unseen IDs after
solving the replica split panel. Register this analysis before the new
fits. Both namespaces are previously examined development layouts.

Use the original [contrast aggregate](../value_contrast/result.json)
with SHA-256 `b2af709b89ac8cb801e8457e532d9cec023629ba1b3cecd484069c2ffd2ea712`
and its fixed upstream training and transfer manifests. Keep all cases
in the original order. Reconstruct the same fit-only whitening, quadratic
generalized direction and centered scalar page scores x and y on the 192
training quartets. Require exact encoder and product fit fingerprints and
reproduce every product panel score. All three heads use that one map.

| Head | Scalar before training standardization |
|---|---|
| product | xy, the original contrast head |
| squared | (x − y)², the candidate |
| absolute | abs(x − y), a descriptive companion |

Center each feature and divide by its centered RMS on 768 training rows.
Use the same 96-way zero-start softmax with bias, learning rate 4 and
one simultaneous mean cross-entropy SGD step per quartet in source order.
No tuning, selection, address or ID features, bit labels or transfer
fitting. Only the classifier uses answer labels in fitting. Require
equal logits for singletons, row shuffles, independent slot permutations
and exchanged pages. Check the raw distance features after adding +1 and
−1 to both scalar scores, allowing FP64 roundoff. Do not apply shifts to
the actual predictions.

## Paired outcomes

Primary is product minus squared loss on **replica distractors** in nats
per answer. Flag improvement only if its 2.5th percentile exceeds zero.
Report complete-layout rate changes separately, candidate minus product.
Each complete layout requires all 16 greedy predictions correct. Include
the same paired effects for absolute and report all scores on fresh,
common, split, unseen and distractors in both namespaces. Positive always
favors the distance head. Share 10,000 PCG64(42) draws of 12 whole layouts
with replacement across heads and effects. Use linear percentile 95%
intervals and show layout directions. These pointwise summaries omit
refitting uncertainty, dependence from panel reuse and multiple testing.

After prediction only, compare the same rows on fresh and distractors.
Report the RMS change in the midpoint (x + y)/2 and in the half-gap
abs(x − y)/2. This order-independent decomposition pairs the smaller and
larger scalars within each pair. The gap term is optimistic if the order
of underlying records changes. It does not identify a causal mechanism.

The generator overwrites two background symbols per page with one of
each familiar value. Counting familiar values could therefore solve the
task without a general comparison rule. Overwrites can also affect
different vectors differently. A common scalar shift cancels exactly in
real arithmetic, but actual distractors need not cause one. A split or
distractor win cannot demonstrate unseen-ID transfer or natural language
improvement. This changes no model, training credit or promotion decision.
