# Does full page distance need grouped edits during fitting?

Register this generated development follow-up before fitting any new
heads. The earlier [full geometry](../value_geometry/DESIGN.md) reached
192/192 on replica unseen. Pin its aggregate to SHA-256
`548a14f56ad2eca26dff62a380fb79d941d4f924ae4b1413dc7e686b5e988fe9`.
Keep both authenticated input captures, every row and the same P2 writer.

## One main change

The **plain** geometry receives a collection of 1,536 individual training
pages, each with 16 vectors of length 16. It has no pair or quartet axes,
roles, positions, token IDs, bit labels or answers. Preserve the original
shared training-slot whitening and 136-dimensional quadratic page means.
Replace population covariance of the 384 quartet-side centroids by
population covariance of **all** page means. Keep the symmetric inverse
square root with ridge 0.0001 times mean diagonal, transform both centered
means and take their squared Euclidean distance. This retains variation
that the previous centroids removed. The training population still has
repeated backgrounds and balanced edits.

| Readout | Change from plain |
|---|---|
| Full | Replay the previous grouped fit separately |
| Null | Replay the previous zero-input 96-way fit separately |
| Diagonal | Keep only the regularized diagonal of all-page covariance |
| Euclidean | Omit the page transform, retain slot whitening |
| Raw | Also omit slot whitening and centering before quadratic means |
| First | Replace quadratic means by 16-dimensional slot means and apply the corresponding dense all-page transform |

Use FP64 and no tuning. Require exact replay of full and null fingerprints,
fit losses and panel scores. Center and scale every scalar by training mean
and centered RMS, preserving the zero null. Each separate 96-way classifier
uses bias, zero initialization and 192 simultaneous mean cross-entropy SGD
updates at learning rate 4 on the **original ordered quartets**. Pairing
is needed to form the classifier input. Grouping remains in batches and
scoring. There is no transfer fit or grouping at prediction. Check singletons,
row shuffles, page swaps and independent slot permutations.

## Single primary comparison

Use **replica unseen** full minus plain vocabulary NLL. Positive favors
plain. Call the loss lower for plain only if the paired 2.5th percentile
exceeds zero, higher only if the 97.5th percentile is negative, otherwise
unresolved. An unresolved difference cannot establish equivalence.
Separately report whether plain beats the null with positive lower bound,
is below log(2) loss and exceeds 96/192 correct. No descriptive control
can substitute for the primary.

Report all scores including complete layouts and every control minus plain
NLL in both namespaces on fresh, common, split, unseen and distractor
views. Reuse 10,000 shared PCG64(42) draws of 12 whole layouts with
replacement and pointwise linear percentile 95% intervals. They omit
training and reuse uncertainty. The generated vocabulary permits token
counting and novelty shortcuts. No natural language improvement, promotion,
cost advantage or equivalence claim follows from this single fit.
