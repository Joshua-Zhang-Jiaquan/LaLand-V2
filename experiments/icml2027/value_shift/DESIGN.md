# Does the all-page distance lose ordering or extrapolate?

The [plain P2 distance](../value_plain/DESIGN.md) scored about 339 nats
per answer and 67/192 greedy on replica unseen. This follow-up is a
diagnostic on the same generated development panels. Freeze before new
measurements. Pin the previous aggregate to SHA-256
`876d013a55d1eda1dd812f2ea4a6f7465b30f93427ce99c2cdef4ec212a6c340`.
Keep both manifests, row order, training labels and transfer coverage.
Reproduce both earlier geometries, full and plain fitted readouts and
every corresponding transfer score.

## A training-only falsifier

Keep the full method's slot whitening and 136-D quadratic page means.
For the new shuffled fit only, randomly permute the 768 training rows
before computing four-row means per native page side. Draw successive
permutations with NumPy PCG64(42) and take the first in which every
pseudoquartet contains four distinct original family numbers. No value,
bit or answer influences that choice. Do not balance edits within groups.
Preserve row pairs and all observations. Fit the same regularized covariance
on 384 pseudoquartet centroids. Leave the subsequent fit and transfer
order unchanged. Training feature standardization, 192 ordered quartet
SGD steps at rate four, 96-way output, singleton and permutation checks
follow the parent exactly. No tuning or transfer normalization.

## Prespecified diagnostics

For each head use z, its squared distance minus training mean divided by
training population SD. Orient z by the sign of the fitted logit slope
for equal minus unequal answers. A zero slope yields ties. Award one
for ranking an equal case higher, half for ties. Report pooled AUROC
and within-query concordance, the latter averaging all four equal versus
unequal comparisons per quartet. Only scoring uses test groups and labels.
The primary diagnostic is plain within-query concordance on replica unseen.
Call it above chance if its paired layout interval lies strictly above
0.5, reversed if strictly below and unresolved otherwise.

Report training and all ten panels, z RMS and 95th percentile absolute z,
fraction outside the closed training range and that subset's contribution
to mean NLL over all rows. Split 96-way NLL into conditional binary NLL
and negative log mass of the two answers. Count greedy non-answer outputs.
These diagnostics can coexist. Retained ordering alone cannot establish
useful prediction or identify a corrective threshold.

Compare shuffled minus full NLL and full minus shuffled concordance on
each panel. Positive favors true grouping. Draw 10,000 shared whole-layout
resamples of size 12 from a separate PCG64(42) stream for pointwise linear
percentile 95% intervals on these differences and within-query concordance.
Each layout contains four queries and 16 rows. One permutation cannot
identify a unique mechanism. It changes the backgrounds averaged together
as well as cancellation of edits. The intervals omit fit, shuffle and panel
reuse uncertainty. No model, deployment or scaling decision follows.
