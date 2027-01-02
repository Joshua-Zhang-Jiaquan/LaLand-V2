# Can address-free calibration account for the ordinary sparse result?

Freeze before computing these scores. This exploratory follow-up uses
the [known ordinary results](../ordinary_backoff/TABLES.md) and [known
decomposition](../repeat_contribution/TABLES.md). The earlier [offset
comparison](../offset_filter/README.md) and [packed tracking
result](../copy_path/PRIMARY.md) motivate the diagnostic. No fitting,
tuning, new model inference, data selection, scaling decision or held-out
access. The identity comparison and baseline comparison are separate.

## Matched information

Use the parent at SHA-256
`e9157f750b73beb7f5d9ef2ec55fd094433dba87ebd23ea12918431d61057db3`.
Require exact replay, including the registered exclusions and all 240
development sources, 60 per domain, with 256 targets each. Use its frozen
F2, step 11,778 seed 42, native 4K probabilities P including the trained
pointer. Reuse the same accepted prefixes, crops and returned postings in
each local 4K, intact 16K and exchanged 16K view. Only the sparse history
varies. Include keys that straddle the exchange. Start every policy fresh
at the first target and carry through 32-slot boundaries.

On a four-key hit keep the longest ties among the four latest postings
extended to at most 16 IDs. Use the frequency distribution R of their
successors, including duplicates. On a miss use the three existing short
lists, up to four votes each. Visit nonempty lists in increasing order
of key length. Initialize R with the first normalized histogram. For
each further list with n votes, d distinct IDs and normalized histogram
H, replace R by (n H + d R)/(n + d). Empty lists do nothing. If all
lists are empty, return P and make no weight update. Use no current or
future target in choosing a gate, vote, distribution or coefficient.

## Two sets of four weights

Within each history keep separate weights for four-key hits and active
short lookups. Start each vector uniform over copy fractions 0, 1/32,
1/2 and 15/16. Each expert forecasts (1−fraction)P + fraction R.
Predict with the current weights. After observing the accepted ID,
multiply only the active gate's weights by its four expert likelihoods,
then normalize. The extra state stores no earlier source addresses. The
underlying index still stores positions. Also show the descriptive
constant control using 1/2 on exact and 1/32 on short lookups, keeping
the same R. This control neither learns weights nor carries source credit.

For either gate separately the product of calibrated conditionals equals
the arithmetic mean of the four products on its active subsequence.
For every prefix from reset its excess loss is at most log(4) against
the best constant fraction in that gate. Together the two cost at most
log(16) against the best pair and therefore against native. These are
sequence bounds, excluding arbitrary interior intervals. Verify these
bounds and the per-token probabilities against independent direct
products in high precision. On unsupported targets all cache experts
are bounded above by P. Report support and all-target contributions.

## Carry diagnostic on the original intact 16K trajectory

Keep the original [keyed predictor](../copy_path/DESIGN.md), local
to this 16K index, including its online base, gate and evolving position
credit. Before each observation redistribute only inherited copy mass
uniformly over the current longest-tied **postings**. The fresh injection
is already uniform. Keep the neural coefficient and total keyed copy
mass. Pool duplicate IDs afterwards. On all four-key misses use the
original adaptive prediction unchanged. Update the original trajectory
with the original forecast. Never feed the diagnostic forecast back.
This is a counterfactual on the original state and has no claimed
cumulative bound. Check against an independent unnormalized calculation,
count pooled distribution and realized loss changes over 10⁻¹² and
require equality on unsupported targets within numerical tolerance.

## Four joint contrasts in nats per target

1. Original adaptive 16K minus calibrated 16K.
2. Calibrated 4K minus calibrated 16K.
3. Calibrated exchanged 16K minus calibrated 16K.
4. Original carry redistributed at 16K minus original adaptive 16K.

Use every target, average both directions of each reciprocal pair and
weight all 120 pairs equally. Use 10,000 common paired bootstrap draws,
30 pairs within each domain with replacement, PCG64 seed 42, exactly the
parent draws. Let s be each contrast's bootstrap standard deviation
(ddof 1), fixed across replicates. Use the linear 95th percentile of
the maximum over contrasts of absolute bootstrap deviation from its
observed mean divided by s. The approximate simultaneous interval is
the observed mean plus or minus this critical value times s. This fixed
standardization accommodates the very different magnitudes of the
address and history effects. If all pair values are constant within
each domain or s is at most 10⁻¹⁵, assign scale zero, exclude that
contrast from the maximum and report a point interval with **no
directional decision**. An entirely degenerate family uses critical zero.

For (1) and (4) separately call a gain only with a strictly positive
lower bound and a loss only with a strictly negative upper bound.
A positive (4) favors original address allocation. A claim for additional
useful history requires both (2) and (3) to have positive lower bounds
and nonzero scales. Also report pointwise 2.5/97.5 percentile intervals
and the parent's unscaled maximum absolute centered band across these
four as descriptive sensitivity only. Never choose a band after seeing
the measurements. Report domain means, pair signs with 10⁻¹² tie tolerance,
levels and logical work. Equal posting counts do not imply equal runtime.
Reused development data and one seed cannot establish generalization,
learned reasoning or serving speed.
