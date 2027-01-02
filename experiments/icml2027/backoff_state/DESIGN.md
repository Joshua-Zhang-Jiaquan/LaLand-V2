# Can shorter keys help when a four-token continuation lookup fails?

Freeze before examining any short-key scores. Reuse the [keyed
baseline](../copy_path/PRIMARY.md) B and its 40 packed development
histories at step 11,778, F2 seed 42. Each has 524,288 positions and
256 scored targets. The existing full index found a four-token posting
at 1,850 of 10,240 sites. This study tests the remaining 8,390 without
conditioning the primary estimates on successful retrieval. Earlier
[alignment results](../alignment_repair/TABLES.md) informed this design.
There is no new training, model selection, tuning or independent test.

## Prediction before observation

Use the same intact B and exact four-token gate in every arm. If the gate
finds any posting, use B unchanged and append the accepted token normally.
Otherwise form three lists, one for each key length j in 1, 2, 3. A posting
p requires observed successor ID[p], with its preceding j IDs equal to the
last j accepted IDs. Keep up to four newest postings per length. Overlaps
are allowed and repeated successor IDs count with multiplicity.

Let R_j be this empirical distribution. Predict Q_j = (31 B + R_j)/32
if available and Q_j = B on an empty list or closed gate. Start once per
recipient with prior weights (1/2, 1/6, 1/6, 1/6) on (B, Q_1, Q_2, Q_3).
After scoring each token update by its four likelihoods and renormalize.
Never reset at block boundaries. All experts see the same accepted prefix.
For any prefix of the scored suffix the cumulative probability is

    M = B/2 + (Q_1 + Q_2 + Q_3)/6,

where the symbols on the right denote products of conditional probabilities.
This follows by telescoping the posterior normalizers. Hence M >= B/2
and the cumulative excess NLL over B is at most log(2) nats from reset.
This covers all adaptive views, excludes the fixed-weight control and
gives no such guarantee for an arbitrary interior span. Each single
prediction retains at least 31/32 of B.

## Controls and decision

Report reference minus adaptive intact loss in nats per target for all four.

1. The unchanged keyed baseline B.
2. The same forecasts with original priors every token.
3. Adaptive short keys allowed only in the last 266,240 positions including
   the targets. Each posting must have p−j >= 258,048.
4. Adaptive short keys after replacing only the opening [0, 258048) by
   the reciprocal partner's opening. Include keys crossing the seam in
   both full views. Only the short-key lookup and its posterior change.

Require strict positivity of **all four** simultaneous lower bounds for
joint success. For each contrast use all 10,240 targets, averaging both
recipients of each pair, with ten whole pairs per language (English and
Chinese). Use 10,000 stratified paired PCG64 draws with seed 42 as in
copy_path. The simultaneous 95% radius is the 95th percentile of the
largest absolute centered error across all four contrasts per draw.
Report pointwise percentile intervals, signs (ties within 1e-12), medians,
sensitivity to dropping up to three largest positive pairs and, separately,
up to three largest negative pairs. Language and block-slot breakdowns,
activation, coverage, vote counts, win counts, largest excess losses and
contributions on locally changed versus unchanged short-key lists are
descriptive. A changed current list and a changed posterior are distinct.

Require byte-identical replay of the pinned parent before scoring. Check
each lookup against independent visible-prefix scans. Compare conditional
scores with independent marginal likelihoods and audit the prefix bounds.
Test future mutation, duplicate votes, the buffer boundary and update order
on generated inputs. Publish only aggregates.

The reused histories are packed across source records and the interventions
leave learned weights fixed. Gains cannot establish long-document reasoning,
a learned attention improvement, serving speed or training eligibility.
