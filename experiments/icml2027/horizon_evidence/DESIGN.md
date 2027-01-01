# Should an inexpensive reader trust an old match?

Register before running the new algorithm. The previous [final F2 replay](../short_endpoint/TABLES.md) used the same 40 constructed histories. On these observations the 4K neural reader plus a full continuation index beat the local index in only four of 20 reciprocal pairs despite a better mean. This follow-up is exploratory. Test one prefix-only mixture fixed in advance. Use no training, held-out documents, generation, tuning, scheduler work or new model selection. Retain the original failed joint test.

## Mechanism and controls

Use the 4K neural base with two reads and its native pointer throughout. The index uses only accepted tokens. The same four postings at most for a four-token key support three history lengths. Extend each match to at most 16. Crop and rerank to obtain local (4,096), buffer (266,240) and full (524,288) predictions. Lengths include the 256 scored targets. Each child keeps the original posterior over neural alone versus equal interpolation with the exact match, using neural alone on a miss. Update every child on every observation. Use the same conditional child probabilities for all combinations.

The global state is a Bayesian mixture over these three children. A second state separates evidence by longest full match (absent, 4–7, 8–15 or 16). Only the current bin updates. The final prediction mixes global and conditional using their running likelihoods. Use uniform priors at every level, reset once per recipient, and observe each label only after predicting. This is adaptive sparse inference with a small recurrent state. It cannot establish a learned change to linear attention. The worst cumulative excess over the best single child is log(6) nats per suffix. Relative to neural alone it is log(12). Both follow by retaining one product term, even though the paths share their child states.

* Replay the same rule after removing the first 258,048 positions from lookup. The third child now duplicates the buffer. The local and buffer predictions must remain identical. The conditioning bin follows the restricted postings.
* In a separate comparison exchange exactly those 258,048 positions with the reciprocal partner's opening. Retain all remaining positions and both neural trajectories. The shortest distance to a replaced successor is 265,985. Here too local and buffer must match.
* Compare against the three individual children, the per-token equal blend of the three, global alone and conditional alone. Include the 4K neural base and 524K neural base without an added index for context. Keep all controls, even in a negative result.

## Verification

Require exact regeneration of the [prior aggregate](../short_endpoint/trained-11778.json) with SHA-256
`6f61ff6cc9ba85143cf30bb63c13df01642e31c53b6d2bff967773f0216498b0`.
Reuse only its authenticated short and long neural scores, documents, reciprocal links, and independently checked strict-prefix posting scans. Recheck cropped postings against the independent shorter indices. Require agreement of the three child losses with the archive, all seven predictive paths with the independent cumulative oracle, and the suffix regret inequalities on every one of the three histories. Use absolute tolerance 2e-9 nats. Require counts and shapes for every step. Reproduce the aggregate from the same private inputs before publishing it.

## Decision

Use mean reference minus candidate NLL across all 10,240 suffix targets, in nats per target. Average the two recipients within each pair. Use 10,000 paired PCG64 seed-42 bootstrap draws over ten whole pairs per language, equal weights on English and Chinese. Report pair signs, medians, sensitivity to removing up to three largest positive pair effects, language means, and pointwise 95% percentile intervals. Use the 95th percentile of maximum absolute centered draw error across each prespecified family for its simultaneous intervals.

1. **Dependence on distant content** requires positive simultaneous lower bounds against both the truncated and exchanged candidate within a two-contrast family.
2. **Advantage of the adaptive rule** requires positive simultaneous lower bounds against global alone, the equal child blend and each of the three individual children within a five-contrast family. Report conditional alone descriptively.
3. **Joint success** requires both criteria and positive lower bounds for all seven contrasts in a joint band. The two neural references cannot substitute for any comparison.

Report maximum observed regression to each child per complete suffix, both overall and for the two altered histories. The pointwise comparison with conditional alone, apparent compliance with the regret bound, or singleton gains cannot change any decision. Inferences apply to a reused development panel at a single seed. Even success cannot demonstrate generalization, nonverbatim reasoning, continuous-document performance, hardware savings or eligibility to scale.
