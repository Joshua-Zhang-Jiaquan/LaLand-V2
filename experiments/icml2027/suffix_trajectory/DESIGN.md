# Paired change in lexical cache effects during the 65K stage

31 December 2026. Registered after observing the [8,954 diagnostic](../suffix_history/README.md) and before the 10,882 results. This comparison follows the [original plan](../suffix_history/DESIGN.md). It is a training diagnostic on reused records. It cannot enter recipe selection, promotion or confirmation.

## Eligibility

Use exactly steps 8,954 and 10,882 at seed 42. Require the original F1, F2, H1 and H2 promotion checks at the later endpoint, including the 131,072 probe. Independently pin both cache summaries. Replay both source archives with their original cumulative receipts and verified profile hashes. Require exact reproduction of the source and cache summaries, compatible source code and the same ordered histories, target IDs, page choices, redirects and sparse lookup activity. Retain all 110 continuous records scheduled from step 10,883 onward. Abort on incomplete or inconsistent evidence. Do not generate missing scores.

## Signed changes

Pair each target at both checkpoints before averaging. Report each later effect minus its earlier value. The main descriptive comparison is the change in the F2 posterior's 16K to 65K cache gain with the native 16K neural reader. Repeat for F1 and for both readers using the cued 65K neural context. Neural weights and base likelihoods may differ across checkpoints. All interventions within a checkpoint hold the corresponding neural predictions fixed.

For each reader and neural context use exactly these effects in nats per target.

- `posterior_length` is posterior loss with the 16K cache minus the 65K cache.
- `posterior_swap` is donated minus intact 65K posterior loss. Only the oldest 49,152 sparse cache positions change, exchanged between reciprocal partners in the same domain.
- `over_fixed` is fixed Q minus posterior loss at 65K.
- `extra` is the posterior length gain minus the fixed Q length gain.
- `posterior_gain` is neural base loss minus 65K posterior loss.

Report three F2 minus F1 interactions within each context. Use `length_F2_minus_F1` for the additional length gain, `gain_F2_minus_F1` for the additional gain over the neural base and `extra_F2_minus_F1` for the difference in the incremental length benefit of posterior weighting. In each case subtract F1's change from F2's on the same target. A positive change indicates a growing gain or a growing swap penalty. Evaluate the original criteria at each endpoint separately. A change cannot satisfy a missing endpoint criterion.

## Pairing and interpretation

Retain 256 targets per record in eight 32-token blocks. Report all targets, first positions and later positions, with four domain means. Use the same 10,000 seed-42 stratified draws of whole reciprocal pairs from the source study for all 78 changes. Keep 16 English, 7 Chinese, 16 math and 16 QA pairs and weight domains by their pair counts. Use paired percentile 95% intervals. Never subtract interval bounds or resample checkpoints independently.

These intervals condition on one training seed and a previously observed cohort. They include no multiplicity correction. Changes can reflect learning in the base predictor even with unchanged cache votes. The diagnostic cannot establish a benefit from training a second read, a causal effect of additional training or generalization to new records.
