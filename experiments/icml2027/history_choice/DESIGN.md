# Can one observed block identify when a 131K history will help?

Locked December 31 before computing this analysis. We have seen the [baseline means](../source_131/TABLES.md) from step 10,882. The linear paths respond to older content. On average the 131K prediction did not beat the 65K crop. Can earlier observations predict when to use that content?

## Population and timing

Use only the two registered snapshots and private loss records from [the 131K intervention](../source_131/DESIGN.md). Both have the same 72 scheduled training records in 36 reciprocal pairs, three English and 33 math pairs. F2 trained at 65K through step 10,882. The prespecified endpoint is step 11,394 after 131K training. These records start in the training schedule at step 11,395 or later. Never score later checkpoints, fit on these rows, change training, or use the result to admit an architecture. Publish both and the paired change even if the first observation is unfavorable.

## Causal rule

Predict the first 32 targets from the 65K crop. After accepting them, compare their summed losses under the 131K and 65K views. Use 131K for the following seven complete blocks if and only if its loss on the first block was strictly lower. Otherwise continue at 65K. No adjustment, tie splitting, per-token oracle or second decision is permitted. Independently recompute this choice on the exchanged-prefix view. Both views came from the same frozen predictor. The writer commits accepted tokens, so the unchosen predictions need never be written back.

The primary path uses the trained pointer and the trained second query. Repeat without the pointer and with one query at the same weights. Also retain the joint removal. In each control, form both losses, choices and comparisons entirely within that control. Every history, including the first 32 accepted tokens, is identical between views after the exchange boundary. Keep the 256-token buffer. Report selection counts and decision flips.

## Comparison and interpretation

Report loss reductions relative to always using 65K and always using 131K. Compare with a static per-token 50/50 probability mixture of both models on the complete 256 targets. As an exposure control, assign the longer path at random for blocks two to eight using each language's selection frequency. Its expected loss uses both branches' population means, recomputing the frequency and both means within every paired resample. This aggregate control is not a deployable predictor. Report the improvement over it. Compute a hindsight ceiling by choosing the better loss across all seven later blocks jointly after scoring them. Never use the ceiling to construct a prediction.

Also measure the switched loss increase under exchanged history. Decompose that difference into changing the history with the original decisions held fixed and changing the decisions on the exchanged evidence. Report both terms. Use all 256 targets for every primary difference, including first-block overhead in likelihood. Report the always-short comparison separately on the 224 later targets.

Use 10,000 common draws of whole reciprocal pairs in each domain with seed 42, weighting pairs equally. Record paired 95% percentile intervals, both domain means and the change in each contrast over training. Require strictly positive lower limits against **both constant widths and the frequency control** on the primary path before interpreting the decision as useful. Also require a positive lower limit for the exchange penalty before interpreting an advantage as depending on older text. Keep any nonpositive or uncertain effects. These are exploratory pointwise comparisons. No claims about generalization, other languages, seed variance or model selection follow.

The rule requires nine block predictions for eight blocks of output, including the first full-width probe. A paired mixture requires sixteen. Separate states and dual prefix preparation may dominate inference cost. These counts are logical work, exclude state construction and do not measure latency, energy or peak memory. No serving or GPU efficiency claim follows.
