# Does the transferred reader still help when F2 uses one query?

**MAIN-ONE-BLEND** tests a cheaper candidate on the same 64 familiar histories. The [intact mixture results](../mixture_transfer/README.md) and the [query intervention without the mixture](../query_profile/README.md) motivated the experiment. Those outcomes are known. Freeze the comparison below before scoring the transferred reader on single-query F2. This is exploratory model development. No new group, training, choice of mixture weight or selection of checkpoints is part of this comparison.

## Inputs and interventions

- Keep flat F2 as trained at 10B positions, step 11,778, seed 42, with its trained next-token pointer. Keep the [registered native intervention](../refinement_trial/DESIGN.md). The intact decoder uses two internal queries for an opened block. Single uses one for the entire supplied input, including every prefix that supplies a later memory. Keep the same clean commits and block schedule. No extra query is added on a clean commit.
- Use the [same 64 shifted texts](../context_trial/DESIGN.md) in alternating English, Chinese, math and QA order. Within each 16,384-position history score the last 256 accepted next tokens. All forecasts see the same sequence. They receive only strictly earlier observations when predicting a token. Do not run this comparison on the other 172 histories. Keep the locked sets closed.
- Authenticate the [original four head receipts](../mixture_transfer/mix-heads.json), step 4,096, 46,338 parameters per reader. Analyze only Credit and Plain. For each use its initial and final external read. Use the same F2 states within a mode. Rebuild the entire index, observed supports, memory features, contextual probabilities, proposed values and evidence independently in each mode. A candidate set from intact F2 would give a different experiment. Retain the frozen frequency table, projection and training-side coefficients.
- Evaluate nine forecasts per mode. They are contextual alone, four transferred distributions alone and each of those four mixed with contextual. A transferred distribution is a weighted sum of the native distribution and point masses on retrieved IDs. Multiple positions for one ID add to that word's probability. Each mixture uses 0.75 times contextual plus 0.25 times transferred **probability**, before taking a log or selecting the highest probability. The four head and exit choices are fixed controls. Credit final is the designated mixture. No retuning or filtering of predictions.

## Required checks

1. Check source hashes, model, capture mode, order, 16K input identities and suffix alignment. Reproduce the [measured contextual forecasts](../query_profile/README.md) in each mode to within 0.000003 nats per target and with identical hits. Reconcile intact means and hit counts against the [earlier exact greedy comparison](../mixture_transfer/mix-dense-primary.json) wherever a forecast was reported, to the same tolerance on means. That file names the intact mixtures by head and exit without the `mix.` prefix. Its `credit.final.sparse` is the unblended distribution.
2. Validate every available address, prefix bound, ordinal, mask, prior and normalization. Check that retrieved words equal the earlier committed IDs. Check total probabilities to absolute error 0.000005. Track the full maximum among already observed words and the maximum of each rescaled unseen group. Use the first known ordinal on a known tie and the smallest group winner ID on an unseen tie. An exact tie between the two partitions goes to the unseen winner. Cross-check the greedy decision and the target probability using independent arithmetic. A list of candidate words alone is insufficient.
3. On the first history of each mode change the accepted IDs starting at suffix offset 125, change the subsequent hidden states strictly after that offset and change the supplied target loss starting at it. Check identical positions, masks, words, features and transferred distributions through the changed token, inclusive. This complements the upstream causal decoder and contextual checks. Do not compare the loss assigned to a different target at the changed position.
4. Replay the reductions, independently verify the paired resampling, and retain checksums locally. Publish aggregates only. Describe changes in retrieved position sets, distinct word sets, coverage and matches more than 4,096 positions back after prediction. Coverage does not demonstrate use of that evidence. Failed authentication, parity, support or causal checks block interpretation.

## Paired estimands

Let D(path) be mean loss of single minus intact in nats, or intact minus single for hit fraction. Positive D favors keeping the second **internal** query. For the final five comparisons a positive number favors the forecast on the right, all in single mode. A second **external** read refers only to the difference between initial and final for the transferred reader.

| Row | Paired contrast |
|---:|---|
| 1 | D(contextual) |
| 2 | D(mix.credit.final) |
| 3 | D(mix.credit.initial) |
| 4 | D(mix.plain.final) |
| 5 | D(mix.plain.initial) |
| 6 | D(mix.credit.final) − D(contextual) |
| 7 | D(mix.credit.final) − D(mix.plain.final) |
| 8 | contextual → mix.credit.final |
| 9 | mix.plain.final → mix.credit.final |
| 10 | mix.credit.initial → mix.credit.final |
| 11 | credit.final → mix.credit.final |
| 12 | mix.plain.initial → mix.plain.final |

Average the 256 scores within each document. For each metric, resample 16 documents with replacement per domain, retaining the full paired vector. Use 20,000 draws with PCG64 seed 177313. Give pointwise percentile intervals and simultaneous 95% intervals from the 95th percentile of the maximum absolute centered deviation divided by its bootstrap standard deviation, computed over all 12 nonconstant contrasts of that metric together. Omit any within-domain constant contrast from the maximum. Mark it descriptive. Give wins, ties and losses by document. Give changed correct counts for each direct hit comparison.

## Interpretation fixed before scoring

Use the loss family for decisions. A material benefit requires a mean of at least 0.01 nats and a strictly positive joint lower bound. A contrast constant within domains cannot pass.

- Retain evidence of a useful second neural query if row 2 passes. Single is within 0.001 nats of intact for this mixture only if row 2's joint upper limit is strictly below 0.001.
- Require **both** rows 8 and 11 to establish a material benefit of blending in single mode. A material Credit-specific benefit also requires row 9 to pass, and evidence of a useful second external read requires row 10 to pass.
- Interpret rows 6 and 7 as changes in sensitivity to the neural intervention. They permit support, features and values to move together. They cannot identify the causal value of changing only the address.

A successful single-query result would motivate measuring that full reader's cost. The [existing serial timing protocol](../query_latency/DESIGN.md) covers native and calibrated predictions only. Fewer neural queries do not establish cheaper retrieval, faster GPU inference, a gain at 524K or more accurate free generation.
