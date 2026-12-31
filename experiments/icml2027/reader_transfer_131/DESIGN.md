# Does training with a second read improve the extra value of history?

## What we already know

This follow-up uses the same 36 reciprocal pairs as the [131K source study](../source_131/README.md). F2's 65K and 131K scores and shorter-context development results from the other arms are known. The flat two-read predictor improved across training, but its extra history did not clearly help. Turning off read two in that trained model changed little. Comparing a model trained with one read to one trained with two addresses a different question.

## Frozen scope

Use the four cycle-four seed-42 arms, trained from their existing registered initializations. Compare steps 10,882 and 11,394 only. Both precede the sampled training packets. Finish the 131K gate before using any arm at step 11,394. Use the registered promotion probe at 10,882. No later checkpoint, update to a running job, promotion decision, recipe choice, held-out data or independent 524K test is involved.

Use the original ordered 72 training histories, three reciprocal English pairs followed by 33 math pairs. Each history has 256 scored targets in eight complete blocks. Evaluate on one CPU thread with the historical weights, code and BF16 arithmetic, reusing the verified F2 archive. Run the short tail of 65,536 tokens, the intact 131,072 and the exchange of the earliest 65,280. Preserve the 256-token guard. No forced sparse addresses. Recheck target identity, paired input and original order, lexical pages, the first pair per domain without prefix reuse, and the no-op of disabling query two in F1 and H1. Include the trained and first-query versions of each predictor with and without copying. Compare the ordered pages to the original F2 commitments and record any disagreement. Keep the labels, per-target outputs, and retrieval choices private.

## Endpoints and controls

The primary comparison is F2 against F1 at 11,394. Include H2 against H1 as a separate comparison and give their difference. Use nats per target, positive for lower loss in the two-read arm. Report 65K minus intact loss (length gain) and exchanged minus intact loss (identity gain) for each reader. For a second-read advantage on continuous context require strictly positive lower bounds for all five measurements below.

1. F1 intact loss minus F2 intact loss.
2. F2 length gain.
3. F2 identity gain.
4. F2 length gain minus F1 length gain.
5. F2 identity gain minus F1 identity gain.

Repeat this conjunction for H2 and H1. Compare the effect of training with query two against removing it only at inference. Decompose each trained difference into the remaining gap at a single query and the change induced by activating query two on the two-read model. Verify the sum for every token. Keep the earlier checkpoint and paired change even when the result goes against the hypothesis. The H/L contrast does not isolate individual hierarchy parameters. The models differ in several aspects of compute placement.

Use all 10,000 shared whole-pair bootstrap draws from the source intervention, stratified within domain at seed 42. Weight pairs equally. Report domain means, 95% intervals, pair signs, first slots and later slots and disclose ties. These resamples describe this panel. They do not cover variation over training seeds, repeated inspection or the many contrasts. Keep this exploratory comparison outside selection and confirmation.
