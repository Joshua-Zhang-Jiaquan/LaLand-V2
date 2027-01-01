# How much does the second query contribute at the final weights?

**Exploratory development protocol, January 1.** The paired F2 and F1 endpoint losses, the [earlier intervention](../cycle_four_findings/MECHANISM.md) and the [distant digit scores](../sums_262/README.md) are known. This design precedes the following interventions on the final weights. Its results cannot select a checkpoint or change the requirements for confirmation.

## Why compare a model with itself?

F2 and F1 trained separately on the same schedule. Any difference in their endpoint losses can include changes learned in the writer, decoder and first read. To isolate what the additional correction does *now*, keep F2's final weights, first query, complete prefix, lexical pages, corrected additive state and all visible tokens fixed. Repeat separately on H2 once verified. No training or checkpoint modification.

Use the ordinary development panel that produced the final training report. In the longer stages this consists of 64 sources in each of English, Chinese, mathematics and QA. It differs from the 236 targets of the initial 16K experiment and from the separate 40 long packed histories. Use the same last 256 tokens at 4,096 and 16,384 positions. Keep the final checkpoint after 10 billion positions, seed 42, at step 11,778. Check the complete boundary record and match all 256 source and suffix hashes. Use the frozen CPU BF16 reader with one thread.

## Four conditions

At each of the eight block boundaries keep the original or corrected predictive state, independently of the original or corrected additive pointer bias. Decode all 32 slots causally using the same weights. Compute the full next-token loss and the vocabulary-only loss with the pointer disabled.

| Condition | Predictive state | Additive pointer bias |
|---|---|---|
| Neither | First | First |
| State only | Corrected | First |
| Bias only | First | Corrected |
| Live | Corrected | Corrected |

Check that both bias contrasts vanish exactly when copying is disabled. Independently reproduce all eight scores for the first source per domain at both widths with direct evaluation and fresh prefix computation. Report CPU differences from the training report. Differences between hardware and software paths can exceed the effect of interest, so never combine a GPU baseline with a CPU intervention. The probe has no timing interpretation.

## Estimands

The primary effect for **F2** is neither minus live on 16K loss. A positive value means that removing the correction increased loss. Report H2 separately. Also report neither minus state only, neither minus bias only, and their interaction (state only plus bias only minus neither minus live). The two main effects and interaction sum to the total. With the pointer disabled report neither minus live. Repeat at 4K and subtract the 4K effects from the 16K effects. These last differences measure whether any effect increases with extra history on identical labels.

Use one document as a resampling unit. Balance domains with 64 draws each, using 10,000 paired draws from PCG64 seed 42 and linear 2.5th and 97.5th percentiles. Include all sources. Use common draws across conditions and both widths. Report domain means, counts by sign, and pointwise ranges conditional on the training seed. This exercise cannot identify the training effect of the second query, show that an additional student transition helps, or establish evidence for history beyond 16K. A near-zero effect would motivate testing a cheaper one-query readout at these weights. It would leave the learning-time comparison open.

Keep individual records, prompts and targets private. Freeze the source and checkpoint bindings before scoring. Verify the stored results by digest and replay before publishing aggregates. Do not use held-out cases or the retired standalone evaluation.
