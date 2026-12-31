# A length cap for the linear background, with exact sparse memory unchanged

31 December 2026. This is an exploratory inference intervention after the [65K cue study](../cued_65/README.md), the [two-pointer transfer](../pointer_posterior/long/README.md), and the older [S17 horizon ablation](../read_horizon/README.md). The F2 16K crop study is in progress. No scores from this new background intervention have been viewed. Keep the entire registered training trajectory, vocabulary computation, lexical address choices and model parameters fixed. This is a development experiment. It cannot select a confirmation model or establish benchmark performance.

## Motivation

In an additive kernel, receiving 32 times as many unrelated writes can bury an older useful one or displace useful local information. The residual second query rereads that same state. We want to limit the share of old background writes without suppressing the two exact pages selected by the sparse reader. Earlier copy interventions improved some scores with little evidence of better use of more history. This intervention targets the input to both queries and the decoder.

## Causal definition

Let t be the number of visible tokens at the start of the next 32-token block. Partition the prefix into aligned 4,096-token segments. Set the cutoff to 4,096 times the maximum of zero and floor(t / 4,096) minus three. The recent span comprises the last three complete segments plus the visible part of the open segment. At the 65K targets the cutoff is 49,152. At the 16K and 4K targets it is zero. No final document length or future token controls the cutoff.

Let G be the original corrected sum over the visible prefix, excluding the latest page and both promoted pages. Let N be a second corrected sum over just the recent span. It excludes each exact page **only if it belongs to that span**. Each term includes both its feature-weighted values and the mass coordinate. Let g and n count the two sets of unpromoted tokens. Use the original count g and replace G by

```
S = (a G + (1 − a) N) × g / (a g + (1 − a) n)
```

- Baseline has a = 1 and directly uses G.
- Length-capped has a = min(1, 16,384 / cutoff), taking a = 1 at zero. At the 65K targets a = 1/3. Old source positions contribute at most 16,384 unnormalized token equivalents before the common scale.
- Recent-only background has a = 0 with the same scale. It retains the original exact pages including promoted remote pages. It is an ablation of the additive background only.

These are the only settings. Return the original result directly at cutoff zero. Require positive n and g on an active split. Scale the numerator and mass together to match g under a constant feature. Actual query-specific mass can change. No division of the cumulative sum by an estimated norm or subtraction of one nearly equal prefix from another is needed. Score with CPU BF16 and FP32 additive arithmetic. Report ordinary deployment NLL to match the frozen controls.

The offline reference can rebuild N from the bounded suffix of stored K/V. A serving implementation could retain a ring of complete segment totals and a partial sum, then correct promoted writes as above. Neither the offline replay nor metadata prove throughput on GPUs or language quality beyond 65K.

## Cases and gates

Use the [20 reciprocal development pairs](../donor_65/DESIGN.md), F2 step 8,954, seed 42. Use both original and exchanged prefixes. Keep all final 4,096 positions, all 256 targets and the two fixed lexical policies. The **fixed cue reader** is primary because of the prior large loss cost of native addresses on this panel. Native is a sensitivity check. Compare the same neural decoder with the original one-pointer head throughout. Do not fit weights on these cases. Do not use confirmation, test or future training packets. Do not launch the separate 524K evaluation.

1. First test the weighted contribution formula against direct FP64 enumeration including duplicate rejection, sparse pages on either side, near-boundary offsets, and exact short-window identity. Test prefix isolation on generated inputs, both routing policies and the live residual reader code. Verify each policy's deployment outputs against its stored control on every target and every exchange. Require identical ordered addresses and valid exact keys, values and counts. Verify the FP32 mass by direct count. Audit dense versus corrected state and suffix mutations on the first reciprocal pair per language.
2. Primary measure is original cue loss minus capped cue loss. Report the effect of the same intervention on original native scores and on both donated controls. Report original versus donated sensitivity for each condition and the interaction. Include recent-only background as a separate ablation. Compare the full capped reader against both the same 16K policy and the archived native 4K crop on original texts.
3. A positive lower 95% bound on the primary measure supports further study. To suggest useful distant context, also require positive lower bounds for **16K minus capped 65K** and **donated minus original**. To attribute useful information to the older linear background, separately require a positive lower bound for recent-only minus capped with the same exact pages. A result on these reused packed inputs cannot establish continuous long-document quality.
4. Use 10,000 seed-42 bootstrap draws of intact pairs stratified by language with equal weights. Include the exact paired sign-flip sensitivity for the primary effect. Report directions, intervals and both language means. Publish only aggregate results after full receipt replay. Expose unfavorable and failed comparisons. No training or benchmark decision follows automatically.

## Implementation boundary recorded before the first model score

The [initial planner](../architecture/network.py) reads the unmodified global state before the sparse partition. All three settings preserve it. The first query is therefore shared. Its linear result, the updated second query, the pointer bias and the final decoder can respond to the modified corrected background. The recent-only ablation removes the oldest writes from this corrected bank alone. Full-prefix features can still enter through the planner, writer and selected pages. Interpret a difference conditional on those paths.

On the real-model audit pairs, compare each FP32 bank to a disjoint FP64 sum formed from the same features and values. For each head and query, separately for mass and value coordinates, the maximum absolute discrepancy must be below 0.000002 plus 0.00002 times the largest absolute reference coordinate. Counts must match. Perturb the suffix from offset 107 through the end and require unchanged predictions through the first altered target. Report the deployed scores, including pointer-off readout as a secondary control. The synthetic rehearsal used a 36,864-position tiny input to activate the cap, plus 4K and 16K inputs that must be identical.

Report the paired original-minus-donated change in the recent-only minus capped difference as a sensitivity check. A donation also replaces positions between 4K and 16K. The change cannot by itself isolate a specific distant fact. The separate [buffered experiment](../source_far/README.md) leaves those positions intact.
