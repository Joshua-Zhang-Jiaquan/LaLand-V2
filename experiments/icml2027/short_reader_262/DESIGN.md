# Can a 4K neural prefix make use of a 262K sparse index?

The first 262K F1 development profile at 11,514 had 40/40 exact retrieval answers but higher NLL over the full input than on a 4K crop. Earlier experiments at [65K](../suffix_cache/README.md) and [131K](../read_cost_131/README.md) showed a strong continuation predictor, with much less evidence that its oldest entries helped. This follow-up freezes a deployment comparison before the end of 262K training. The data are repeatedly observed and constructed. No result may admit a model, unlock a held-out panel, replace an official score or change a training decision.

## One checkpoint and one fixed set of targets

Use only cycle-four F2 with seed 42 at step 11,650, after a separately verified 262K primary gate and the additional 131K probe. Recheck the entire gate chain and the endpoint payload. Use its original 40 constructed development histories in the approved order. Each has 256 causal targets. Pair adjacent histories within English and Chinese for 20 reciprocal pairs. Keep the existing 524K standalone test off. Do not touch confirmation or test examples. Use the historical BF16 CPU path, both reads and the ordinary copy head. Retain the stored GPU development summaries for an implementation discrepancy check only. A comparison always uses the same checkpoint, CPU implementation and suffix.

With one neural evaluation per length, record per-target NLL for the last 4,096 positions and all 262,144. There are 3,840 or 261,888 prompt tokens and 256 scored tokens. This changes the prompt work of the neural writer by a factor of 68.2. Both cases still decode 256 positions. The long sparse index must still process all 262,144 tokens. Do not infer a wall-clock or memory saving from a length ratio.

Apply the frozen [suffix posterior](../suffix_cache/README.md) to each neural trajectory with identical initial odds, count rule and update order. Include the unchanged neural loss. A query sees only previously visible tokens. Compare four sparse histories.

- The **local** index sees the same 4K crop as the small neural reader.
- The **buffer** sees the last 131,328 tokens.
- The **full** index sees all 262,144 tokens.
- The **exchange** index replaces the earliest 130,816 tokens with those of the reciprocal partner. It preserves the last 131,328. The nearest exchanged position is 131,073 tokens before the first target.

These sparse interventions leave neural predictions fixed. Rebuild every posting and posterior using the independent reference. Count target sites with changed normalized successor distributions for each shorter or exchanged scope against full. Count winners and correct winners whose successor lies in the exchanged region. Those counts use observed targets for analysis only.

## Decision and reporting

All gains are NLL reductions in nats per target, positive favoring the **4K neural reader with the full 262K index**. Subtract its NLL from five controls in order.

1. Native 262K neural prediction without the continuation index.
2. 262K neural prediction with the same full continuation index.
3. 4K neural prediction with the local continuation index.
4. 4K neural prediction with the buffer index.
5. 4K neural prediction with the exchanged index.

Report paired percentile intervals and a simultaneous band from the 95th percentile of the maximum absolute centered error over these five NLL differences. Draw 10,000 bootstrap samples jointly, stratified by language and resampling whole reciprocal pairs, NumPy PCG64 seed 42. Include all five even if a shorter index never changes a distribution. Require strictly positive lower simultaneous bounds on all five before describing a joint advantage. A cheaper neural path is a separate question from useful information beyond 131K. Require the last two lower bounds above zero before attributing any improvement to those distant entries.

Give levels for all ten paths, first versus remaining block positions, group means, increased and decreased pair counts, median pair effects and the full estimate after removing the three largest positive pair contributions where present. Include CPU minus GPU discrepancies for native short and full predictions and a future-label mutation check on both neural paths at the first pair in each language. Keep all case-level data private. Mixed sources, preprocessing and near-duplicate passages limit interpretation. This analysis measures likelihood, not the ability to integrate dispersed facts.
