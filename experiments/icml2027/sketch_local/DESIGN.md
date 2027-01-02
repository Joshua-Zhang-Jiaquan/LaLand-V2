# Short neural history with a longer lexical correction

## Motivation and timing

On the [matched F2 histories](../history_profile/README.md), giving calibrated copy a 16K lookup instead of 4K saved 0.085842 nats with 4K neural input. Extending the neural input as well did not clearly help that reader. The full contextual reader is stronger, but its search uses a dense history of neural keys. Can we retain the older **words** and restrict the **neural work** to the recent part of the history?

This is a separate exploratory test, MAIN-LOCAL-GLOBAL. Freeze this protocol before fitting the [bounded heads](../sketch_trial/DESIGN.md) or evaluating them on development. The calibrated and full contextual results, the fixed neural query comparison and the four-reader screen through 12,800 are known. The short neural traces have been captured. Scoring the [crossed dense reference](../crossed_history/DESIGN.md) has begun. Its aggregate is pending. Neither its outcome nor any score from this test may alter the existing bounded fit, validation, timing protocol, checks or decision rule.

## Fixed sources and order

Use the original flat F2 decoder with its trained pointer, both internal queries, seed 42, step 11,778 and 10 billion training positions. For each of the same 64 shifted development documents, use the 3,840-token neural prompt and score the last 256 accepted tokens. Exactly 12,288 additional committed IDs are available to the long lexical index. Never compute old neural keys for the proposed reader. Keep the [4K neural pass with 16K word scores](../crossed_capture/README.md) separate from the [16K neural pass](../context_trial/README.md). Do not use the other 172 texts, any confirmation or test set, or a separate long-context job.

First finish the 192 fitting and 48 training-validation histories and reproduce the bound fit digest. Authenticate the original transform and all four fitted heads L, S, F and R. Replay the unmodified [primary bounded evaluation](../sketch_trial/DESIGN.md) first and report it independently. Freeze those results before reducing this supplementary comparison. Do not fit anything on a short crop, choose a new coefficient or select an endpoint. No later performance ranking can replace an input.

## Probability rule

For a fixed accepted prefix let p be the next-token probabilities of **short** F2. For lexical lookup, L either sees the short prefix (LL) or the entire prefix (GL). In both cases use the same fitted coefficients. LS is the local semantic reader. LF adds the second search with the unmodified query. LR revises that query using the provisional local probabilities. All three local arms use the registered bounded search, their existing coefficients and only the short decoder states.

Each component produces a logit change d for a limited set of words. An absent word has change zero. For each local semantic reader A in {S, F, R} compute

```text
d_GA(w) = clip(d_GL(w) + (d_LA(w) − d_LL(w)), −12, 12)
q_GA(w) = p(w) exp(d_GA(w)) / Z
```

The difference replaces local lexical evidence while keeping the change made by the local semantic reader. Without clipping or a numerical repair this is proportional to q_GL times q_LA divided by q_LL. The trained functions need not represent independent evidence. The ratio is a hypothesis to test. In exact arithmetic, identical long and short lexical changes cancel back to the local reader. Identical local semantic and local lexical changes recover the long lexical reader. Rounding and a change in the set of listed words can affect the numerical repair. The global correction cannot influence the local address selection. A refinement benefit here need not mean the search used a distant neural key.

Combine **before** observing the label. Use the union of listed IDs, verify a common native score on shared columns and retain the unchanged sixteenth native candidate as the strongest unlisted control. Recompute the residual and normalize once using the [bounded probability convention](../sketch_law/README.md). Give every unlisted native probability the same multiplier. Record all capped updates, numerical repairs, clipped losses and support sizes. The local lexical IDs are a subset of the local semantic support. At most 15 leading, 32 global and 96 local entries yield 143 distinct listed words. Query refinement uses the 64 initial local positions before its 32 additional probes.

## Checks and comparators

- Verify the trained state, native pointer, target identity and prefix order independently. Rebuild the observed vocabulary from each crop. Require identical native outputs to the original short trace. Require LL, LS, LF and LR to reproduce a direct short call to the bounded evaluator. Compare the dedicated long lexical lookup with the original index using zero placeholder keys. Recheck the cancellation identities and dense probability arithmetic on generated inputs.
- For the first text, use the seven suffix changes at offsets 0, 15, 16, 31, 32, 123 and 255. Require the same available candidates, features, listed and residual probabilities and greedy forecasts through each changed token inclusive. Limit numerical differences to 10⁻¹¹ absolute, require exact IDs and rankings, and compare target losses only before the change. A separate change to all 12,288 older words must preserve all four local forecasts. The longer lexical readers are allowed to change.
- C is calibrated copy at 4K neural and 16K lexical width. X is the crossed contextual reader RL with local semantic keys and the registered midpoint for missing confidence. B is the original 16K bounded R reader. T is the 16K full contextual reader. Use the fixed paired observations from their independent studies. Verify exact ordered histories, labels and masks. If X fails its own audit, withhold comparisons involving it and the full family. Do not replace it based on performance.
- Use equal per-document weight and identical target positions. Publish aggregate probabilities, loss differences, changes of correctness and word-group counts only. Replay the full reduction before publication. A failed alignment, leakage or numerical check blocks a positive finding.

## Prespecified contrasts

Use one simultaneous 95% family over 14 loss contrasts. Follow the [paired document procedure](../width_trial/DESIGN.md) with 20,000 draws, PCG64 seed 177313, 16 resampled documents in each of four domains. Compute the maximum absolute centered deviation standardized by bootstrap standard deviation. Within-domain constants are descriptive only. Include pointwise intervals, four domain means and document wins, ties and losses. Rows 1–11 are direct comparisons. Positive loss differences favor the right side.

| Row | Loss difference | Question |
|---:|---|---|
| 1 | LL − GL | Does lexical lookup itself benefit from older IDs? |
| 2–4 | LS − GS, LF − GF, LR − GR | Does substituting the long lexical correction help each local reader? |
| 5 | GL − GR | Does adding the local reader improve on long lexical lookup? |
| 6 | GS − GF | Does a second unmodified request help? |
| 7 | GF − GR | Does revising the query and using its trained head help? |
| 8 | C − GR | Does composition beat calibrated copy? |
| 9 | GR − X | What is the gap to the dense reader with short semantic history? |
| 10 | GR − B | What is the gap to the full-input bounded reader? |
| 11 | GR − T | What is the gap to the full-input contextual reader? |
| 12 | (LR − GR) × far | Gain from targets last seen more than 4,096 positions back |
| 13 | (LR − GR) × unseen | Gain or penalty on new words |
| 14 | (LR − GR) − (LF − GF) | Does revising the query change the value of longer lexical lookup? |

Rows 12 and 13 use the [prior occurrence groups](../history_profile/DESIGN.md) after all predictions and include zero contributions outside each group. Divide by **all** positions. A distant occurrence gives no guarantee that a word was recovered from it. Repetition, association and calibration may all contribute.

Require mean gains of at least 0.01 nats and strictly positive joint lower limits on **both** 4 and 5 for a complementary gain. Require the same criterion on 8 to support usefulness over calibrated copy. Require at least 0.002 nats and a positive joint lower limit on 7 to support the additional revision. For a gain involving distant repeats require positive joint lower bounds on 4 and 12. Assess each of 9, 10 and 11 separately against a strict upper limit of 0.05 nats. No constant contrast can pass. The [separate address controls](../sketch_intervention/DESIGN.md) govern attribution to the address alone.

## Cost boundary

The reference keeps two separate indexes. Report **both** even when they are built in successive offline passes. Storage includes the replicated frequency and last-position arrays. Refer to the full bounded index at the same capacity. A combined implementation must match all lexical results, local positions, counts, candidate features and probabilities before any speed comparison. Keep extra copies, compiler work and temporary arrays separate from persistent bytes. Limiting neural prefill to 3,840 tokens saves old projections but adds lexical reads and normalization work. Do not infer end-to-end latency, GPU throughput or retrieval beyond 16K from a count of projections. This study does not open long or sealed evaluations.
