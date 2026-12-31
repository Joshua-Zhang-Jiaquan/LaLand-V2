# Half the neural context with the same sparse history

December 31, 2026. This is a transfer check of [the earlier compute comparison](../read_tradeoff/DESIGN.md). It uses the [131K training study](../source_131/DESIGN.md). We inspected step 10,882 results on those histories for the native reader and the cache, and 11,394 on other panels, including two much longer histories. The new 11,394 source capture is in progress. We have not inspected the scores on that panel. No training or advancement decision may use these outcomes.

## Fixed question

Keep the full 131,072-token continuation index, its posterior and the trained F2 weights fixed. Compare **one query on the newest 65,536 tokens** against **two queries on all 131,072**. The primary quantity is their difference in mean teacher-forced NLL per target, in that order, after 131K training at step 11,394. Positive regret means the cheaper neural configuration loses accuracy. Report step 10,882 separately, with the paired change. An interval crossing zero cannot establish equality or acceptable regret. No equivalence margin or throughput claim is proposed.

Use the four combinations of neural length and query count with the native pointer on. The first-only ablation disables just the residual correction at the same weights. Score each with no external cache, the buffered posterior and the full posterior. No tuning. For both paths report the loss cost of removing query two, then shortening the neural input, and the reverse order. Include their interaction. Verify that either order gives exactly the primary difference up to numerical precision.

For the one-query short reader hold the neural input fixed. Compare intact full posterior against buffered posterior and against the same external index with the far opening exchanged. Each exchanged ID is more than 65,536 positions away. A credible indication of useful far history here requires **both** paired lower 95% bounds to exceed zero. Include the same cache-only control at all four neural settings. Even for the longer neural settings keep the neural input intact, so the exchange affects only the index. This does not test an exchanged neural state.

## Inputs and verification

Keep all 36 reciprocal pairs, ordered three English then 33 mathematics, with two recipients and 256 targets each. The neural widths include those targets. These are scheduled training sources scored before their scheduled appearance. No independent evaluation or confirmation data enter this comparison.

Use the [original index](../cache_131/DESIGN.md) and prequential posterior with no fitted parameters. Validate the two-query losses and cache effects against the earlier reports. Derive the first-only losses from the authenticated neural observations and independently reconcile their feedback contrasts. Independently scan the visible IDs and rebuild every log probability before scoring. Check the full-view target order across checkpoints, identities and cumulative receipts.

Compute recipient means, then reciprocal pair means. Draw 10,000 paired bootstrap resamples at seed 42, preserving pair counts within each domain. Keep both checkpoints and all conditions together. Report the unweighted mean over pairs with pointwise percentile intervals and domain breakdowns. Include all exact ties. These are reused training cases and exploratory controls. The panel is heavily weighted toward math. No correction for comparisons is implied.

## Cost boundary

Report clean neural prefix positions, 32-slot blocks, historical query passes over those blocks, decoder outputs and the common lexical index separately. No neural-prefix speed ratio follows from a position ratio. Both variants still index all visible IDs and score every target. Wall time, peak memory, batch throughput and generation behavior need their own hardware measurement.
