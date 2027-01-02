# Does the extra history need to reach the neural model?

## Scope and timing

This adds two development analyses to the [frozen contextual comparison](../context_trial/DESIGN.md). The original F2 result, the unshifted 240-document study and the 16-document serial timing are known. Captures and baseline scoring have started. The new crossed lookup losses and offer corrections have not been scored. Keep the original primary comparisons and their seven-control adjustments unchanged.

Reuse all 64 shifted documents in the same order and the same last 256 accepted IDs. Use the original 10B checkpoints for flat F1 and F2, step 11,778 and seed 42. F1 makes one query, F2 makes two. Both learned with their respective readers. Changing the checkpoint can test whether a pattern transfers. It cannot isolate the causal effect of an inference query.

Use the native target probability with the trained pointer and the same frozen [copy prior](../calibrated_cache/README.md). Feed accepted IDs to each index after scoring. Reset at every new view and document. Let C(n, h) be the resulting loss for neural width n and lookup width h in thousands of binary positions. Widths 4 and 16 mean 4,096 and 16,384 including the suffix. N(n) denotes native loss. R(n) denotes the frozen full contextual reader. All differences below are in nats per target.

## Cost and history

Evaluate C(4,4), C(4,16), C(16,4) and C(16,16). For C(4,16) a 4K trace lacks probabilities for some earlier successors. The original copy formula needs only the native target probability to compute loss. Report loss alone there. Never impute a missing greedy score or substitute a 16K probability.

Compute six paired effects per checkpoint, in this order. Positive values favor the second path. Show all 12 jointly.

| Contrast | Meaning |
|---|---|
| C(4,4) − C(4,16) | Added index history at short neural width |
| C(16,4) − C(16,16) | Added index history at full neural width |
| C(4,16) − C(16,16) | Added neural history at full lookup width |
| N(16) − C(4,16) | Short neural input with long lookup versus full native |
| C(4,16) − R(16) | Gap from the low-cost path to the quality reference |
| R(4) − R(16) | Added history throughout the contextual reader |

A useful cost result on F2 requires a positive simultaneous lower bound for the fourth effect and an upper bound below 0.01 for the third. A gain from longer lookup requires positive simultaneous lower bounds on both of the first two effects. The [separate CPU clocks](../calibrated_latency/TABLES.md) measure 33-token requests on another development cut. Do not treat them as timings of this replay. Report the difference between F2 and F1 in gain over native separately for R(4), R(16), C(4,4) and C(16,16), with pointwise intervals only.

## Do past misses help divide the sparse probability?

Use the [frozen offer update](../offered_copy/DESIGN.md) without fitting. Compare the original, counts-only and expected-counts versions at aligned widths 4 and 16 for both models. Require exact agreement of original losses, hits and lookup counts with the [reference adapter](../context_copy/README.md). Reject the entire affected comparison on disagreement. Use only native candidate probabilities available before scoring. Report ambiguous top choices from FP32 rounding, the number of offers and the number of multi-offer and eligible positions. All target positions, including ineligible ones, contribute equally to the primary losses.

Compare original minus expected and counts-only minus expected in all four views, one simultaneous family of eight loss contrasts. To support further development of offer accounting require both lower bounds above zero at F2 16K. To count it as practically useful also require at least 0.001 nats per target against each control there. Report the remaining views even on failure. Treat hit differences as descriptive. Any speed or cost claim requires timing the implementation separately.

## Inference and limits

For each family take paired document mean differences. Use 20,000 draws with NumPy PCG64 seed 177313. Draw 16 whole documents with replacement within each of English, Chinese, math and QA. Share every index across methods and checkpoints. Center each bootstrap estimate on the observed statistic, divide by its own bootstrap standard deviation (sample denominator), and use the 95th percentile of the largest absolute standardized difference across the family for simultaneous two-sided intervals. Also give pointwise percentile intervals. Use linear quantiles throughout. A constant contrast is descriptive and cannot pass a directional test. Verify that mean effects equal the mean of the four domain effects.

These documents have been used before. All intervals describe variability across this development sample at a single training seed. A result at 16K does not establish accuracy at 262K or 524K. Preserve the training, publication and held-out gates.
