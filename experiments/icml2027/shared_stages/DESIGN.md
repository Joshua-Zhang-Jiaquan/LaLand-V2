# Does extended training narrow the gap to Qwen3.5-4B?

Fixed on December 31, 2026 before scoring the later readers on this panel. We already examined the [earlier same-text comparison](../shared_interruption/README.md), [lexical controls](../shared_overlay/README.md) and ordinary training metrics. This is a repeated development diagnostic. It cannot qualify a checkpoint, support a claim on unseen benchmarks or establish a long-context effect.

## Inputs and outcomes

Use the original 16 shared development texts, four in each domain. Each model uses the same 3,840 prefix tokens and the following 256 observed targets. Recheck both tokenizers, the signed text commitments and 15,312 total target bytes. Reuse the verified Qwen3.5-4B reference and earlier F2 step-9,728 token losses. Do not recompute the reference with a smaller output vocabulary.

At each completed training stage after step 9,728, use the eligible seed-42 checkpoint at step 10,882, 11,394, 11,650 or 11,778. Require its independent boundary receipt, payload hash and passing stage decision. Never replace failed or missing readers. Keep the F2 estimate available separately. Require all four for matched reader comparisons. Use CPU BF16, one thread, disabled autocast caching, teacher forcing and the existing scorer. Collect individual cross-entropies and their pointer-disabled counterparts. Verify labels and baseline means in FP32 before any FP64 calculations. Store all individual data privately.

The primary reader is F2. The principal quantity is its native bits per byte minus Qwen's. The training improvement is the reduction in that gap since step 9,728. Report the curve through the last registered stage without choosing the most favorable point. F1 is the matched single-query comparison. H1 and H2 test whether the ordering changes with the hierarchy. Report all four without the direct pointer as controls at fixed weights. A lower gap at a later step can reflect additional training or data changes. Width is confounded with training exposure and each evaluation sees only 4K.

For every model reuse the same causal four-posting, 16-token-capped continuation index. Score the fixed half-copy mixture, static midpoint and online posterior without any additional fit. Retain the independent chronological scan, score identity and log-product checks. The secondary comparison is the gap under the same online policy for both models and its paired change since 9,728. Also report how much the common policy changes the native gap. Use the identical model for both policies. No cache result counts as a learned architecture improvement.

## Uncertainty and restrictions

For every point estimate, sum the losses in bits and divide by total bytes within each domain, then average the four ratios. Share 10,000 paired resamples of four whole documents within each domain using NumPy seed 42. Recompute denominators per draw. Report pointwise 95% percentile intervals, domain values and the count of documents with each sign. Use agreement with the original step-9,728 aggregate and its native means as a precondition. Retain rounding differences from averaging individual loss terms in FP64.

Only describe a reduction when the paired lower limit is positive. Only describe a lower language cost on this panel if the upper limit on the gap is negative. Reusing the small panel and one training seed limits both conclusions. Keep task evaluation, longer windows and efficiency separate. No confirmation or test data enter this experiment.
