# Can a causal gate limit mistakes from older matches?

This development analysis was fixed on December 31 after observing the [single-length results at update 10,882](../cache_131/README.md). No two-length outcome or update 11,394 outcome had been computed. The motivation was the uneven distribution of gains. At 10,882, extending the cache helped eight reciprocal pairs and hurt 26. A few large gains outweighed more frequent small losses.

## Comparison

Use the frozen F2 observations of [the strict-distance cache study](../cache_131/DESIGN.md). Retain all 36 reciprocal pairs of uninterrupted scheduled training inputs, three English followed by 33 mathematics, two recipients and 256 teacher-forced labels per recipient. Keep the 65,536-token neural scores fixed for primary comparisons. Repeat with the 131,072-token neural scores. Step 10,882 is exploratory. Step 11,394 is the primary checkpoint. Both precede these training examples. No held-out inputs, changes to the training recipe or standalone long test are permitted here.

## One index and two updates

Use the existing last-four-token index. Query once per target and obtain the latest four postings in the full 131,072-token input. Derive the postings for its final 65,792 tokens by excluding successors without a complete four-token key in that crop and truncating extensions at the crop boundary. Rerank the two lists separately. Verify all rows against independent scans. The buffered crop includes 256 prediction positions and 65,536 initially visible tokens. The full cache alone includes records more than 65,536 positions before the first target.

Each cache uses its own existing [sequential posterior](../suffix_cache/engine.py) between the neural distribution and its equal blend with empirical successors. Call the resulting predictive distributions B for the buffered crop and F for the full history. Keep two scalar log likelihood ratios for these children against the neural model. This suffices to calculate their relative marginal likelihoods. The length gate starts at equal mass at the first of the 256 targets. Before observing the current label, weight F relative to B by the product of F/B on the previous observed labels. Update only after predicting. For a static control mix B and F equally each time while retaining both child updates. Also exchange the first 65,280 tokens with the same-language partner and repeat both rules. The neural scores and B stay fixed.

The joint predictive likelihood on a suffix must equal the arithmetic mean of the two child likelihoods. Its loss exceeds that of either child by at most log(2) nats over the **entire** suffix. Verify this for every trajectory. The bound covers model selection between the two children over one episode. It does not guarantee any individual prediction, faster decoding or a mean improvement. Compare the online sparse implementation against an independently reconstructed sequence mixture. Test first-token equality, crop boundaries, order, normalization, blind prefix predictions and long repeated runs using generated cases.

## Decision and reporting

Report paired percentile intervals over 10,000 bootstrap replicates with seed 42. Resample whole reciprocal pairs independently within each language, using common draws for both neural widths and checkpoints. Include signs by pair, means by language, the count of worse recipients and the largest per-recipient increase relative to B for the full and adaptive policies. Use a tolerance of 10⁻¹² nats per target for signs.

At 11,394 require strictly positive lower 95% bounds on all four differences for a favorable joint result with the 65,536-token neural reader. Subtract the intact dynamic loss from the buffered posterior loss, the full posterior loss, the static length mixture loss and the exchanged dynamic loss. Report all contrasts even if this conjunction fails. No tuning or substitution by a later rule. A smaller maximum regression confirms loss control only. These heavily math-weighted, reused training inputs cannot establish generalization or count as evidence for a second neural query. No promotion or hardware work follows from this diagnostic alone.
