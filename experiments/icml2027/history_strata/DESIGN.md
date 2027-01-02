# Which forecasts account for the change in loss?

This is a descriptive follow-up to the [64-text replay](../context_trial/README.md) and the [Relay9 pairing](../relay_pair/DESIGN.md). The pooled results and arm ordering are known. Set the grouping, contrasts and reporting rules before computing the grouped results. Keep every document and target. Never use these groups to select a predictor.

## Frozen predictions

Classify each target using the last earlier occurrence of its token ID in the same 16,384 positions. Classify **before** updating the occurrence map.

| Group | Last occurrence, zero based |
|---|---|
| Early prompt only | 0 through 12,287 |
| Kept prompt | 12,288 through 16,127 |
| Earlier in suffix | 16,128 or later, strictly before this target |
| Unseen | No earlier occurrence |

A 4K input includes 3,840 prompt tokens and the final 256 targets, so the crop boundary is fixed through the suffix. The groups use the answer for analysis. A token from the early prompt might be predictable from other information. The same ID may also have appeared at several addresses in the early prompt. The group name makes no claim about a unique fact or a necessary distant dependency.

Compare four loss differences, all with a full 16K neural input and the same trained pointer at the original F2 checkpoint. Use the 64 paired texts and the exact scores from the frozen replay. Report the left reader's loss minus the right reader's and the right reader's greedy hits minus the left reader's.

1. Native versus full contextual.
2. Calibrated copy versus full contextual.
3. Separately fitted address versus full contextual.
4. Cropped versus full calibrated copy. Only the external lookup history varies here.

Report both change within each group and contribution to the overall change. Divide a contribution by all 16,384 targets. Check the sum against the paired total and show corrections and regressions. Use the [width estimator](../width_trial/DESIGN.md) with one family for all sixteen loss contributions and another for all sixteen accuracy contributions. The groups are exploratory. Intervals describe only variation in the participating documents. No model decision or significance claim follows.

## Trained predictions

The current GPU archive retains document means. It cannot support a token-level comparison of Credit with the frozen reader. At step 2,048 use an explicitly different unit. Within each of the four domains, order the sixteen texts by the number of early-prompt-only targets, resolving equal counts by source order. Compare the eight texts at either end. Report the same descriptive comparison for the final matched checkpoint if available. Keep signs as in [the Relay9 comparison](../relay_pair/DESIGN.md), positive favoring Credit. Check the two equal-size strata average to the earlier full-panel change. Use neither group differences nor pooled results as an estimate of the causal value of distant context.
