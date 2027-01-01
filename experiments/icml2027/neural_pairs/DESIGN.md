# What information about a pair survives the frozen P2 writer?

The [raw-page control](../pair_access/TABLES.md) recovered the four known value combinations. [End-to-end comparison](../page_comparison/TABLES.md) did not. This exercise asks whether a direct learned next-token readout can decode the already trained activity. It is a development test on the same small binary task. It is not a new language model or a demonstration of unseen-value reasoning.

## Frozen input

Use only the final plain P2 state reproduced from the [192-quartet training comparison](../equality_probe/README.md). Read the two selected pages of neural values before the recurrent update. Use the native retrieval order. The first study retains all 16 vectors per page. A second study uses the per-page summary at the queried slot after the original attention weights and RMS scaling. Use the same 768 training examples, the 24 two-record quartets at 640 and 1,280 positions, and all 12 four-record layouts. These reused development cases are exploratory.

Input features are functions of one pair at a time. Prohibit raw IDs, record offsets, page addresses, labels, other examples, counterfactual grouping and evaluation statistics at prediction. No answer masking, binary output head or target-specific coordinate. Require the independently checked capture and all expected pages. The scorer alone restores row order and compares the two candidate logits. It uses the complete vocabulary for greedy decoding and cross entropy.

## Fits

Use each training source to fit a single shared mean and whitening map over training pages and slots. Add 0.0001 times the mean covariance eigenvalue to the diagonal before taking the symmetric inverse square root. Work in FP64. With the resulting vectors x and y on the selected pages, take the mean across slots of one of the following features. Keep the full flattened outer product. Products between different vectors use the average of both orders.

| Head | Feature before averaging |
|---|---|
| Add | Mean of x and y |
| Squares | Mean of xxᵀ and yyᵀ |
| Aligned | Symmetric outer product of corresponding slots |
| Shifted | Same with the second page rotated forward by one slot |
| Cross | Symmetric product of the two unweighted page averages |
| Pooled add | Add on the two single-vector summaries |
| Pooled squares | Squares on the summaries |
| Pooled pair | Symmetric product of the summaries |

Center each feature using its training mean and divide the entire feature vector by the root mean squared Euclidean norm over training examples. Include 96 independent intercepts. Fit 96-way softmax regression from zero with 192 simultaneous SGD updates at learning rate 4 on mean cross entropy, one quartet per update in source order. Use every example once. No penalty, tuning, validation selection or early exit. The heads have different costs and feature counts. The two squares controls match their paired outer products in dimension. All calculations apply to a single frozen student and seed.

## Evidence

The primary contrast is four-record NLL with pooled pair minus NLL with aligned. Positive favors the unpooled read. Report all seven comparisons to aligned, strict and greedy answers, complete layouts and agreement with one-name and two-name changes. Also report the two-record panels and final fitted loss. Resample whole layouts 10,000 times with NumPy PCG64 seed 42, paired across heads. Report ordinary pointwise percentile bands and the number of layouts improved. The bands omit training uncertainty. A strong claim about access needs improvement against the matched squares and shifted controls as well as the original pooled source. A strict tie is a failure. Prefer no conclusion to a ranking based on tiny floating-point tie breaks.

Run singleton and permuted-batch prediction checks. Require identical fitted preprocessing for every evaluation view of the same head. Repeat capture reduction from fresh processes. These diagnostics do not alter the production model, spend GPU time or grant promotion.
