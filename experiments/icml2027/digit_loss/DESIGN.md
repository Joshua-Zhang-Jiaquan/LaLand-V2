# Where do distant arithmetic answers go wrong?

This exploratory follow-up starts **after** inspecting the [F1 development result](../sums_262/DESIGN.md) and before the F2 aggregate was available. In F1, the first digit was correct 114 times but all three digits were correct only eight times among the same 160 prompts. We will use only the saved generations and leading digit log probabilities of the same registered arithmetic comparison at step 11,650. No new inference, model selection, or change to a checkpoint is involved.

For each reader and each of the six recorded modes, classify a wrong answer by its first erroneous token. Split misses into a different digit and a token outside the ten digit IDs. Position two is examined only if position one was correct, and position three only after two correct predictions. This partitions the original 160 unprompted greedy answers. Compare the frequency of a correct first digit with the count of first digits followed by correct completions. The denominator for the latter can change between modes.

The original four alternatives use answer information. To separate error types, take the leading-digit likelihood assigned by the model and use the nesting of answer sets. D contains all ten digit tokens, C contains the four possible leading digits for this family, and y is the correct one. For every evaluated prefix,

    −log P(y) = −log P(D) − log P(C | D) − log P(y | C).

Report each term in nats. Use stable summation of the ten stored log probabilities. Both ranking diagnostics divide credit among tied maxima. Four-way ranking uses the family labels. Ten-way ranking uses only the fixed digit alphabet. Neither changes generation.

Count one background with all four counterfactual prompts as a unit. Keep the [same inputs](../distant_sums/README.md), balance 20 English and 20 Chinese families, and reuse 10,000 paired stratified resamples from PCG64 with seed 42. Summarize the losses and first-digit and full-answer accuracies for F2 relative to F1 and for each live reader relative to disabling copying, feedback, linear memory, sparse retrieval, or all memory. Positive effects favor the live two-query reader in the model comparison and the intact reader within each checkpoint. Intervals are exploratory pointwise development summaries. They do not account for repeated inspection, model seeds or multiple comparisons. The loss terms are descriptive and depend on the chosen nesting.
