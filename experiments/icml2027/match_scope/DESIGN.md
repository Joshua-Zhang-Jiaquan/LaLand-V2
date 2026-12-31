# Does the trained F2 advantage require an exact suffix match?

31 December 2026. Registered before computing the following partitions. Motivation comes from earlier observations on the same materials, so this is exploratory development analysis. The causal comparison of two trained models cannot identify a training intervention. Keep the within-reader correction experiment separate.

## Primary question

Use the original native 16K, cue-enabled per-token loss at 8,834 on the fixed [236 development documents](../suffix_transfer/DESIGN.md), equally balanced across English, Chinese, math and QA. For each of the last 256 targets, ask whether the last four visible IDs have a prior occurrence followed by a known successor. Only the visible prefix may inform this question. Include overlapping occurrences. Query before inserting the current label. An independent visible-prefix scan must agree at every position.

The primary contrast is the full-panel contribution of the no-entry positions to the F1 minus F2 difference. Set the contribution to zero on entry positions. Keep all 256 targets in the denominator for every document. Pair documents and resample within domain with the original 10,000 draws at seed 42. Report each stratum's weight, contribution, conditional mean and interval for the contribution. Positive lower limits support a difference in this cohort. A nonpositive lower limit leaves that difference unresolved. No ranking or promotion follows.

The contrast on positions with an entry must restore the original overall difference when added to the primary. A second, outcome-dependent partition distinguishes unseen IDs, IDs previously visible without a correct index successor and IDs with a correct winning successor. These labels are for attribution only. No score, candidate selection, model update or decode may depend on them.

## Mechanism checks

On the 110 existing continuous [training histories](../suffix_history/DESIGN.md) at 8,954, apply a common 65K lexical eligibility partition to 16K and 65K inputs. Repeat at 10,882 only after receipt and promotion checks and the previous interventions have succeeded. Recompute the [frozen F2 subsets](../read_paths/DESIGN.md) at each neural length using the authenticated score archive. Compare the trained F1 minus F2 gap with the within-F2 effect of applying all second-query paths in place of none, both with and without the pointer. Check that intact path scores reproduce the native baseline to the existing tolerance.

Report each 65K contrast, its 16K counterpart and their paired change under the same eligibility labels. Preserve the original 55 reciprocal pairs and domain weights. Give per-pair estimates and 95% intervals only in aggregate, including first slots and later slots. Verify exact additivity of all partitions. Separate this training-stream diagnostic from development. No-entry means a particular four-ID rule has no entry. The neural system can still retrieve individual tokens, patterns and features. A result cannot establish reasoning, held-out generalization, scaling readiness, or a direct advantage from learning a loop.
