# Transfer the fixed pair-order and cue rules to 65K

**31 December 2026, before computing new page orders or generating answers.** The [earlier priority experiment](../revision_order/README.md) favored presenting the latest matching page first on a 16K revision task. The [fixed cue rule](../cued_65/README.md) improved packed 65K language losses while sometimes rejecting useful information. The observed native revision counts at 65K are 24/40 for F2 and 35/40 for H2. This reused development panel provides a mechanism check. Both checkpoints and the comparison are exploratory.

## Fixed conditions

Use step 8,954, seed 42, F2 as primary and H2 as a secondary higher-revision-accuracy reader. Pin both model digests, underlying packet hashes and the existing 65,536-token training-side evaluation. Use all 40 registered backgrounds, the native generation seed and all four unchanged conditions in the existing probe generator. The last 32 positions form a single prediction block. Decode the first four tokens greedily and score whole-answer exact matches. On the updated prompt score stale matches against the old value as well.

Give the writer each unmodified input once. Compare the following **address-only** options inside that same model, including on distractor and removed conditions. Every option selects exactly two ordered pages. Reuse a generation only when ordered addresses agree exactly. Always rerun the native generation on CPU. Validate the native page selection against an independent prefix-only oracle, the cued fallback against the frozen rule, and every priority decision by explicitly enumerating matches in the selected pages.

- Native lookup.
- Fixed lexical cue rule with a 4K fallback.
- Newer-first rule on native pages. Only reorder if both pages contain the terminal four-token cue exactly once with space for a successor.
- Same newer-first rule after the lexical cue selection.
- Older-first rule on native pages under the same eligibility condition.

The priority direction applies to every input without a task label. No answer, version counter, location band, modification indicator or future token is used for selection. For each model and each option report the number of inputs where ordered addresses differ from native and separate gains from reversals. Verify that the cued implementation returns the same chosen pair and first four generated tokens as the corresponding forced-address path for at least the first background in each language.

## Criteria and interpretation

Primary comparison is **newer-first after cue selection minus native update accuracy on F2**. Include 10,000 resamples of whole backgrounds within English and Chinese separately at seed 42. Report both domains, exact counts and paired percentile intervals including ties. Compare the two stage-specific rules, the two priority directions, and the difference between incremental effects on F2 and H2 on identical cases. Track stale, intact, removed and unrelated-key outcomes. Require CPU BF16 native exact and stale decisions to reproduce the published GPU records before interpreting an effect as a change from the training-side reference. Otherwise report discrepancies and keep any CPU-to-CPU contrast provisional.

A positive lower bound, no losses on intact or unrelated controls and no increase in removed exact matches would support this **specific development probe**. It would not support a generic preference for recent claims, useful 65K language modeling, unseen tasks or accelerator speed. Before considering a general policy, measure collateral effects on ordinary text and other retrieval tasks separately. This experiment cannot authorize a training change.
