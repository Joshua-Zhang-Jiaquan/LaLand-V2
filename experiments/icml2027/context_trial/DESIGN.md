# Does contextual memory improve a fixed flat reader?

The primary comparison is fixed before scoring the calibrated copy policy on this cut. Existing transfer results are known. These are development diagnostics on familiar documents. All arms use one training seed. No confirmation, benchmark or submission decision follows.

## Fixed population and unit

Freeze the flat two-read model at 10 billion training positions, step 11,778 and seed 42. Use the ordinary development population from the fourth cycle, shifted by 768 tokens relative to the common stage comparison. Start from the 59 eligible complete histories in each domain after the original ordering and duplicate exclusions. Take the first 16 in each domain, rotating domains within each index. Supply the preceding 16,128 IDs and score the final 256 accepted targets in order. The pooled target count is 16,384. The same native scores, including the trained pointer, feed every 16K reader. The unshifted 240-document comparison cannot be subtracted from these scores.

| Binding | SHA-256 |
|---|---|
| F2 weights | `1b8ba7e38e901de706ecb6e195def900448269bbdb3c4d4db685cbd8920559a5` |
| Ordinary development panel in domain order, little-endian uint32 | `abf298dfe16ef748b66dd60cc71ad63e889e5020eb203e6ea51182790dcb5abe` |
| Targets in evaluation order, little-endian uint32 | `b3f2dfcceaaa136553b8755f9e5b7d0d74e98ad469f3908dede69779f44db772` |
| Fitting and selection block, 240 training rows | `c40cdcb5c68ea16a5e937cff71474252b2d09bce843aa3fffea035f9034622ef` |
| External transfer protocol | `830d8121d8cc82225567092cb4f21f5a6adf0e4b903edc4496f9c27e595e0ee9` |
| Frozen external reader choice | `867de73a780af92a4992aafd8f895da4780b31352298f291eecb5a20b494c06b` |
| Prior aggregate on these documents | `447430f49da93e6ee2c89a51e8e0ffaf3ef6b0166e81335f913ad5c580748be3` |

## Question and comparisons

The main new comparison uses [the calibrated copy rule](../calibrated_cache/README.md) with the complete 16K lookup and all available native context. Reuse all four prespecified copy fractions. Reset the two sets of four weights at each suffix. Each lookup and forecast precedes the update with the observed ID.

The external contextual reader starts with repeated phrases and decoder-state evidence. It merges candidate continuations into 62 listed IDs, other seen IDs and unseen IDs. Its fitted residual adjustments and spelling features also affect predictions without a listed match. The frozen version compares surprise at the write and the read. Its closest alternative uses separate confidence features and independently fitted weights. The shortlist bounds the final correction. The current search retains all prefix states and scans earlier positions. A quality result for this reference cannot establish low serving cost.

Compare the selected contextual reader with seven fixed controls, namely native, sparse edit, full lexical, shared gate, neural cache, the separately fitted address and calibrated copy. Reproduce the six archived controls and contextual result before accepting the seventh. Compare paired **document** means, in nats per target, control minus contextual. Also report top-one accuracy change in percentage points, contextual minus control, including corrections and regressions. Greedy here means the next token under the true prefix. It does not measure free generation.

Use the original matched protocol for the six-reader reproduction. For this development extension include all seven contrasts in each family. Use 100,000 two-sided paired sign draws with seed 624179 and a plus-one correction. Apply Holm within the seven loss tests and separately within the seven accuracy tests. Use 20,000 within-domain document bootstrap replicates with seed 177313 for pointwise 95% intervals. Reuse each draw across readers. Report loss success only for reductions of at least 0.01 nats with positive lower limit and adjusted p below 0.05. The threshold measures the gain against each control separately. A small gain against the matched control leaves the address mechanism unresolved even when other controls lose.

## Follow-ups and interpretation

- Keep all 16K neural evidence and crop only the copy index to the most recent 3,840 prompt IDs. Compare it with the full lookup on the same targets. This changes the external history alone.
- Repeat with both neural and external histories cropped to 4K on the same last 256 positions. Report differences relative to the full 16K result and keep these descriptive sensitivity analyses separate from the primary family.
- Repeat both widths with F1 at the same update. Use the paired change of the gain over native F2 versus the gain over native F1 to assess interaction with the second read. Replaying a different checkpoint alone cannot isolate the benefit of a second inference query.
- Report memory for stored keys, examined prefix positions and separate time for materializing native scores and applying a reader. Off-line diagnostics may also compute controls. Exclude warm-up only when clearly specified. Never quote an offline reference as a serving speed.
- Require score normalization, exclusion of future positions and an explicit tie convention. Preserve native pointer behavior in controls. Disclose any probability quantization affecting candidate comparisons. Keep raw histories, token and document outcomes, weights and private paths outside the repository.

If an implementation cannot satisfy the archived protocol, state the discrepancy and withhold the affected comparison. A limited window, a memory-bounded approximation and the full reader are three different experiments. Any approximation needs its own fixed budget and evaluation.
