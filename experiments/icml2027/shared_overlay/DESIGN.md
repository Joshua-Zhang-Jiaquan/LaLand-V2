# Can a fixed lexical memory narrow the gap to Qwen on the same text?

Registered 31 December 2026 before recomputing token losses for this overlay. The motivation comes from earlier [16K transfer](../suffix_transfer/README.md) and [65K history](../suffix_history/README.md) results. The [baseline comparison](../shared_interruption/README.md) and the data have already been inspected. This is an exploratory development comparison.

## Models and data

Evaluate Qwen3.5-4B with its pinned weights, full padded projection and causal CPU scorer, and the existing F2 reader at update 9,728 with its trained pointer enabled. Its weights and receipts are retained in the interrupted-run archive. Use the exact 16-document [shared text](../shared_text/README.md) panel, four documents per domain. All readers get identical token IDs and score the same final 256 tokens of a 4,096-token sequence. The scored regions contain 15,312 UTF-8 bytes. Do not change prompt format, regenerate completions or select documents on scores.

Collect FP32 unreduced cross-entropies during the unchanged scorers. Verify label order, finiteness and completeness. Check Qwen's FP64 document mean and F2's original FP32 document mean against prior document receipts. Retain F2's copy-disabled scores as a diagnostic. Use FP64 for mixture calculations, including baseline means from individual terms. Report rounding relative to the published means. Reject a missing or mismatched receipt. Keep text, IDs and individual scores private.

## Intervention and decision

Apply the [registered suffix rule](../suffix_cache/DESIGN.md) without changing its index, weights or update. Use only earlier text in the current document. Pool successors of maximal matches from the last four eligible prior occurrences. Keep the fixed copy rule Q, the static midpoint between P and Q, and the online posterior between P and Q. Reset the index for each document and start each scored suffix with equal prior odds. Never let a target affect its own prediction. Cross-check every lookup against the independent prefix scan, every score against the direct formula, and the posterior cumulative loss against its two-expert identity and log(2) bound.

The primary estimate is the difference in gain from adding the online posterior to F2 and to Qwen. This equals the original F2 minus Qwen gap less the gap when both use the posterior. A positive value favors F2's relative improvement. Report the two absolute gaps, every base and enhanced score, both gains, the corresponding fixed and static comparisons and the change from fixed to online weighting. Also report match coverage. A smaller gap leaves the absolute ranking open until the adjusted gap is examined.

Sum nats within each domain, divide by that domain's target bytes and log(2), then weight the four domain rates equally. Estimate descriptive 95% percentile intervals with the same 10,000 paired, within-domain whole-document draws at seed 42 for every endpoint. Report sign counts and leave-one-document-out sensitivity. Use a positive lower limit only as evidence of narrowing on this small panel. No selection or advancement follows, regardless of the result. This does not establish generalization, long-range reasoning, cost parity, free-generation quality or a neural-loop advantage. No sealed data are involved.
