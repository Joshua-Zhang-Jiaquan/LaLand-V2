# Does the linear state use a specific history beyond 16K?

**31 December 2026, locked before any reader scores on the 110 selected members.** The [original comparison](../source_65/DESIGN.md) exchanges all but the last 4,096 tokens. A positive effect there could come entirely from tokens between 4K and 16K. This supplemental test isolates more distant history on the same unmodified continuations. It adds no targets to the sample. It uses training rows only. No selection or release decision depends on this result.

## Experimental conditions

Use the exact private identities, commitments, ordered pairs and the 55 same-domain reciprocal clusters of the original study. Test the cycle-four seed-42 F2 reader at update 8,954, then the same reader at 10,882 only if the original 65K endpoint and 131K development checks pass. Require the entire matched F2 and F1 primary archive at that step to be complete and authenticated before scoring this supplement. Refuse any reader that has consumed one of these training packets. Require identical 16K and 65K native losses for every target, with and without pointer, across the two implementations.

For every partner retain the final **16,384** tokens and exchange only the first 49,152. This intervention preserves the 16K suffix and absolute target positions across original and donated conditions. Use the same eight 32-token teacher-forced prediction blocks. Apply the [existing intervention](../donor_65/score.py) with a 16K short length and the corresponding 49,152-token distant prefix.

1. Measure native 16K and native 65K. Repeat full 65K with the exchanged history.
2. Use the 16K-selected pair of ordered sparse page indices, offset by exactly 3,072 pages in each 65K prefix. Recompute the original and donated full reads with these addresses fixed. Check actual selected addresses and input IDs. Score with the direct copy branch disabled and enabled.
3. Repeat the forced-address pointer-off comparisons with the global linear inputs to planning and state refinement also zeroed. Keep all remaining paths, absolute lengths and positions unchanged.

## Interpretation

For the primary contrast let S be donated minus original loss with fixed 16K-derived addresses and pointer off. Let Z be the same contrast with linear inputs also disabled. Estimate **S minus Z**. Positive values indicate that a matching distant prefix helps more with the global path open. Require the maximum absolute paired Z difference on all targets at most 0.00002 nats and verify that neither condition uses a distant sparse page. A larger discrepancy blocks a mechanistic interpretation. The flat reader has no hierarchical encoder in the writer. Conditional on the forced pages, only the linear-memory paths should transmit remote content. An effect could reflect statistics or implicit copying.

Report the primary effect, S, Z, full native identity effect, corresponding pointer-off effects, and the 16K minus 65K gain at both native and forced addresses. Also show first and later slots, every domain and the descriptive stratum without any earlier complete verbatim continuation, as defined [before the selected tokens were read](../source_65/SUPPORT.md). Retain every example. Use 10,000 draws of reciprocal pairs within each domain at seed 42, weighted by realized parent counts. Compare endpoint changes on the same pair identities if both endpoints are available. These estimates are exploratory. Useful native long context requires improvements over the 16K crop and matched swap. A positive isolated effect alone does not establish that claim.
