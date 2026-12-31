# Does the existing development panel benefit from text beyond 262,144 positions?

Registered on December 31 before reaching the 262K or 524K stage. This is a paired analysis of the **same constructed development histories** used in the approved training curriculum. Its endpoints do not control admission. The discontinued standalone 524K experiment stays stopped. No held-out case, unseen benchmark item or additional GPU allocation is required.

## Eligibility and pairing

Use only the final cycle-four F2 checkpoint at update 11,778 after training reaches 10B positions. Require a separately verified checkpoint digest and final successful development decision, including the primary gates through 11,778 and both additional 131K probes. Replay the step 11,650 and 11,778 case identities against the verified development bundle. Use all 40 original backgrounds in their registered order, 20 English followed by 20 Chinese. Pair adjacent rows within each language and exchange prefixes in both directions. One row is a packed stream and may cross source boundaries. Never use the sealed split.

The 262,144 and 524,288 views use the **same weights**, absolute implementation and final 256 targets at step 11,778. Step 11,650 binds the identity of the shorter crop. Its previous losses are excluded from the primary contrasts. Use a single CPU thread and the historical BF16 reader. All comparisons are within that implementation. Report any discrepancy between its native scores and the development logs separately.

## Intervention

Positions are zero-based and intervals exclude their right endpoint.

| Segment | Positions in the full history | Source |
|---|---|---|
| Remote prefix | [0, 258048) | Original or reciprocal partner |
| Buffer | [258048, 262144) | Recipient |
| Remaining observed context | [262144, 524032) | Recipient |
| Scored targets | [524032, 524288) | Recipient |

Every replaced position is at least 265,985 positions before the first target, with at least 265,984 intervening tokens. Keep the 4,096-token buffer, the 256-token local mixer and the same 4,096-token writer chunk boundaries. The short view starts at 262,144 with an empty memory. Never transplant a short state into a full writer.

Repeat the [18-channel intervention](../source_131/DESIGN.md) on each pair. Hold both sparse page IDs and their order fixed across full histories by translating the short lookup by 16,384 pages. Force those addresses **before** the surviving-contribution correction and the sparse reads. Separately remove the pointer, suppress the second query, and disable both linear paths with fixed ordered pages and no pointer. The last control must agree exactly on the decoder inputs and every target loss for both full histories to attribute any effect to linear memory. Record failures. Verify page ordering and chronology and check direct prefill and target mutation on the first pair of each language. Store per-case measurements privately and publish only aggregates, digests and the verifier.

## Interpretation

Compute the short loss minus the intact full loss and the exchanged full loss minus the intact full loss in nats per target. A useful remote-context result requires both lower 95% bounds strictly above zero. Resample whole reciprocal pairs 10,000 times at seed 42 within language, with 10 pairs from each language per draw. Use the same draws for all effects. Give per-language estimates, first slots, later slots, the controlled linear effect and one-query controls. Intervals are conditional on this fixed panel and single trained seed.

The [training exposure census](../continuity/README.md) found only two ordinary source members with more than 262,144 prior tokens, with 264 nonoverlapping 256-token spans between them. These spans are highly correlated. A constructed-stream effect concerns dependence on older context. It cannot establish long-document comprehension, an unseen-task win or the contribution of the second read during training.
