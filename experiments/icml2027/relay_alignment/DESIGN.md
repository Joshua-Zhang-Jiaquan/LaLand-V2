# Can a second read make use of a retrieved intermediate value?

Our F2 step-2,048 conditional lookup recovered both required pages on 120 of 128 related questions. It decoded zero complete replies. Answer loss fell 3.313 nats per token while the reduction with the learned pointer disabled was only 0.011. The direct alignment path may still be copying the intermediate value. Finding both pages is insufficient.

## Readout intervention

Use the [adaptive unigram policy](../routing_review/DESIGN.md). This is a frozen post-training diagnostic on the previously used development set. The lookup sees only a completed prefix. Keep the linear state, writer, exact page membership, index, decoder, checkpoint and generation algorithm. For a query Q and ordered pair (A,B), try a second alignment cue as follows.

1. Require two complete historical pages and a real visible page. Find the unique longest suffix of Q of length at least four occurring in A with at least four positions left on A. Reject a tie. Reject if the final four tokens of Q appear anywhere in B.
2. Starting immediately after that match in A, find the longest contiguous run also present on B, requiring a following position on B. Reject ties and matches shorter than four. Reject if the run contains a pair of adjacent tokens from Q. Exact identity checks precede every decision. No set of known keys, task indicator, required page, answer location or supervised slot selects this path.
3. Align on the identified run, right-aligned with negative padding. Change only the recent-token buffer that supplies relative agreement features for the same trained pointer. Each additional generated token enters the buffer in the ordinary way. All paths use the same prefix before the block. Earlier generated predictions do not become a different prompt for the next question.

## Registered comparisons

Run F2 at update 2,048 first. Keep F1 at the same update as the matched comparison. Every ineligible case keeps its original answer. On every eligible case cross two address orders with two alignment inputs, restoring the existing result unmodified in the first cell.

| Address order | Actual cue | Intermediate cue |
|---|---|---|
| Original | Reference | Primary intervention |
| Reversed | Order control | Interaction control |

Reversing the pair requires an actual rerun through memory preparation. Use the same eligibility, anchor identity and derived intermediate cue in both orders. Address order may change pointer bias and the neural computation. An alignment-only change must preserve the copy-disabled logits for the same partial answer. Include a fifth condition that reverses the derived sequence at the original address order, preserving its length and token multiset. This control is only meaningful when reversal changes the sequence.

Primary measurement is paired change in greedy exact replies out of all 128 two-hop questions, comparing intermediate with actual cue in original order. Also report first-token success and token-averaged causal NLL, with all 512 linked questions included across task strata. Keep the learned copy probability. Do not assign a completion from the source directly. Reuse eligible answers only after recomputing the original score and verifying identity. Require exact native agreement or explicitly report discrepancies. Reuse ineligible answers only from a complete, externally pinned source after confirming the original conditional and adaptive decisions on every prefix. Check order swaps, disabled copy logits, answer-free decisions, and output equivalence under teacher forcing and autoregressive decoding. Keep language-specific whole-document bootstrap draws intact, 10,000 resamples with seed 42. Compare controls on exactly the same sample. Ineligible queries contribute a zero paired difference.

Also count the rule's activation on the three training packets and the same 236 ordinary 16K development suffixes. Report collateral changes across all tasks. If the rule changes ordinary predictions, measure their full causal loss effect on the 60,416 targets. The decision must remain fixed even on failures. The task generator uses structured layouts, so gains could reflect the layout alone. No benchmark, confirmation, independent generalization, language modeling or timing claim follows from these measurements. No training changes are made.
