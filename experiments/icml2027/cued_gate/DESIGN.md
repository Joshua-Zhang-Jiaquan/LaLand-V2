# Retain a distant page when a longer prompt contains its key

## Reason for a separate candidate

The [four-token experiment](../contiguous_gate/DESIGN.md) found one clear failure on the three existing [training packets](../contiguous_gate/evidence/training.json). Its unconditional fallback removed all 8,753 successful math lookups among 9,808 questions. The same rule retained every previously complete linked span, update and related lookup. The math prompt appends an operator after a key. A literal suffix match cannot reliably recover that key. This finding rules out using that rule as the default. Preserve its measurements as an experiment.

## Policy frozen before scoring the new rule

Start from the same native pair, local boundary and fallbacks. Retain both native addresses when either of these prefix conditions is satisfied on a **selected remote** page.

1. The final four visible IDs match a contiguous run with at least one following position on the same page.
2. Any eight consecutive IDs in the last visible page also occur consecutively on that remote page with at least one following position. There are nine possible query starts and eight allowed source starts.

If the pair has a remote member but neither condition holds, use the same local ranking as the first experiment. Otherwise bypass. The second rule looks for a stronger match to offset the extra opportunities introduced by uncertain alignment. It has no token-specific exception, no task or language flag, no extra index, trained weight or archive fetch. It does add work. Count comparisons, memory and time. The full writer and compulsory recent page remain available on every block. The choice is fixed before prediction. No reference data, expected response length or answer is available to this policy.

## Comparisons

* Repeat the three training packets, all 512 linked development questions and 160 direct retrieval controls. Include the original trained lexical and four-token readers on exactly the same queries. Show support for all operands, single records, revisions and two-hop links. Report removed and unrelated controls separately. Count paired gains and losses for each task. Do not confuse selected evidence with a correct prediction.
* On the same 236 development documents per checkpoint, reconstruct step 2,048 results with F2 and F1, using all 60,416 target tokens. Recompute the deployed losses with the actual new reader. At updates 6,144 and 8,834 use direct full-history scores, the native reader with the same full writer and a cropped 4K control. Report the paired change versus the four-token policy as well as versus native and short. All blocks with unchanged address and state must agree, including the copy-disabled control. Keep documents as the sampling unit. Use 10,000 paired draws within the four domains with seed 42. Report first and later positions, including all bypasses. Primary measure is mean native minus modified loss on all targets for F2 at 8,834. Treat F1 as an architecture control.
* A single lost task or additional systematic deterioration is evidence against promotion. A recovery of arithmetic support alone does not solve arithmetic. A tied natural result cannot establish an improvement. Do not tune another threshold on the development panel. Keep any two-hop override, learned state and pointer alternatives separate.
* Results are exploratory, use the same training seed and repeat development data. Any promising rule still needs independent confirmation, measured end-to-end cost and matched long-context training. No separate 524K test, benchmark access, scheduler change or training default is enabled here.
