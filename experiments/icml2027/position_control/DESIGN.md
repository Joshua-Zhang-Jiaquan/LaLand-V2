# Does the reader track content when an address moves?

The [frozen table](../../../results/icml2027/screens/SIGNATURE.md) admitted 5,215 linked proposals on the final **training** packet. All used 16 feature patterns. Earlier synthetic layout controls found that different record formats can change the task. This follow-up asks a narrower question about the information available to the ID reader after retrieval. It is exploratory and motivated by the observed results.

## Fixed inputs and population

Repeat only the linked portion of the same 16,384-question training replay, part-06401. Recheck the [three-role commitments](../signature_gate/DESIGN.md), the frozen selector and FP32 reader, both fit digests, the original aggregate and the unmodified linked totals. Keep the retrieved protected pair, chronological order, recency page, support selector, address kernels, abstention, lookup rule and threshold fixed. No refitting, neural checkpoint, additional search, development panel, benchmark, confirmation, test or accelerator. Do not use this result for nomination.

## Change content placement after retrieval

For each valid historical page, mark as shared any ID present in either the query page or the other original historical page. Starting at the right edge take the maximal run of unshared IDs. Rotate that run **right** by 0, 1, 2 or 3 places, wrapping within the run. Apply both rotations simultaneously from the originals. Leave missing pages and all positions unchanged. A run of length zero or one stays fixed. No target, question type, document, decision or model output enters the transformation. Recompute the selector, address weights, top proposals and both rules for every view using their original precision. Compare the three cross-page equality matrices, all 16 features, support decisions and unpooled address weights directly. Require exact agreement. Top IDs, within-page repetitions, tie outcomes and four-slot completeness may change. A gate using completeness can therefore change even if its numerical inputs for complete proposals stay the same.

A separate negative control replaces every valid ID in all three original pages by 248069 minus that ID. Keep sentinels fixed. Require identical weights and decisions and exactly relabeled top IDs, including abstentions. Any failed invariant stops the comparison. Repeat the full run in a second process and require byte equality of the public aggregate.

## Scoring and upper bound

Consume the original scored target only after all views have predictions and decisions. Ignore the original reply padding. For the primary paired population require all of the following.

* The first target ID occurs exactly once across the original two **raw** historical pages. It lies on a page the reader kept.
* The complete target lies contiguously in that page's movable suffix, including the unique first ID.
* The complete target is still contiguous in view 1 on the same page, starting one position later, without wrapping.

Use the analogous nested population for views 0 through 3. In that population all four targets must fit at the four original-plus-shift offsets. No filtering on whether the original answer was accepted or correct. Verify membership by an independent scalar calculation. Publish all counts even if a population is empty.

The **primary contrast** is the change from view 0 to view 1 in accepted correct lookup proposals per eligible question. Report paired wins, losses, ties, ID changes and accepted wrong answers. Report ungated complete proposals, affine decisions and the four-view result separately. Tabulate all questions, tasks and first queries, and keep the number of represented packed rows visible. Treat paired counts as descriptive. Multiple questions in one row and multiple views of a single question are dependent. Report the total with zero, one and more than one correct view on the eligible populations, with and without the lookup filter.

For a deterministic reader with unchanged, nonnegative address weights and unique highest pooled mass required for success, at most one eligible view can recover the original target. A unique first ID moves to a different address. For it to win, its single weight must strictly exceed every other retained weight because all other IDs have at least their own individual mass. That cannot happen at two distinct addresses. An abstention rule can only reduce the count. Check this implication row by row. The bound concerns this class of readers on the constructed views. A reader using content or an explicit marker could behave differently.

Keep the original target as an operational definition of content recovery. Rotating unshared IDs can change the meaning of a real record. Counts outside the paired population describe proposal sensitivity only. They cannot establish a change in task accuracy. The experiment cannot determine language loss, generation quality, end-to-end retrieval, generalization or long-context performance.
