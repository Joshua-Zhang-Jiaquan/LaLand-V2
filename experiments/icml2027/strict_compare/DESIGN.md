# When should a distant match displace local evidence?

Registered December 31, 2026, after the [two-length baseline](../dual_history/README.md) at 10,882. The 11,394 endpoint is still pending. The prior dynamic mixture helped on average, yet 45 of 72 recipients lost probability relative to the shorter index. This exploratory follow-up asks whether the cost of a weak distant match can be reduced using only information available at prediction time. Keep every earlier test, decision rule and deployment unchanged.

## One new decision

Use the same index and prefix cursor as the [original study](../dual_history/DESIGN.md). One lookup supplies the last four matches of a four-ID key and their exact extension lengths through 16. Crop those matches at position 65,280 to reconstruct the shorter cache. A key straddling that boundary vanishes. A longer extension crossing it shrinks to the visible length. Rerank the survivors. Let f and b be the longest full and cropped match lengths, taking zero if none survive.

The new child uses the full list only when **f > max(4, b)**. Otherwise it takes the cropped list with its clipped lengths. An equally long match or a bare key cannot displace the buffered evidence. A longer exact extension into the distant region may qualify even if the successor itself is recent. This is a test of access to the older region. Report old successor support separately. No condition uses the current target, its neural probability or a trained threshold.

The child keeps the original within-cache update of the likelihood ratio between a fixed equal neural and sparse blend and the neural base. Combine this child and the buffered posterior using equal prior odds and their past likelihoods. Reset at the start of each recipient, accumulate for 256 targets, update only after emitting the distribution. A fixed equal blend of the two children controls for the running length weights. Apply the same rules to exchanged histories. An independently reconstructed full scan must match every original posting, crop, choice and mixture trajectory. Check the one-bit prefix bound against each child. The comparison against the original two-length mixture has no such bound.

## Fixed analysis

Use only the two registered F2 [training archives](../source_131/DESIGN.md), in order, with their checkpoint, gate, source, cache and two-length report commitments. The first archive, at 10,882, is a descriptive baseline. The primary comparison uses 11,394 and the 65,536-token neural context. Repeat at the 131,072-token neural context and report paired changes on the same token identities. Use the full 36 reciprocal pairs, three English and 33 math, both directions, no exclusions. For each paired interval use the original stratified 10,000 draws and seed 42 with realized language weights. Keep the prefix interventions, neural losses, recipient order and 256 scored tokens per record fixed. Report every outcome including negative results.

For each recipient compute its mean loss difference from the buffered reference. Count regressions above 10⁻¹² and report the maximum and the mean positive part over **all** 72 recipients. The harm reduction equals this last quantity for the original dynamic mixture minus the same quantity for the new rule. Resample paired differences in recipient-level harm, with clipping applied after averaging each recipient's tokens.

A joint favorable result requires strictly positive lower 95% bounds for all four primary contrasts at 11,394.

- Original dynamic loss minus new dynamic loss.
- Buffered posterior loss minus new dynamic loss.
- Original harm minus new harm.
- Exchanged dynamic loss minus intact dynamic loss under the new rule.

For a separate attribution to the running length weights also require a positive lower bound relative to the fixed blend and the new child alone. Report the loss comparison with the neural base, recipient regression counts, number of admitted and changed predictions, and zero-eligibility cases. Interpret the intervals as pointwise estimates in one training stream and one seed. These exploratory tests cannot select a checkpoint, authorize training, demonstrate out-of-sample language gains or establish the contribution of a second neural read. No extra GPU call, standalone 524K test or sealed data is involved.
