# Can the same 16 measurements separate reliable copies?

The [previous affine fit](../../../results/icml2027/screens/CALIBRATION.md) placed at least 56 ordinary calibration documents above every correct linked reply on the two observed packets. Exact overlap vectors rarely collided across the groups. That combination motivates a single follow-up. Test whether a table of training counts for identical overlap vectors retains more correct proposals than a new affine fit on the same rows.

This is an exploratory **training-only** experiment outside the 38 screens. It follows earlier observations, including partial development counts for the fixed S17 routes. Those measurements cannot guide tuning of this table. The earlier decision and existing controls remain fixed. No development, confirmation, test, external benchmark or GPU data enters this experiment. A count of correct proposals measures addresses. It cannot establish generation, causal language quality or deployment safety.

## Roles fixed before fitting

Use these three 16K training releases from the [original inventory](../../../results/hl-block200/inventory.json). Only the public inventory, release hashes and shape metadata were reviewed for this design. Each packet contains 1,024 linked rows with 16 queries and 3,072 ordinary rows. Distinct release names do not establish statistical independence or new task formats.

| Role | Packet | SHA-256 of release manifest |
|---|---|---|
| FIT | part-01025 | `ac5e3fbb7e709496c1dbf3f73aab309bdde47629eecdfe8f08b8e86c8ee3e76f` |
| CAL | part-03329 | `ac56592e3543c8f05b879645bc6a90d166d69e7cbc0c792ef909e2f5ef0d11de` |
| OUT | part-06401 | `cf86c6924cf5e015305c40b24d4f88a14bff2befd85a892c5bb89d1ef459521e` |

Use the previous [protected prefix pair](../chain_transfer/README.md), fixed FP32 address reader, support selector and four-slot eligibility. Only the 16 unmasked integer overlap and ordering features enter the score. The current target, task, answer length, slot number, absolute position, language, document and vocabulary identity are unavailable to the decision. A block's history includes earlier clean blocks. No extra search, template, feature, alternate cutoff, refitting or winner-dependent expansion is allowed.

## Two paired scores

For FIT use all 16,384 linked questions and 24,576 ordinary blocks, eight aligned suffix blocks per document at 16K. Omit an item unless all four raw IDs are proposed. A complete linked proposal is positive exactly when every scored target ID is correct. Shorter replies ignore padding for correctness. Label all ordinary proposals negative, including correct repeats. This tests the same operational target as the earlier fit. Count observations without deduplicating within rows. Track distinct contributing training rows separately.

1. Refit the [original standardized logistic model](../copy_calibration/gate.py) with ridge 0.001 and 25 Newton steps. Compare rounded integer millionth logits.
2. Build one exact lookup keyed by the same 16 integers. With `p` positives and `n` total eligible FIT examples for a key, score it as `(p+1)/(n+2)`. An absent key scores one half. Compare rational numbers exactly, including ties. This is a smoothed frequency in this training mixture. It carries no calibrated probability guarantee.

For each rule compute the maximum **eligible** score per ordinary CAL row across the eight final blocks at 4K and the eight at 16K. Empty documents rank last. Freeze the higher of its third-highest document maximum and its neutral score (zero logit or one half). Activate only for a complete proposal strictly above that fixed threshold. This limits each rule to at most two CAL documents and forces abstention for unseen keys. Later positions never influence an individual OUT decision. Each calibration maximum is for setting the common threshold only.

Run two fresh FIT + CAL processes and require identical private artifacts and independent digests before reading OUT observations. Check inputs, features, label counts, table counts, ties and strict comparisons by a second calculation. Report failures and do not revise this protocol in response to OUT.

## Report the costs alongside retention

The primary contrast is **lookup minus affine in accepted correct linked proposals per 16,384 OUT questions**. Include both absolute counts, paired gains and losses, wrong accepted proposals and total eligible correct opportunities. Report task strata, the first query of each document and complete FIT-seen versus unseen keys. Group accepted linked proposals by number of distinct FIT rows supporting their key (one, two to seven, at least eight). Require the expected tokenizer, no development flag, and disjoint row hashes and source-member document, content and prefix identifiers across roles. Report sizes and overlap counts from those private sets. A collision stops the experiment before interpretation. Keep all observations on a passing inventory. Do not treat the 16 questions in a document as independent replications.

Report ordinary activated documents out of 3,072 in the union of both lengths, activated blocks and FIT-seen versus unseen eligibility at each length. Report paired intersections and differences. With mixture strength 0.5 and four affected positions per 32-token block, a conservative added-loss ceiling relative to the same protected neural route is `4 ln(2) × activated_blocks / (3072 × 256)` nats per suffix token at each length. No neural evaluation enters this ceiling. The two-document criterion is a calibration target. Any violation on OUT is a failure to meet the same empirical target there, even if retention improves.

Report table cardinality and packed payload separately from host object overhead and actual timing. A positive result may reflect recognition of repeated synthetic formats. A negative result speaks only to this count table and the stated calibration, leaving other nonlinear functions unresolved. No gate is promoted by this study.
