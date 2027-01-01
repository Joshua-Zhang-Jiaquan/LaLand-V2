# More within-record exposure at the same number of positions

**Prospective training data design, January 1.** The [length census](../history_ceiling/README.md) already counted 59 unused ends of ordinary training records with room for at least one target after 262,144 prior tokens. The inventory is dominated by math. The following test asks a narrower question before building any batch. How many **matched** placements can we make while keeping domain quotas, update boundaries, and every per-position token multiset equal across two proposed training conditions?

## Inputs and limits

Use only the 110 registered training releases after the initial 128-step screen and the original length and offset metadata for contributing ordinary groups. Verify all inputs against the earlier census. Use no token files. Skip development, confirmation, test, the initial screen, all targets in linked rows, and any other index groups. Check for duplicate selected parent identities across the training release metadata. No data release, active job, sampling policy or experiment decision changes here.

An eligible tail is the end of a parent after its entire original ordinary member. It contains none of the original member positions. Record identity is a metadata constraint. It does not certify semantic continuity, text novelty or effective dependence. The original document filters cannot replace checks of new crops and joins. Any later materialization requires fresh exclusion checks, token hashes, source separation, checkpoint provenance and independent authorization under the training policy.

## Pairing rule fixed before the join

- Keep at most one tail per parent. Set its available length to the smaller of the unused suffix length and 524,288, rounded down to a multiple of 4,096. Require at least 274,432 positions, comprising 4,096 exchanged positions, a 266,240-position guard, and 4,096 measured positions.
- Within each exact source tag, sort by decreasing available length, then by the integer group and offset. Pair adjacent entries without reuse. Use the **same length** for both members, chosen as the smaller available length. Keep the last positions of each tail. A leftover member has no partner.
- For length L split the L minus 266,240 available positions into whole 4,096-position tiles. Exchange the first half of these tiles, rounding the exchange down. Measure the remainder at the end, after the guard. Every measured target is at least 266,241 positions after the final exchanged token. Count potential measurements separately from total targets with long histories.
- Reserve plain host rows of the same domain inside each 16-row optimizer update at width 524,288. Protect any existing member longer than 262,145 positions and every host containing a parent with any strict-history tail. Pair hosts by increasing step and row within each domain. Allocate candidate pairs by decreasing common length, source tag and identity, in that order. Require at least one free host pair for each accepted pair. No host may appear twice.
- Replace the last L positions of each host with its own tail in condition A. In condition B reciprocally exchange the specified portions of the two tails. The ordinary row schedule, row lengths, domain totals and linked supervision stay fixed. No token installation or token read is part of the calculation. All assignments are ephemeral. Publish only aggregate counts and one commitment to the entire schedule.

## Primary outputs

Report paired records and affected updates, measured targets, and the number of positions with **strictly more** than 262,144 contiguous prior positions from the same parent within the row. A contiguous piece of length n contributes max(0, n minus 262,145). Count both conditions and compare with the 68,056 native opportunities across 805,306,368 ordinary positions. Each displaced host suffix consists entirely of originally unqualified targets by construction. State how many training positions would change and what share belongs to each domain. These numbers measure opportunities, never independent samples or model quality.

The proposed comparison changes which earlier text the measured positions can see. Training on complete rows would also change local predictions at the joins, transitional losses, and the learning trajectory. A causal claim about remote information needs a **fixed checkpoint** and paired predictions on unchanged suffixes, with direct copy, retrieval, and prefix controls. This design alone cannot establish such a claim.
