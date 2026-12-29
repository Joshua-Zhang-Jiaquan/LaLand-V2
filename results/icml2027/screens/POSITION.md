# A one-token move defeats the frozen copy reader

[Protocol fixed before replay](../../../experiments/icml2027/position_control/DESIGN.md) · [Aggregate counts](../../../experiments/icml2027/position_control/evidence.json) · [Independent arithmetic](../../../experiments/icml2027/position_control/review.py) · [Reproduction](../../../experiments/icml2027/position_control/README.md)

**On the 3,433 eligible training questions, the frozen ID reader recovered all 3,433 original answers and none after a one-position move.** The [lookup filter](SIGNATURE.md) continued to accept the same 2,389 questions. Every accepted original was correct and every accepted displaced proposal was wrong. The change in accepted correct answers was **−69.59 percentage points per eligible question**. All predictions and decisions preceded eligibility checks.

## The paired comparison

Keep the two historical pages returned by the protected lookup, the visible query and the original target. On each historical page, rotate the trailing run of IDs that occur in neither the query nor the other page. Keep all other IDs fixed. For the paired comparison the first target ID must be unique across the two original pages. The complete target must be present on retained support and move contiguously without wrapping.

All 3,433 questions eligible for the one-position comparison also qualified for the three-position displacement. They covered 796 of 1,024 packed rows. They are the same population counted once, with four correlated views.

| Shift | Complete proposals | Exact before filter | Accepted | Accepted exact | Accepted wrong |
|---:|---:|---:|---:|---:|---:|
| 0 | 3,433 | 3,433 | 2,389 | 2,389 | 0 |
| +1 | 3,433 | 0 | 2,389 | 0 | 2,389 |
| +2 | 3,433 | 0 | 2,389 | 0 | 2,389 |
| +3 | 3,433 | 0 | 2,389 | 0 | 2,389 |

For shift +1 versus 0 there were no gains, 2,389 losses, no successes in both and 1,044 successes in neither under the lookup rule. The affine filter never accepted. All 3,433 scored top proposals changed. Neither completeness nor lookup acceptance changed. With four views per question the unfiltered reader succeeded once on every question. After filtering, 2,389 had one success and 1,044 had none. No question succeeded twice under either rule.

| Eligible group | Questions | Packed rows | Original accepted exact | +1 accepted exact |
|---|---:|---:|---:|---:|
| Span | 1,653 | 399 | 1,061 | 0 |
| Related | 1,118 | 247 | 839 | 0 |
| Update | 662 | 150 | 489 | 0 |
| Arithmetic | 0 | 0 | 0 | 0 |
| First query only, overlapping | 210 | 210 | 145 | 0 |

The first-query subset shows the same direction without repeated queries from one row. No arithmetic question met the displacement condition, so that task provides no evidence either way.

## Why this happens

All 16,384 training questions and 64,302 scored positions reproduced the [original release](signature-gate.json). The three equality grids, all 16 gate features, the retained support, unpooled FP32 address weights and fallback mass remained exactly fixed under all shifts. The negative control that renamed all IDs bijectively changed neither the decisions nor the relabeled top proposals. Within-page duplicate pooling can change which ID wins even if the weights are fixed. In these data no change in four-slot completeness occurred.

The unique first target ID has the mass of a single address. To win strictly, its weight must exceed every other individual address weight, since pooling other occurrences only adds nonnegative mass. There is at most one such address. The target occupies a different address in each eligible view. At most one of the views can therefore succeed, before or after filtering. This gives ceilings of 50% across two views and 25% across four. These denominators include every eligible question and view, even when the rule abstains.

For all 16,384 cases a one-position displacement changed the supplied pages for 13,725 and the scored proposals for 5,738. The lookup filter still accepted 5,215 and the number matching the original target went from 5,210 to 1,838. Outside the paired population the original target may no longer be present intact. These broader counts describe sensitivity only.

## Decision

Keep this lookup rule out of the nomination decision. A confidence threshold on the unchanged features cannot tell whether an accepted answer has moved. [The next check](../../../experiments/icml2027/placement_bound/DESIGN.md) measures how many placements can be distinguished even with all within-page equality information. Do this before fitting another rule.

The local intervention can change the meaning of a record. Its score measures recovery of the original ID sequence after a constructed edit. It does not estimate the language model's answer quality, the frequency of these changes in natural documents, long-context performance, or the benefit of a state loop. This reused a training packet. Two independent full runs returned the same SHA-256 `8bf7bc1f57c2862c09eb8f7116482448aa9bbdec65cca4a1dccb8406f7a9c973` and all 25 checks passed.

## Additional information needed

The [follow-up on distinguishability](../../../experiments/icml2027/placement_bound/README.md) found that 3,060 of the 3,433 four-view questions had just one equality pattern on retained support. Even all within-page equality relations give an upper limit of 33.10% over those 13,732 eligible views for readers equivariant to ID renaming at fixed auxiliary input. A token-aware prefix statistic or learned representation falls outside that restriction.
