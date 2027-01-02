# Can a short neural reader use more text through sparse lookups?

**Prospective development comparison on January 1, 2027.** The [16 shared
texts](../backoff_shared/TABLES.md) show improved loss for all four LaLand
readers after adding shorter keys. The [packed comparison](../backoff_state/TABLES.md)
found no clear advantage from the distant opening. We now ask whether the
effect holds on other ordinary sources and whether earlier text is useful
for this predictor. Record this protocol before capturing new token losses.

## Population

Use the final seed-42 F2 checkpoint after 10B positions, step 11,778. Require
the same 256 development identities and suffixes as the [fixed-weight
intervention](../endpoint_correction/DESIGN.md). Verify native 4K scores
against its private rows and verify the earlier 16 shared rows independently.
The shared texts end 256 positions later. Exclude their 16 source IDs anyway.
Use the other 60 documents per domain, 240 in total. This removes the sources
that informed the 4K transfer observation. These remain familiar development
documents. Do not treat them as independent confirmation.

Within English, Chinese, math and QA separately, sort the retained sources by
their original zero-based number and pair neighbors. For exchange, swap the
opening between the two members of each pair. Keep each local input, target
and neural likelihood fixed.

## Prediction

Score exactly 256 targets in causal order. Native 4K sees the preceding 3,840
IDs and past accepted targets. Native 16K sees an additional 12,288 IDs.
Both use their original trained pointers. Reuse the native 16K per-document
mean. Do not mix neural models. All sparse policies start with the same
native 4K per-token losses. The four-ID online rule, [position tracker](../copy_path/DESIGN.md)
and [adaptive backoff](../backoff_shared/DESIGN.md) keep all their settings.
Each history starts fresh. No target or later ID may enter any lookup.

* **Keyed 4K** runs online and position tracking in 4K.
* **Adaptive 4K** adds keys of lengths one through three on each four-ID miss.
* **Adaptive 16K** uses the full 16K for all three sparse operations. The
  neural input is still 4K. Limit every key to its four newest predecessors.
* **Exchanged 16K** uses exactly that rule with the partner's opening.
  Keep matches across the join. This intervention includes any effects of
  boundary changes and unrelated content.

The fixed prior, native 4K and online 4K are descriptive controls.
Independently audit each posting list against direct prefix scans, each
update against the existing likelihood oracles, and the adaptive excess
loss bound from reset. Count first-slot and subsequent gains separately.

## Decision

Use mean NLL in nats per target with equal domain weights. Report the
following four paired differences together. Positive values favor the
second named policy.

1. Keyed 4K minus adaptive 4K tests shorter keys on new sources.
2. Adaptive 4K minus adaptive 16K tests additional index history.
3. Exchanged 16K minus adaptive 16K tests the content of the opening.
4. Native 16K minus adaptive 16K tests the sparse policy against the full
   neural input on exactly the same targets.

Use paired PCG64 seed 42, 10,000 draws of 30 reciprocal pairs with replacement
in each domain. Reuse indices across policies, resampling within domain.
Report percentile intervals and a simultaneous 95% band using the 95th
percentile of the largest absolute centered error across all four contrasts.
Require a strictly positive simultaneous lower bound for question 1, both 2
and 3 for evidence of additional useful history, and 4 for lower loss than
the full reader. Overall success requires all four. Include every retained
document. Report domain estimates, pair signs, and the remaining gain after
removing the three largest positive pair effects. These are diagnostics.
Do not count dropped pairs in the primary tests.

This checks a sparse readout in teacher forcing up to 16K, with no fitting
or changes to the weights. It cannot establish learned long-range reasoning,
performance past 262K, serving speed or a reason to open a sealed panel.
Keep token IDs, individual predictions, losses and document ordering private.
