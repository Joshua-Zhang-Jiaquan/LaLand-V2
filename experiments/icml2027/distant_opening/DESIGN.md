# Does a separate distant index improve ordinary token prediction?

**Registered before inspecting the selected endings or their scores.**
This is an in-memory, fixed-weight training-source diagnostic. It measures
an explicit sparse read. It cannot establish neural memory, generalization
to unrelated sources, or superiority over another model.

## Why separate the opening?

On [ordinary development text](../ordinary_backoff/TABLES.md), adaptive
shorter keys improved the local prediction. The simultaneous interval for
giving the same index more text still crossed zero. On [packed documents](../backoff_state/TABLES.md)
most matches had no reason to point into the oldest text. A single index
can displace distant votes with local repetitions. Keep a separate set of
remote candidates and ask whether a causal trust update can exploit it
over an already strong recent index. Only this one proposal will be tested
on the [registered sources](../tail_scope/DESIGN.md).

## Eligibility and context

Use the [frozen metadata result](../tail_scope/status.json). Verify
authenticity and bounds, source and training membership including all
same-content checks, and both implementations of the prior schedule. Use
the training exclusion filter through an isolated validation process.
Require the same source and exclusion receipts twice. Proceed only if all
20 reciprocal pairs qualify. Preserve the original order of one Chinese
pair and 19 math pairs. No search, replacement, cherry-picking, screen
access, held-out data, or modification of training or evaluation releases.

Use the original F2 reader at seed 42 and step 11,778. Use the
[registered historical CPU implementation](../ordinary_terms/README.md)
and the native pointer, with the 3,840 IDs immediately preceding the
256 targets. Score the same 256 accepted IDs in order in all arms.
Use the last L positions of the full parent, where L is the paired crop.
The opening comprises the first E positions. The common prefix is the
next 266,240 positions. Stop immediately after the next 256 positions.
The model has already trained on an earlier segment of each parent.
The tested segments lie past that boundary and can still repeat content.

## Predictions

Reset all trackers per recipient. Score each ID before appending it. For
the recent predictor B use the same three-stage adaptive rule as in the
[packed comparison](../backoff_state/DESIGN.md). Give the neural reader
and initial posterior only the 3,840-ID suffix. Give the two outer stages
the entire common prefix and subsequent accepted IDs. The standard full
and exchanged predictors instead give the two outer stages the complete
opening followed by that same recent history, with unchanged query guards.
A four-ID lookup can cross this join. In the exchange, replace the opening
with the partner's first E positions from its matched crop.

A new predictor retains B unchanged and builds **one additional fixed index**
over the opening. At each position take the longest matching key of length
one through four among the last accepted IDs. Require the key and its
observed successor to be entirely within the opening. Up to the four
newest such successors vote, keeping multiplicity. Let R be this empirical
distribution. At key length four set w = 1/2, at lengths one through three
set w = 1/32, otherwise set w = 0. Define Q = (1 − w) B + w R, using Q = B
at w = 0. No value from a distant vote is added to the index again until
that value actually arrives in the accepted prefix.

Assign prior probability 1/2 each to B and Q. At each prediction mix their
distributions with the current posterior. Multiply their weights by the
respective likelihoods of the accepted ID and renormalize once per step.
Run separate trackers on the actual and exchanged opening. A fixed control
retains the initial prior throughout on the actual opening. In exact
arithmetic each adaptive mixture assigns at least half the cumulative
probability of B to every observed prefix. Reject violations beyond
2 × 10⁻¹⁰ nats. This bound starts at reset and does not apply to a chosen
interior interval, the fixed control, or exact token accuracy.

## Decision

Use equal-weight pairs. Average nats per token over 256 targets and both
directions of each reciprocal exchange. Require positive simultaneous
lower bounds on all three differences below.

1. **Recent minus remote** tests whether the opening contributes over B.
2. **Swapped minus remote** tests whether the particular opening matters.
3. **Full minus remote** tests whether separation improves on pooled lookup.

Draw 10,000 unstratified bootstrap samples of 20 whole pairs with
replacement using PCG64, seed 42. Use one shared draw matrix. Subtract
and add the 95th percentile of the maximum absolute centered error over
the three contrasts. Use linear interpolation. Include every pair and
treat differences up to 10⁻¹² in magnitude as ties for sign summaries.

Report descriptive recent minus pooled, pooled-exchange minus pooled and
fixed minus remote. Also show domain means, signs, gains on voted and
unsupported IDs, intact key lengths and a separate sensitivity dropping
up to the three most favorable pairs per contrast. Preserve the original
denominator when decomposing gains. Do not promote a favorable subgroup
after an overall failure. Uncertainty here is conditional on these sources
and a single trained reader. The 40 records may be correlated beyond the
pairing. No conclusions about other domains, free generation, memory
savings or serving speed follow from this test.
