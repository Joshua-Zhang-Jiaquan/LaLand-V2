# Can earlier offers help choose among repeated successors?

Freeze this comparison before implementation. Use the unchanged
[calibrated reader](../calibrated_cache/README.md) and the same native
forecast, prefix, sparse postings and accepted IDs in all three arms.
The question concerns allocation of its sparse mass. No fitting, parameter
search, extra index probes or changes to the neural reader are planned.

## What is visible

Reset on the first target of each 256-ID suffix. At step t the prefix
contains exactly t accepted suffix IDs. The original reader supplies
a native multiplier b and sparse additions a(i) merged by token ID.
An offer is a positive addition. There are at most four on the exact path.
Otherwise three short lists of four can supply at most twelve distinct
IDs. The two paths are mutually exclusive.

Before accepting an ID, read just the native losses for the offered IDs,
including the trained pointer. Their original probabilities are
`q(i) = b exp(−native_nll(i)) + a(i)`. These probabilities enter only
the **next** step's state. A subsequent target loss must agree for a
previously scored ID within `2^-23 × max(1, |native_nll|)` to accommodate
FP32 storage of candidates. Never replace a forecast with the observed
loss. Check available native probabilities sum to at most 1 + 2^-20.

## Three fixed forecasts

Maintain an observed count C and expected count E per retained ID.
A missing entry supplies two zeros. For the original reader use a(i)
unchanged. For the other two use the following ratios.

| Arm | Ratio |
|---|---|
| Counts only | (C + 0.5) / 0.5 |
| Expected counts | (C + 0.5) / (E + 0.5) |

Multiply each a(i) by the square root of the ratio clipped to [1/4, 4].
Renormalize those products to the original total addition. Keep b
unchanged. Thus unoffered IDs retain exactly the same probabilities,
and any offered ID's loss can move by at most log(4) nats. With zero
or one offer there can be no redistribution.

## Commit after observing the next ID

Use one common state across all arms and both lookup paths. Advance
the original posterior with the original forecast and the accepted ID.
Decay all counts once per accepted ID, including empty steps, by the
fixed factor `2^(-1/32)`. For each offered ID increment C by one if
accepted, zero otherwise, and E by q(i). Each ID contributes once even
if several postings proposed it. Never insert or refresh an unoffered
ID. Decay can be deferred using the last offer step.

Retain the 256 most recently offered distinct IDs. Ties evict smaller
IDs first. Process simultaneous offers against the same pre-step state
before eviction. Do not carry counts between documents or prompt views.
Both variants pay for the same opportunities.

## Checks and reporting

Use generated inputs for normalization, exact original trajectory,
strict prefix ordering, decay, support and eviction checks. For a later
paired replay report all three mean losses, differences on identical
targets and the fraction of steps with multiple offers. Compare expected
counts to both controls. An improvement over the original alone cannot
identify a benefit from accounting for unfulfilled offers. Any empirical
conclusion also needs separately measured runtime and storage.
