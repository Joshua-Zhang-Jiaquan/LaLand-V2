# Does the same cache calibration help five readers?

Freeze this development check before scoring. The ordinary F2 analysis
excluded these 16 sources. Previous [shared results](../backoff_shared/TABLES.md)
on the same texts are already known. These are familiar development
examples. There is no independent confirmation, model selection, fitting,
checkpoint change or sealed evaluation.

## Fixed streams

Reproduce [backoff_shared/result.json](../backoff_shared/result.json)
byte for byte at SHA-256
`9428bba6bc7bb89b90e02a8a343a67aa88912eca668acde22216d8b1747fcbe3`.
Use the existing authenticated 4K native likelihoods for F1, F2, H1, H2
at step 11,778 (10B positions, seed 42) and Qwen3.5-4B. Keep all 16
texts and all 256 causal targets after each 3,840-token prefix. Keep
native pointers. No new inference. Use the original adaptive predictions
from this exact replay.

Apply [calibrated_cache](../calibrated_cache/DESIGN.md) unchanged to
each native stream separately. The concatenated hex SHA-256s of its
`__init__`, `measure`, `reference` and `schema` Python files hash to
`8ed8a1c04e20f7dc78d44474953fc7e76c8ee11ef9d018f5a039ea8b301efd1f`.
Keep identical causal postings for all readers. Reset at each suffix,
forecast before observing each target, then update the active gate.
Compare with the same successor distribution R and constant copy
fractions 1/2 on exact and 1/32 on short lookups. Use independent
high-precision products for both rules and check cumulative calibrated
excess from reset against the best fraction per gate and best pair,
bounded by log(4) and log(16) nats respectively. Tolerance is 2e-10 nats.

## Five paired gains

For each reader subtract calibrated loss from original adaptive loss.
Sum bits over all targets divided by total UTF-8 target bytes within
each domain and average these four rates equally. Resample four whole
texts per domain with replacement, using the parent's 10,000 common
PCG64(42) draws and recomputing byte denominators. Use linear quantiles.
Give paired percentile limits and a common simultaneous 95% radius,
the 95th percentile of the maximum absolute centered error across the
five gains. A strictly positive simultaneous lower bound supports lower
loss. A strictly negative upper bound supports higher loss. Otherwise
report uncertainty. Transfer across all five requires five lower bounds
above zero.

Split each gain by whether an eligible successor votes for the observed
ID, using the longest ties on an exact hit, or any active short list on
a miss. Divide both contributions by **all** target bytes in each domain.
This split uses the observed answer after prediction. Gains without a
vote measure reduced penalties. Report native and constant minus calibrated
and calibrated F2 minus calibrated Qwen descriptively. A positive gap
favors Qwen. Only the primary family receives simultaneous bands.
The comparison changes several parts of the original policy together.
No conclusion about a learned mechanism, remote context or speed follows.
