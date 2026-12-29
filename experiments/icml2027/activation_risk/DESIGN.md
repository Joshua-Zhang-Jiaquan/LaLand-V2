# How much can a quiet gate establish?

We registered this sensitivity analysis after seeing the [linked generation results](../signature_dev/README.md), while the paired S17 text replay was incomplete. We have not used the text activation counts to design it. The [existing decision](../signature_dev/DESIGN.md) still uses the upper identification endpoint for the mean over observed documents. Here we ask whether a small sample can rule out rare costs on other documents. This calculation is separate from both that decision and the paired bootstrap.

## Fixed inputs and scope

Use only the published document counts from the [earlier affine gate](../copy_calibration/DESIGN.md) and the [paired affine and lookup rules](../signature_dev/DESIGN.md). Freeze the rules, checkpoint, protected route and 50% mixture. The two prefixes share the same suffix. Count any activation on a document at 4K **or** 16K as one event. Given only marginal counts, use the conservative upper count `k = min(256, k4 + k16)`. Never treat the two lengths, eight blocks, four slots, or multiple rules on one document as independent trials.

The sensitivity model assumes independent documents, 64 per domain, sampled from stable populations with the same equal-domain weighting. Document event probabilities may differ. Neither independence nor representativeness is established. Shared source material, new formats, domain shifts or changes to the gate can invalidate this interpretation. These development results cannot certify deployment risk. We will obtain no extra samples, fit no thresholds and make no promotion decisions here.

## From activation to possible loss

Compare to the identical protected neural reader using a clean prefix. For neural probability `p`, total retrieved probability mass `M` and matched mass `A ≥ 0`, the mixed probability is `(1 − M/2)p + A/2`. The [mass check](../shared_dev/audit.py) permits `M ≤ 1 + 10⁻¹²`. On a triggered block only the first four of 32 slots can change. Each 256-token suffix therefore pays at most

```text
C = (8 × 4 / 256) × −log(1 − 0.5 × (1 + 10⁻¹²)) ≈ 0.08664340 nats/token
```

in extra loss on a document with any activation, and zero otherwise. This is an algebraic bound for the ideal probability mixture. Floating-point discrepancies must be audited separately. It excludes the cost of changing the search route and any feedback from previous generated answers.

## Single rule and joint family

Let `q` be mean event probability. For `x = k/n < q` an upper bound on the lower-tail probability of **at most** `k` events is `exp(−n D(x ‖ q))`, with binary relative entropy in nats. Indeed, for negative `t` the independent Bernoulli moment generating function is a product of `1 − pᵢ + pᵢ exp(t)`. Its geometric mean is at most the arithmetic mean `1 − q + q exp(t)`. Apply Markov's inequality to the product and optimize over negative `t`. Invert this bound for an upper limit on `q`. A conservative larger observed count can only increase that limit.

Report the one-sided 95% limit for a prespecified single rule and a simultaneous 95% limit for all three rules by using `0.05/3` per rule. Dependence among the rules is allowed. Multiply each probability limit by `C` to bound mean added loss at **each** length under the sensitivity model. The simultaneous calculation covers just these three fixed rules. It gives no protection for searching other gate families.

Even with zero affected documents, the upper event limit is `1 − α^(1/n)`. At 256 documents the corresponding penalty ceilings are 0.001008 nats/token for one rule and 0.001375 for the family. Both exceed the 0.001 reference. Under the same hypothetical zero count, at least 260 and 356 documents respectively would be needed in equal groups of four for this particular bound to reach that reference. These are algebraic sample sizes, neither a power calculation nor a request to open another split. A high upper limit does not imply any observed loss increase.

## Verification

Use the standard library, reproduce the zero-event formula independently, check one less balanced sample group, invert nonzero counts against a separate likelihood calculation and enumerate small heterogeneous Bernoulli panels. Publish only case-free results tied to verified input digests. Leave the original paired estimators and the 38-arm screen unchanged.
