# Does the equal-read gap persist under calibration?

Frozen January 1, 2027 after seeing the full F2 calibration result. The
F1 terms capture has begun. No paired comparison of these one-read terms
has run. This follow-up is descriptive only. It adds no threshold, test,
promotion rule, fitted model or new neural inference.

## Fixed inputs and controls

Require canonical public results with caller-supplied SHA-256 pins from
[single_backoff](../single_backoff/DESIGN.md) when complete and from
[calibrated_cache](../calibrated_cache/DESIGN.md) at
`f2f49014a4770d95ebe93e77769615b147dc41bf91c1f8d18573968eb5add947`.
Verify both parent protocols, code and receipts before replay. Reproduce
the entire adaptive comparison byte for byte from [single_terms](../single_terms/README.md)
using the same authenticated document order and training checkpoints.
Retain the same 240 familiar development documents after excluding the
16 shared sources, four per domain. Use all 61,440 targets. No sealed data.

Keep the original seed 42 and step 11,778 after 10B positions. O uses F1
with one query, B uses F2 weights with one query, and L uses F2 with two
queries. All three neural forecasts include the native pointer and see the
last 3,840 prefix IDs plus already accepted targets. Only the sparse index
uses the full intact 16K view. Use exactly the same causal postings and
short-key fallback lists for all three readers and both policies.

Reset the original calibrated two-gate state once per document and reader,
forecast before observing each target, then update with that reader's own
likelihood. Use the existing independent high-precision products and
prefix-regret audits. Match direct votes with the adaptive classification.
Recompute the intact L trajectory with the original calibration observer
including its constant and carry controls and require exact agreement with
a fresh streaming pass on every calibrated term. Require exact agreement
with the pinned L intact levels, work, audit maxima, contributions and
carry diagnostics. The old aggregate lacks a per-token commitment. The
term comparison checks the two current computations only.

## Descriptive differences

Report the three intact levels in nats per target for adaptive and
calibrated prediction, overall and per domain. The three effects are

1. Calibrated O minus calibrated B. Positive values favor F2 at equal reads.
2. Calibrated B minus calibrated L. Positive values are the cost of
   removing the second query at F2 weights.
3. Effect 1 minus adaptive O minus B, with the adaptive gap taken as one
   quantity. Positive values mean calibration widens the equal-read gap.

Also show pointwise relative intervals for effects 1 and 2 as in the
adaptive parent, using 100 times the ratio of means to O and L respectively.
Leave a ratio undefined where its denominator is nonpositive.

Split each absolute effect by whether the observed ID received a direct
vote. Sum the signed differences in each part and divide by **all** scored
targets, or all targets in a domain for its domain value. Both contributions
must sum to the corresponding effect. Answer-dependent accounting cannot
select a policy. Unsupported terms may still change as the share of neural
probability changes.

## One joint uncertainty calculation

Average the two members of every reciprocal pair. Use the exact
[ordinary weights](../ordinary_backoff/stats.py) of the adaptive comparison.
Resample 30 whole pairs with replacement in each of four domains, 10,000
common PCG64 seed 42 draws. Couple all readers, policies and contributions.
Compute differences of gaps within draws. Never subtract interval limits.

Use one family of nine absolute quantities comprising the three effects
and their six contributions. Follow the calibration parent's fixed-scale
procedure. For each column take the bootstrap standard deviation with
ddof 1. Give constant-within-domain columns or scales at most 10⁻¹⁵ zero
width and exclude them from the maximum. The approximate simultaneous
95% half-width is the scale times the linear 95th percentile of the
largest absolute centered deviation divided by its column scale. Use
zero critical value if all columns are constant. Report pointwise
2.5th and 97.5th percentiles, pair signs with 10⁻¹² tie tolerance and
domain means. No directional decisions follow from these intervals.

A comparison at one seed on reused development text cannot identify the
causal effect of training depth, long-range reasoning or serving speed.
Only aggregate results and commitments may leave private custody.
