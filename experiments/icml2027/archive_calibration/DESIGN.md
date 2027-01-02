# Does the calibrated lookup gain from the distant opening?

Register before measuring these policies here. Reuse all 40 packed
development histories from [the earlier diagnostic](../backoff_state/TABLES.md),
F2 step 11,778 seed 42, 256 targets each. This is exploratory. No fit,
model call, held-out evaluation, standalone long run or selection.
Require byte-identical replay of the original backoff aggregate
`95233e82803a5dc6ed2d749cf9ebc70291dc45ae9ecacbc2ab54b2204db2b98b`
and its authenticated upstream inputs. Use the original 4K neural losses
with trained pointer in every view.

## Intervention

Use [the frozen calibrated policy](../calibrated_cache/DESIGN.md)
(`__init__.py` SHA-256
`01a4e5bdc61f1839a7a2b0bd4415735c5c7ecbfbae88e705ea043ba728adeaf6`).
Start each view fresh. Select the longest ties on a four-ID hit, or
interpolate the nonempty one-, two- and three-ID lists on a miss. Retain
multiplicity and at most four newest successors per key. Start separate
uniform weights on copy fractions 0, 1/32, 1/2 and 15/16 for each of the
two gates. Update only the active gate after observing each ID. Keep
state through block boundaries. Check postings by direct visible-prefix
scans and likelihoods by independent sequence products. Require prefix
excess at most log(4) for each gate and log(16) jointly relative to the
best constant pair and thus native, allowing 2e-10 nats rounding error.

* Intact uses all 524,288 positions including the suffix.
* Recent starts at zero-based position 258,048 and retains 266,240
  positions including the suffix.
* Exchange replaces only the first 258,048 IDs with the reciprocal
  partner's opening. Preserve matches crossing the join.

Recompute both lookup gates and all short-key forecasts under each view.
The old short-key-only interventions are unsuitable controls. Require
the recent four-ID rows from both longer views to agree with a direct
scan after clipping extensions and removing keys that cross the crop.
Verify short-list restrictions whenever both lookups are active. Even
at the first target, a successor depending on the opening must be at
least 524,032 − (258,048 + 15) = 265,969 positions earlier, strictly
over 262,144. The bound covers the longest possible crossing. Changes
can also alter future calibration weights or open a local fallback.
The comparison does not isolate copying a distant successor.

## Paired comparisons

Subtract calibrated intact NLL from each of the following, in nats per
target. Positive favors calibrated intact.

1. Original intact adaptive NLL.
2. Calibrated recent NLL.
3. Calibrated exchange NLL.

Average the 256 targets and both recipients per pair. Weight 20 pairs
equally. Draw 10,000 common paired resamples with replacement, ten pairs
within English then ten within Chinese, PCG64(42) in original order.
As in calibrated_cache, divide each absolute centered deviation by
its fixed bootstrap SD (ddof 1). Use the linear 95th percentile of the
draw-wise maximum across these three for approximate simultaneous
two-sided bands. Set scale zero for SD at most 1e-15 or pair values
constant within each language, omit such terms from the maximum and
give them point bands with no directional decision. An empty maximum
is zero. Report pointwise percentile intervals and unscaled maximum
absolute centered bands only as descriptive sensitivity.

Require strict exclusion of zero with nonzero scale to assign a sign.
Interpret (1) independently from the history comparison. Additional
useful history requires *both* (2) and (3) to have positive lower
limits. Include language means, pair signs with 1e-12 tolerance and a
descriptive mean excluding up to the three largest positive pair gains
above tolerance per comparison. Partition each gain by whether the
intact calibrated sparse histogram contains the accepted ID, using
all targets in the denominator. Also decompose native minus calibrated
within each view by its own support. Any gain there on unsupported IDs
beyond rounding fails the audit. Report logical lookup work separately
from verification costs. Reused packed examples and one training run
cannot identify neural long-context competence, natural document
generalization or decoding speed.
