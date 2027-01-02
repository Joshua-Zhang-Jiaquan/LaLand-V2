# Does a distant successor carry useful information at the instant of retrieval?

Freeze this exploratory development test before computing any of its four
contrasts. The [earlier opening experiment](../archive_calibration/TABLES.md)
changed both access and adaptation. Its two history contrasts were unresolved.
This diagnostic changes the values returned by the existing index after
lookup. It measures the effect on a single next-token forecast under the
actual accepted history. It includes no training, policy fitting, neural calls,
new histories, standalone context evaluation, selection or held-out data.

## Admission

Start from the public repository at `9094107`. Require the unchanged
[calibrated replay](../archive_calibration/DESIGN.md), aggregate SHA-256
`cb3ee225a275df0bdd34c63510c8503d510776598cdd823d7b0637acc35364ff`,
and its complete authenticated ancestry. Reproduce its aggregate byte for
byte through the original capture and verification. Observe only checked
inputs and outputs of this immutable replay. Keep prompts, checkpoint and
case evidence private. A mismatch, missing case or failed check voids the
measurement.

Use F2 at 11,778, seed 42 and 10 billion positions, its fixed 4,096-position
neural loss with both reads and trained pointer, and all 40 ordered packed
524,288-position histories. There are ten reciprocal pairs per language,
English then Chinese, with both recipients and 256 causal targets per
recipient. Keep all 10,240 targets, including no lookup, no remote value,
unchanged prediction, abstention and failure. Report nats per target.

## One-step interventions

Number each history from zero. At target `524032 + j` take only the previous
visible prefix. Reuse the authentic four-ID postings and the one-, two- and
three-ID fallback lists under their original gate. For each posting with
successor position `p < 258048` substitute the accepted word at
`(p + 129024) % 258048`. The opening is closed before any scored forecast.
Every substituted source and destination is at least 265,985 positions
earlier than the first target. Leave positions at or beyond the cut intact,
including any crossing matches. Never change the lookup input, gate,
position, length, posting multiplicity, ordering, winner ties or neural loss.
The rotation preserves the opening's word counts. Retrieved counts may change.

Start the intact calibrated state at suffix offset zero and carry it across
all block boundaries. At each position form all forecasts from this **same
intact pre-observation state**. Read the observed word and native loss only
for scoring and advance the state **once**, with the intact observation.
No rotated forecast updates any subsequent weight. Take the recent-only
loss directly from the verified parent, with its own clipped lookup, gates
and calibration over the final 266,240 positions.

The single family consists of the following control NLLs minus intact NLL,
positive favoring intact.

1. **Exact** rotates remote four-ID postings only. Keep the longest ties and
   empirical votes. This is the primary value-binding question.
2. **Short** rotates only remote postings in fallback lists. Recompute each
   list histogram and the original interpolation. Changed numbers of distinct
   words can alter interpolation weights even with fixed positions. Report
   how many positions change distinct counts and how many can change a
   noninitial list's interpolation weight, with their loss contributions.
3. **Both** applies both substitutions to the current forecast. As the two
   gates are mutually exclusive, this gain must equal Exact plus Short for
   every target. Verify the interaction residual before aggregation and in
   both language means. No independent policy trajectory is implied.
4. **Recent** uses the original calibrated recent comparison. Its separate
   access and adaptation effects preclude interpreting it as a value swap.

## Audits and readouts

Check that the parent lists and conditional losses replay, including raw
opening IDs, counts and target support. Rebuild rotated sparse masses and
target likelihoods independently. Preserve the gate and neural coefficient
exactly. Require unchanged losses on unaffected sites and identical intact
losses and support to the captured parent. Bound absolute numerical audit
errors by 2e-10. Check that each value contrast has zero gain where neither
forecast supports the target and the correct sign on support gains and
losses. Include generated tests for visible-prefix order, ties, duplicates,
cutoff endpoints, short interpolation, no activations and state isolation.

Report mean loss and language means, gate activity, remote posting and
selected counts, changed values and sparse distributions, and target-support
transitions. Decompose the four gains by intact target support using all
targets as denominator. For each value intervention additionally show
**descriptive** conditional means on sites with any eligible remote vote
(longest winners for exact, all active votes for short) and on sites where
the sparse distribution changes. Use a missing mean for an empty subset.
Include no-effect counts. No conditioning or choice by correctness enters
prediction or the primary analysis.

Follow [the parent resampling](../archive_calibration/stats.py) jointly for
all four contrasts. Average each 512-target pair equally. Draw 10,000
bootstrap replicates with NumPy PCG64 seed 42, first ten pairs within English
then ten within Chinese, with replacement and shared indices. Use the linear
95th percentile of the draw-wise maximum absolute centered deviation divided
by each contrast's fixed bootstrap SD (ddof 1). Give simultaneous two-sided
bands. Constant within-language pair effects or SD at most 1e-15 have zero
scale, point bands and no directional decision. An empty maximum is zero.
Require a strictly positive lower bound and positive scale to call a gain,
or a strictly negative upper bound and positive scale for loss. Report
pointwise percentile intervals, pair signs (tolerance 1e-12), medians and
the remaining mean after removing up to three largest positive pairs above
tolerance. These sensitivities cannot change a decision.

A rotation penalty could reflect disruption by irrelevant words. Require
positive simultaneous evidence on **both** Both and Recent before describing
a joint advantage over rotation and recent retrieval on this panel. Retain
the separate exact and short results and the earlier failed decisions.
A joint win would still concern an external continuation index on repeatedly
observed packed histories. It would establish neither learned neural memory,
compact semantic-key quality, ordinary long-document reasoning, independent
generalization nor serving speed. Publish only verified aggregates and digests.
