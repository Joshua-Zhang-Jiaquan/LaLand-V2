# Does a more accurate linear read use the older key and word bindings?

[Original results](../prefix_ridge/TABLES.md) · [Signal definitions](../prefix_ridge/DESIGN.md) · [Read code](trace.py) · [Paired analysis](report.py)

## Motivation and boundaries

An exact 64-dimensional solve improved loss by 0.011907 nats over O
and 0.009397 over D. Earlier comparisons changed the fitted scorer
as well as the solver. Removing the older 12,288 positions from T's
extra memory gave an uncertain result. These observations on 64
familiar F2 development histories motivated this follow-up. No claim
of independent confirmation is possible here.

Before measuring the new alternatives, freeze all prior inputs and
fits from [the original study](../prefix_ridge/registration.json).
Use step 11,778, both neural queries, seed 42, the original 16,384
positions per history and the same 256 scored tokens. Keep the same
S proposals, original O distribution, native scores and candidate
features. The intervention changes only the additional linear memory.
The model and the sparse search retain their full 16K histories. No
additional training, model selection, longer windows or new sources.

## Hold the scoring weights fixed

Replay O, calibration D, two-step T and the exact solve E. For each
new path, use E's original 56 scoring coefficients and feature map.

| Path | Linear memory | Direction |
|---|---|---|
| E | Original full prefix | Direct solution |
| C1, C2, C4, C8 | Same as E | After 1, 2, 4, 8 conjugate gradient iterations |
| P | Start at absolute position 12,288 | Direct solution on the shorter prefix |
| L | Reassign older keys by +4,096 positions | Reuse E's direction |
| R | Reassign older keys by −4,096 positions | Reuse E's direction |

C2 and T differ in their fitted head. The earlier P used T's head
and two iterations. Here P is an exact solve with E's head. Use the
original normalization, 0.25 ridge, zero-key convention and relative
residual threshold. All iterations start at zero on one trajectory.
The two initial steps preserve the earlier arithmetic. Before forming
directions 3–8, remove projections onto the prior normalized residuals
twice. These projections vanish in exact arithmetic. If convergence
occurs early keep the last iterate at later depths.

## Destroy specific associations without changing the matrix

Retain the three older blocks of 4,096 positions. Associate word
w[j] with key q[(j + s) mod 12288] for j < 12288, using s of +4096
for L or −4096 for R. Both are fixed permutations applied only once
**after** the 16,128 prompt tokens are committed. No predictions
are made inside the permuted region. Both keep the same token
counts, key multiset, slot map, last occurrence indices, elapsed
length, original Gram matrix, direction and recent suffix. Recompute
the key sums and last keys attached to each ID in the old span.
A more recent occurrence still replaces the last key. Subsequent
writes pair accepted words with their own unmodified keys.

Rotating by a multiple of 32 preserves position within a decoder block.
The old associations can change even if a word is frequent. The
rotation can accidentally preserve associations in repetitive text,
or create implausible associations. A worse rotated reader alone is
insufficient evidence that intact history helps. P also changes the
matrix and counts, so require agreement across all three interventions.

## Checks and analysis

Require the original O, D, T, E losses and greedy decisions to match.
Check C1, C2 and E signals against the existing solver. Independently
compute a projection onto successive residual directions at a rotating
suffix position in each text and rebuild bindings by explicitly
gathering earlier occurrences. Allow 10⁻¹⁰ absolute error for the
directions and signals. Use the same seven suffix changes as in
[the prefix check](../sketch_prefix/__init__.py) on the first text
and one rotating cutoff thereafter. Require exact discrete decisions
and at most 10⁻¹² error in probabilities and losses. Compare through
the changed position inclusive, excluding the altered label itself.
Replay every forecast and independently verify the summary. Missing
or failed records block interpretation.

Report all domain means and greedy transitions. Use one simultaneous
95% band across the following 14 loss gains with positive values
favoring the right-hand reader. Use the [same document bootstrap](../width_trial/DESIGN.md)
with 20,000 joint draws, PCG64 seed 177313 and 16 resampled histories
per domain. Report pointwise percentiles alongside the joint limits.
Constants cannot clear interval criteria. Rows 1–3 have already
been seen. The joint limits can change with the family.

| Rows | Ordered comparisons |
|---|---|
| 1–3 | O to E, D to E, T to E |
| 4–7 | C1 to E, C2 to E, C4 to E, C8 to E |
| 8 | C2 to C4 |
| 9–11 | P to E, L to E, R to E |
| 12–14 | Same three comparisons on distant repeats, divided by all targets |

Classify [distant repeats](../history_profile/DESIGN.md) using the last
occurrence in the original full prefix, strictly more than 4,096
positions before the target. Include zero contributions elsewhere.
The **older binding** criterion requires losses lower by at least
0.010 nats with strictly positive joint lower limits on rows 9–11,
and strictly positive joint lower limits on all three distant-repeat
contributions. This addresses memory associations in the registered
reader, subject to the limitations of these perturbations.

Separately, support **four steps** only when the joint upper limit
of row 6 is below 0.002 nats and row 8 gains at least 0.002 nats with
a positive joint lower limit. No alternative depth can replace this
decision. Neither decision establishes speed, transfer to 524K,
retrieval at arbitrary offsets or a reason to scale training.
