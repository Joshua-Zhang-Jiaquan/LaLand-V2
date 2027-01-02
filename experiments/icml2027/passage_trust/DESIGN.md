# Can a reader stop before unhelpful retrieval costs too much?

[Earlier 16K and 524K results](../passage_read/README.md) · [Fixed design of the passage index](../passage_read/DESIGN.md)

## Why this change

Four earlier passages improved loss by 0.010875 nats over the existing
adaptive forecast on the ordinary development histories. The mean gain
came from words with no positive sparse increment. On the packed
panel, every pair lost. We cannot know in advance whether the next word
will have an increment. Instead keep all increments, and add the
passage histogram only to the neural part. Stop retrieving after poor
performance on the accepted prefix. The small difference between the
previous score weights and equal weights motivates using equal weights.

These results motivated the design. Reusing the same histories makes
this an exploratory study.

## Information and cost

Use both authenticated panels in their previous order, with the earlier
F2 step 11,778, seed 42, 4,096-position neural window and the same 256
supplied targets at the end. Reproduce both earlier aggregates exactly.
Keep the 120 ordinary and 20 packed reciprocal pairs intact. Opening
lengths are 12,288 and 258,048. Minimum opening lags are 3,841 and
265,985. No new fitting, neural inference or threshold search.

Before using the current query, decide whether a read is allowed from
this policy's own past evidence alone. When allowed, use the same
128-ID query ending 16 positions before the prediction, integer block
ranking and up to four value halves as the earlier reader. H is the
normalized count histogram over their tokens, 128 tokens per half.
Use the unchanged parent when no block matches. Count every lookup,
including misses, and separately count posting increments, selected
blocks, value tokens and distinct IDs offered. No speculative reads
count as skips. Report only work on the production path. The index is
built for each history even if the policy soon stops. Separate controls
and reference calculations still run on the same inputs.

## Posterior and bound

Let P = S + a N be the intact adaptive forecast. N is the neural
distribution. S contains its sparse increments and has total mass
1 − a. Keep all parent updates independent of the retrieval policy.
At a permitted nonempty read use the following four normalized experts
with an initially uniform prior.

```
r = 0, 1/128, 1/32, 1/8
Q_r = S + a [(1 − r) N + r H]
```

A word may receive both increments. Its overall probability can change.
The effective weight on H is a times the mean posterior rate. Predict
with posterior weights computed before observing the word. After scoring
multiply each weight by that expert's assigned probability and normalize.
For skips and empty retrieval, all experts use P and the weights freeze.

Let w be the normalized weights before the next prediction. Query only
when

```
w_0 ≤ Σ_{r>0} w_r (1 − r).
```

This decision uses no current lookup, target, target score or label.
Each expert assigns at least (1 − r) P to every word. Thus the worst
case after a permitted read puts at most half of the posterior on r = 0.
A refusal freezes the same decision for the remainder of the suffix.
The posterior mass on zero equals its prior, 1/4, times the cumulative
likelihood ratio of P to the posterior mixture. This identity holds
under causal stopping by the product rule. Therefore the extra loss
over P is at most log(2) on every prefix, or 0.002708 nats per target
over 256 positions. This is an upper bound on harm, with no guarantee
of improvement. Compare to the old bound of log(4).

## Controls

| Arm | Definition |
|---|---|
| guard | Protected mixture with the prefix decision |
| safe | Intact parent P |
| rotate | Guard with values shifted by half the opening blocks |
| donor | Guard querying the partner's opening, parent unchanged |
| recent | Original calibrated crop |
| exchange | Guard with partner opening in both lookup and parent |
| native | Frozen neural forecast |
| flat | Original equal-weight read, whole-distribution mixture |
| read | Original score-weighted read, whole-distribution mixture |
| plain | Same decision as guard with experts (1 − r) P + r H |
| all | Protected mixture with no early stop |
| prefix | Protected mixture on just the first 41 positions |
| prior | Protected mixture with no early stop, prior (1/2, 1/6, 1/6, 1/6) |

Each adaptive control updates its own weights. Their realized lookup
counts need not be equal. The original flat and weighted readers retain
their earlier all-position evaluations. With complete misses the
uniform-prior rule allows 41 reads because Σ over positive rates of
(1 − r)^n is at least one for n = 41 and below one at n = 42. Thus
prefix controls for a fixed initial schedule, and has the same regret
bound. Prior also guarantees log(2) from its prior alone. The all
control has the original log(4) bound.

## Checks and decisions

For every executed lookup, independently verify all selected addresses,
their ranks and histogram masses. Verify each allowance, mixture weight
and conditional loss against decimal likelihood products, and every
prefix regret bound within 10⁻⁹ nats. Check the parent and unchanged
prior results byte for byte. Repeat both complete panels twice. Any
mismatch invalidates the comparison.

Form the twelve differences per panel as control NLL minus guard NLL.
Use the earlier paired procedure with 10,000 seed-42 stratified bootstrap
draws and simultaneous 97.5% limits per panel. This Bonferroni allocation
targets 95% coverage within this study across the two panels. Report
pointwise 95% limits, signs, all domain means and the mean after removing
up to the three strongest positive pairs per comparison. Check the
draws using both counts and direct indexing.

A robust gain requires nonzero scale, a strictly positive simultaneous
lower bound and a positive trimmed mean. Use unrounded comparisons.

- **Association** requires robust gains over safe, rotate and donor
  with mean gain over safe at least 0.002 nats.
- **Distance** requires robust gains over recent and exchange.
- **Retention** requires nonzero scale, a simultaneous lower bound
  above −0.002 and a trimmed gain above −0.002 against both read and flat.
- **Advance** requires all three quality checks on that panel.
- **Work** requires skipping at least 25% of all lookups and reading
  at most 75% of the previous value tokens. Require advance and work
  on the same panel before a timing comparison.
- **Protection** and **stopping** separately report robust gains over
  plain and all. These are diagnostic. No control can replace guard.

Report losses by presence of a prior sparse increment after scoring.
A smaller harmful effect on the packed panel cannot establish useful
distant context. That needs association and distance on the packed
panel itself. Even a positive result on the concatenated development
histories cannot establish generalization, inference speed, semantic
reasoning or a successful end-to-end long-context model.
