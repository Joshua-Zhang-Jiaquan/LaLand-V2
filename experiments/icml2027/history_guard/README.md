# A quarter-bit budget for distant continuations

This is a mathematical reference for the existing sparse predictors. It uses
one fixed prior and no fitting. No trained checkpoint was run. The registered
experiments, decisions and reader implementations remain unchanged.

## A bound at every prefix

Write B, F and S for the probabilities of the same observed prefix under
the buffered, full and [strict](../strict_history/__init__.py) posterior
children. Each starts with equal mass on the neural path P and its own
cache path Q. The existing [two-length mixture](../dual_history/README.md)
has prefix probability D = (B + F)/2. The [filtered mixture](../strict_compare/README.md)
has T = (B + S)/2.

Take one quarter of the existing one-bit budget as a conservative example.
Set β = 2^(−1/4) and r = 1 − β. Split the residual prior equally across
the two alternatives. The new distribution on sequences is

    M = β B + r (F + S)/2 = (1 − 2r) B + r D + r T.

At **every** prefix M ≥ β B. Subtracting cumulative log losses therefore
gives L(M) − L(B) ≤ −log β = log(2)/4. The argument is deterministic and
applies separately to every recipient, even at a stopping time. These are
bounds in exact arithmetic.

| Reference | Worst-case excess bound in nats | Bound per target after 256 |
| --- | ---: | ---: |
| Buffered B under the old equal priors | 0.693148 | 0.002708 |
| Buffered B under M | 0.173287 | 0.000677 |
| Either original mixture D or T under M | 1.838200 | 0.007181 |
| Full F or strict S under M | 2.531347 | 0.009889 |

Bounds are rounded upward. The larger alternative penalties pay for the
stronger protection of B. The bound against B is sharp in the limit. Let
a local four-token match favor an extremely unlikely true token and a
longer distant match favor a wrong one. Both distant paths can then assign
arbitrarily little probability relative to B. A lower bound of β on B's
prior is necessary for this mixture family. Equal residual priors maximize
the smaller of the two remaining weights.

A single late token can lose more than the budget after earlier gains.
Restarting the weights costs a fresh budget. The bound gives no protection
for an arbitrary subset of tokens. Also M/B − 1 = r ((F + S)/(2B) − 1).
For this fixed pair of alternatives, changing the positive residual weight
shrinks both gains and harms without changing their signs. A numerical
threshold can count tiny effects as ties. No reduction in the number of
harmed recipients is guaranteed. A zero budget at every possible prefix
would force exact agreement with B by normalization.

## What the published means imply

The [original](../dual_history/evidence/step-10882.json) and
[filtered](../strict_compare/evidence/step-10882.json) public aggregates
share the step 10,882 F2 training panel, 36 reciprocal pairs and 256 targets
per recipient. For one recipient let x and y be the respective mean gains
of D and T against B in nats per target. The exact gain of M is

    g(x,y) = log(1 − 2r + r exp(256 x) + r exp(256 y)) / 256.

This function is increasing and convex by the log-sum-exp identity. Jensen's
inequality gives a lower bound from each language's two published means.
Combine them with weights 3/36 English and 33/36 math. For harm write
a = max(0, −x) and b = max(0, −y). Monotonicity and g(0,0) = 0 imply
max(0, −g(x,y)) ≤ −g(−a,−b). The right side is concave in a and b, so
substituting their reported means bounds average clipped harm from above.

| Fixed neural input | Lower bound on mean gain | Upper bound on mean positive increase |
| --- | ---: | ---: |
| 65,536 | 0.003593 | 0.000215 |
| 131,072 | 0.003381 | 0.000215 |

Both bounds round outward in nats per target and cover these 72 recipients
only. Clipping occurs after averaging a recipient's targets. The denominator
includes every recipient. The bounds leave the actual mean, number harmed,
paired uncertainty and performance on fresh data unresolved. The analysis
was motivated by these reports and gives no independent validation.

## Reference computation

The reader obtains four postings at most from one shared index. It crops,
clips and reranks for the buffered votes. Strict uses the full votes only if
the winning length exceeds both four and the best cropped length. Each Q
uses P on abstention and the equal blend of P and votes on a hit. Maintain
three log likelihood ratios a_i = log(Q_i/P) from visible observations.
Since B, F and S each average the **sequence** probabilities of P and Q_i,
the next-token weights on P and the three Q paths are proportional to
1 and π_i exp(a_i), where π = (β,r/2,r/2). This preserves both the neural
coefficient and at most four sparse token increments. All three paths
update after observation even when two vote lists coincide.

Call `Reader(prefix, start, targets).predict()` on the same reader before
each `observe(token, base_nll)`. The prediction exposes the log neural
coefficient and log increments keyed by successor. The update returns the
guarded NLL. The reader uses exact rational sums of binary floating-point
log terms to retain small offsets on rare events. The elementary functions
and final probabilities still have floating-point error. This CPU reference
does not measure serving cost.

Run from the experiment directory using the standard library.

~~~sh
python -BS -m history_guard.bounds
python -BS -W error -m unittest discover -s history_guard/tests -v
~~~
