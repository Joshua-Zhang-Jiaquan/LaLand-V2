# How development latency affects the 524K crossing

**The unknown share of evaluation spent reading long prefixes can change whether the first crossing fits the 2% limit.** In the 50% prompt and 50% suffix scenario, S30 / S27 misses by about 300 seconds even with ideal update timing. S28 / S27 has at most 80 seconds to spare before accounting for update granularity. Raising its suffix share to 100% gives a shortfall of at least 21 seconds. All three examples use unchanged training throughput after 16K.

These are conditional calculations for the [38-screen roster](../../../results/icml2027/qualification/shortlist-38.json). No long-stage timing has been measured here. The study chooses neither a winner nor a target. It does not alter qualification, training, registration or resource reservations.

## Sensitivity at unchanged training throughput

Each entry gives projected trainer H100-hours for six fresh 10B runs, counting the largest additional charge for one 524K crossing per run. **Bold** means at least one projected interval passes the timing and budget checks and the full estimate fits 2,400 hours. None of the S37 comparisons in these rows has overlapping final stages. A small bill alone cannot establish a match.

| Prompt share | Suffix share | S30 / S27 | S30 / S37 | S28 / S27 | S28 / S37 |
|---|---|---|---|---|---|
| 0% | 0% | **408.4** | 362.1 | **411.3** | 365.0 |
| 25% | 50% | **432.2** | 387.0 | **430.2** | 385.0 |
| 50% | 50% | 452.4 | 411.2 | **442.3** | 401.1 |
| 50% | 100% | 456.1 | 411.8 | 449.2 | 404.9 |
| 100% | 100% | 496.4 | 460.2 | 473.4 | 437.1 |

The [49 scenarios](sensitivity.json) also include 2× and 4× later training cost, a 16× stress case and a doubled estimate for single-row scoring. The 16× case exceeds 2,400 hours for all four pairs. The shares are hypothetical and have no assigned probabilities. The output applies each share to all models for sensitivity. Real shares, stragglers and training rates can differ by model and length.

## Work performed at one full check

Both [research](../evaluation/development.py) and [control](../evaluation/controls.py) readers shard the [same roles](../training/train.py) over eight workers. Each rank finishes its local tasks before the first gather.

| Work | Total | Each rank 0–3 | Each rank 4–7 | Length |
|---|---|---|---|---|
| Ordinary language documents in batches of two | 256 | 32 | 32 | 4K and 16K |
| [Linked](../evaluation/linked.py) documents | 32 | 4 | 4 | Fixed 16K source with 16 questions each |
| [Binding prompts](../../hl-block200/evaluate.py) | 160 | 24 | 16 | Four branches per probe, each committing n − 32 positions |
| Constructed documents above 16K | 40 | 6 | 4 | Single rows at 4K and n |

Ranks 0–3 have 20% more probes than the rank mean. The 16K full-check clock already includes this imbalance. We calibrate the prompt cost to 24 commits and take the maximum rank sum, with no additional 20% multiplier.

The [clock estimates](../nomination/clock.py) subtract a typical update duration from the median increment at steps 256 and 384 for ordinary evaluation E, and from step 512 for the full estimate F, floored at E. These differences include timing noise. They cannot identify separate task costs.

* Keep E and the fraction 1 − p of F − E fixed, including linked questions and other overhead. At width n charge each prompt p × (F − E) / 24 times (n − 32) / 16,352. The assumed prompt share p prices the prefix work that grows with length.
* Above 16K add a new cost for each constructed row. Use k × E / 32 as a reference price per document and multiply it by 1 + b × (n − 16,384) / 19,968. The assumed suffix share b prices the growing prefill of the two suffix evaluations. Their 4K and 16K reference prefixes exclude 256 scored positions each. The multiplier k is one in the table. A second case uses two since batch size one may cost more per document.
* The zero-share scenario still charges the new constructed rows. These assumptions leave out changes in fixed overhead, data loading, nonlinear search and memory effects. They provide no guaranteed bounds on real runtimes.

## Clock and measurement requirements

The tool verifies the [original inputs and sources](../finalist_budget/sources.py) and an additional source manifest. It reprices full evaluations in the [existing staged calculation](../finalist_budget/README.md). Each later width has a profile and an endpoint. Step 11,650 follows the 262K profile and precedes both the 262K endpoint check and its 131K repeat. The separate observer after 65K remains outside the trainer clock. A first crossing always pays full evaluation before recording price, even at a scheduled check.

The [existing window calculation](../confirmation_window/README.md) projects the same per-arm times for seeds 42, 43 and 44 with illustrative half-stage exposure bands. It checks the first decision, the paired gap and overshoot, then the 2,400-hour ceiling on six targets and six crossing prices. The JSON gives counts of disjoint intervals before and after those budget checks, the widest surviving interval in elapsed seconds, and full completion costs before and after the maximum additional charge. Width does not measure robustness to independent seed drift.

The optimistic margin uses the earlier of the last common decision and the 400-hour target ceiling. Subtract the larger full-check cost from 2% of that time and convert at 450 seconds per trainer H100-hour. Negative values rule out a match in the scenario. Positive values still need the exact window check. A null margin means there is no shared final-stage timing range under the target ceiling.

Before registration, obtain independently approved per-model timings at each width, including warmup variation, startup, replay, saves, gates and stragglers. Record the exact pre-evaluation decision and post-evaluation price on the same trainer clock. Compare the elapsed difference to synchronized rank timings. Preserve official timestamps and all existing development checks.

* `elapsed(width, ranks, tail_seconds=...)` takes ranks 0 through 7 as integer keys. Supply elapsed seconds per rank in the order ordinary text, linked, binding and constructed. Include entry skew and local overhead once. Constructed time is zero only at 16K. Tail time starts after the last rank finishes and includes the remaining gather, aggregation and recording delay. Use a common clock and avoid double charging waits.
* `path(rates, slowdown, full)` takes five full-check prices in trainer H100-hours from 16K through 524K, starting at the supplied final estimate. It keeps one price per width. Use separate measured schedules per seed and the original window calculation if costs vary across checkpoints. Real admission also depends on hardware, the program budget, scheduler accounting and every stage gate.

## Reproduce from the repository root

~~~bash
cd experiments/icml2027
python -B -S -m eval_timing | cmp - eval_timing/sensitivity.json
python -B -S -m unittest discover -s eval_timing/tests -q
~~~
