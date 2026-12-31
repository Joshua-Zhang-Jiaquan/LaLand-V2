# Does paired row placement explain the 65K imbalance?

**Changing row order shifts activity between the two halves of an update. It leaves the most expensive pair present.** Test ways to reduce the time for two plain rows, and measure synchronization and backward work per rank before changing the data schedule.

## Same-update comparisons

Each 65K update processes 12 plain rows (P) and four linked rows (L) with sparse answer labels. The [native unpacked assignment](../training/objective.py) gives worker r row r, then row r + 8. The first backward pass skips gradient synchronization. In 99 training updates per arm the counts were 434 PP, 161 PL, 159 LP and 38 LL. All four arms use the same assignments.

The table compares GPU busy in percentage points and per-card power in watts. On each update we average accepted periodic samples per board, then subtract the mean over PP workers from the mean over workers with one or two linked rows. LP minus PL compares order directly. Each eligible update receives equal weight.

| Arm | One L vs PP, pp / W | LL vs PP, pp / W | LP minus PL, pp [95% interval] | First half, pp | Second half, pp |
|---|---:|---:|---:|---:|---:|
| F1 | −4.05 / −29.56 | −6.17 / −64.16 | −0.01 [−1.23, 1.20] | −12.27 | +13.34 |
| F2 | −4.74 / −28.49 | −8.92 / −60.94 | −0.52 [−1.59, 0.54] | −12.95 | +12.38 |
| H1 | −3.40 / −27.37 | −6.84 / −58.10 | +0.42 [−0.76, 1.74] | −11.06 | +11.99 |
| H2 | −3.06 / −26.21 | −7.13 / −56.31 | −0.47 [−1.67, 0.66] | −13.48 | +12.57 |

One-L comparisons had 97 updates, LL had 36 and order had 80. On those 80 updates the LP minus PL power difference reversed from −56 to −49 W in the first elapsed half to +48 to +57 W in the second. Each half requires all board timestamps on that side of the midpoint. The midpoint approximates the change of row. Actual GPU phases, sensor averaging windows and rank wait times remain unknown. See the [paired intervals and counts](placement.json) and the [original sampling and bootstrap rules](README.md).

## How much variation tracks linked count?

We fit one slope per arm for the number of linked rows after removing the common update mean and each board's persistent offset. The snapshot version removes a mean at each reading and weights readings equally within each update. The partial R² describes remaining variation across boards. It cannot explain a common change in activity near update end.

| Metric | Rank means per update | Individual snapshots |
|---|---:|---:|
| Busy | 10.2–20.9% | 1.4–2.7% |
| Power | 91.3–93.9% | 35.1–38.5% |

Worker rank maps to the local CUDA ordinal. The monitor reports board index. Neither receipt establishes their physical correspondence. Using equal indices gives the most negative centered association of linked count with both busy and power among all 40,320 fixed board permutations in every arm. This supports the assumed order. The permutation check reuses these measurements and supplies no independent significance test. Unobserved device remapping, timing skew and row content could alter the estimates.

## Execution check and limit of reordering

All four training receipts at update 8,954 agree on the training release. Its digest binds the row metadata. Each execution receipt also matches its recorded digest, worker rank order, aggregate matrix count and replay duration. Sparse position counts reconcile with each of the first 120 updates. No tokens or model files enter this analysis.

The instrumented warmup at update 8,836 had four PP workers and two of each mixed order. Every mixed worker had 64 linked answer positions and used **41.686 trillion fewer matrix FLOPs** than a PP worker in the same arm. The orders tied. There was no LL worker in this trace. The maximum divided by mean matrix count was 1.087 across arms, a measure of arithmetic imbalance on that single update.

If k workers get LL, then 4 + k get PP and 4 − 2k get a mixed pair. Of 1,820 assignments of four L positions, 1,120 have four PP, 672 have five and 28 have six. With additive homogeneous costs, each P at least as expensive as each L, the largest load is always two P rows. The resulting ideal speedup from reordering whole rows is **1.00×**. Perfectly divisible matrix work would change that arithmetic bound to 1.087× on the trace. Neither bound predicts wall time. Communication overlap, cache effects and heterogeneous row times can change it.

In the measured profiles, 63 updates had no LL and 34 had one. Within each arm their median durations differed by less than 0.02 s. Only two updates had two LL. These are observational comparisons. Any future scheduling experiment should preserve per-row RNG, global loss denominators and the synchronized update.

## Reproduce

From `experiments/icml2027`, set `ROUND_FOUR` to the authorized telemetry root and `PILOT` to the directory containing the registered training bundle. The script opens only the two metadata files in that bundle and the four arms' training receipts and telemetry.

```sh
python -BS -m unittest discover -s activity_phase/tests -p 'test_placement.py' -v
python -BS -m activity_phase.placement --root "$ROUND_FOUR" --pilot "$PILOT" | cmp - activity_phase/placement.json
```
