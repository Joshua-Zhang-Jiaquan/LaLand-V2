# The cost of repairing selected background reads

**Keep this method experimental.** Checking the mass left after subtraction and repairing only some queries reduced the cost of positive exclusion in the ordinary CPU panel. The same method was slower when most queries needed repair. A separate example gives the correct mass and the wrong value. No model checkpoint, router, training configuration or accelerator was used.

[Design and first failed attempt](DESIGN.md) · [Implementation](reader.py) · [Stress cases](evidence/stress.json) · [Run A](evidence/timing-a.json) · [Run B](evidence/timing-b.json) · [Recalculate](review.py)

## Decision at each query

The exact lane keeps the latest page and up to two nominated older pages. The [native recurrence](../architecture/memory.py) provides a linear state that already omits the latest write. Apply the original surviving subtraction for the older pages. When any residual mass feature is at most 1/16 of the corresponding mass before this subtraction and at least one background page should remain, discard this query's linear result and rebuild it by [positive exclusion](../positive_tile/README.md). Keep all forget factors. The exact keys and values, validity and token counts stay unchanged. The decision has no derivative. The chosen branch supplies the first derivative.

Append deferred cuts to a separate tree on demand. Each cut enters the tree at most once, so a late first alarm can be expensive. This implementation keeps the original history and the auxiliary views. It neither limits archive growth nor supports a hardware dispatch.

## Accuracy against explicit FP64 exclusion

The two complete numerical runs produced identical files. The 47 synthetic cases reuse earlier fixtures. The stress conditions were known when the heuristic was designed. All aggregate results for each branch matched the prior [native](../positive_online/numerical.json) and [batched](../positive_tile/evidence/numerical.json) references. Of 47 comparisons, 23 triggered repair. All 24 initial or ordinary-decay comparisons used the native path. An independent test also checks the precise threshold and the derivative on both sides of a multi-cut comparison.

| Worst error unless a count | Native | Always positive | Selective |
|---|---:|---:|---:|
| Nonpositive query masses, total | 1,280 | 0 | 0 |
| Relative query mass | 2.27 | 1.65e−6 | 1.65e−6 |
| Relative state L2 | 1.65e−3 | 2.70e−6 | 2.70e−6 |
| Relative K/V gradient L2 | 1.46e−3 | 2.84e−6 | 2.84e−6 |
| Absolute mixed read | 5.03e−7 | 5.03e−7 | 5.03e−7 |
| Relative mixed-read gradient L2 | 5.46e−7 | 4.12e−7 | 4.12e−7 |

**A mass check misses loss of value information.** In [one additional example](stress.py), uniform keys and three retained pages give exactly 24 in both the mass and a value column. The large value 2²⁶ on an excluded page erases the smaller writes during FP32 accumulation. The guard reports no alarm, the mass is 24 and the returned value is zero. Direct positive exclusion returns 24 in both columns. This artificial value scale illustrates a limitation of the diagnostic. Its training incidence is unknown.

## Timings

Each cell gives **run A / run B**. Values below one favor selective repair. Each ratio uses the median of six complete forward and first-backward process times per treatment, then the median across matched cases. The measures include source validation inside each operator, deferred tree construction, the exact lane and the linear read. All addresses are preselected. Each row uses one 64-wide head, 64 or 256 pages, and at most 4,096 positions.

| Case family | Cases | Repairs / all queries | Selective / positive | Selective / native |
|---|---:|---:|---:|---:|
| Standard, 8-page cuts | 12 | 6 / 960 | 0.597 / 0.590 | 1.183 / 1.191 |
| Standard, 64-page cuts | 12 | 6 / 960 | 0.571 / 0.562 | 1.297 / 1.219 |
| **Standard overall** | **24** | **12 / 1,920** | **0.595 / 0.583** | **1.208 / 1.196** |
| Delayed first alarm | 4 | 4 / 320 | 0.959 / 0.937 | 1.426 / 1.406 |
| Frequent alarms | 4 | 312 / 320 | 1.550 / 1.555 | 2.861 / 2.764 |

The standard denominator includes 48 empty backgrounds. Every ordinary gated case repaired one query, always in its first cut. None of the additive cases repaired a query. Identical inputs recur under different cuts and routes. The counts describe work on those schedules and cannot estimate an alarm probability for real inputs. The auxiliary tree received 432 of 3,840 page appearances in this family. Selective repair beat the always-positive reader in both repetitions of all 24 cases. It beat native subtraction in neither repetition of any standard case.

In the delayed group, the auxiliary tree had to ingest up to 256 pages at once. With frequent alarms the algorithm pays for both paths. All timing comparisons matched on exact K/V, validity and token counts. The largest relative L2 difference between selective and always-positive outputs was below 4.72e−7 for states and 5.91e−7 for any input gradient.

### Storage matters

Maximum storage saved by autograd outside input and output tensors, MiB, by family. Both measurements agreed on the bytes.

| Family | Native | Always positive | Selective |
|---|---:|---:|---:|
| Standard | 53.680 | 0.838 | 53.712 |
| Delayed | 53.680 | 0.584 | 54.167 |
| Frequent | 53.680 | 0.455 | 58.136 |

The always-positive operator replays tiles during backward. The selective operator retains the native graph, plus up to 4,672,480 additional saved bytes in the frequent group. These figures exclude temporary allocations, Python references outside autograd, the optimizer and the rest of the model. They cannot establish GPU memory savings. Measurements use a shared host and single-thread process time. No confidence interval over task performance follows from repeated operator timings.

## Reproduce

The first timing attempt stopped on a stricter input check than the known generator supports. [The repair](https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/commit/16eedc190e05777c27edb9bd796a480ccf4e86fe1c26fc453f6420a8a658989e) preserved every generated weight. Two fresh complete runs used that revision. The 11 implementation tests and 14 review tests include independent FP64 sums, first gradients, a threshold tie, a delayed alarm and altered receipts.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m mass_replay.review
python -m pytest --import-mode=importlib -q experiments/icml2027/mass_replay/tests
for i in a b; do
    python -m mass_replay.stress >"$OUT/stress-$i.json" || exit 1
    python -m mass_replay.benchmark --out "$OUT/timing-$i.json" || exit 1
done
cmp "$OUT/stress-a.json" "$OUT/stress-b.json"
```

Use a fresh absolute directory for `OUT`. The verifier reads the archived digests and recomputes the paired calculations with the standard library. Independent timings will vary.
