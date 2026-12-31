# How much of the 65K slowdown could checkpoint replay explain?

**Test cast reuse and inner activation retention separately. Keep the segment size and rank placement fixed.** A second target is the ordinary backward path. It accounts for 43–44% of the increase in ATen calls per position. Even subtracting the entire gradient-enabled backward category leaves 13.4–13.6 times the packed call count. Calls include views and have unequal costs. Only a hardware comparison can attribute elapsed time.

## How much time would need to disappear?

The [16K](../efficiency_v4/steady-7424.json) and [65K](../efficiency_v4/steady-9216.json) sustained windows each cover 128 full updates with the same release. A long update has twice as many positions, so the time to save for equal throughput is the long duration minus twice the short duration. The [clean replays](../stream_accounting/cycle-four.json) are separate warmup observations paired with the instrumented operation counts. All ratios below compare time per physical position.

| Arm | Sustained ratio | Long seconds | Seconds to save | Clean replay ratio | Inner replay scenario, share of long matrix work |
|---|---:|---:|---:|---:|---:|
| F1 | 4.66× | 13.96 | 10.96 | 4.86× | 16.68% |
| F2 | 4.71× | 14.23 | 11.21 | 4.76× | 16.67% |
| H1 | 4.92× | 14.49 | 11.54 | 4.95× | 16.66% |
| H2 | 4.92× | 14.62 | 11.65 | 4.95× | 16.65% |

## What the traces identify

At step 8,836 the [rank totals](../activity_phase/placement.json) reconcile exactly with the global matrix counts. Each ordinary row scores 65,536 targets and each linked row in this trace scores 64, for 786,688 targets. The [two vocabulary projections](../../hl-block200/model.py) cost `2 × 256 × (640 + 248070)` matrix FLOPs per scored target. Every arm's two-plain minus mixed rank difference equals `(65536 − 64) × 5 × 127339520` FLOPs. This matches a forward, two matrix derivatives, one segment replay and one inner cross-entropy replay. Removing one such repetition represents 95.54 million matrix FLOPs per physical position, **5.23–5.25%** of the long total.

The [one-group CPU controls](../stream_c4/work.json) show two vocabulary replays per forward without retention and one with retention. Sharing the cast changes conversion counts while preserving matrix counts. At 65K all sixteen 4,096-position segments fit in one group. [Outer bypass](../stream_outer/RESULTS.md) has no work to remove.

Let G be the matrix count in gradient-enabled backward and F the forward count. The table's scenario assigns one F to the retained segment replay and G − F to removable inner replay, including the vocabulary repetition above. This is a sensitivity calculation. The counter identifies grad mode only. Early stops, operations outside the inner checkpoints and no-grad replay can change that split.

## Timing sensitivity

For clean replay time ratio R, parity requires saving a fraction `d = 1 − 1/R` of the long time, here 79.0–79.8%. If removed work has count share f, its mean critical-path cost per counted unit would need to be `d(1 − f) / (f(1 − d))` times that of the remainder. This assumes complete removal with unchanged remaining work and no overlap.

- At equal cost per matrix FLOP, the inner scenario covers 20.9–21.1% of the time gap. To cover half the gap it would need 3.26–3.32× the cost per remaining FLOP. To cover the whole gap it would need 18.8–19.8×.
- For a deliberately generous check, remove **all** gradient-enabled backward work. Under any fixed nonnegative prices for matrix FLOPs and ATen calls plus unchanged nonnegative overhead, the fraction of long time removed cannot exceed the larger of the two removed count shares. This covers at most 47.5% of the gap. The prototype retains the segment replay and cannot perform that deletion.
- A different reference prices the increase in G at the packed replay's average time per matrix FLOP. That accounts for 9.1–9.5% of the gap under this assumption. The references overlap and must never be added.

These conditional limits do not bound real hardware. Vocabulary casts, gradient padding, launch gaps, collectives and memory traffic can change disproportionately. The 65K window averaged 8.08–8.20 GiB and 47–48% periodic busy. A single FP32 vocabulary plane across one segment is 3.79 GiB. The peak with retained tensors is unknown. Measure the original, cast-only, retain-only and combined paths using identical rows, synchronized slowest-rank updates, peak reserved memory, per-phase timing and numerical restart checks. Profile the [projection derivative](../projection_grad/README.md) separately if the remaining backward work dominates.

## Reproduce

Run from `experiments/icml2027`. Only the five pinned public aggregates and standard-library Python are required.

```sh
python -BS -m unittest discover -s stream_limits/tests -v
python -BS -m stream_limits.audit | cmp - stream_limits/limits.json
```
