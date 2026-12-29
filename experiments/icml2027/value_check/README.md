# Which errors can be repaired after a page is removed?

**An extra check caught all 51 losses of value caused by removing a large write in these constructed cases. It missed ten errors with large, opposing writes in the retained history.** Rebuilding the positive sum in FP32 fixed neither those ten nor the underlying issue. It produced 26 more incorrect answers on that retained-only subset. The [mass-only check](../mass_replay/README.md) and the added check perform identically on the earlier generated panel.

This is an exploratory CPU study. The [design](DESIGN.md) fixed the panel, threshold and timing comparison before measurement. The original value failure was known. The signs, exponents and segment boundaries are a diagnostic grid, with no sampling model. Counts have no direct interpretation as an error rate during training. No pilot, checkpoint, optimizer or deployed reader changed.

## What the check observes

The [reader](reader.py) first runs the same FP32 recurrence and removes the surviving contributions of the two selected older pages. The most recent page was already absent. For a nonempty background the original alarm fires on a residual mass at or below 1/16 of its prior value in any feature. The two extra alarms consider the largest absolute numerator before subtraction and a scale estimate for the removed values. They are applied only with a valid older slot. If any alarm fires, the query is replayed with [positive exclusion](../positive_tile/README.md). The choice is detached. A replay excludes the selected writes while retaining their forget factors.

For a retained mass `B`, the proposed risk threshold is `1e-4 B`. Compare that threshold with `2^(-24)` times either the prior numerator magnitude or the product of the peak selected value and the nonnegative part of the rounded removed mass. This estimate cannot bound errors already accumulated in history. A large removed contribution can also be benign.

## Direct FP64 omission

The [216 generated queries](evidence/stress.json) cover nine value scales, two signs, four segmentations and three placements. At boundary 6 the reader removes pages 0 and 4 and the recent page 5. Every denominator was exactly 24. The table counts queries with an incorrect unnormalized value in the final background. The expected value is 24 in the first two rows and 8 in the third.

| Placement | Cases | Mass only wrong | Added check wrong | Always positive wrong | Added alarms | Alarms on correct values |
|---|---:|---:|---:|---:|---:|---:|
| One large removed page | 72 | 36 | 0 | 0 | 56 | 20 |
| Opposite removed pages | 72 | 15 | 0 | 0 | 56 | 41 |
| Opposite retained pages | 72 | 10 | 10 | 36 | 0 | 0 |

All 56 alarms in the second row came solely from the peak selected value. The opposing terms largely canceled before subtraction. In the first row, 48 alarms came from both tests and eight from the peak alone. All 112 alarms were also detected by the peak test alone. The prior test can fire independently in the [separate BF16 unit check](tests/test_oracle.py). Any change of diagnostic needs fresh evaluation.

The last row puts the extremes on pages 1 and 3. Both removed values are one. An [additional analytic example](tests/test_reader.py) puts **zeros** on both removed pages. After a cut, `2^33 + 8` rounds to `2^33` in FP32. An opposite retained value cancels this term in the next cut, leaving zero instead of eight. The mass remains 40. Even exact subtraction cannot recover the missing eight from this state. Positive exclusion avoids subtracting estimated contributions. Its remaining value reductions still add numbers of both signs.

The previous [47 generated stress queries](../mass_replay/evidence/stress.json) produced the same 23 repairs and no nonpositive query masses. Maximum relative query mass error was 1.65e−6. The worst relative state and K/V gradient L2 errors were 2.70e−6 and 2.84e−6. The independently authored [FP64 oracle](tests/test_oracle.py) checks forget, write, key and value gradients across cuts, the latest and selected pages, an empty background and invariance to a future perturbation.

## Paired CPU costs

The [first](evidence/timing-a.json) and [second](evidence/timing-b.json) repetitions use the earlier 32 workloads. Each includes one 64-wide head and at most 4,096 positions. With addresses fixed, the clock covers the read, the probe loss and the first backward pass. It includes checking and replay construction. Each cell compares median process time across six orderings for the same inputs, then takes the median across the indicated workloads. Values below one favor the extra check. Both repetitions are shown.

| Cases | Repairs / queries, both checks | Forward / mass only | Backward / mass only | Total / mass only | Total / always positive |
|---|---:|---:|---:|---:|---:|
| Ordinary, 24 | 12 / 1,920 | 1.094 / 1.104 | 0.995 / 0.998 | 1.045 / 1.050 | 0.626 / 0.618 |
| Delayed first alarm, 4 | 4 / 320 | 1.068 / 1.059 | 1.001 / 1.001 | 1.035 / 1.027 | 0.980 / 0.984 |
| Frequent alarms, 4 | 312 / 320 | 1.042 / 1.054 | 1.007 / 1.006 | 1.023 / 1.027 | 1.612 / 1.618 |

The added check reduced total time relative to always-positive exclusion in both runs of all 24 ordinary cases. Its forward time was higher at the median. The net advantage came from lower backward cost. In the frequent-repair group it lost on every case. Both selective methods took the same branches on these workloads. Relative errors against the positive method were below 4.72e−7 for the state and 5.91e−7 for the largest per-input gradient L2 difference. Agreement at this scale is not an accuracy guarantee. The signed fixtures show why the positive treatment cannot serve as ground truth.

**Decision.** Keep the experiment separate from the campaign. A check performed at read time can miss earlier loss of precision. Before considering an implementation for hardware, measure the actual range of values and compare retained mass and signed value errors against direct higher-precision omission. Avoid using the generated alarm counts to predict model behavior.

## Reproduce

Run from the repository root. The [verifier](review.py) needs only the standard library. It checks file identities, the historical controls, all signed placements, the six-order timing schedule and the paired arithmetic. The experiment requires the existing CPU dependencies. Use distinct empty output paths. Two stress runs agreed byte for byte. The timing runs must have separate samples with identical inputs and numerical results.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
python -S -m value_check.review
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest --import-mode=importlib -p no:cacheprovider -q experiments/icml2027/value_check/tests
out=$(mktemp -d)
for run in a b
do
    python -m value_check.stress --out "$out/stress-$run.json"
    python -m value_check.benchmark --out "$out/timing-$run.json"
done
cmp "$out/stress-a.json" "$out/stress-b.json"
cmp "$out/stress-a.json" experiments/icml2027/value_check/evidence/stress.json
```
