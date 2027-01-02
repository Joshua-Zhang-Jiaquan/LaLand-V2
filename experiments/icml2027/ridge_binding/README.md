# Which older word follows a particular state?

[Prespecified decisions](DESIGN.md) · [Solver and rotations](trace.py) · [Summary](report.py) · [Previous results](../prefix_ridge/README.md)

The original exact solver outperformed its two-step approximation
on familiar texts. Here one scoring function is held fixed. The
comparison varies how accurately the solver reads the same memory
and whether old states are attached to the right words.

## Four steps approximate the solve on familiar documents

[All comparisons](TABLES.md) · [Aggregate records](result.json) · [Decision criteria](DESIGN.md)

**Four iterations passed both numerical criteria.** With the same
frozen scoring head and candidate lists, C4 reduced loss relative to
C2 on 50 of 64 histories. It corrected 62 decisions and introduced
43 errors. The remaining gap to the exact solve E was positive, but
its simultaneous upper limit was well below 0.002 nats per token.

| Fixed-head prediction | Nats per token | Correct of 16,384 |
|---|---:|---:|
| One step C1 | 2.895481 | 7,812 |
| Two steps C2 | 2.884830 | 7,838 |
| Four steps C4 | 2.879740 | 7,857 |
| Eight steps C8 | 2.879253 | 7,860 |
| Exact E | 2.879262 | 7,860 |

C4 gained 0.005090 [0.002647, 0.007532] over C2. Its gap to E was
0.000478 [0.000144, 0.000813]. The advantage over C2 appeared in
all four domain means. The smallest was 0.003204 nats in math.
C8 was an additional diagnostic. The C8 minus E interval includes
zero. The earlier two-step T and the present C2 use different fitted
coefficients, so T is a separate comparator.

## Evidence from the older associations

**The older binding criterion failed.** Removing the earliest
12,288 memory entries changed the statistics as well as which
associations were available. Rotating the old keys preserved both
the Gram matrix and the inventory of words. Each perturbation kept
the neural input and candidate generator fixed.

| Change from exact E | Increase in loss | Simultaneous 95% interval |
|---|---:|---:|
| Crop memory P | 0.003338 | [−0.001413, 0.008089] |
| Rotate by +4,096 L | 0.007324 | [0.001908, 0.012740] |
| Rotate by −4,096 R | 0.007305 | [0.001851, 0.012759] |

Both rotations hurt overall. None of the three average effects
reached 0.010. On words last seen more than 4,096 positions earlier,
the contribution of the crop to total loss was 0.005041 nats
[0.001461, 0.008622]. The corresponding rotation intervals both
included zero. Each contribution uses **all 16,384 targets** in
its denominator. An effect of disrupting associations does not show
that the model retrieves the correct distant fact.

## Verification and next decision

We kept F2 at step 11,778 and ran the checks twice. The report
covers 516,668 listed entries, 64 independent direction checks,
70 suffix interventions and 14 paired contrasts with a common
simultaneous band. All 70 edits left forecasts and signals unchanged
through the edited prediction. No score clipped. The largest direct
signal discrepancy was below 1.51 × 10⁻¹⁴. Earlier O, D, T and E
predictions and losses reproduced exactly. Independent resampling
reconciled the estimated effects and intervals within 1.57 × 10⁻¹⁷.

The first aggregate check stopped before producing a result because
the archived IDs were signed 32-bit integers. We verified their range
and shape and converted them to the unsigned type required by the
occurrence classifier. Two subsequent reductions matched byte for byte.

Prioritize C4 for a timing comparison with C2 and E. A four-step
solver can still be slower than a direct factorization at dimension
64. These are repeats of a familiar 16K panel. The results leave
independent language gains, performance at 524K and speed open.

## Numerical checks

With a strongly anisotropic generated input, ordinary FP64 conjugate
gradients at eight iterations differed from the independent projected
direction by 8.23 × 10⁻⁸. A second pass removing projections on earlier
residuals reduced the largest absolute difference to 3.61 × 10⁻¹⁶.
The same stabilization is used after iteration two in all new tests.
It adds at most seven saved 64-vectors or 3,584 bytes in FP64.
At eight steps that work includes up to 54 projections, seven square
roots and 448 scalar divisions. These counts do not measure elapsed
time. The two rotated states share E's direction and Gram matrix.
They need separate sum and last-key arrays for checking.

## Reproduction

Authenticate the original [fits and observations](../prefix_ridge/README.md)
first. Keep the original S lists and O distribution. The diagnostics
below consume only prefix inputs and scores during the forecast step.

~~~python
from prefix_ridge import normalize, scoring
from ridge_binding.trace import trace
from ridge_binding import report

_, dense = transform.apply(states, suffix=len(words))
b = original.proposal.batch
signals, audit = trace(normalize(dense), words.astype("int32"),
                       b.ptr, b.words, check=pivot)
forecasts = {
    k: scoring.predict(original.base, scoring.features(original.base, values),
                       coefficients["E"])
    for k, values in signals.items()
}
~~~

After forecasting, use the same scoring call as before. Stack the
64 histories in the original interleaved order. Include O, D, T and
the eight keys returned by the new function. Assign the full-history
groups with [history_profile.bucket](../history_profile/__init__.py).
Reduce with `report.summarize(loss, hit, groups)`. Use
`report.render(summary)` for the tables.

From `experiments/icml2027`, run the generated checks with one CPU thread.

~~~sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.." python -B -W error -m unittest discover -s ridge_binding/tests -v
~~~

These generated comparisons exercise edge cases and the independent
projection. No computation here changes neural weights or the original
linear readout.
