# Which older word follows a particular state?

[Prespecified decisions](DESIGN.md) · [Solver and rotations](trace.py) · [Summary](report.py) · [Previous results](../prefix_ridge/README.md)

The original exact solver outperformed its two-step approximation
on familiar texts. Here one scoring function is held fixed. The
comparison varies how accurately the solver reads the same memory
and whether old states are attached to the right words.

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
