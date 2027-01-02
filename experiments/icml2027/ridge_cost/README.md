# CPU cost of the fixed-head ridge read

[Timing plan](DESIGN.md) · [Solver](solve.py) · [Paired summary](report.py) · [Loss and controls](../ridge_binding/README.md)

The joint accuracy implementation computes several solvers together.
This study runs each independently so that C4 pays for its four
steps and E pays for its own dense solve. Each starts from a fresh
memory and uses exactly the same prompt keys and proposed words.

From `experiments/icml2027`, run the generated checks with

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m pytest --import-mode=importlib -q -p no:cacheprovider ridge_cost/tests
```

`solve.trace(x, words, ptr, ids, mode)` returns one FP64 matrix with
three columns and a row per listed candidate. Use `C2`, `C4` or `E`.
The score endpoint applies `prefix_ridge.scoring.features` and
`prefix_ridge.scoring.predict` with the fixed base and E coefficients.

`report.order(i, j)` specifies each trial. Supply `report.summarize`
with an ordered list of 64 dictionaries, each containing its zero-based
`index` and six `trials`. Each trial contains three dictionaries in
execution order, each with a `path` and two-element `cpu` and `wall`
lists of cumulative nanoseconds through trace and score.
`report.render` reproduces the pooled tables from the summary.
Generated tests cover the paired bootstrap, decision thresholds and
single-path equivalence. They provide no measured speed result.
