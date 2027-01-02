# CPU cost of the fixed-head ridge read

[Timing plan](DESIGN.md) · [Solver](solve.py) · [Paired summary](report.py) · [Loss and controls](../ridge_binding/README.md)

The joint accuracy implementation computes several solvers together.
This study runs each independently so that C4 pays for its four
steps and E pays for its own dense solve. Each starts from a fresh
memory and uses exactly the same prompt keys and proposed words.

## Four iterations cost more than the exact solve on CPU

[Timing tables](TABLES.md) · [Aggregate and checks](result.json) · [Loss comparison](../ridge_binding/TABLES.md)

The four-step implementation missed all three CPU criteria. With
the input lists and scoring head held fixed, C4 took 6.16% more
process CPU time through scoring than E. C4 was slower on every
history. Its paired wall-time ratio of 1.06177 was very similar.
Two steps were faster than E on all 64 histories and incurred
a larger penalty in the earlier loss comparison.

| Solver | Loss in nats | Correct of 16,384 | Median CPU ms | Median paired ratio to E | 95% interval |
|---|---:|---:|---:|---:|---:|
| C2 | 2.884830 | 7,838 | 32.917 | 0.83299 | 0.83173 to 0.83539 |
| C4 | 2.879740 | 7,857 | 41.976 | 1.06157 | 1.06043 to 1.06322 |
| E | 2.879262 | 7,860 | 39.490 | 1 | Reference |

Use E for the quality reference and C2 for the cheaper comparison.
C4's [numerical result](../ridge_binding/README.md) still holds.
This implementation gives no cost reason to replace E with C4.
C2's cost is descriptive. It cannot satisfy a criterion assigned to C4.

One numerical thread processed the same 64 familiar 16K histories
and 516,668 listed entries per path and repetition. Each trial built
a fresh prompt memory before 256 reads, writes and batched score
calculations. All 1,152 measurements completed in one session without
a restart. The other team paused its intensive CPU scorer for this
window. The host remained shared. The inputs, three signal columns
and forecasts matched the untimed references throughout. Two
reductions gave identical results. A separate count-based bootstrap
reproduced all 12 intervals and all 96 numerical checks exactly.

CPU time here excludes native model execution, projection of the
keys, candidate generation, base forecasting and input validation
outside the two cuts. The figures do not estimate full generation
speed or cost on a GPU. These measurements can change with the
matrix size, interpreter and numerical library.

To rebuild the table in this directory's parent, run

```sh
python -B -c 'import json
from ridge_cost.report import render
print(render(json.load(open("ridge_cost/result.json"))["clocks"]), end="")' \
  | cmp - ridge_cost/TABLES.md
```

## Generated checks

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
