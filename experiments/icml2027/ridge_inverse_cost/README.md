# What does it cost to keep an inverse?

[Decision rule and schedule](DESIGN.md) · [Previous numerical result](../ridge_inverse/README.md) · [Timing reducer](report.py)

Each history pairs four ways to read the same prepared keys. C2 takes
two conjugate gradient steps. I0 updates its inverse after each
prediction. I1 also corrects the readout once for the change in scale.
E solves a new system directly. I1 is the only primary timing candidate.

## Reproduce the summary

In `experiments/icml2027` with NumPy and the original CPU dependencies,
run the generated schedule and inference checks.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest --import-mode=importlib -q -p no:cacheprovider \
  ridge_inverse_cost/tests ridge_inverse/tests ridge_cost/tests
~~~

Use the following interface on 64 verified histories. The caller
must check the underlying corpus, model, predictions, code and
clock boundaries. Individual timings remain private.

~~~python
from ridge_inverse_cost import report

summary = report.summarize(records)
text = report.render(summary)
print(summary["checks"])
~~~

Each input record has integer `index` and eight `trials` in order.
Within trial `j`, supply four dictionaries in the precise order
`report.order(index, j)`. Each has the path name under `path` and two
arrays `cpu` and `wall`. Each array holds two positive, strictly
increasing integer timestamps relative to the start in nanoseconds.
The first covers the whole trace. The second includes final scoring.
All paired comparisons use the medians within histories. No individual
trial or execution position can independently qualify a reader.
