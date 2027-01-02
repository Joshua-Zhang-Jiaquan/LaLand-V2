# Can an extra linear solve step improve a bounded memory?

[Design and decision rule](DESIGN.md) · [Streaming state](__init__.py) · [Direct oracle](reference.py) · [Scoring](scoring.py) · [Panel](panel.py) · [Paired inference](report.py)

The [teacher projection](../list_projection/README.md) closed
61.60% of the single-search loss gap on familiar histories when the
full teacher provided the scores. This study asks how much a reader
can learn using only its own earlier prediction states and accepted
words. Its central comparison holds the candidate list, number of
learned parameters and feature definitions fixed. One extra
conjugate gradient iteration allows a change of direction. There is
no second lookup.

## Cost of the proposed memory

With d coordinates, m distinct-token slots and vocabulary size V, the
additional persistent FP64 arrays occupy 8d² + (16d + 4)m + 4V bytes.
The two vectors for each word store its sum and its last preceding key.
The matrix stores a sum of outer products. The two integer arrays
store counts and the token-to-slot map.

For d = 64 and V = 248,070 the additional arrays are at most 17.04 MiB
with 16,384 slots and 244.18 MiB with one slot per vocabulary item.
Batch prefill reserves the number of different prompt words plus
room for the scored suffix, capped at V. This is an array count,
excluding inputs, the original reader, transient allocations, weights
and runtime overhead. A memory bound alone says nothing about speed.

One write costs O(d²), including a single outer product. With a given
list of k unique candidates and a fixed number of refinements, a read
uses O(d² + kd) arithmetic, plus the reference API's duplicate check
by sorting k IDs. The dense solve control costs O(d³ + kd).
For fixed geometry and list size, the streaming reader's work grows
linearly with the number of tokens. The offline comparison builds
several counterfactual paths, including a dense solve, for each token.
It is unsuitable as an implementation timing.

## Reproduction

Use one thread, NumPy, SciPy and the C++ compiler required by the
[bounded index](../sketch_index/README.md). Run from
`experiments/icml2027`.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=. python -B -m pytest --import-mode=importlib -q -p no:cacheprovider prefix_ridge/tests
~~~

The generated tests include a 16K history, a change to the accepted
word and all later evidence, numerical derivatives, a vocabulary
small enough to enumerate, and the independent projected solve.
On the full experiment authenticate the inputs from the
[earlier training run](../competition/README.md). Retain every
original suffix label and preserve the calibrated native tail.

~~~python
from prefix_ridge import panel, scoring, report
from sketch_trial.addresses import labels

# transform and theta are the frozen S transform and weights.
# once is the 1,168-component O fit.
p = panel.prepare(words, states, native, transform, theta, once,
                  crop=False, check=125)
y, lp = labels(words, native)
row = scoring.Examples.observed(p.base, p.matrix("T"), y, lp)

# For this arm, collect rows for the 192 fitting histories in order.
problem = scoring.Examples.join(training_rows)
rank = scoring.design_rank(problem.x)
coef = problem.fit().x
~~~

Run each fit twice and compare digests. Share T's weights with A and
P. Score the 48 training-validation histories, then freeze the four
fits and their records before reading the development panel. For
each of the 64 aligned histories, change a later input and compare
the unchanged portion of each prediction, including the edited
position before accepting its token. Preserve all arrays privately.

~~~python
p = panel.prepare(words, states, native, transform, theta, once, check=125)
forecasts = p.forecasts(weights)  # Four coefficient vectors keyed by D, K, T and E
y, lp = labels(words, native)
observations = {k: f.observe(y, lp) for k, f in forecasts.items()}
~~~

Check O against its archived values, then add X from the exact same
target sequence. Supply all eight paths to `report.summarize(loss, hit)`
as dictionaries of 64 × 256 FP64 loss and Boolean correctness matrices
in the original order. Regenerate the table with `report.render(summary)`.
The paper and aggregate may contain only grouped measurements.
