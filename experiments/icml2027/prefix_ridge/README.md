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

## Development result

[Paired estimates](TABLES.md) · [Aggregate result](result.json) · [Frozen training fits](registration.json) · [Training validation](training-validation.json)

**Retain O as the reference.** Two steps (T) improved on one step
(K) in 54 of 64 documents. Its gain of 0.005617 nats had a positive
simultaneous lower limit but fell short of the prespecified 0.010.
The exact solve E gave the lowest loss among these small corrections.
It was a diagnostic control. Its gain over O cleared 0.010, while its
gain over the equal-size calibration control D fell just short.

| Reader | Training-validation NLL | Development NLL | Development hits |
|---|---:|---:|---:|
| O, original one-update reader | 3.575647 | 2.891168 | 7,839 |
| D, existing features | 3.574641 | 2.888659 | 7,855 |
| K, one solver step | 3.573161 | 2.889286 | 7,842 |
| T, two solver steps | 3.571678 | 2.883669 | 7,843 |
| E, direct solve | 3.570418 | 2.879262 | 7,860 |
| A, T coefficients and one step | 3.573806 | 2.892983 | 7,834 |
| P, T with a shorter memory | 3.572693 | 2.886190 | 7,845 |
| X, full contextual reader | — | 2.640240 | 8,252 |

The two panels use different texts. Compare rows **within** a column.
Validation used 48 training-release histories with 12,288 targets.
Development used the 64 familiar F2 histories with 16,384 targets.
It includes the same four domains and the same suffixes as the
[original comparison](../competition/README.md).

| Change in scoring | Loss reduction | Joint 95% interval |
|---|---:|---:|
| O to T | +0.007500 | [+0.004119, +0.010881] |
| K to T | +0.005617 | [+0.003260, +0.007975] |
| A to T, same coefficients | +0.009315 | [+0.004470, +0.014160] |
| P to T, extra memory history | +0.002522 | [−0.001088, +0.006132] |
| O to E | +0.011907 | [+0.007223, +0.016591] |
| D to E | +0.009397 | [+0.005210, +0.013585] |
| T to E | +0.004407 | [+0.002540, +0.006273] |

The contrast with A isolates the extra iteration at fixed T
coefficients. The result against K also includes refitting. The
change from P to T alters **only** the new association memory, from
4K to 16K. Both retain the full model input and the same candidates.
Its interval crosses zero. These observations motivate checking
whether accurate matrix inversion preserves useful key-to-word
bindings. They cannot show a distant recall advantage or justify a
larger training run.

## Checks and numerical detail

All four 56-column designs had full column rank. Each fit started
from zero and repeated exactly on the same 192 training histories.
The validation and development passes each matched their full replays.
The original O and contextual X controls matched. All 70 development
prefix edits passed, the maximum discrepancy against the independent
subspace solver was below 5.4 × 10⁻¹⁵ and no reported target loss was
clipped. Rechecking the two sets of 12 simultaneous comparisons gave
a maximum difference below 6 × 10⁻¹⁷. The two reductions agreed byte
for byte.

A detail about the [matrix scaling](DESIGN.md) matters when a
projection is zero. The mean eigenvalue of the data term is the
number of nonzero keys divided by max(d, t). It reaches one for a
prefix of at least d keys when all are nonzero. Zero keys count in
the denominator. This clarifies the text without changing the solver.
The maximum observed additional storage for the full memory arrays
was 6,015,988 bytes on this panel. No service clock was measured.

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
