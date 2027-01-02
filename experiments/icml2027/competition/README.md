# Reusing sparse candidates for a second update

[Protocol](DESIGN.md) · [Scoring and gradient](./__init__.py) · [Optimizer](training.py) · [Paired estimates](../competition_report/__init__.py)

A 16-dimensional vector summarizes the words on offer at the current
position. Their predicted probabilities supply the weights. There is
no persistent state beyond the existing S index. The residual vocabulary
contributes a zero vector and keeps its original conditional distribution.
A confident prediction and a diffuse one can therefore yield different
summaries even if the listed words have similar features.

## Training

Use NumPy with one numerical thread. From `experiments/icml2027` obtain
the frozen S coefficients as a contiguous 40-vector in FP64. Supply an
authenticated `fetch(i)` that returns the S [training row](../sketch_trial/training.py)
from the matching [shard](../sketch_shards/README.md) for index i.
Authenticate the same transform and source manifest as the original fit.

~~~python
from competition import predict, training

state = training.start("update")
for _ in range(training.EPOCHS):
    state, metrics = training.epoch(state, theta, fetch)
    save_private(state, metrics)
~~~

The caller persists full epochs only. Bind the inputs, source, mode,
step, parameter vector and both moments. Chain the recorded state digests
and verify the order on recovery. Replay the last epoch from its parent.
Repeat independently for `"once"` and `"fixed"` from the same initialization.
The optimizer averages gradients in document order within each update.
All 192 fitting documents contribute exactly 256 labels per epoch.
No coefficient, document, checkpoint or prediction needs to be published.

The final loss differentiates through both transitions. In the refreshed
mode, a change to a first-step score also changes the pool in the second
step. Its derivative multiplies each listed probability by the difference
between the candidate's contribution and the pool's contribution. Using
an average conditional on being listed would drop the unlisted mass and
give a different gradient.

## Applying the head

~~~python
forecast = predict(batch, theta, state.params, state.mode)
observed = forecast.observe(labels, target_log_probability)
~~~

Pass the original [sparse batch](../sketch_law/README.md) with a reserved
unlisted competitor for evaluation. Provide labels only after computing
the forecast. The batched scorer groups whole positions for temporary
storage. It never combines candidates from different forecasts. The
first matrix-vector product uses the original S block layout, which may
have [last-bit differences](../sketch_layout/README.md) on repacking.
Keep the original layout for scored comparisons.

One update uses a projection with 640 multiply-accumulates per listed
candidate. Each transition then uses 256 for the candidate state, 16 for
the readout, 16 for weighted accumulation per candidate and 256 per query
for the pooled projection. These counts exclude the frozen scorer,
normalization, nonlinear operations and memory traffic. At maximum width
79, two transitions add at most **96,576** multiply-accumulates per query
under this convention. This calculation is separate from measured time.

After verifying aligned labels, supply eight FP64 loss matrices and eight
Boolean hit matrices with shape (64, 256) to
`competition_report.summarize(loss, hit)`. Each set is keyed by S, R, X,
O, F, U, A and B as defined in the [protocol](DESIGN.md). The renderer
rechecks the aggregate digest, levels, intervals, domain counts, changes
in correctness and decisions. Preserve a separate external receipt for
the aggregate. These checks cannot authenticate a data source.

## Generated checks

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s competition/tests -v
python -B -m unittest discover -s competition_report/tests -v
~~~

An independent dense calculation checks all 1,168 partial derivatives
in each mode. Other fixtures exercise empty lists, mass repair, ties,
row isolation, fixed versus refreshed pooling, optimizer replay and a
second calculation of the paired intervals. Generated checks establish
implementation behavior only.
