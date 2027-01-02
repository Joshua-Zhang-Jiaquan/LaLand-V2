# Reusing sparse candidates for a second update

[Protocol](DESIGN.md) · [Scoring and gradient](./__init__.py) · [Optimizer](training.py) · [Paired estimates](../competition_report/__init__.py)

A 16-dimensional vector summarizes the words on offer at the current
position. Their predicted probabilities supply the weights. There is
no persistent state beyond the existing S index. The residual vocabulary
contributes a zero vector and keeps its original conditional distribution.
A confident prediction and a diffuse one can therefore yield different
summaries even if the listed words have similar features.

## Decision on the ordinary 16K histories

[Training record](registration.json) · [Training validation](training-validation.json) · [Paired outcomes](TABLES.md) · [Aggregate](result.json)

**Use the one-update scorer as the low-cost starting point.** With
the same 64-slot search, it recovered 94.04% of the observed loss
improvement of the two-update scorer with refreshed probabilities.
The additional 0.004605 nats from the second update was positive
on this panel. Its simultaneous interval lay below the prespecified
0.01-nat threshold for promotion. No measured deployment speedup
follows from an update count.

| Reader | Loss in nats | Correct of 16,384 | Gain from S |
|---|---:|---:|---:|
| S, original linear scores | 2.963880 | 7,586 | — |
| O, one update | 2.891168 | 7,839 | 0.072711 |
| F, two updates with fixed pool | 2.892202 | 7,853 | 0.071678 |
| U, two updates with refreshed pool | 2.886564 | 7,851 | 0.077316 |
| R, previous second lookup | 2.957583 | 7,568 | 0.006297 |
| X, full contextual reader | 2.640240 | 8,252 | 0.323640 |

Each gain is computed before rounding. O, F and U use 1,168 learned
parameters each. The same S candidates and native distribution are
available to all three. R can access 96 postings. X is a separate
system with a different budget.

### What did the second update add?

| Reference for U | Mean loss reduction | Simultaneous 95% | Net hits |
|---|---:|---:|---:|
| O, separately trained | +0.004605 | [0.001460, 0.007750] | +12 |
| F, separately trained | +0.005638 | [0.002071, 0.009206] | −2 |
| A, stop U after one update | +0.338503 | [0.296163, 0.380843] | +779 |
| B, keep U's first pool | +0.019686 | [0.011175, 0.028196] | +6 |
| R, earlier corrected search | +0.071020 | [0.048979, 0.093061] | +283 |
| X, full contextual reader | −0.246324 | [−0.289617, −0.203031] | −401 |

A and B use the weights learned for U. Their deficits show dependence
on the schedule used to train U. A separately trained one-update model
does much better than exiting U early. The comparison against O answers
whether training a second step is worth pursuing under this protocol.
The comparison against F isolates refreshing the probabilities at
the same depth and parameter count. Neither clears the 0.01 threshold.
The hit differences against O, F and B remain uncertain.

O beat S on 62 of 64 histories, gained 253 hits in total and lowered
average loss in each domain. The gain was 0.072711 nats with a
simultaneous interval [0.052427, 0.092996]. The gap to X is still
substantial. Test whether a better target distribution on these same
addresses can close it in the [separate projection study](../list_projection/DESIGN.md).

### Execution and verification

* Fit all three schedules from the same initialization, seed 42, with
  a frozen flat F2 step 11,778. Each epoch used 192 training histories
  with 49,152 suffix targets and 1,631,569 candidate entries, in the
  same order across arms. Each fit took 32 epochs and 1,536 AdamW updates.
  The epochs revisit those targets. The 48 training-validation histories
  were excluded from optimization. No checkpoint was selected on them.
* After the last fit, an inherited log parser rejected indices above
  63. Only the fit-log reader was extended to accept exactly 96 saved
  records. We verified hashes and state transitions, then recomputed the
  final 48 updates per arm from the epoch-31 states. All parameters,
  AdamW moments and training diagnostics replayed identically. No model
  changed during recovery. The parser adapter SHA-256 was
  `e49a3e4fa90b87f96380574c314d8600c3ab7328aaf5002fe2071d404c1d300d`.
* Both scoring passes agreed on every training-validation and development
  record. The development run checked 42,300 prefix comparisons under
  70 mutations, with zero discrepancy. The largest normalization error
  was below 9e−16. No forecast loss needed clipping. The 20 paired
  intervals agreed with an independent frequency-based resampling
  calculation to within 3e−16. Reducing the authenticated records twice
  produced identical outputs.

The 64 development histories have informed other designs. The intervals
measure variation across these histories. The update runs inside a
single forecast with the same candidates at both steps. This experiment
does not measure distant evidence use, a new backbone or a new seed.

### Reproduce the checks from the published aggregates

~~~sh
cd experiments/icml2027
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=. python -B -m competition.check_result
~~~

The [verifier](check_result.py) reconstructs the schedule, initial
values, contrast means, simultaneous bounds from reported standard
deviations and critical values, decisions and table bytes. It checks
all 96 epoch records and the four aggregate digests. The underlying
resampling distributions and exact parameter replay require private
records.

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
