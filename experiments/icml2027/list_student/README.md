# Can a small reader learn the full teacher's ranking?

[Registered experiment](DESIGN.md) · [Projection](targets.py) · [Fit](training.py) · [Paired analysis](report.py)

Assigning the contextual teacher's scores to repeated words on a
shortlist was promising in the [earlier diagnostic](../list_projection/README.md).
That calculation still needed the full teacher on every prediction.
This study trains the original 40-feature head using soft targets on
the same list. A calibration control allocates the same total
probability to the repeated words but preserves their native odds.
This separates the value of knowing **which** word to raise from a
change in the total assigned to repeats.

### Inputs

Use the [existing S search](../sketch_trial/README.md) with the
original transform. The teacher supplies probabilities over all
known words and an unseen pool during fitting. The student input
contains the original bounded candidate batch. Retain the original
native scores outside the adjusted list and normalize once. The
teacher's conditional ranking of unseen words never enters this fit.

A preflight restored the populated match features in the first
previously measured development history. All 1,606 populated
matches agreed at their input precision. Teacher slots, posterior,
remaining seen probabilities and native unseen mass matched exactly.
On the first training history all seven target changes preserved
the earlier forecast through the changed prediction. A type check
initially rejected a memory-mapped array. The adapter now copies
validated IDs to a contiguous signed 32-bit array. This check used
no parameter fitting. The full experiment is pending.

### Use

Start in `experiments/icml2027` with one numerical thread. Supply
the native dictionary in first-occurrence order and the four tables
returned by [assemble](../list_projection/align.py). Keep each
soft vector aligned to the list on which it was constructed.

```python
from list_student import targets, training
from sketch_law import predict

soft = targets.build(batch, dictionary, sizes, p, q, p_new, q_new)
fit = training.fit(batch, labels, native_logp, soft.teacher, 1e-4, 0.5)
if not fit.success:
    raise RuntimeError(fit.message)
forecast = predict(new_batch, fit.x)
```

The example shows the M objective. For the registered fit,
concatenate the 192 sparse training batches and soft vectors in
their original order before minimizing. Retain the dictionary and
teacher tables for one history at a time. Check the gradient at the
final coefficients and replay the fit. Do not use the returned
objective values to rank different target mixtures. Their constant
terms differ.

For the paired analysis call `report.summarize(loss, hit, groups)`
on all 64 histories. Use the registered seven keys with 64-by-256
arrays, FP64 nats and Boolean hits. Supply the previous-occurrence
labels only after forming the forecasts. Independent resampling is
required before interpreting the report.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=. python -B -m pytest --import-mode=importlib -q -p no:cacheprovider list_student/tests
```
