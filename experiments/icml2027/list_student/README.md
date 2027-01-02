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

## Result on the familiar 16K histories

[Fit record](registration.json) · [Training validation](training-validation.json) · [Paired estimates](TABLES.md) · [Aggregate evidence](result.json)

**Keep the [one-update reader O](../competition/README.md) as the
low-cost reference.** At fixed capacity, teaching the 40-feature
linear reader which repeats to prefer recovered the loss incurred
by smoothing toward the native scores. It did not improve on training
with hard labels alone. The two readers tied on total correct
predictions, with 29 corrections and 29 regressions.

| Training signal or earlier reader | Validation loss | Validation correct | Development loss | Development correct |
|---|---:|---:|---:|---:|
| S · Hard labels | 3.626068 | 4,706 | 2.963880 | 7,586 |
| N · Half native | 3.659758 | 4,550 | 3.045638 | 7,248 |
| A · Half repeat-mass control | 3.657264 | 4,557 | 3.040005 | 7,260 |
| M · Half teacher with individual scores | 3.627131 | 4,697 | 2.964253 | 7,586 |
| Q · Teacher alone | 3.628582 | 4,688 | 2.965059 | 7,587 |
| O · Earlier one-update reader | — | — | 2.891168 | 7,839 |
| X · Full contextual reader | — | — | 2.640240 | 8,252 |

Each cell is a mean in nats or a count. The 48 training-validation
histories supplied 12,288 targets. The 64 development histories supplied
16,384 different targets. The blanks indicate controls reused only for
development in this comparison. Compare readers within a panel.

### What transferred?

On the development histories, M reduced loss by 0.075752 nats
[0.044879, 0.106625] against A and by 0.081385 [0.048108, 0.114661]
against N. The same amount of probability on repeated candidates can
train very different readers depending on how it is distributed. But
the reduction against S was −0.000373 [−0.000994, +0.000247], far
short of the required +0.010. O beat M on 62 of 64 histories by
0.073085 on average. The teacher remains 0.324014 ahead of M.

The 946 targets whose last match was more than 4,096 tokens back
contributed −0.000547 [−0.000723, −0.000370] to S minus M, averaged
over all 16,384 targets. This is a retrospective partition of the loss.
It cannot establish how far either reader looked back.

All 11 intervals use one simultaneous 95% procedure. The earlier
[projection](../list_projection/README.md) assigned teacher scores
at read time. Soft supervision during training did not reproduce that
benefit. This result concerns the specified features, loss and fit
on familiar texts at one seed. It gives no basis to rule out a
richer state or to claim performance at a longer length.

### Checks

Both runs reconstructed the same teacher targets over 49,152 fitting
positions. Every fit converged and reproduced its coefficients. The
two validation reports agreed before development scoring. The saved
S losses and greedy outcomes were reproduced exactly. All 54 validation
edits and 70 development edits preserved earlier forecasts through the
changed prediction. The 64 development records replayed exactly, and
an independent implementation reproduced the paired estimates to
within 2 × 10⁻¹⁶. No target losses were clipped on either scored panel.

From `experiments/icml2027`, check the input links, decisions and table
below. Recreating the original resamples and scores requires the
private histories, recorded forecasts and frozen heads.

~~~sh
python -B - <<'PY'
from hashlib import sha256
import json
from pathlib import Path
from list_student import report
d = Path("list_student")
read = lambda p: json.loads(p.read_text())
digest = lambda p: sha256(p.read_bytes()).hexdigest()
a = read(d/"registration.json")
v = read(d/"training-validation.json")
r = read(d/"result.json")
p = Path("prefix_ridge/result.json")
s, h = r["comparison"], r["binding"]
assert h["registration"] == v["source"]["registration"] == digest(d/"registration.json")
assert h["training_validation"] == digest(d/"training-validation.json")
assert h["prior"] == digest(p)
assert h["panel"] == r["panel_digest"] == read(p)["panel_digest"]
assert h["suffix"] == r["linked_targets"] == read(p)["linked_targets"]
assert h["design"] == digest(d/"DESIGN.md")
assert all(digest(Path(name)) == key for name, key in a["targets"]["sources"].items())
assert a["arms"] == list(report.PATHS[:5])
assert set(v["levels"]) == set(h["weights"]) == set(a["details"]) == set(a["arms"])
assert all(a["details"][k]["coefficients"] == h["weights"][k] for k in a["arms"])
assert all(row["status"] == 0 and row["positions"] == 49152 for row in a["details"].values())
assert v["source"]["documents"] == 48 and v["source"]["positions"] == 12288
assert v["changes"] == 54 and v["maximum"] <= 1e-12
assert r["verification"]["edits"] == 70 and r["verification"]["worst"] <= 1e-12
report.validate(s)
assert report.render(s).encode() == (d/"TABLES.md").read_bytes()
print(s["checks"])
PY
~~~

## Inputs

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
