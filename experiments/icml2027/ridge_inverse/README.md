# Correcting a streaming ridge inverse

[Study design and bound](DESIGN.md) · [Single reader](solve.py) · [Direct checks](reference.py) · [Paired report](report.py)

## Development decision

[Losses and intervals](TABLES.md) · [Evidence and verification](result.json) · [Prior cost measurement](../ridge_cost/README.md)

**I1 reproduced the direct solver's accuracy closely enough to time.**
The extra correction reduced the maximum error in the direction, but
it increased loss slightly compared with I0. Keeping the inverse state
and correcting the state are separate choices.

| Same E head with different reads | Nats per target | Correct of 16,384 |
|---|---:|---:|
| C2 · Two conjugate gradient steps | 2.884829673 | 7,838 |
| C4 · Four steps | 2.879740170 | 7,857 |
| E · Direct solve | 2.879261929 | 7,860 |
| I0 · Online inverse with fixed regularization | **2.879235212** | 7,860 |
| I1 · Online inverse with one correction | 2.879262058 | 7,860 |

The original flat F2 model at step 11,778 provided the same 16K
inputs in all cases. The 64 familiar histories each contributed the
last 256 next-token predictions. All five loss differences use one
family of simultaneous 95% intervals. The corrections below refer
only to these supplied continuations at one seed.

- I1 improved over C2 by 0.005568 nats [0.003341, 0.007794]
  and 22 correct predictions. It also beat C4 by 0.000478
  [0.000197, 0.000759].
- I1 incurred 1.29 × 10⁻⁷ nats more loss than E
  [2.58 × 10⁻⁸, 2.32 × 10⁻⁷]. The upper limit is far below
  the 0.0001 tolerance. Neither I0 nor I1 changed which targets
  were predicted correctly compared with E.
- I0 beat I1 by 0.00002685 nats [0.00000563, 0.00004806].
  This difference is small and does not establish that the prompt's
  regularization is best for other lengths. The separate requirement
  that the correction improve loss failed.

### Numerical verification

The maximum relative direction error against a direct solve decreased
from 1.12931% for I0 to 0.01395% for I1. All 16,384 reads of both
methods met their respective bounds. The largest absolute difference
from a separate implementation of each approximation was below
1.32 × 10⁻¹⁴ for directions and 4.18 × 10⁻¹⁴ for the 516,668
listed candidate triples. The three older score paths reproduced
their reference arrays. No observed loss was clipped. All 70 prefix
edits preserved the required outputs. Replaying each history and
repeating the reduction reproduced identical results. Independent
resampling reconciled all five estimates within 2 × 10⁻¹⁸.

This result permits a timing study at this prefix and continuation
length. It does not establish a speed improvement, a long-generation
bound or an advantage from using distant evidence. An inverse with a
fixed prompt regularizer can accumulate a much larger relative error
when the generated sequence approaches the length of that prompt.

### Check the public report

From `experiments/icml2027`, verify the source and input links, decision
and tables. Replaying predictions and resampling requires the private
inputs and scores.

~~~sh
python -B - <<'PY'
from pathlib import Path
import hashlib
import json
from ridge_inverse import report

d = Path("ridge_inverse")
r = json.loads((d/"result.json").read_text())
s = r["comparison"]
old = json.loads(Path("ridge_cost/result.json").read_text())
for name, pin in r["binding"]["sources"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == pin
assert r["binding"]["archive"] == old["records"]
assert r["binding"]["prior"] == old["binding"]
assert all(r[k] == old[k] for k in ("linked_targets", "panel_digest"))
v = r["verification"]
assert v["edits"] == 70 and v["prefix"] <= 1e-12
assert v["listed"] == old["entries"] and v["queries"] == 16384
for power, mode in enumerate(("I0", "I1"), 1):
    assert max(v[mode][k] for k in ("direction","signal","excess")) <= 1e-10
    assert v[mode]["relative"] <= (255 / 16128)**power + 1e-10
report.validate(s)
assert report.render(s).encode() == (d/"TABLES.md").read_bytes()
print(s["checks"])
PY
~~~

## Implementation

The exact solver scales a prefix Gram matrix by its current length.
A fixed initial regularizer instead allows us to update one inverse
with a rank-one write. I1 uses one additional read of that matrix
to correct for the change in length. The write is identical to I0.

```python
from ridge_inverse import reference, solve

paths = {m: solve.trace(x, words, ptr, ids, m, diagnose=True)
         for m in ("I0", "I1")}
checks = reference.verify(x, words, ptr, ids, paths)
```

The two inputs describing the sequence are FP64 normalized keys
`x` of shape (16,384, 64) and accepted int32 `words`. The int32
row pointer `ptr` has 257 entries. It indexes a flat int32 array
`ids` of proposed words. Use `diagnose=False` for one path during
inference. The function returns only its three-column signal matrix
in this mode. Candidate generation and the scoring head are unchanged
from the [fixed-head comparison](../ridge_binding/README.md).

From `experiments/icml2027`, run the generated checks with

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m pytest --import-mode=importlib -q -p no:cacheprovider ridge_inverse/tests
```

The generated checks include zero keys, a sharp error-bound example,
causal writes, separate direct solves and independent whole-history
resampling. They provide no measured language or timing advantage.
