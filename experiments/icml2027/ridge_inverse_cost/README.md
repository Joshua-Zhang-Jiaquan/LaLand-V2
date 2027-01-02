# What does it cost to keep an inverse?

[Decision rule and schedule](DESIGN.md) · [Previous numerical result](../ridge_inverse/README.md) · [Timing reducer](report.py)

Each history pairs four ways to read the same prepared keys. C2 takes
two conjugate gradient steps. I0 updates its inverse after each
prediction. I1 also corrects the readout once for the change in scale.
E solves a new system directly. I1 is the only primary timing candidate.

## Result for the prepared 16K request

[All times and ratios](TABLES.md) · [Aggregate and source checks](result.json) · [Loss comparison](../ridge_inverse/TABLES.md)

**The corrected inverse I1 passed the CPU timing criterion.** Compared
with the direct solver the median paired saving in CPU time through
scoring was 21.46%. The prior excess loss was 0.000000129
nats per target. The simpler I0 was fastest in this run, and the
extra correction was unnecessary for accuracy on these short suffixes.
Use I0 as a candidate for measuring the complete path. Keep I1 when
matching the direct solver's direction is important.

| Reader | CPU through trace, ms | CPU through score, ms | Paired score time vs E | 95% interval | Faster than E |
|---|---:|---:|---:|---:|---:|
| E | 36.283 | 39.798 | 1 | — | — |
| C2 | 29.729 | 33.067 | 0.831778 | [0.829700, 0.836242] | 64/64 |
| I0 | 27.058 | **30.470** | 0.768421 | [0.765327, 0.770200] | 64/64 |
| I1 | 27.779 | 31.223 | **0.785423** | [0.783523, 0.788887] | 64/64 |

Computing the ratios within histories before taking the median gives
slightly different results from dividing the displayed medians. The
primary I1/E ratio lies below 0.90 and its upper limit is below 1.
In descriptive comparisons I1 took 5.68% less time than C2 and 2.33%
more time than I0. CPU and wall measurements agree closely. Only the
I1/E CPU comparison through scoring decides this test.

The original F2 model at step 11,778 supplied the same 64 development
histories as the loss comparison. All 2,048 timed requests initialized
a fresh memory with 16,128 keys, then scored 256 positions. The two
clocks include the prompt inverse where applicable, every read and
write, and the batched E readout at the second cut. The neural forward
pass, projection of keys, candidate generation and O base forecast
are outside both clocks. The savings cannot be attributed to the
entire model. A longer generated suffix could alter the numerical
error of either inverse and a different implementation could alter
the cost ordering. No GPU speedup is implied.

The preflight and all timed calls matched their reference arrays.
There were no interrupted histories. Two reductions reproduced
identical output bytes. A separate rank calculation verified 168
values including all 24 intervals with no observed numerical difference.
The intervals reflect variation over familiar histories in this one
session. Individual clock samples and per-history predictions remain
private.

### Verify the public record

From `experiments/icml2027`, check the source and history links and
rebuild the table.

~~~sh
python -B - <<'PY'
from hashlib import sha256
from pathlib import Path
import json
from ridge_inverse_cost import report

d = Path("ridge_inverse_cost")
body = json.loads((d/"result.json").read_text())
ref = json.loads(Path("ridge_inverse/result.json").read_text())
b = body["binding"]
for file, stamp in b["sources"].items():
    assert sha256(Path(file).read_bytes()).hexdigest() == stamp
assert b["history"] == ref["records"] and b["previous"] == ref["binding"]
assert body["panel_digest"] == b["panel"] == ref["panel_digest"]
assert body["linked_targets"] == b["suffix"] == ref["linked_targets"]
assert body["entries"] == ref["verification"]["listed"] == 516668
s = body["clocks"]
assert s["documents"] * s["repetitions"] * len(b["paths"]) == 2048
assert body["verification"]["verified"] == 168
assert body["verification"]["intervals"] == 24
report.validate(s)
assert report.render(s).encode() == (d/"TABLES.md").read_bytes()
print(s["checks"])
PY
~~~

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
