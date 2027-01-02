# Repeated words in the bounded and contextual candidate lists

[Analysis plan](DESIGN.md) · [Prior decomposition](../sketch_trial/README.md#where-r-loses-to-contextual-memory) · [Paired contrasts](paired.py) · [Timing scope](../matched_increment/DESIGN.md)

## Which difference matters most?

[Contributions](SUPPORT.md) · [Simultaneous intervals](PAIRED.md) · [Verified aggregate](result.json) · [CPU times](../matched_increment/TIMING.md)

**Prioritize scoring the words already listed.** Of the 694 extra
correct repeated-word predictions from the full contextual reader X
versus the bounded second lookup R, 667 occurred when both readers
listed the target. A further 27 came when only X listed it. On
previously unseen words, X lost ten hits. The overall difference was
684 hits in favor of X.

| Repeated target | Positions | X loss advantage per target | Net hits for X |
|---|---:|---:|---:|
| Listed by both | 13,019 | +0.191778 | +667 |
| Only R | 69 | −0.002635 | 0 |
| Only X | 1,037 | +0.100926 | +27 |
| Neither | 1,019 | +0.052422 | 0 |

All contributions use the same 16,384-target denominator. The 15,144
repeated targets contributed 0.342491 nats. The remaining 1,240 first
occurrences contributed −0.025148 nats. The total was +0.317344
using unrounded contributions.

For R, the both-listed loss contribution exceeded the X-only
contribution by **0.090852 nats** [0.038133, 0.143572]. The analogous
hit difference was +3.9063 percentage points [2.7019, 5.1106].
For the single lookup S, the loss difference was +0.062849
[0.013403, 0.112294]. All intervals are simultaneous over the
registered family of 40 comparisons. Eight constant contrasts remain
descriptive. Independent resampling by document frequencies recovered
the estimated effects and interval bounds to within 2e−16.

This prioritizes a research direction on familiar data. The target
word's presence in both lists does not align the other candidates,
their features or the mass assigned to unlisted words. The
[projection test](../list_projection/DESIGN.md) asks what can be
retained if the bounded addresses stay fixed. It still uses the
full teacher for scoring.

## Reproduce the aggregate tables

~~~sh
cd experiments/icml2027
python -B - <<'PY'
from pathlib import Path
from hashlib import sha256
import json
import repeat_support as s
from repeat_support import paired
from matched_increment import render

root = Path("repeat_support")
body = (root / "result.json").read_bytes()
assert sha256(body).hexdigest() == "0867d390df1d50cd247c5031d0a17be63eb2e7893cfc7e34bbd23ec1c80c82d3"
data = json.loads(body)
assert s.render(data["groups"]) == (root / "SUPPORT.md").read_text()
assert paired.table(data["bands"]) == (root / "PAIRED.md").read_text()
assert render(data["clocks"]) == Path("matched_increment/TIMING.md").read_text()
PY
~~~

This diagnostic distinguishes two reasons to investigate the 694-hit deficit on repeated words. The correct word may be missing from the explicit candidates, or both readers may list it and assign it different probabilities. The split can set a development priority. It cannot measure the causal effect of making a word available.

The public reducers accept only the fixed dimensions, dtypes and reader keys. A real replay also requires the private source, chronology and forecast receipts. From `experiments/icml2027` run the generated examples and failure checks with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m unittest discover -s repeat_support/tests
```

The paired report uses one family of 40 effects. It includes every target in each denominator and reports accuracy changes in percentage points. The machine-readable paired fractions use units of one.
