# From one serial F2 emission to one bounded read

The adapter consumes an already computed [serial emission](../dual_greedy/f2.py).
It accepts no history, label, future ID, model or recorded score table. Create one
identity map per vocabulary and reuse it across requests. Each emission produces
a separate row. The caller controls the cursor and the two history indexes.

## Use

Run from `experiments/icml2027` with the import path below. For one local R
forecast, supply a live index, its matching pre-emission state, the fitted
transform and the four frozen weight vectors.

```python
from sketch_native import Adapter
from sketch_clock.rows import forecast

adapter = Adapter()  # shared across requests
# Per prediction, obtain one dual_greedy.Emission and the matching state.
row = adapter.project(emission)
key, _, _, (proposal, law) = forecast(
    local, state, row.native, transform, weights, "R", lambda phase: None)
native_id, adjusted_id = row.pred, int(law.pred[0])
y = next(accepted_ids)  # first read of this target
native_nll, score = row.observe(law, y)
local.append(y, key)
```

For a [combined forecast](../sketch_compose/README.md), pass the same
`row.native` to the lexical heads and the local reader. Complete the composition
before reading `y`, then call `row.observe(combined, y)`. The method checks a
single ranked law's native winner, reserved maximum, leading entries and listed
scores before validating the token. It returns a Python float in nats and a
`sketch_law.Score` with one-element arrays. It has no side effects. The caller
must append the same accepted ID once to the neural cursor and each active
index, using the original local code and a zero global lexical code.

## Probability and ordering

* `Projection(emission, V, (), 0.)` supplies the FP64 vocabulary denominator,
  gate and grouped valid pointer contributions for the serial control. It
  ignores masked padding and combines repeated IDs, including valid zero.
  Without a live copy channel it uses the vocabulary distribution alone.
  Compute one vector in the same subtraction order as the scalar scorer.
  Replace each addressed score with that scorer's exact total. Check finite
  log probabilities, unit mass to 2e-10, the native maximum and entropy in
  nats. Score tails directly in log space even when exponentiation underflows.
* Sort the leading 16 by descending native log probability and ascending ID
  on ties. Move the serial winner to the first slot under the existing
  `native_order` rule. Keep the sixteenth entry unmodified so that
  `sketch_law` can compare the strongest unlisted candidate with the adjusted
  listed entries. An empty lookup can still adjust the leading 15.
* The full `row.logp` and the leading entries remain FP64. Only the scores for
  gathering historical words are converted to FP32. A listed target must
  match its full score or its FP32 rounding. The accepted-token score always
  uses the full FP64 value. A mismatched listed score fails.
* The [archived parallel capture](../crossed_capture/README.md) supplies
  precomputed native fields from different prefix chunks, batched slot
  projections and its own pointer arithmetic and tied top-k selection.
  Matching field formats do not guarantee bitwise agreement with that path.
  The numerical control here is the serial [Projection](../dual_greedy/README.md).
  Check any independent archived comparison separately.

## Storage and generated fixtures

`Adapter()` uses 248,070 entries. Its read-only int32 identity map occupies
992,280 bytes. `row.native` contains uint32 top IDs and FP64 log probabilities
of shape (1,16), FP64 entropy of shape (1,), the shared rank vector and one
FP32 score per ID. Together with `row.logp` the new arrays occupy 2,977,040
bytes per row. Temporary FP64 probability and selection scratch, cutoff tie
indices, model logits, indexes and Python objects are separate. Include
projection, pointer normalization, entropy, top selection and observation
in a full request timing. The identity map contains every possible ID.
The caller must source nonleading candidates only from committed positions.
The sketch feature builder independently requires positive history counts.

For a generated smaller vocabulary use `Adapter(vocab=96)` or another width
in [16, 248070]. Direct `rows.forecast` accepts the resulting shorter lookup
tables. If a test harness requires full-width vectors, project at the true
width first, then supply a fixture-only view. Keep every ID below 96 and use
the original row for scoring.

```python
import numpy as np
identity = Adapter().identity
n = row.native  # from Adapter(96)
padded = n._replace(rank=identity, scores=np.pad(
    n.scores, (0, len(identity)-96), constant_values=np.finfo(np.float32).min))
```

Padding logits would change normalization and the leading set. The fixture
test verifies unchanged listed probabilities and scoring after lookup padding.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
nice -n 15 python -B -Werror -m unittest discover -s sketch_native/tests -v
```

These generated tests compare an independent dense mixture and per-ID serial
scores, including full pointer banks, malformed rows, ties, large offsets,
tails, both index bindings, L/S/F/R and composed greedy forecasts. They
require NumPy and a local C++17 compiler. They establish no trained quality
or end-to-end timing result.
