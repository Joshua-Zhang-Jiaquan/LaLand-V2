# One neural query and two probability readers

[Design and decision rules](DESIGN.md) · [Single-query baseline](../query_profile/README.md) · [Intact mixture](../mixture_transfer/README.md)

The two-reader forecast shares one F2 decoder. The choice of one or two internal neural queries can affect which observations the transferred reader retrieves. Compare both under the same fixed mixture weight. Keep separate the two exits of the external reader.

## Recompute the summaries

From `experiments/icml2027` use Python with NumPy in one thread. Supply aligned costs and hits from authenticated forecasts in [the registered order](DESIGN.md).

```python
import json
from query_blend import VIEWS, summarize, validate, render

assert set(loss) == set(hit) == set(VIEWS)
result = summarize(loss, hit)
payload = json.dumps(result, sort_keys=True, allow_nan=False)
validate(json.loads(payload))
print(render(result))
```

Each key is a `(mode, path)` tuple. Modes are `single` and `intact`. Paths include `contextual`, `credit.initial`, `credit.final`, `plain.initial`, `plain.final` and each transferred path prefixed by `mix.`. The loss arrays have shape (64, 256) and FP64 values in nats. The corresponding hit arrays are Boolean. Resample entire histories and publish only the aggregate. The summary checker verifies level identities, signs, hit changes and joint decisions. Input authentication and prefix isolation must be checked upstream.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s query_blend/tests -v
```

The generated tests include a separate computation using per-document resampling frequencies. They check interactions, boundary decisions, constant effects, malformed inputs and inconsistencies in a saved summary. They do not estimate the effect of any trained head.
