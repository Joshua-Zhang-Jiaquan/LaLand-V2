# One neural query and two probability readers

[Design and decision rules](DESIGN.md) · [Single-query baseline](../query_profile/README.md) · [Intact mixture](../mixture_transfer/README.md)

The two-reader forecast shares one F2 decoder. The choice of one or two internal neural queries can affect which observations the transferred reader retrieves. Compare both under the same fixed mixture weight. Keep separate the two exits of the external reader.

## Independent probability calculation

[The probability oracle](forecast.py) reconstructs likelihood and top one without materializing every vocabulary entry. Feed it the same conditional model and transferred proposals as the main calculation. Use [the paired support check](../query_support/README.md) after both modes have supplied their forecasts.

```python
from query_blend.forecast import assess

check = assess(native, ids, rest, peak, top, words, scale, position, valid,
               probs, label, fresh, base, gold)
loss, hit = check["mix"]
```

- `native` gives unconditional probabilities for the already observed words listed in ordinal order by `ids`. Later words have zero probability in those columns until committed. Each unseen group has total native mass `rest`, maximum native word probability `peak` and corresponding ID `top`.
- `words` gives contextual probabilities for known words. `scale` multiplies all native probabilities within each unseen group. The operation preserves the ranking within a group.
- `probs` puts its first weight on the full native forecast and its remaining weights on copy proposals. For this function `position` contains **vocabulary ordinals**, after converting the earlier sequence positions. Invalid entries under `valid` must have zero weight. Several proposals may copy the same word. The independent calculation sums those weights by ordinal.
- `gold` is the target ID and `base` its native probability. Exactly one of its known ordinal `label` or unseen group `fresh` is nonnegative. The inactive index must be −1. The function returns loss and hit arrays for `contextual`, `sparse` and `mix`. It checks each probability total to within 0.000005 without renormalizing. A zero target probability yields infinite loss and cannot enter the paired reduction.

For an unseen group with multiplier s and sparse native weight p, the mixture multiplier is 0.75s + 0.25p. It therefore suffices to compare the largest rescaled unseen word in each group with all known words. Resolve exact ties by the [registered rule](DESIGN.md). The generated tests also compare the grouped calculation against an explicitly expanded vocabulary.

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
