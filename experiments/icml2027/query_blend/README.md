# One neural query and two probability readers

[Design and decision rules](DESIGN.md) · [Single-query baseline](../query_profile/README.md) · [Intact mixture](../mixture_transfer/README.md)

The two-reader forecast shares one F2 decoder. The choice of one or two internal neural queries can affect which observations the transferred reader retrieves. Compare both under the same fixed mixture weight. Keep separate the two exits of the external reader.

## Matched development result

[All 18 forecasts and 24 paired estimates](TABLES.md) · [Retrieved evidence](SUPPORT.md) · [Aggregate results and precision audit](result.json)

A single internal query preserves the fixed blend on this panel. The
second internal query changed the retrieved position set on 29.72% of
predictions. Its net target coverage gain was just **2 of 16,384**.
Only 12 predictions gained coverage and 10 lost it. Having a matching
word available does not establish that the reader used it.

| Decoder and reader | Loss in nats | Correct out of 16,384 |
|---|---:|---:|
| Single with contextual | 2.640210 | 8,258 |
| Single with Credit final alone | 2.721905 | 8,293 |
| Single with contextual and Plain final | 2.623993 | 8,325 |
| Single with contextual and Credit initial | 2.627416 | 8,310 |
| Single with contextual and Credit final | **2.621971** | **8,338** |
| Two internal queries with the same final Credit blend | 2.622000 | 8,340 |

The last row is the intact control. All blends mix 75% contextual and
25% transferred probability before selecting a word. Both modes share
the original flat F2 checkpoint at step 11,778 and the same external
heads at step 4,096. The 64 familiar 16K histories each contribute a
teacher-forced suffix of 256 tokens. These comparisons are paired within
histories and use simultaneous 95% intervals over 12 contrasts per metric.

- Single minus intact loss for the final Credit mixture was −0.000029
  [−0.000610, +0.000551]. The upper limit is below the registered
  0.001-nat margin. No gain from the second internal query is established.
- With one internal query, the final Credit blend improved loss by
  0.018239 [0.009150, 0.027329] over contextual alone and 0.099935
  [0.077817, 0.122052] over Credit alone. It gained 80 hits over
  contextual alone and reduced loss in all four domains. Both loss
  contrasts pass the 0.01 mean and positive joint lower-bound rule.
- Substituting Credit for Plain gained 0.002022 [0.000031, 0.004014].
  The second external read with Credit gained 0.005446 [0.002988,
  0.007903]. Each interval excludes zero. Neither point estimate reaches
  the registered 0.01-nat materiality threshold.

Prioritize the blend and test its cost. These data do not establish a
speedup from dropping the second query, a distinct benefit of training
credit assignment, or an improvement at 524K. The development panel was
already familiar when the design was written. The intervals condition
on one checkpoint and exclude variation across training runs.

### Numerical exception and full replay

The first pass stopped on history 47. A check required every individual
loss to be nonnegative even when the absolute mass discrepancy passed
the forecast check. Two initial, unblended forecasts across the completed
panel assigned slightly more than unit probability to their target.
The smallest loss was −7.65e−8. The largest absolute mass error was
3.14e−7 or less. Neither affected an initial mixture or final forecast.

After the stop, we [bounded the discrepancy](mass.py) by the measured
total mass error of each mode and history. We [kept the raw measurements](recorded.py)
and repeated the full loss analysis with negative values clamped to zero. This is a post-stop numerical amendment. No forecast, tie rule,
materiality threshold, training parameter or resample was changed.

The first 46 complete histories reproduced byte for byte on restart.
Replaying all 64 matched all saved records. The independent probability
calculation agreed on greedy decisions and differed by at most 8.02e−7
nats. Both future-change checks agreed through the intervention point.
The largest change to any of the 18 mean losses after clamping was
4.67e−12 nats. Neither affected path enters a registered loss contrast.
All 12 loss contrasts, simultaneous intervals and decisions were unchanged.
A separate frequency-based bootstrap reproduced both interval families.
Two reductions produced identical aggregate files. No token-level
records, weights or history identifiers are included.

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
