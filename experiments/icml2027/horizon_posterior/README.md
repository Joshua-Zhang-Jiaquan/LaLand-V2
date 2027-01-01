# Causal horizon mixtures

The [registered design and proof](DESIGN.md) concern one 256-token suffix.
Use one initial state per history and intervention. Positions in the input
row are absolute. Verify posting identity and prefix provenance upstream.

```python
from horizon_posterior import NAMES, State

state = State()
for _ in range(256):
    row = index.lookup()
    forecast = state.predict(row)
    # Each mixture has log neural weight and sparse log increments.
    distributions = dict(zip(NAMES, forecast.mixtures, strict=True))
    token, neural_nll = observe_next()
    state, nll = forecast.observe(int(token), float(neural_nll))
    index.append(int(token))
    losses = dict(zip(NAMES, nll, strict=True))
```

The order is local, buffer, full, equal, global, conditional, final.
For a mixture m the probability of y is exp(m.neural) times P(y) plus
the exponentiated entry for y in m.extra, or zero extra if missing.
Use `m.loss(token, neural_nll)` for log-space scoring. Prediction leaves
the state untouched. The returned state advances the three shared children,
one global vector, one of the four conditional vectors and the final pair.

For a separate masked replay, retain the clipped lengths and absolute
positions. Use the masked row for both the forecasts and the bin.

```python
from dual_history import crop

masked = tuple((p + 258048, y, n) for p, y, n in crop(row, 258048))
```

Outer updates remove a common log scale to preserve relative evidence
when a neural score is very small. Calculations require finite representable
floating-point evidence. The guarantees apply in exact arithmetic. An
interior interval can exceed the bound when earlier observations have
already moved the posterior away from its best expert.

## Generated tests

From `experiments/icml2027`, run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s horizon_posterior/tests -v
```

The package reuses the existing crop, winner, distribution and log-mixture
helpers. Their modules import NumPy. The independent test oracle uses
rational sequence products on all 5,832 depth-three posting and outcome
paths. Other tests cover complete generated suffixes, original child
parity, the rebased control and very large neural losses. No checkpoint
or observed case is needed.
