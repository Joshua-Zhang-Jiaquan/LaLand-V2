# Tracking sparse continuations across predictions

`offset_filter.score(base, observed, rows)` consumes the same 256 aligned
FP64 neural losses, accepted IDs and candidate tuples as
[`suffix_cache.engine.score`](../suffix_cache/engine.py). It returns four
arrays of next-token negative log likelihoods in nats, the carried mass
and three boolean indicators. Each array has 256 entries.

The caller authenticates each row against the visible history before the
target. A row lists up to four previous successor positions, token IDs and
match lengths in newest-first order. The scorer has no absolute prefix
boundary or underlying prompt from which to authenticate those positions.
Use a fresh invocation per 256-ID episode. Slots 32, 64 and subsequent
neural block boundaries retain the state.

## Forecast and update

Let W contain the positions tied for the longest match. Let P be the neural
distribution and U the empirical distribution of W's tokens, counting
duplicates. The fallback Q averages P and U. Start with empty posterior
weights b. For each position i in W compute c(i) = 0.75 b(i−1) and sum
these weights to obtain C. Missing sources contribute zero.

| Output | Forecast before accepting the current ID |
|---|---|
| `offset` | (1−C) Q plus c(i) on each source i's token |
| `uniform` | (1−C) Q plus C U |
| `newest` | (1−C) Q plus C on the newest token among W |
| `strength` | Blend P with U using copy weight 1/2 for length four and 7/8 for longer matches |

Only after scoring y, replace b with the latest matching sources. Each
receives its **entire** sparse weight, c(i) + (1−C)/(2|W|), divided by
the probability of y under `offset`, including the neural contribution.
All other positions receive zero. The controls share this one trajectory.
An empty W returns P under every method and clears b.

`carry` records C. `split` means W has distinct token IDs. The flags
`changed_uniform` and `changed_newest` compare full forecasts to
`offset` before observing y. Because their common terms cancel, comparing
pooled carry weights per token suffices. The diagnostic uses exact ratios
of the represented floating-point weights to avoid rounding a duplicate
sum into a false difference. A change can leave the realized loss unchanged.

The filter uses up to four previous positions and masses, sharing the
existing neural prediction and sparse lookup. A gain over a constant copy
weight can come from changing overall confidence. The matched controls
isolate where the choice of source matters. These tests do not establish
serving latency or general reasoning ability.

## Generated checks

Run from `experiments/icml2027` with NumPy. The dense oracle rescans
visible prefixes, constructs every vocabulary probability and updates a
posterior over absolute source positions.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s offset_filter/tests -v
```
