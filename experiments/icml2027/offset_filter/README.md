# Tracking sparse continuations across predictions

## Result on the frozen development data

**Do not promote the offset filter.** In the [predeclared comparison](DESIGN.md), F2 at step 8,834 scored 3.600035 nats per target with the 16K index. Tracking the earlier source increased loss by 0.000493 [0.000181, 0.000822] relative to assigning exactly the same carried mass uniformly across the winning positions. The matched F1 control had the same direction, +0.000482 [0.000165, 0.000813]. These results share documents and are not independent replications.

F2 carried some mass on 11,801 of 60,416 targets, yet only 397 predictions differed from uniform weighting after pooling token IDs. The observed token's loss changed by more than 1e−12 on 192. [A derivation and generated examples](IDENTITY.md) explain why unequal weights require a difference in earlier winning positions, through the four-posting limit or the 16-token match cap. Most continuations do not distinguish sources.

The strong length-based rule and putting all carried mass on the newest source both lost to the offset filter. The comparison with the simpler fixed half-copy expert was unresolved. First slots alone were worse than fixed by 0.01850 [0.00904, 0.02846]. These are pointwise, exploratory results on reused development documents. No decision about the architecture or long-context scaling follows. The [full tables](TABLES.md) include all controls at both lengths, the slot split, paired changes and sensitivity to domain omission.

Each reader used 59 documents in each of four domains and 256 targets per document. Both cache lengths had the same 16K neural probabilities. We revalidated the [entire previous comparison](../suffix_transfer/README.md), checked every posting with an independent scan, then scored all 944 arm, document and length combinations. Two full replays agreed byte for byte. No raw text, token IDs, model files or per-document predictions are included.

## Scoring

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

## Reproducing the results

From `experiments/icml2027`, use the standard library for the [aggregate](paired-8834.json) and table checks.

```sh
python -BS offset_filter/verify.py | cmp - offset_filter/TABLES.md
```

Run synthetic regressions with NumPy, PyTorch and pytest. The last command also requires the authenticated training workspace, the pilot development store and the original private probability archives for F1 and F2. The historical reader snapshot is isolated from the live host and uses one CPU thread.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider offset_filter/tests
python -B -c 'from historical_reader import launch; import sys; launch(["-m","offset_filter.run",*sys.argv[1:]])' \
  --root "$ROUND_FOUR" --pilot "$PILOT" --archive "$PRIVATE" | cmp - offset_filter/paired-8834.json
```
