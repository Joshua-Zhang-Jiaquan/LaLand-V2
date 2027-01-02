# Let accepted words determine when to stop reading earlier passages

[Design and decisions](DESIGN.md) · [Original measurements](../passage_read/README.md) · [Prediction rule](mix.py) · [Independent check](evidence.py)

The [previous read](../passage_read/ordinary.md) helped words outside
the existing sparse predictions on ordinary histories. It cost loss on
words with a sparse increment. On the [packed histories](../passage_read/packed.md)
both groups lost. This test keeps each sparse increment intact. It uses
some of the probability mass assigned to the neural model to introduce
words from earlier passages.

A second change limits how much continued retrieval can cost. Before
each query, check whether a complete miss could take cumulative extra
loss above log(2) nats relative to the unchanged adaptive reader. If so,
use that reader alone for the rest of this suffix. This comparison
requires only the four weights available from previously accepted
words. A lookup has no access to the target being predicted.

The probability of the observed words under the unchanged reader divided
by their probability under the mixture can never exceed two. The
guarantee applies to each 256-token prediction suffix and its prefixes.
It cannot establish that the mixture helps. The opening index and the
original adaptive model still carry their full cost.

## Reproduction

From `experiments/icml2027`, use the original CPU environment and run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m pytest --import-mode=importlib -p no:cacheprovider -q \
  passage_trust/tests passage_read/tests vote_state/tests
```

Tests use generated histories and public control summaries. They check
the accepted prefix, an empty lookup, overlapping terms, the 41-query
cutoff under complete misses, numeric extremes and both paired layouts.

For a full development replay use the authenticated inputs and CPU
interpreter from [the previous study](../passage_read/README.md).
Keep the two existing sets of arguments and use `passage_trust.run`
as the module. Each run reproduces and verifies all bytes of its earlier
aggregate, then reports the new paired differences. Run each panel
twice in fresh processes. Use `python -B -m passage_trust.verify FILE`
on the aggregate to verify and produce its tables. A comparison of
logical lookup counts does not measure inference latency.
