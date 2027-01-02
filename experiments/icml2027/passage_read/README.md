# Retrieval from the second half of an earlier passage

[Study design](DESIGN.md) · [Bounded index](index.py) · [Causal mixture](mix.py) · [Independent checks](reference.py) · [Earlier trust model](../vote_state/README.md)

Can distinctive terms at the start of a passage help predict words
in the next part? The reader stores which earlier blocks contained
each ID in their first 128 tokens. A query uses IDs from the current
history, excluding the most recent 16. A match proposes words from
the following 128 positions of the older block.

The primary comparison adds these words to an unchanged causal
prediction. Every candidate is available before scoring the next
token. After that token arrives, the model updates how much to
trust the passage vocabulary. One control preserves the same scores
and addresses and changes only the values. A second control searches
another opening while preserving the original adaptive forecast.

For the ordinary panel every new value comes from the first 12,288
positions of a 16K history. For the packed panel every new value
comes from the first 258,048 positions of a 524K history. Both
panels use the same 4K neural window as the earlier comparisons.

## Verification

From `experiments/icml2027` in the original CPU environment, run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m pytest --import-mode=importlib -p no:cacheprovider -q \
  passage_read/tests region_trust/tests vote_state/tests
```

Generated cases cover bounded lookups, exact rotations, independent
integer aggregation, arbitrary-precision evidence accumulation, both
sequence lengths, delayed queries and the two paired layouts.

Use the [earlier runner](../vote_state/README.md) in the authorized
development environment. Keep its input arguments and CPU interpreter
and change the module from `vote_state.run` to `passage_read.run`.
Run each panel twice in fresh processes. The runner checks the
published parent bytes, per-target base losses, query ages, retrieved
blocks and cumulative mixture likelihoods. It emits only aggregate
JSON. To validate and render the output, run
`python -B -m passage_read.verify FILE`. A full replay requires
the original development records.
