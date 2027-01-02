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

## The same reader helped at 16K and hurt at 524K

[Ordinary histories](ordinary.md) · [Packed histories](packed.md) · [Ordinary aggregate](ordinary.json) · [Packed aggregate](packed.json)

F2 at step 11,778 kept the same 4K neural window and predicted the same
final 256 tokens in each comparison. The additional lookup used the
first 12,288 or 258,048 tokens respectively. Each pair contributed both
directions of the opening exchange. Positive gains mean lower loss with
the added read.

| Reused development panel | Pairs | Adaptive NLL | With passages | Gain in nats | Joint 97.5% interval | Pairs improved |
|---|---:|---:|---:|---:|---:|---:|
| 16K ordinary | 120 | 3.260517 | 3.249642 | +0.010875 | [+0.006343, +0.015408] | 77 |
| 524K packed | 20 | 4.064642 | 4.067936 | −0.003294 | [−0.004070, −0.002519] | 0 |

**At 16K**, reading the matching passage halves beat rotating their
values by 0.003449 nats and using a partner's opening for the new
lookup by 0.014459. The gains against the recent crop and exchanged
opening were 0.074551 and 0.077822. All five comparisons survived
the joint bounds and removal of the three best pairs. Scoring the
four retrieved blocks equally came within 0.0001041 nats of weighting
by match strength. That difference remains unresolved.

The ordinary gain came from words without a positive increment in the
adaptive forecast. Their contribution was +0.018445, offset by −0.007570
on the remaining words. Both groups lost on the packed panel. The
groups are defined after scoring and cannot be used as a routing rule.

**At 524K**, the earlier opening ended at least 265,985 positions away.
All 20 pairs favored the unchanged adaptive forecast. The apparent
gains of 0.101593 over the recent crop and 0.090227 over full exchange
fell to −0.003738 and −0.016374 after trimming. Neither interval
excluded zero. The longer panel consists of concatenated texts.
The reader has no demonstrated benefit beyond 262,144 positions.

The additional read used four 128-token value blocks at every target.
Each panel reproduced byte for byte in two fresh processes. Independent
evidence calculations differed by less than 7 × 10⁻¹⁵ nats. These are
development measurements of a lexical retrieval mechanism. They do
not establish semantic reasoning, deployment speed or generalization
to new documents.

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
