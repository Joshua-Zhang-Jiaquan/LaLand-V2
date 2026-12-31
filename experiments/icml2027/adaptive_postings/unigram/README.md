# Restore second unigram hits on bypass

This variant keeps the [original direct policy](../../one_index/README.md).
Each query proposes the newest eligible page for all 16 tokens and the two
newest distinct pages for all 15 adjacent pairs. It applies the same exact
weights, duplicate handling and fallback. The [adaptive gate](../README.md)
then assigns 16 more slots to one of two continuations.

- A bypass reads each unigram's runner-up. The ordered-segment bound is the
  exclusive page ID of that unigram's first hit. Absent hits have an empty
  interval. The prior table provides its second eligible page if it supplied
  the first hit, or its first eligible page if the current segment supplied
  the newest hit. Merging scores before fallback restores all 62 native ranks.
- An attempt reads eight novel anchor pairs at depth two. The second lane
  jumps over repeated events from the newest page. A missing runner-up can
  come from the prior table. At the first boundary, skip the visible page
  independently for each colliding bucket. A failed attempt retains the
  direct pair.

The gate is necessary for every successful original redirect. If min(F,R)
is at least two and exceeds S, then F is at least two and exceeds S, and the
anchor has at least two distinct eligible trigrams. Thus both selectors
agree on every attempt. Every bypass replaces the original direct ranking
with native. This makes it possible to isolate the effect of restoration
without a second bridge search.

## Work per query

| Count | Sorted segment only | Prior only | Both |
|---|---:|---:|---:|
| Admitted posting slots | 62 | 62 | 62 |
| Ordered searches | 47 | 0 | 47 |
| Ordinal gathers | 23 | 0 | 23 |
| Sorted event payloads | 62 | 0 | 62 |
| Prior index words | 0 | 62 | 62 |
| Raw ID pages per archive chunk | 65 | 65 | 65 |

A packed segment with an earlier index reads both sources before merging.
The counts include padded lanes. The mixed supplemental stage uses 16
searches and eight ordinal gathers when sorted events exist. Archive widths
are 1, 46, 2 and 16. Both comparison grids score the supplemental rows.
Writer costs are separate. Each sorted write event also consumes two sorted
payloads, one ordinal gather, and two prior words when the prior exists.
Search counts exclude implementation-dependent internal comparisons and
traffic. These counts cannot establish latency or GPU throughput.

## Matched replay

The new training adapter reuses the [frozen release checks and branch
metrics](../training.py). Its native shadow consumes an extra 62 diagnostic
slots. Compare `one_index_implied_hits` to the earlier training replay.
This is the hit count derived from the equivalence above. Relative to
that policy, `restoration_gain` and `restoration_loss` count newly recovered
and lost required-page hits. Relative to native, `failed_gain`, `failed_loss`,
`redirected_gain` and `redirected_loss` separate the two attempt outcomes.
The verifier reconciles both decompositions. Routing coverage alone does
not establish better language modeling.

From the repository root, use synthetic tests first. The second command
requires a verified training release.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest -q -p no:cacheprovider --import-mode=importlib experiments/icml2027/adaptive_postings/unigram/tests
python -B -m adaptive_postings.unigram.training --training-root "$TRAINING_ROOT"
```
