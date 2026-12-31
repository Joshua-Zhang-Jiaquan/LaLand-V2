# Adaptive allocation of 62 lexical postings

The opt-in `adaptive-postings-46-16-v1` reader uses the same clean 16-token pages,
lexical table, writer, corrected memory, and decoder as cycle four. It changes
how the final two historical pages are selected. The latest page remains visible
automatically. No label, role, target token, or learned gate is used for selection.

## Policy

1. Read two distinct historical postings for every query token and for each of
   its last seven adjacent pairs. Rank the 46 slots using native exact scores,
   duplicate suppression, recency and fallback. Keep the raw scores and call
   the provisional winners A and B.
2. Let F and S count distinct trigrams shared by the query with A and B
   respectively. A trigram in A is eligible if neither of its pairs occurs
   in the query. Attempt a chain only when both pages exist, F ≥ 2, F > S,
   and A has at least two distinct eligible trigrams.
3. Issue a single batched read for eight keys at depth two. On **bypass** use
   the first eight query pairs. Merge actual scores from both stages, suppress
   duplicate pages, then apply fallback. This reconstructs the native ranking
   including all 62 positions and padding. A restored pair may differ from the
   provisional pair.
4. On an **attempt** use the last eight positions of pairs in A absent from
   the query. Keep repeated positions and pad missing positions. Remove A, B
   and padding after the lookup. Select the remaining C with the greatest
   count R of distinct eligible trigrams shared with A, breaking ties by
   recency. **Redirect** B to C only when min(F, R) ≥ 2 and min(F, R) > S.
   A **failed** attempt retains the provisional ranking, which can differ from
   native. Only a verified winner may enter the direct shortlist.

## Controls and cost

`training.decide(x, pos, diagnostics)` returns native, provisional and final
pairs for aligned cuts in a batch of clean pages. Its native shadow incurs
another 62 slots and checks the full ranking on every bypass. The training
replay reports native and final under `lexical` and `conditional`, with
`direct46` as the provisional control. Each `X_over_Y` counts required-page
hits unique to X in that paired comparison. `changed` compares native and final
ordered pairs and splits into `changed_set` and `reordered_only`. It also splits
by branch. `restored` counts bypasses where the direct pair differed from
native. `attempted` equals `failed` plus `redirected`. Pair changes alone
cannot establish a language-model improvement.

The production-shaped selector calls `History.read` twice and gathers raw
page IDs at widths 1, 46, 2 and 16 per physical archive chunk. This is 65
page slots per query versus native's 63. Both branch arithmetic paths run on
the same 16 supplemental rows, including bypasses and unsuccessful attempts.
The lexical meter charges 62 candidate token/pair checks and 18 trigram
comparisons per position grid, plus query duplicate, novelty, distinctness,
and boundary collision checks. Counters describe logical work. They exclude
sort and reduction overhead, kernel timing, replays, and the common model.
A packed training lookup scores all boundaries. Clean commit uses the native
writer with ranking disabled.

`reader.view(net)` creates a frozen, shared-tensor intervention with a distinct
configuration identity. `text.paired(net, seq)` privately binds this reader
to the original common-prefix comparison. Neither changes the original module.
For linked evaluation use the explicit `attempted` and `redirected` diagnostics.
The provisional-to-final difference alone includes native restorations.

## Reproduction

Run from the repository root. Tests use only generated inputs and random tiny
CPU networks. The training replay is a separate command for a verified
training release.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest -q -p no:cacheprovider --import-mode=importlib experiments/icml2027/adaptive_postings/tests
python -B -m adaptive_postings.training --training-root "$TRAINING_ROOT"
```
