# What can a reader learn from token equality alone?

[Study design](DESIGN.md) · [Aggregate counts](evidence.json) · [Public checks](review.py) · [Preceding intervention](../../../results/icml2027/screens/POSITION.md)

**On 3,060 of 3,433 eligible training questions, the four placements are indistinguishable even with every equality relation on the selected pages and query.** Relabeling the IDs is enough to turn each view into another. A deterministic reader that respects that symmetry can follow the correct answer in at most one of the four views for these questions.

We counted distinguishable placements in the same training packet, without generating new predictions. The question was whether using within-page repetitions, which the frozen address function ignores, could solve the observed failure.

## Ceilings on recovery of the original target

Each row is a different restriction on the reader. A ceiling is a limit from the information available to that class of reader. It does not estimate the accuracy of a fitted model.

| Available information | D=1 | D=2 | D=3 | D=4 | Four views, at most | Two views, at most |
|---|---:|---:|---:|---:|---:|---:|
| Frozen address weights | 3,433 | 0 | 0 | 0 | 3,433 / 13,732 (25.00%) | 3,433 / 6,866 (50.00%) |
| Previous occurrence flags on the answer page | 3,067 | 35 | 164 | 167 | 4,297 / 13,732 (31.29%) | 3,780 / 6,866 (55.05%) |
| All equality relations on the answer page | 3,067 | 0 | 0 | 366 | 4,531 / 13,732 (33.00%) | 3,799 / 6,866 (55.33%) |
| Query and selected support | 3,060 | 3 | 1 | 369 | 4,545 / 13,732 (33.10%) | 3,806 / 6,866 (55.43%) |
| Query and both raw retrieved pages | 2,837 | 30 | 22 | 544 | 5,139 / 13,732 (37.42%) | 4,029 / 6,866 (58.68%) |

D is the number of distinguishable patterns among four views of one question. The histograms use all four views, including the original. The two-view column uses a separate count for just 0 and +1. Both populations contain the same 3,433 questions from 796 packed rows. For each question there can be at most D correct answers across its views under the corresponding restriction. Summing D and retaining failures and abstentions in the denominator gives each bound. The frozen row follows from the [previous proof](../position_control/DESIGN.md). It attained its ceiling with a perfect unfiltered original score and zero on displaced targets.

Among 210 eligible first queries, 190 were indistinguishable on retained support and 178 even on the raw pair. No arithmetic question qualified. All groups and histograms, including the empty cells, are in the aggregate. Each `movable` field counts questions with multiple distinguishable patterns. Every eligible target physically moves.

## Why the limit holds

Fix the query and positions. Represent each tuple of IDs by the index of the first occurrence of each ID. Keep missing positions fixed. Two tuples have the same representation exactly when the observed IDs can be put in bijection, position for position. Any such mapping extends to a vocabulary permutation. We checked each pair by first-occurrence indices, full equality matrices and explicit forward and inverse maps.

For the last two rows the deterministic reader must obey `R(πx, a) = πR(x, a)` for every vocabulary permutation π, with the **same** auxiliary input a. Abstentions are fixed by π. Within a class of equal patterns the unique first target ID moves to a different location, so the corresponding renaming changes that ID. A correct output in one view cannot remain correct in another view of that class. Extra loops or additional layers using only this information cannot remove the symmetry.

For the two page-local rows, assume nonnegative weights pooled by ID and a unique winning ID. A correct first target requires the greatest individual weight on its page, strictly. If that within-page ranking is fixed for the same cue, only one location in that class can win. The flags indicate which IDs already occurred earlier on the same page. Both local cues distinguish more than one pattern on 366 questions. Full equality distinguishes more placements within those questions.

## Implication for the next model

The selected-support bound leaves at most 8.10 percentage points above the observed 25.00% across equally weighted views. An unchanged position, age or scalar confidence feature cannot resolve an indistinguishable class. A prefix summary keyed by token ID could distinguish positions even if the summary stays unchanged during a local edit. Its symmetry would involve renaming the summary too. Learned token embeddings and cached neural keys or values can also supply different information. The result supports testing such additional information while holding the retrieved pages and compute budget fixed.

These are training-only, constructed edits which can alter the meaning of the original record. Following the original ID sequence does not necessarily recover the intended meaning of the edited record. We have no new language loss, genuine retrieval score, long-context task result or reason to change the campaign ranking.

## Reproduction

From `experiments/icml2027` the public check and 15 tests use the Python standard library.

```sh
python -S -m placement_bound.review
python -S -m unittest discover -s placement_bound/tests -q
```

For owner replay use the training environment, approved root `DATA`, selector `SEL` and an empty private output directory `OUT` as in [the preceding study](../position_control/README.md). Only the selector is applied. The frozen reader, copy gate and language model make no predictions. The inputs and denominators must match the preceding aggregate. The two invocations must yield identical bytes.

```sh
set -eu
umask 077
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
PIN=f042c2647b3ac31a8cdb4c449d14ceaf9cdfc5abd901304407cb82918b169b8c
test "$(python -m placement_bound.worker --identity)" = "$PIN"
for k in a b
do
  python -m placement_bound.worker --data "$DATA" --selector "$SEL" \
    --expected "$PIN" --out "$OUT/placement-bound-$k.json"
done
cmp "$OUT/placement-bound-a.json" "$OUT/placement-bound-b.json"
cmp "$OUT/placement-bound-a.json" placement_bound/evidence.json
```

The measured aggregate SHA-256 from both runs is `272cd7d792a64dc388d418cc8ebac3634d492a1fef2bb67952708b1ffc291924`. The checker verifies its source commitments, count arithmetic, nested populations and refinement order. Recomputing the actual partitions requires the training packet.
