# The first-token copy probability limits the two-hop readout

The [conditional index](../adaptive_postings/unigram/README.md) selected both required pages on 120 of 128 two-hop development questions. A unique link between those pages passed the [prefix checks](DESIGN.md) on 113. It did not activate on the other 384 linked questions. The resulting change to position scores helped both readers. Most greedy answers still failed.

## Frozen checkpoints after 1,073,741,824 positions

Each row uses the same ordered addresses from the adaptive index at update 2,048. Only the cue entering the pointer changes. The original cue consists of the last visible page. The replacement cue is an intermediate fragment shared by the two retrieved pages. Generation starts at the registered answer boundary and uses four free-running tokens. Later queries in a document can see the clean prefix including earlier answers. The loss uses all 512 answer tokens under teacher forcing. The conditioning differs between these two metrics.

| Reader | Exact before | Exact with cue | First correct before | First correct with cue | Original loss | Cue loss | Paired gain and 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| [F1](evidence/f1-linked.json) | 0/128 | 9/128 | 7/128 | 11/128 | 4.49112 | 2.23467 | 2.25645 [2.13039, 2.40125] |
| [F2](evidence/f2-linked.json) | 0/128 | 1/128 | 6/128 | 7/128 | 4.58344 | 2.60522 | 1.97822 [1.82687, 2.12280] |

Reversing the cue gave zero exact completions for both readers. Swapping the address order alone also gave zero. Pairing the cue with a swap gave nine exact for F1 and zero for F2. The pointwise intervals use 10,000 resamples of whole documents within language. There are only eight documents and one training seed. This study uses the same development documents as earlier diagnostics.

## Which part of the pointer changes?

The [factorial comparison](COPY_MASS.md) separately intervenes on position ranking and total copy probability while keeping the vocabulary contribution's underlying logits fixed. The first three probability columns below average only the 113 eligible initial slots. The last two columns divide the total changes in loss across **all 512** answer tokens, assigning half the interaction to each term.

| Reader | Target given copy before | Target given copy with cue | Copy probability with cue | Ranking gain | Copy mass gain |
|---|---:|---:|---:|---:|---:|
| [F1](evidence/f1-mass.json) | 1.770% | 99.981% | 0.575% | 1.3187 | 0.9378 |
| [F2](evidence/f2-mass.json) | 1.771% | 99.978% | 0.468% | 1.2842 | 0.6940 |

The strong conditional ranking is compatible with a simple positional shortcut. In this layout the intermediate fragment ends exactly at the boundary of the first page. Only the second page has a following token after the complete match. The [mechanical control](../relay_literal/DESIGN.md) and [transfer panel](../relay_transfer/DESIGN.md) test this explanation.

## Natural text and decision

Replacing the cue increased loss on 11 of the 12 active documents for both [F1](evidence/f1-language.json) and [F2](evidence/f2-language.json). Mean cost over all 60,416 ordinary targets was 0.000959 and 0.000969 nats respectively. The earlier diagnostic measured no calls on the other 224 documents. [Training usage](evidence/coverage.json) included three span and one update activations outside the intended two-hop examples. Do not switch the trained readout by default. The [probabilistic comparison](../cue_mixture/COMMITMENT.md) changes the use of copy mass and tests an explicit fixed-weight control.

## Regrade

Use one CPU thread. Put both experiment directories and the repository on the import path. The three training summaries listed in the [routing review](../routing_review/README.md) and the matching one-index CPU response receipt are required. Use a new private output directory per reader and study.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
args=(--pilot "$PILOT" --expected "$CHECKPOINT_SHA" --source "$ONE_INDEX" --pin "$ONE_PIN"
      --restoration "$DIRECT" "$PAIR_BYPASS" "$UNIGRAM_BYPASS")
python -B -m relay_alignment.study "${args[@]}" --checkpoint "$WEIGHTS" --private "$PRIMARY"
python -B -m relay_alignment.mass "${args[@]}" --checkpoint "$WEIGHTS" --private "$MASS" \
  --primary "$PRIMARY" --primary-pin "$PRIMARY_PIN"
python -B -m relay_alignment.natural --root "$ROUND_FOUR" --pilot "$PILOT" \
  --arm "$ARM" --expected "$CHECKPOINT_SHA"
```

Retain each printed receipt separately. For resumed scoring add `--receipt` with the last complete receipt. For a complete regrade of either linked run replace `--checkpoint` and its argument by `--receipt` and the final digest. Keep all case data, raw routes and weights private.
