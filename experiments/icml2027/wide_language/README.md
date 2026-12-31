# How long training affects ordinary language loss

[Checkpoint comparisons](TABLES.md) · [Effect definitions](../wide_effect/README.md) · [Evidence checks](../wide_save/README.md)

At step 11,264, F2 scored 3.73137 and F1 scored 3.74873 on the same 256 ordinary suffixes. The relative reduction was **0.463% [0.279%, 0.644%]**. F2 gained +0.00063 [−0.00130, +0.00247] nats more than F1 when increasing the scoring window from 4K to 16K. The paired change in the absolute advantage since step 11,002 was −0.00217 [−0.00706, +0.00246]. The magnitude required for promotion remains uncertain. All four observations are pointwise.

At step 11,136, F2 scored 3.75075 nats per target on 16K ordinary text and F1 scored 3.76498. The second flat read reduced loss by **0.378% [0.193%, 0.564%]**. The two earlier estimates were 0.515% [0.336%, 0.697%] at 11,002 and 0.533% [0.353%, 0.712%] at 11,008. The estimate at 11,136 falls below the 0.5% target. All three pointwise intervals include that threshold. The gain in nats narrowed by 0.00530 [0.00078, 0.01007] from 11,002 to 11,136.

F2's extra improvement when moving the scoring window from 4K to 16K was +0.00119 [−0.00067, +0.00305] at 11,136. We have evidence for lower ordinary loss on these documents. The extra benefit of longer history remains uncertain. Context beyond 16K needs a separate test.

The [six-checkpoint analysis](MARGIN.md) was fixed after the first two paired scores and the F1 score at 11,136 were known. The [first report](margin-11136.json) covered three comparisons. The [updated report](margin-11264.json) covers four. Simultaneous intervals for each metric require all six checkpoints.

These checkpoints share seed 42 and the same data order. Step 11,002 ended the first 120 updates at width 131,072. Step 11,008 is six updates later. Comparing these observations does not isolate a training width effect. It includes the additional exposure, differences in optimizer state and the stage schedule. At each width we compare the two profiles with their immediate predecessor. Ordinary saves use the initial 120-update profile at their training width as the reference. The 256 documents and 256 targets per document are reused throughout development. The pointwise intervals describe variation in this panel, without a sequential testing correction. No result on this page changes the training gate.

## Replay

Use the experiment directory and one CPU thread. The public command checks the entire receipt inventory against the published hashes, linked stage observations, signed domain and slot means and difference identities.

~~~sh
python -B -m wide_language.table | cmp - wide_language/TABLES.md
python -B -W error -m unittest discover -s wide_language/tests
~~~

The paired bootstrap additionally needs the private training snapshots and development reports. The reader verifies frozen document commitments, the run metadata and matching training positions and corpus commitments, then measures the differences within documents. Use `--group flat`, `--group hierarchy` or `--group all`. A partial cohort never includes the missing readers.

~~~sh
python -B -m wide_language.run --root "$ROUND_FOUR" --group flat --step 11002 \
  | cmp - wide_language/evidence/flat-11002.json
python -B -m wide_language.run --root "$ROUND_FOUR" --group flat --step 11008 \
  --prior wide_language/evidence/flat-11008.json \
  --pin 50ae5b4dc35dafb3b12830a6adaf82e9ddebebaa5d82918c7295f8a2a3bd10f9 \
  | cmp - wide_language/evidence/flat-11008.json
python -B -m wide_language.margin --root "$ROUND_FOUR" --through 11264 \
  | cmp - wide_language/margin-11264.json
~~~

Ordinary checkpoints can rotate before another reader reaches the same step. On first observation, omit both `--prior` and `--pin` to require the complete binary. The checked eight-field observations can also be retained individually, with an independent hash for each. In that case `wide_language.join` accepts a repeated `--witness FILE SHA256` in F1, F2, H1, H2 order for the requested group. It recomputes the paired statistics using the full reports. A missing payload requires a trusted prior and emits a warning. This recovers earlier evidence without claiming a fresh binary check. The two profile anchors use [boundary receipts](../boundary_snapshot/README.md) from their original full payload checks.
