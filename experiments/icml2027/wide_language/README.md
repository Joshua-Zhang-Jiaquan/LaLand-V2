# How long training affects ordinary language loss

[Checkpoint comparisons](TABLES.md) · [Effect definitions](../wide_effect/README.md) · [Evidence checks](../wide_save/README.md)

## Four 10B endpoints

At [step 11,778](evidence/all-11778.json) F2 scored 3.67562 nats per target on the common 256-document panel, which uses a 16K window even after the 524K training stage. Compared with F1 the second query saved 0.01506 [0.00846, 0.02172]. In H/L it added 0.08302 [0.07047, 0.09635]. For the flat pair only 0.00015 [−0.00156, 0.00187] of the advantage was specific to extending from 4K to 16K.

These intervals pair the same development targets within a single training seed at equal exposure. See [retained training cost](../terminal_cost/TABLES.md) for the separate interpolated comparison and [long histories](../window_gain/SUMMARY.md) for the full trained window.

## First 262K profile at step 11,514

F2 led F1 on ordinary 16K text by [0.01607 nats per target](TABLES.md) [0.00920, 0.02288]. At equal exposure the relative reduction was 0.432%. The change in the advantage since the end of 131K training was +0.00168 [−0.00175, 0.00533]. The additional advantage from 4K to 16K was +0.00016 [−0.00171, 0.00195]. The 262K width describes training. The ordinary texts end at 16K.

At the 131K boundary H2 trailed H1 by 0.08668 nats [0.07441, 0.09945] on the same ordinary metric. Even the stronger H1 trailed F2 by 0.15280 [0.13169, 0.17299]. The [constructed histories](../window_gain/SUMMARY.md) show why the ordinary prediction ranking cannot stand in for answer revisions.

## At the end of 131K training

F2 had lower 16K loss than F1 at all six checkpoints. At 7,852,516,352 training positions the two readers scored **3.72807 and 3.74246**, respectively. The difference was 0.01439 nats per target [0.00723, 0.02123]. Its point estimate was positive in all four domains, from 0.00315 in QA to 0.02487 in English. English and Chinese contributed most of the difference.

**The advantage persists, but its link to context length is uncertain.** The relative reduction was 0.385%. Its simultaneous 95% band was 0.163% to 0.606%. The band for additional benefit from 4K to 16K included zero at every checkpoint. The change in the ordinary advantage since step 11,002 was −0.00514 nats [−0.01073, −0.00011] with a pointwise interval. The last two observations differ by just two updates and share every development parent.

![Across six observations, F2 reduces 16K loss. Its additional gain from 4K to 16K has a band spanning zero throughout.](margin-11394.svg)

[Accessible table](margin-11394.md) · [Six paired observations](margin-11394.json) · [Design and limits](MARGIN.md)

The [training records](../boundary_snapshot/TABLES.md) put F2 at 134.676 retained optimizer H100-hours compared with 132.866 for F1, a 1.36% overhead. These times include surviving updates from interrupted runs. The [research floor](../stage_account/TABLES.md) excludes those hours. Over the final 392 updates, the eight-card throughput was 58,420 versus 59,963 positions/s. Neither comparison estimates serving cost. Equal-cost interpolation waits for the [complete four-reader grid](../terminal_cost/README.md).

With [all four models at 11,264](TABLES.md), F2 scored 3.73137 vs 3.74873 for F1. H2 scored 3.97731 vs 3.88915 for H1. H1 still trailed F2 by 0.15778 nats [0.13718, 0.17766]. The [interim cost comparison](../wide_clock/README.md) uses this later observation to bracket the two-read models' training time at step 11,136.

## Earlier observations

At step 11,264, F2 scored 3.73137 and F1 scored 3.74873 on the same 256 ordinary suffixes. The relative reduction was **0.463% [0.279%, 0.644%]**. F2 gained +0.00063 [−0.00130, +0.00247] nats more than F1 when increasing the scoring window from 4K to 16K. The paired change in the absolute advantage since step 11,002 was −0.00217 [−0.00706, +0.00246]. The magnitude required for promotion remains uncertain. All four observations are pointwise.

At step 11,136, F2 scored 3.75075 nats per target on 16K ordinary text and F1 scored 3.76498. The second flat read reduced loss by **0.378% [0.193%, 0.564%]**. The two earlier estimates were 0.515% [0.336%, 0.697%] at 11,002 and 0.533% [0.353%, 0.712%] at 11,008. The estimate at 11,136 falls below the 0.5% target. All three pointwise intervals include that threshold. The gain in nats narrowed by 0.00530 [0.00078, 0.01007] from 11,002 to 11,136.

F2's extra improvement when moving the scoring window from 4K to 16K was +0.00119 [−0.00067, +0.00305] at 11,136. We have evidence for lower ordinary loss on these documents. The extra benefit of longer history remains uncertain. Context beyond 16K needs a separate test.

The [six-checkpoint analysis](MARGIN.md) was fixed after the first two paired scores and the F1 score at 11,136 were known. The [first report](margin-11136.json) covered three comparisons. The following reports covered [four](margin-11264.json) and [five](margin-11392.json). We first computed simultaneous intervals with all six observations.

These checkpoints share seed 42 and the same data order. Step 11,002 ended the first 120 updates at width 131,072. Step 11,008 is six updates later. Comparing these observations does not isolate a training width effect. It includes the additional exposure, differences in optimizer state and the stage schedule. At each width we compare the two profiles with their immediate predecessor. Ordinary saves use the initial 120-update profile at their training width as the reference. The 256 documents and 256 targets per document are reused throughout development. The pointwise intervals describe variation in this panel, without a sequential testing correction. No result on this page changes the training gate.

## Replay

Use the experiment directory and one CPU thread. The public command checks the entire receipt inventory against the published hashes, linked stage observations, signed domain and slot means and difference identities.

~~~sh
PIN=72ff95856b97ae7271902bd742412b1e120b7c8e46622ce06e8dbcca590364f2
python -BS -m wide_language.plot --sha256 "$PIN" | cmp - wide_language/margin-11394.svg
python -BS -m wide_language.plot --sha256 "$PIN" --format markdown | cmp - wide_language/margin-11394.md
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
