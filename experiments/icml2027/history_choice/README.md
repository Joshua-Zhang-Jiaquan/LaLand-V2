# Determining history length from the first block

## After training at 131K

**The first-block choice still failed both criteria.** At step 11,394 it selected 131K for 35 of 72 histories. Exchanging distant text changed 24 decisions. The rule used 131K for 31 of the exchanged histories. Use [the full paired report](step-11394.json) for the one-query and pointer-disabled controls.

| Reduction in nats per target | Step 11,394, paired 95% interval | Paired change since 10,882 |
|---|---:|---:|
| 65K constant minus decision | +0.000038 [−0.003357, +0.004778] | +0.002070 [−0.002565, +0.007582] |
| 131K constant minus decision | +0.001702 [−0.002345, +0.005938] | +0.001386 [−0.003385, +0.007051] |
| Same selection frequency minus decision | +0.000426 [−0.002202, +0.003512] | +0.002052 [−0.001877, +0.007377] |
| Equal mixture minus decision | −0.004158 [−0.007973, −0.000874] | +0.001813 [−0.002863, +0.007303] |
| Decision on exchanged minus original | +0.001585 [−0.001846, +0.006238] | +0.002333 [−0.002479, +0.008010] |

The equal mixture scored 3.513909 nats per target, compared with 3.518067 for the decision. The mixture runs both neural histories and makes 16 block predictions instead of nine. The decision saved work relative to mixing but had higher loss in both measurements. Scoring the exchanged history at the original choices added 0.002090 nats. The changed decisions offset 0.000504 of that difference. Both components have intervals spanning zero.

This diagnostic uses the same 36 pairs as the [source intervention](../source_131/README.md), with 33 math pairs and three English pairs. Two independent calculations reproduced the same report including the earlier record. Use the [protocol](DESIGN.md) for interpretation. No training, release or architecture choice follows.

## Before 131K training

At step 10,882 the first block was a poor guide to whether older text would help on the next seven blocks. The two-query reader selected 131K on 39 of the 72 histories. Replacing the distant prefix changed 35 decisions, yet the resulting loss barely moved. **Neither decision criterion passed** at this exploratory baseline.

The [design](DESIGN.md) fixes a second observation at step 11,394, after 131K training. Both use the same 36 reciprocal pairs of scheduled training inputs, 33 math and three English. These are diagnostic results only. They cannot determine a recipe or establish benchmark performance. The full [step 10,882 record](step-10882.json) includes both domains, all controls and the decomposed effect of changed decisions.

| Comparison on all 256 targets | Loss reduction in nats | Paired 95% interval |
|---|---:|---:|
| 65K constant minus decision | −0.002032 | [−0.006112, +0.001795] |
| 131K constant minus decision | +0.000316 | [−0.003827, +0.003275] |
| Same selection frequency minus decision | −0.001626 | [−0.004247, +0.000380] |
| Equal mixture of both complete predictions minus decision | −0.005971 | [−0.013076, −0.001267] |
| Decision on exchanged minus original history | −0.000748 | [−0.004850, +0.003141] |
| 65K constant minus hindsight choice | +0.004770 | [+0.001322, +0.009520] |

The hindsight calculation looks at the seven future blocks and sets an upper bound on this specific choice. It cannot be deployed. The probability mixture scores 16 blocks for eight blocks of output, compared with nine for the decision rule and eight for a fixed width. None of these counts measure elapsed time. The [single-decoder experiment](../scope_mix/DESIGN.md) asks whether using two address ranges inside one full-history predictor is enough.

## Reproduction

Recheck the original [source evidence](../source_131_verify/README.md) before computing the decision. Use the same CPU environment, a single NumPy thread, and the ordered list of previously witnessed archive digests from the [source intervention](../source_131/README.md). Supply both sets of inputs in chronological order for the paired change.

```sh
python -B -m history_choice --private "$ARCHIVE" \
  --reports source_131/evidence/step-10882.json \
  --pins b7fe18366a7e27810f0d31ddc5c42b0f506c5ab33d36c6f89995ab9f74c1b00a \
  --receipts 0371f1946512d41394ba48475203fd545d536b980057a6064d5bfbe7231e1cff \
  | cmp - history_choice/step-10882.json
```

With both verified archives, reproduce the complete paired change from the same working directory.

~~~sh
python -B -m history_choice --private "$ARCHIVE_10882" "$ARCHIVE_11394" \
  --reports source_131/evidence/step-{10882,11394}.json \
  --pins b7fe18366a7e27810f0d31ddc5c42b0f506c5ab33d36c6f89995ab9f74c1b00a e02808388ad10ffefa55dea53fc04261da29bbae8613a9a4220a1dae6abcbd8b \
  --receipts 0371f1946512d41394ba48475203fd545d536b980057a6064d5bfbe7231e1cff b1480525a37c9e003c3aea4c8371187cfbc3407e2ce59aea9253a256a9c48d88 \
  | cmp - history_choice/step-11394.json
~~~
