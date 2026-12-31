# Determining history length from the first block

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
