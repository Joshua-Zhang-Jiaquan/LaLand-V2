# When does a remote address help a 16K reader?

The [intervention](DESIGN.md) separates changes to the selected pages from changes to the rest of the prefix. Both readers use the trained native lookup at step 2,048. The same 236 development documents contribute the same last 256 target tokens to every method. In each case a clean full-history writer first commits the observed prefix. The intervention substitutes the addresses that the same selector would have chosen from a cropped context. All addresses precede the prediction block.

Let S be the cropped 4K evaluation, L the full 16K evaluation, and C the 16K evaluation with the 4K pair inserted. A positive C−L means the trained full addresses help. S−C includes the remaining effect of the writer and history. Summed together they equal S−L. The resulting effects include interactions with exact-state subtraction and copying.

## Evidence at 1,073,741,824 training positions

[Full F1 measurement](evidence/f1-2048.json) · [Full F2 measurement](evidence/f2-2048.json) · [Paired controls](evidence/paired-2048.json)

| Condition | Blocks | Contributing documents | F1 address gain and 95% interval | F2 address gain and 95% interval |
|---|---:|---:|---:|---:|
| All targets | 1,888 | 236 | −0.00329 [−0.01630, 0.01153] | −0.00158 [−0.01449, 0.01311] |
| Local addresses | 1,027 | 232 | 0 | 0 |
| Distant with matching suffix | 103 | 67 | 0.18280 [0.07921, 0.28739] | 0.18087 [0.07912, 0.27958] |
| Other distant reads | 758 | 209 | −0.03303 [−0.06072, −0.00243] | −0.02850 [−0.05603, 0.00172] |

Each block has 32 target positions. The fixed groups use only information visible before its first prediction. A match requires the last four tokens on a distant selected page with room to continue. Group assignment depends on the native route. These conditional findings do not establish causality of the suffix feature itself. All 10,000 bootstrap draws retain complete documents within their four domains. These are pointwise intervals on reused development data at one training seed.

F2's advantage over F1 in the address effect was 0.00171 nats [−0.00003, 0.00347] across all positions. In the 758 other distant reads it was 0.00453 [0.00105, 0.00803]. Both point estimates in that group still favor the shorter addresses. In the 1,027 unchanged blocks the remaining effect was 0.00157 [0.00041, 0.00279] on F2. The aggregate CPU context differences were −0.00323 for F1 and −0.00013 for F2. They do not establish an overall 16K gain.

The per-document short-minus-full effect differs slightly between the archived training evaluation and this CPU BF16 run. The mean absolute discrepancy was 0.00189 on F1 and 0.00199 on F2. Seven F1 and twelve F2 documents changed sign. The largest absolute discrepancy was 0.01461. Compare interventions only within the same arithmetic path.

## Consequence

The [first fallback](../contiguous_gate/DESIGN.md) kept the matching remote pairs and redirected the other 758 blocks to the local choice. The reconstructed reduction in loss versus the native 16K reader was [0.01326 for F1](../contiguous_gate/evidence/f1-replay-2048.json) and [0.01144 for F2](../contiguous_gate/evidence/f2-replay-2048.json). Without the copy head the reductions were just 0.00095 and 0.00026. F2's interval against native included zero. Both readers require a fresh quality check because the rule was motivated by this analysis. The first fallback also lost arithmetic evidence and was rejected. The [second policy](../cued_gate/README.md) must satisfy task support, ordinary text quality and compute requirements together.

## Replay

Run from the repository root in a single-threaded, CPU-only environment. Use the pilot and experiment directories on the Python path. Keep the two private directories and their receipts separate. After the first complete invocation, use `--replay --receipt` with the final digest to recompute the aggregate. An interrupted run accepts `--receipt` with the last complete digest. Preserve all source files and scoring parameters.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m remote_cues --pilot "$PILOT" --root "$ROUND_FOUR" --step 2048 \
  --arm "$ARM" --expected "$CHECKPOINT_SHA" --private "$OUT"
python -B -m remote_cues.paired --pilot "$PILOT" --root "$ROUND_FOUR" --step 2048 \
  --expected "$F1_SHA" "$F2_SHA" --receipt "$F1_PIN" "$F2_PIN" --private "$F1_OUT" "$F2_OUT"
python -B -m contiguous_gate.regrade --pilot "$PILOT" --root "$ROUND_FOUR" \
  --arm "$ARM" --expected "$CHECKPOINT_SHA" --private "$OUT" --receipt "$PIN"
```
