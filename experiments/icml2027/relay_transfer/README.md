# Does changing a distant link change the reply?

The [registered generator and scoring rule](DESIGN.md) distinguish retrieving evidence from acting on it. A continuous 16K prefix contains competing records. A swap changes the correct reply with the same query. A key earns credit only for two correct four-token continuations, one in each world. There are 32 independent synthetic families with two keys per family, 128 main queries and 112 additional controls. All scores include retrieval failures.

[The frozen F2 result](evidence/f2-2048.json) uses the cycle-four 2,048 checkpoint in CPU BF16. Each prefix is processed independently. An inferred cue changes the pointer's input while leaving the trained weights and historical page count fixed.

| Readout | Main exact /128 | Correct in both worlds /64 | 95% family interval for both |
|---|---:|---:|---:|
| Trained input | 0 | 0 | 0–0% |
| Inferred intermediate | 37 | 12 | 12.5–26.6% |
| Reversed control | 0 | 0 | 0–0% |

The intermediate method improved 12 pairs and lost none against the trained input. Only two families solved all four queries. The intervals come from resampling families within eight strata. A zero-width empirical interval at zero only describes these samples.

## What failed

* The selector supplied all required pages on 68/128 prompts and on both worlds of 28/64 key pairs. The inferred cue activated on 76/128. Only 12/28 fully supported pairs succeeded.
* On 31 of 96 queries where a following span from the first page was available, the reader returned that span. Selecting page B does not ensure that the pointer uses B.
* The early crowd control supplied both pages on 5/8 and decoded 2/8. The late crowd control supplied both on 0/8 and decoded 0/8. The index can drop the useful record before ranking.
* The broken-link condition activated 12/32 times and the intermediate readout emitted the conflict span twice. The confidence of a prediction cannot certify that the route is valid.

The [anchored allocation](../anchored_postings/README.md) tests candidate coverage. The [mechanical controls](../relay_literal/README.md) test how much of this task requires trained readout. This is a reused development probe. The evidence cannot support a claim of learned multi-hop reasoning.

## Replay

Use the pilot and repository root on the module path and one CPU thread. The CLI verifies the frozen generator digest, weight digest and receipts. Preserve private rows outside the repository. Repeat the command with `--replay --receipt "$FINAL_RECEIPT"` and compare both reports.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m relay_transfer.run --pilot "$PILOT" --root "$ROUND_FOUR" \
  --arm F2 --expected "$F2_SHA" --private "$OUT"
```
