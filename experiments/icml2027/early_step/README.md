# Replaying early D2 updates without a training campaign

[Design](DESIGN.md) · [Input shapes](ROWS.md) · [CPU result](cpu.json) · [131K experiment](../generated_device/README.md)

Two independent two-rank CPU runs produced identical reports. We compared the [original packed and streamed code](../training/train.py) with fresh initial weights at each width. We restored each first update and repeated the second. At the streamed width we repeated the entire comparison with [retention and cast reuse](../stream_state/README.md). All recorded comparisons matched exactly. The optimized path has no effect on the packed check.

| CPU case | Training schedule indices | Losses | Gradient norms |
|---|---|---|---|
| Four rows per rank, packed | 1, 2 | 4.566009, 4.566766 | 0.234413, 0.225806 |
| Linked row in the first slot | 8,835, 8,836 | 4.563142, 4.563012 | 0.169087, 0.196142 |
| Linked row during synchronization | 8,837, 8,838 | 4.573621, 4.564991 | 0.112733, 0.193389 |

The three trials share the same initial student and frozen teacher. The indices choose row seeds and learning rates. Each streamed trial starts from random weights and an empty optimizer. There was no training through step 8,834. Both CPU lengths are 128 tokens. The real lengths would be 16,384 and 65,536. The scaled-down cases exercise a single packed group and a single streamed group of two segments, but omit most vocabulary tiles and segments.

The [supplemental check](DESIGN.md#supplemental-synchronized-gradients) moves the linked row into the synchronized backward on alternating ranks. The two fresh trials are independent starts. We checked every AdamW step after every update. Both original trajectories were unchanged.

The packed CPU case has 400 scored targets per rank, below the 1,024-token vocabulary-cache threshold. It cannot exercise the CUDA allocation threshold, the larger packed vocabulary cache or the stage-ending 15,936-position partial batch.

The [observation code](driver.py) preserves the exact group order and teacher context. It fingerprints inputs, teacher features, each rank's local or synchronized gradients, updated weights and buffers, clipped gradients and AdamW state. All six gradient norms fall below the clipping threshold, which leaves clipping under large gradients untested. PyTorch reported that the fixed DDP configuration did an unused-parameter search without finding an unused parameter. The existing setting was retained for replay.

## Reproduction

Run from `experiments/icml2027` with PyTorch `2.8.0a0+5228986c39.nv25.06` and the training environment. The launcher uses loopback Gloo and two CPU processes, each with one thread. The check requires a temporary directory on a shared host and removes its newly created disposable checkpoints.

```bash
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s early_step/tests -q
python -BS -m early_step.local | cmp - early_step/cpu.json
```

This CPU run establishes a reference for further numerical checks. It yields no timing estimate, device qualification or training credit. Verify the full-width GPU arithmetic, synchronization and memory limits before measuring sustained rates at these widths. The early stages have a [separate budget](../state_cost/README.md).
