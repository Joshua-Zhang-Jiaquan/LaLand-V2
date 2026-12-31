# Two-rank replay and clipping

The [CPU rehearsal](worker.py) tests F2 and H2 on two local Gloo ranks. Each reader uses the original nested cycle-four path and the [replay budget](../replay_budget/README.md) bypass and combined paths. Bypass keeps inner checkpoints. Combined also retains inner activations. Both candidates use target offsets, a shared causal mask, a detached BF16 table per row and separate FP32 gradient edges per projection. No trainer, release or scheduler settings change.

## What was checked

Each update has three ordinary rows and one linked row with 11 labeled targets. Seven of eight positions share a step-specific ID to activate clipping. Rank 0 gets rows 0 and 2. Rank 1 gets rows 1 and 3. The linked row moves from 3 to 0. Widths 256 and 288 exercise two complete groups followed on the second update by a partial segment and singleton group. The controls keep 64 positions per segment, two segments per group and 13 targets per CE tile.

* The unwrapped [reference](../outer_clip/worker.py) calculates the row losses using the explicit global weights, gathers both local FP32 gradient vectors and averages in rank order. It computes the norm and clip coefficient separately and applies them before the same unfused AdamW implementation.
* The DDP trials call the original training accumulation, `no_sync`, clipping and optimizer code through private bindings. Every trainable leaf must receive one FP32 gradient on each backward while the correct synchronization flag is live. Each candidate's vocabulary payload must stay live through these gradients and clear on row exit.
* Each trajectory runs with the native DDP reducer, then again with a communication hook that checks the complete local gradient against the reference before calling PyTorch's default Gloo all-reduce hook. Both executions must agree on per-row outputs and local gradients, pre-clip and clipped gradients, optimizer moments and counters, model weights, losses and replay counts. Both ranks must agree on the reduced result.
* Each trajectory saves step one in memory, performs step two on the same reader and repeats step two after loading both model and optimizer state into a fresh reader, optimizer and DDP wrapper. Repetition must reproduce the uninterrupted step, including observed calls.

## Observations

The [generated receipt](cpu.json) covers two readers, three paths and both reducer settings. All 12 trajectories matched through restart. Each instrumented rank observed one gradient bucket containing 69 trainable tensors and 230,764 FP32 payload bytes on the second backward only. This describes the gradient hook. Statistics, unused-parameter bookkeeping and diagnostic collectives are separate. The tiny single bucket cannot establish transport cost, overlap or bucket count at production size.

| Reader | Step | Rank 0 norm | Rank 1 norm | Cosine | Averaged norm before clipping |
|---|---:|---:|---:|---:|---:|
| F2 | 1 | 8.8404 | 4.8728 | 0.9538 | 6.7836 |
| F2 | 2 | 4.9300 | 8.6667 | 0.9789 | 6.7651 |
| H2 | 1 | 9.2900 | 4.7494 | 0.7244 | 6.5724 |
| H2 | 2 | 5.2014 | 9.0035 | 0.9681 | 7.0497 |

The rank with two ordinary rows had a 1.73–1.96× larger local norm on these fixtures. Both candidates reproduced the same rank gradients. The synthetic inputs and 95% ordinary loss weight constrain interpretation. This comparison cannot establish a persistent imbalance on training data.

Per reader, the stock path entered segments 88 times and called CE 478 times. Bypass recorded 72 and 414. Combined recorded 72 and 276. Both candidates used eight table leases and 72 layout builds. These totals count the two ordinary updates once each. They exclude duplicate hook executions, reference work and repeated second updates. They match the earlier single-process call counts. Floating-point gradient reduction order differs between single-process and distributed accumulation, so the reference here uses the two-rank order.

## Reproduce

From `experiments/icml2027` on Linux with cgroup v2, use the Torch build in the receipt. Only the `replay_distributed` module invocation launches local Gloo workers. The launcher uses loopback and a temporary file rendezvous. It requires anonymous memory under 10.75 decimal GB before starting the ranks and cleans up its two worker sessions if usage exceeds 13.45 GB. A warning about unused-parameter detection is expected under the original fixed DDP policy.

```bash
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -BS -m unittest discover -s replay_distributed/tests -v
set -o pipefail
python -B -m replay_distributed | cmp - replay_distributed/cpu.json
```

The source digest covers the local driver and selected upstream implementation dependencies. The numerical checks use generated CPU rows. CUDA memory, NCCL behavior, elapsed training time and language quality remain unmeasured.
