# Active clipping through two resumed updates

The [pre-registered check](DESIGN.md) passed on two single-thread Gloo ranks. All four F2 paths matched the independent gradient calculation and optimizer state on all three generated updates. In each of `cast` and `both`, the original nested model and outer bypass had identical normalized losses, initial local gradients, averaged gradients and clipped gradients. Fresh wrappers loaded the step-one snapshot and reproduced steps two and three, including the row traces. A fresh two-rank invocation reproduced the aggregate report byte for byte.

| Update | Pre-clip norm | Multiplier | Post-clip norm |
|---|---:|---:|---:|
| 1 | 6.783592 | 0.14741451 | 0.99999976 |
| 2 | 6.765146 | 0.14781645 | 0.99999982 |
| 3 | 6.975755 | 0.14335364 | 0.99999976 |

The synthetic stress comes from making seven of every eight targets the same within a step. Loss scaling and the norm-1 threshold are unchanged. The unwrapped reference accumulates each rank's two rows, gathers both FP32 vectors and explicitly averages their sum. It computes the clipping multiplier from the per-parameter norms and multiplies the gradients directly. A separate instance of the same unfused AdamW implementation then updates the weights. All 69 trainable tensors, optimizer groups, counters and moments matched by byte fingerprints.

The independent calculation shares the original model and optimizer implementation with the DDP path. It tests gradient reduction, clipping and continuation. It does not independently validate AdamW's formula. These tiny generated CPU rows cannot establish long-context quality, speed, accelerator or full-checkpoint behavior.

An initial diagnostic stopped before the first DDP update because the private function binder rejected a nested dependency. The final check uses the [existing composite fingerprint](../outer_ddp/worker.py) covering local outputs, normalized losses and first gradients. No earlier source changed.

## Reproduce

Use the same dependencies as [outer_ddp](../outer_ddp/README.md). Run from repository root on Linux with loopback and a cgroup v2 anonymous-memory counter. The launcher reuses the prior foreground worker guard and fails closed at 11.7 GB on entry or 14.6 GB during execution. Only the explicit two-rank command creates workers.

```bash
set -eo pipefail
umask 077
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -BS -m unittest discover -s experiments/icml2027/outer_clip/tests -v
python -B -m outer_clip | cmp - experiments/icml2027/outer_clip/evidence.json
```

[Aggregate evidence](evidence.json) includes separate hashes of the explicit sum, averaged gradients and clipped state. Execution counts cover the three uninterrupted steps and exclude the two replayed steps. The DDP warning about unused-parameter detection reflects the original reducer configuration.
