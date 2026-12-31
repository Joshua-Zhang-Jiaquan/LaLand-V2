# Two-rank F2 outer replay check

The [pre-registered fixture](DESIGN.md) uses generated rows and the real cycle-four training update on CPU. Both `cast` and `both` matched the original nested implementation after two accumulated updates. All six serialized restarts reproduced update two, including the per-row traces. The original, private nested and bypass variants produced the same byte fingerprints for each mode. The two modes also agreed with each other. A fresh two-rank launch reproduced the complete JSON report byte for byte.

## Observations

Counts cover eight global rows per implementation. They exclude the additional four rows per restart. The private nested control matched the original model's segment offsets and projection counters on each row. It observed 20 group replays and 36 segment checkpoint requests during those replays. Only 16 requests entered segment bodies because non-reentrant checkpointing can stop early.

| Mode | Outer replay | Segment entries during backward | Group replay entries | Vocabulary projection calls during backward |
|---|---|---:|---:|---:|
| cast | Nested | 52 | 20 | 340 |
| cast | Bypassed | 36 | 0 | 276 |
| both | Nested | 52 | 20 | 202 |
| both | Bypassed | 36 | 0 | 138 |

All paths made 36 forward segment visits, 138 forward vocabulary projection calls and eight vocabulary casts. Call counts include entries interrupted by early stop. They do not measure completed matrix products or elapsed time.

| Update | Positions per row | Normalized training objective | Global gradient norm |
|---|---:|---:|---:|
| 1 | 256 | 4.541719 | 0.224387 |
| 2 | 288 | 4.545653 | 0.203550 |

The first local gradient fingerprints differed across ranks. After the second backward the two ranks agreed on all 69 trainable gradients, parameters and AdamW state. The norm-1 clipping call left both updates unchanged. Active clipping remains untested. The objectives use random token IDs and measure arithmetic consistency only.

## Reproduction

Use the repository's CPU training dependencies and the Torch build in [evidence.json](evidence.json). From the repository root run the lightweight checks, then explicitly run the two-rank rehearsal on Linux with loopback and a cgroup v2 anonymous-memory counter.

```bash
set -eo pipefail
umask 077
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -BS -m unittest discover -s experiments/icml2027/outer_ddp/tests -v
python -B -m outer_ddp | cmp - experiments/icml2027/outer_ddp/evidence.json
```

The launcher requires less than 11.9 GB of cgroup anonymous memory at startup. It polls every 200 ms and stops its own worker groups at 14.6 GB or after seven minutes. The two workers use a temporary local Gloo file store and in-memory weights-only restore. DDP can warn about finding no unused parameters. The fixed production reducer options are retained for comparison.

The report's `local` field binds both ranks' first gradients, individual model outputs, normalized losses and component totals. The `full` field also binds global trainer metrics and state fingerprints. The `source_sha256` field covers the files enumerated by [source_digest](__init__.py). Rerun on the same software and CPU for exact comparison.

The tiny geometry checks the multi-group code path relevant from 131,072 positions. It cannot establish long-context quality, production memory fit, NCCL or fused AdamW behavior, or acceleration. Actual hardware qualification remains necessary.
