# A disposable check of predictive state updates

**January 1 hardware result.** [Three comparisons failed](../diagnostic_summary/TABLES.md). Both within-mode restarts passed the preset limits. Keep speed tests on hold and preserve the original result.

The [generated arithmetic check](trajectory.py) tests whether the [streamed candidate](../state_device/README.md) reproduces a native D2 optimizer trajectory and its restart. The native student and frozen teacher both start from fresh CPU FP32 weights, each seeded independently with 42. All inputs come from [generated rows](../generated_step/ROWS.md). No training checkpoints, language data or retrieval annotations are supplied.

This is an implementation check. It has **zero credited hours**. Any GPU allocation would count against the diagnosis and overall budgets, including setup, state comparison and cleanup. It cannot establish a speedup, learning progress or a qualification for further training. The real [student qualification](../state_trial/README.md) still needs a verified parent, a trained teacher, authentic packets and full measurements.

## Protocol fixed before any device observation

Use one group per diagnostic. Run the native path first and the candidate second. Each starts independently and saves a private scratch checkpoint after one update. Run the second update, rebuild the DDP wrapper with a fresh teacher, restore all weights and both optimizer groups, and repeat the second update. The three counters are 1, 2 and 2. Absolute step numbers 10,883 and 10,884 select the two token-indexed learning rates in the original 10B schedule. Nothing advances a real training cursor.

| Setting | CPU check | Planned hardware diagnostic |
|---|---:|---:|
| Group | 2 Gloo ranks | 8 H100s, NCCL |
| Student and teacher | Tiny D2 and tiny teacher | D2, 200,693,443 parameters and legacy teacher, 199,635,840 parameters |
| Global rows × width | 4 × 256 | 16 × 131,072 |
| Segment × group | 64 × 2 | 4,096 × 16 |
| Background targets per update | 768 | 1,572,864 |
| Additional answer targets | 16 | 256 |
| AdamW | Unfused | Fused |

The production-size geometry processes 12,582,912 generated positions over six instrumented updates, including repeats. Each rank processes two serial rows. Only the final backward synchronizes gradients. Use the fixed 64 MiB bucket layout and no BF16 autocast cache. Apply gradient clipping at 1.0 and identical denominators for background, answers and teacher loss. Check the target offsets against the generated labels.

In both modes verify matching student and teacher initialization, row identities, seeds, teacher output bytes, parameter membership and learning rates. Compare native versus candidate after the first and second updates, both within-mode restarts against their uninterrupted second updates, and the restarted candidate against the uninterrupted native update. Keep all five checks. Require exact replica agreement on shared weights and gradients. The rank-local first gradients must remain distinct.

[Numeric checks](audit.py) cover all FP32 entries in the two backward snapshots, clipped gradients, weights, nonpersistent buffers, AdamW moments and counters. Every rank hashes the shared tensors. Rank zero compares each shared element and each worker compares its own local gradients. The [streamed comparator](compare.py) reads bounded chunks and verifies each complete reference against its separately retained digest. Differences must satisfy `abs(current − reference) ≤ 1e-5 + 0.002 × abs(reference)` for tensors and `math.isclose` with the same absolute and relative tolerances for scalar metrics. Also record exact equality separately. A reference may be reused only on exact equality. The CPU [driver](../generated_step/DRIVER.md) has a separate symmetric bound and checks exact restart equality.

## Memory and interpretation

Device readings include two cloned gradient sets and two retained teacher tensors per rank. [Telemetry](telemetry.py) checks all eight rank times against the slowest rank and records separate allocator peaks, current reservation, end use and optional utilization. Require at most 94.7% peak reserved bytes and strictly below 96.8% estimated board use for every rank. The estimate adds the external bytes observed at the end to peak reservation. It may miss transient allocations. The order is fixed and each step includes observation overhead. Do not use the times as an optimizer speed comparison. A full profile would need separate matched warmup and measured windows.

A caller owns the group and device. Use a single node with private local scratch, at least 50 GiB free scratch and at least 64 GiB remaining host memory. This covers the temporary checkpoint and three distinct sets of float witnesses with allowance for memory-backed scratch. Persistent campaign artifacts must contain only the diagnostic report and accounting metadata. A process group rebuild is outside this check.

## Pausing and closing a hardware diagnostic

The controller checks private holds before sending the request. Workers cannot read host-only paths. A pause meant to reach a queued or running worker must also be visible on the shared mount. A `pause` entry in the common experiment directory, `round-four`, the diagnostic root, its run ledger or its attempt directory blocks the worker. Even a dangling symlink counts. The standalone test hold must remain in place. The worker checks at admission and rank zero checks after each recorded event. An event boundary can take time. These checks do not cancel a scheduler reservation or prevent a bill.

Keep the request if submission status is unknown and reconcile it with the authenticated scheduler history before taking another action. Charge all actual running time, including a failed comparison. Verify the complete [private bundle](bundle.py) independently before reporting numerical agreement. An exit code alone cannot show which tolerances passed.

## CPU reproduction

Use one thread per process and hide accelerators. From `experiments/icml2027` run

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s generated_device/tests
python -BS -m generated_device.rehearse
~~~

The first two independent CPU runs returned the same JSON bytes including the trailing newline, SHA256 `860bb8750187316c8830a65e2134ea4a5acaaac60cee614d75254c057562c0e8`. All five comparisons were exact with maximum absolute error zero. The first and second generated objectives were 4.5731790694 and 4.5580874244 in both the [original driver](../generated_step/DRIVER.md) and this rehearsal. They exercise a small synthetic objective. The larger [H100 comparison](../diagnostic_summary/TABLES.md) failed on both fresh updates and the cross-implementation restart.
