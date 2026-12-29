# Seed-45 transfer feasibility

This package reviews the proposed [Phase D transfer](../../../PLAN.md) before selection, after a six-run registration and after an independently reviewed confirmation. The CLI takes no files. The Python functions consume existing public records and aggregate outcomes in memory. They never read a corpus, a prediction, a private case panel, a checkpoint, an account or a scheduler. Every result has `dry_only=True` and `ready_to_train=False`. A successful process exit means the calculation completed. No code here issues an approval.

## Current findings

The [frozen campaign](../campaign/matrix.py) and [paired schedule](../confirmation_schedule/plan.py) support 1B and seed 45. The training and operations path still requires a separate reviewed implementation.

| Concern | Evidence | Consequence |
|---|---|---|
| Parameter match | All 32 catalog entries built on meta. Nine looped and 23 single-pass arms give 207 possible pairings. The largest gap relative to the smaller model is 0.309%. | All satisfy the 2% size rule. The actual pair still comes from the registered development decision. |
| Training admission | [Parent roster](../phase_d_parent/roster.py) requires the 200M size band, six runs and seeds 42–44. [Registration](../confirmation_training/registration.py) and [history](../confirmation_training/gates.py) bind those same seeds. The [crossing reviewer](../phase_d_parent/replay.py) also restricts seeds. [Operations](../confirmation_ops/policy.py) accepts confirmation run names and charges the confirmation phase. | Require an independently reviewed two-arm release linking seed 45, prior evidence, paired training, stage history, costs and the 1,600-hour transfer envelope. Sending a campaign recipe directly to the old trainer would skip the transfer permutation and RNG binding. |
| Cost checkpoint | Both default 1B recipes pin only 1.0 trainer H100-hour and set the nominal stop to 11,778. The first actual development boundary is 8,834. | Protect the prospective comparison target on both arms and enforce profile stops and independent stage clearance. A final checkpoint or interpolated average cannot reconstruct a missing first crossing. |
| Running time | With the historical matrix-work approximation, paired updates alone take 2,127.78 H100-hours. A 20% reserve raises the projection to 2,659.73 hours, or 166.23 concurrent wall hours on two eight-card nodes. | The scenario misses the 1,600-hour phase and five-day window. No real 1B throughput measurement is implied. |
| Single-H100 serving | Dense, sparse and hybrid controls store K/V for all 36 layers. BF16 K/V alone takes 18 GiB per request and 144 GiB at batch eight and 524,288 positions. | Those native caches cannot pass the mandatory [serving grid](../evaluation/serving.py) on one 80 GiB board if named as the efficient control. A distinct efficient control would require matched training exposure and funding. Other shapes need hardware checks too. |

## Reproduction

From an integrated checkout containing the confirmation runtime in `5f294af`, use one CPU thread.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
python -m transfer_readiness
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q --import-mode=importlib \
    -p no:cacheprovider experiments/icml2027/transfer_readiness/tests
```

The [size calculator](capacity.py) counts unique FP32 parameters from the actual model object, including frozen parameters. The control FFN uses 4,128 channels for parameter matching. Research uses 4,096, 20 encoder and 16 decoder layers before any hierarchy collapse. Both have width 1,536, 24 query and four K/V heads, and 512-wide embeddings.

Under the [native optimizer](../training/train.py), a trainable tensor contributes one FP32 gradient, two FP32 AdamW moments and one FP32 step scalar. With P parameters, T trainable elements, K trainable tensors and B buffer bytes, model plus gradients plus optimizer takes `4P + 12T + 4K + B` bytes per rank when gradients are present. The checkpoint tensor payload takes `4P + 8T + 4K` plus persistent buffers. We count once per shared object. Fused DDP uses gradient bucket views. Autocast copies, workspace, communication overhead, optimizer transients, activations, context state and allocator slack still need measurement.

| Example | Parameters | Frozen | Student optimizer bytes | Per-replica static GiB including teacher | Checkpoint tensor bytes |
|---|---:|---:|---:|---:|---:|
| S21 local | 1,013,403,681 | 393,216 | 8,104,084,848 | 15.10 | 12,157,699,572 |
| S23 latent | 1,013,403,937 | 393,216 | 8,104,086,896 | 15.84 | 12,157,702,644 |
| S34 dense | 1,011,004,928 | 0 | 8,088,040,300 | 15.07 | 12,132,060,012 |

S23 and S24 keep the frozen 199,635,840-parameter teacher, 798,543,360 bytes under FP32, plus a 640 × 256 nonpersistent projection basis. The clock model assumes historical teacher preparation was charged once. Student-side teacher inference still consumes update time. The dry review checks the existing teacher commitment and projected topology. The future worker must verify the actual checkpoint and placement.

With the current [worker](../confirmation_training/worker.py) and [checkpoint rules](../long_training/worker.py), every stage retains the first, replay, profile and terminal state, plus steps 128 and 512 across the run. The 22 unique pins and every 128th step yield at least 112 writes per complete arm. S23 needs at least 249.1 GiB retained and 1.362 TB of cumulative tensor writes. Pauses, cost pins, best and rolling recovery points, temporary files and checkpoint metadata can add space or I/O.

For the three full-cache controls the K/V count is `2 tensors × 2 bytes × 4 heads × 64 channels × 36 layers × length × batch`. The research model uses one shared archive, a 4 GiB K/V floor at batch eight and 524K. Tiny two-piece CPU BF16 prefills check the formula against the actual caches. This is a payload lower bound. Full generation and prefill can consume more, including temporary old and new caches at once.

## Curriculum and cost semantics

The reader regenerates the actual permutation over 111 releases and 329,776 rows from the public inventory commitment. It verifies the phase-separated initialization, order, corruption and latent families. It checks the entire learning rate horizon at 0.0002 peak, 64-step warmup and cosine decay to 10%. The expected mix is 247,332 plain rows and 82,444 linked rows. Confirming physical payloads, domains, links, train/evaluation disjointness and row balance still requires authorized provenance checks.

| Width | Replay update | Profile stop | Last update | Cumulative positions |
|---:|---:|---:|---:|---:|
| 16,384 | 2 | 120 | 8,834 | 4,631,290,880 |
| 65,536 | 8,836 | 8,954 | 10,882 | 6,778,774,528 |
| 131,072 | 10,884 | 11,002 | 11,394 | 7,852,516,352 |
| 262,144 | 11,396 | 11,514 | 11,650 | 8,926,258,176 |
| 524,288 | 11,652 | 11,770 | 11,778 | 10,000,000,000 |

Step 8,834 uses 16 rows of width 15,936 and therefore streams two rows per rank. The historical [budget calculation](../costing/budget.py) assigns that one step the packed rate. This package models six rates in order, including a separate adjustment rate. Each width requires 20 warmups, 100 synchronized measurements, eight-rank replay and independent clearance. A 131,072 development check is required after 65,536 and again at 262,144. The separate standalone test remains held.

The default rates are the historical 200M 16K packed and streamed measurements divided by the illustrative work ratio `464.11 / 77.25`. This yields about 69,497 packed and 13,028 streamed positions per second per node. At unchanged short rates and a 20% reserve, the long stages require an effective 24,255.07 positions/s/node. The estimate is intentionally shared across both arms because no measurements are supplied. Different operator mixes, quadratic dense work, head costs, replay and memory pressure can change it substantially.

A common trainer-hour target above 800 per arm alone violates the phase budget. The default projection reaches the end of 262,144 at 880.74 hours per arm, so no target can satisfy both that budget and terminal-stage exposure under those assumptions. [The projection](cost.py) tests the first update at or above a registered target, including exposure bands, overshoot and inter-arm drift. It also checks all possible terminal-stage crossing intervals. This is a diagnostic and never chooses a target. The proxy clock uses update times. Real trainer time includes additional work, development and recovery. The separate 131K observer and scheduler overhead need separate accounting. Use authenticated trainer traces for actual selection. The two workers would require 16 cards within the existing 32-card total, subject to outstanding commitments and the overall 7,500-hour limit.

## Review interfaces

Only supply previously authorized, case-free aggregates. Do not provide private commitments, examples or raw reviewer packets to this package.

* `transfer_readiness.protocol.catalog()` takes no inputs and reports every candidate without a ranking or a proposed lock.
* `before(reg)` independently replays an existing [Registration](../confirmation_training/registration.py), including its external approval, recipe source, teacher, nomination, inventory and physical-order commitments. It derives the two 1B identities directly from the selected 200M recipes. The only architectural changes allowed are size and the 640-wide input for a latent teacher.
* `after(reg, review, handoff, future, approved_sha256=..., transfer_sha256=...)` also validates the aggregate return value of [confirmation.review.review](../confirmation/review.py), the externally issued confirmation decision, and the case-free transfer comparison intent. The two external digests correspond to the decision and the transfer intent, respectively. The decision's `review_sha256` is the canonical digest of the aggregate report. Its `protocol` is the reviewed lock digest. The upstream nomination, both variants, sources, physical seed-45 order, run IDs, model counts and earlier review must agree. This package supports the public protocol before a transfer execution extension exists and rejects unknown execution bindings.
* Timing scenarios accept `speeds={"candidate": [...], "control": [...]}` with six positive aggregate positions/s rates per arm and `reserve=0.2`. The standalone `cost.project` accepts optional registered bands, target and tolerance. Explicit scenario values remain projections.

The primary comparison requires matched 524K exposure, positive language and net recovery bounds, the joint seed rule, all qualified boundaries, the registered cost checks and the serving budget. Equal-position results are recorded separately. The reader checks aggregate consistency and cannot authenticate signatures, chronology, raw trajectories, panels, or the independent decision. Those remain under separate custody. One seed-45 transfer pair supplies document uncertainty conditional on that seed.
