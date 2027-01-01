# Sustained synthetic D2 updates

Call `sustained_step.run(device, emit, arithmetic=prior)` on every member of a
fresh, caller-owned hardware group. The caller first authenticates the raw
arithmetic report through [basis](../sustained_protocol/bundle.py). Omit
`arithmetic` only for the CPU rehearsal. The hardware path expects one node, eight full H100s in rank
order, native BF16 and allocator, the default stream and the 0.947 allocator
fraction set before model allocation. The caller is responsible for admission,
process setup, aborting peers on failure, recording charges and closing the group.
This package provides no hardware launcher.

Use one uninterrupted [generated candidate](../generated_device/build.py) with
fresh seed-42 student and frozen teacher. Generated step numbers 10,883 through
11,002 select the [input rows](../generated_step/ROWS.md) and scheduled learning
rates. AdamW counts start at zero. The runner includes exactly 120 optimizer
updates without a restart. All are synthetic and contribute zero training credit.

- The [update clock](../state_trial/update.py) starts after the barrier and peak
  reset. It includes row generation, target planning, transfers, the original
  teacher and student, backward, synchronization, clipping and AdamW. Only the
  second row synchronizes gradients. `seconds` is the FP64 maximum across ranks.
- Each update retains references to its small input tensors through verification.
  The observer makes no gradient copies and retains no teacher output. Board and
  allocator readings follow device synchronization. Every rank must satisfy
  reserved ≤ 94.7% and estimated board use < 96.8% on each update. End-of-update
  busy is optional. A transient external spike can escape the board estimate.
- Source comparisons, digests, callback emission and post-clip fingerprints
  (counts 1, 2 and 120) run outside the optimizer interval. Rank zero's cumulative
  `elapsed_ns` includes overhead **before** that update's mark. Worker lifetimes
  also include setup and final checks within the runner. Launcher time is separate.
- Rank zero emits an `update` event per successful step. A limit violation emits
  `memory-limit` and aborts. No partial output supports a throughput claim.

A 100-update window after 20 warmups covers 209,715,200 physical positions.
Each update has 1,572,864 ordinary targets and 256 answer targets. Report rates
separately. Generated layouts and a fresh teacher cannot determine data-dependent
training throughput, quality or speed relative to a native baseline.

Before building the student, check at least 64 GiB of available host memory
through the visible cgroup limits. Before the first update compare runtime,
configuration, allocation class, model and teacher identities with the earlier
arithmetic experiment. After committing each of the first two events compare
that update on all ranks with its candidate reference. A single difference
ends the attempt before the next update. The rank-zero writer shares success
or failure with the group after each callback. These collectives occur
outside the update clock and add to elapsed time. A process crash or broken
collective still requires launcher cleanup and full charge reconciliation.

## Warmup timing

During warmup updates 9–16 the [section observer](sections.py) records pairs
of CUDA events on the default stream around input preparation, teacher
targets, student forward and backward on each of the two rows, followed by
gradient clipping and AdamW. This covers one rotation of the generated
answer rows. The observer keeps the row lease, synchronizations and optimizer
bytecode intact. There is no stream synchronization between events and no
operator trace. Read the events after the ordinary update synchronization.

Updates 17–20 separate the section observations from the 100 timed updates.
The CPU mirror uses monotonic host time for structural checks only. To test
that instrumentation leaves the trajectory unchanged, compare the full
120-update CPU report before and after enabling the event observer. Exclude
only the worker clocks, section intervals, instantaneous rates and cumulative
marks. Compare all data commitments and metrics and the three state signatures.

## Generated CPU verification

From `experiments/icml2027` in the research environment run

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s sustained_step/tests -v
export WORK="$(mktemp -d)"
python -B -m sustained_step.rehearse --full --control > "$WORK/control.json"
python -B -m sustained_step.rehearse --full > "$WORK/timed.json"
python -BS -m sustained_step.compare_cpu \
  --control "$WORK/control.json" --timed "$WORK/timed.json" | cmp - cpu.json
```

The helper creates two local Gloo ranks and runs a separate trusted
[arithmetic rehearsal](../generated_device/rehearse.py) before the measured
candidate. Both ranks check the first two generated updates exactly, including
metrics, parameter and buffer fingerprints, AdamW groups and moments, clipped
gradients and the initial teacher. The CPU mirror uses 256 positions, a tiny
FP32 teacher and unfused AdamW. Without `--full` it returns only two updates
for testing. Both CPU paths have null board readings and no hardware meaning.

The [paired comparison](cpu.json) records the digest of both trajectories
after removing the clocks and rates. Its identity includes the reported
PyTorch version. Repeating the comparison on a different software build
requires a new local report. The first two steps have a separate reference.
Steps 3–120 test agreement of the same implementation with and without
instrumentation, with model and optimizer fingerprints at the end.
