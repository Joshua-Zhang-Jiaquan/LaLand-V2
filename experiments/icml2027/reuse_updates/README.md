# Strict generated D2 reuse trials

These adapters use a caller-owned strict process group. Both require
`reuse_session.Session`, deterministic algorithms with errors enabled and the
registered workspace setting before Torch starts. The caller owns release
pins, admission, device checks, preflight, logging, failure handling, accounting
and final verification. Include this package's `__init__.py`,
`replay_six/__init__.py`, `reuse_session` and their dependencies in the release.
Record the arm definitions in that release because the original report schema
does not distinguish them.

## Numerical comparison

`reuse_updates.witnessed(device, emit)` returns the existing `(report, parts)`.
Both arms use fresh `state_device` D2 builds and the same regenerated teacher.
The `n` sessions use decoder replay. The `c` sessions add decoder weight refresh
and teacher continuation reuse. All four sessions enable target auditing.
Each arm executes steps 10,883 and 10,884, restores the first update into a
new machine and repeats step 10,884.

The [strict inspector](../stable_device/diagnose.py) keeps the original
independent scans of local gradients and all synchronized state. The
[trajectory](../generated_device/trajectory.py) retains all five comparisons,
including failed comparisons, original events, board checks and scratch
cleanup. A memory-limit return still reaches its original event handler.
These instrumented steps supply no throughput estimate.

## Independent timing

After separate same-release numerical verification, pass the verified
arithmetic core to `reuse_updates.run(device, emit, arithmetic=core)`.
One new enhanced session runs all 120 updates with duplicate target auditing
disabled. The [timing engine](../sustained_step/engine.py) retains warmup
prefix verification, section sampling, peak checks, DDP checks, events and
snapshots. Its setup clock includes session creation. Peak resets may omit
transient setup allocations. An event can precede the final session checks.
Accept only complete verified reports.

For each build the adapter checks counts from zero and after every successful
update. It closes the session on the last update and on exceptional exit.
Only private function bindings change. A final collective checks that all
ranks completed the expected sessions and preserved RNG states. Both trials
use generated inputs and earn zero training credit.

## CPU checks

Run from `experiments/icml2027`. The unit suite uses standard-library fixtures.
The optional smoke test needs the [pinned CPU environment](../generated_device/README.md#cpu-reproduction)
and two loopback Gloo ranks. It checks the exact existing six-update
fingerprint. Add `--timing` to also compare two fresh CPU updates against
the enhanced witnesses, including events, inputs, losses, clipped gradients,
weights and optimizer state. This CPU check uses FP32 targets and cannot
establish CUDA graph parity or sustained throughput.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -BS -m unittest discover -s reuse_updates/tests -v
python -BS -m reuse_updates.smoke --timing
```

Within an existing strict two-rank CPU group, `reuse_updates._run(device, emit, _limit=2)`
exposes the same prefix alone. Calling `run(device, emit)` on that group
uses the complete tiny 120-update mirror.
