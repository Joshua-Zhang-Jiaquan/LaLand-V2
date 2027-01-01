# Exact decoder replay on the tiny D2 update

This opt-in CPU audit compares a fresh `state_device` D2 student with the same
student under `replay_row.Session`. Both paths have `candidate=True`. It uses
only generated inputs, two loopback Gloo ranks and temporary scratch.

Run from `experiments/icml2027` after integrating `replay_row` in the same tree.
The audit has no fallback when that package is absent. Use the environment
that produced the [pinned CPU witness](../generated_device/README.md#cpu-reproduction).

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -BS -m unittest discover -s replay_audit/tests -v
python -BS -m replay_audit
```

The tests check bindings, counters and reporting with standard-library fixtures.
Only the last command starts workers. It requires PyTorch and NumPy in the
child interpreters. The parent supervises them with the original six-minute
timeout. Run twice and compare stdout bytes for independent replay.

## What must agree

Private copies of the [trajectory](../generated_device/trajectory.py) bind a
common constructor and an update wrapper. Each arm runs seed 42 at schedule
steps 10,883 and 10,884, saves after the first update, then restores into a
new student and repeats the second. The integrated arm creates a fresh session
after each build and enters it around each complete update.

Each rank has two 256-position rows with 64-position segments in groups of two.
The global batch has three plain rows and one with 16 answer targets. The linked
row moves from rank zero to rank one between updates, always in the first
unsynchronized slot. Both synchronized rows are plain. The driver checks the
actual inputs, row seeds, detached teacher outputs, answer offsets, objective
and optimizer schedule. It compares the two distinct local gradients, shared
gradients before and after clipping, model buffers, weights, AdamW moments and
counters. Session exit must leave the checked state intact.

The integrated path must report two rows and eight each of initial, reused and
backward calls per rank per update. Counters must accumulate across the first
two updates and reset on restore. All five comparisons must be exact. The
complete internal witness must reproduce `generated_device.entry.DRIVERS[1]`,
including its pinned runtime version. Only aggregate JSON leaves the launcher.
A different runtime can invalidate the fingerprint even when the two arms agree.

This tests the CPU replay and training bridge. It gives no CUDA graph, NCCL,
speed, memory or long-context evidence and earns zero training credit.
