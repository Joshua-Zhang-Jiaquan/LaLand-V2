# Disposable student replay controller

`state_controller.run` coordinates one mode of the [paired measurement](../state_measure/README.md) on each rank. It takes an already initialized [Trial](../state_trial/README.md) and three I/O callbacks. It has no entry point, path lookup, launcher, training cursor, release authority or advancement decision. Only generated CPU inputs have been exercised.

## Integration boundary

Create a fresh worker, clock and trial for each slot, following the state_trial contract. A separately reviewed worker must authenticate the parent and its training history, teacher and sidecar, schedule, release, software, reservation, hardware, plan and external pins. Supply the complete verified training release map. Every rank makes the same call.

```python
from state_controller import run

body, audit = run(trial, packet=open_packet, restore=load_checkpoint, save=save_private)
```

| Callback | Required behavior |
|---|---|
| `packet(name)` | On each rank, open the verified training packet and return the native `data.Bundle` and the observed SHA256 of its release file. Keep the packet immutable. |
| `restore(role, student, opt, expected, sha256)` | On each rank, verify the bytes, sidecar, full lineage and expected metadata, restore the unwrapped student and optimizer strictly, and return the observed SHA256 and the actual payload metadata. The role is `parent` or `snapshot`. Preserve the loaded learning rates and groups. |
| `save(student, opt, meta)` | On rank zero only, atomically write a new private snapshot in isolated scratch, verify its bytes and metadata by readback, and return its observed SHA256 and metadata. Preserve the resident model, optimizer and gradients. Make the snapshot visible to every rank. |

Use the original [restore checks](../training/store.py) with fully authenticated sources. The writer needs a dedicated private destination with no training publication or pointer changes. A transport must never echo an expected hash as proof of I/O. This controller checks returned evidence, resident state and agreement across ranks. It cannot observe a filesystem read or verify the authority of external witnesses. Keep the callbacks local to each rank and avoid collectives inside them.

The worker owns scratch cleanup, failure accounting, synchronized teardown and aborting peers on device or collective failure. An error invalidates the mode. Discard the partial state and retain the failure separately. A partial optimizer step cannot be rolled back here.

## Replay and evidence

The controller checks all 120 addresses against the [10B schedule](../cycle_four/replay.py) before the first restore. It retains one packet across adjacent uses. Learning rates use absolute steps and cumulative positions after the restored groups have been observed.

| Order | Disposable actions |
|---|---|
| 1 | Restore the parent, then probe offsets 1 and 2. |
| 2 | Restore the same parent, repeat offset 1 for credit in the comparison and check its probe. |
| 3 | Save the first credit. Recheck the writer's resident state, trace offset 2 and discard that update. |
| 4 | Restore the saved first credit, repeat offset 2 for credit and check both its probe and trace. |
| 5 | Credit offsets 3 through 120 and finalize the teacher witness. |

All three restores run the original counter, finite tensor and nonnegative moment checks with only the transport privately rebound. Trial verifies full state before the next learning rate is set. The snapshot binds the mode, plan, parent and complete first-credit event. This disposable sequence omits the live trainer's additional immediate cursor reloads after credits one and two. Its timings include controller overhead and cannot establish full training cost.

The two probes and trace each use [the original replay comparison](../training/qualification.py). The six scalar comparisons use relative tolerance 0.002 and absolute tolerance 0.00001. The 11,523 sampled values use the original elementwise `torch.allclose` with those tolerances in probe-or-trace then credit order. Each sample must match the rank's event digest including 3,762 clipped gradient values. Probe `exact` covers the six scalars and numerical sample. Full-state drift, gradients and background remain visible in the separate paired verifier. Execution checks cover all eight ranks, teacher operations, phase totals, logical bytes and the mass audit.

Keep the results private. The unclocked `body` retains the state_measure schema. The separate `audit` binds its canonical digest, snapshot metadata, parent metadata digest, restart checks, trace comparison and execution counters. The restart section counts two probes and their two credits. Total counts include 120 credits and three discards. The execution digest covers canonical JSON. It cannot replace a live trainer's file checksum.

After releasing worker resources, add `body.update(clock.finish())` on rank zero. Seal the complete receipt and separate audit independently. Verify both chronological modes with `state_measure.compare` and externally witnessed pins. Preserve the original funding, memory, hardware, replay and training review gates.

## Generated checks

From `experiments/icml2027` with repository dependencies installed, run

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s state_controller/tests -v
```

The tests use a tiny parameter list with the registered sample lengths, CPU AdamW, serialized in-memory states and the real Trial load and save hooks. They exercise all three width schedules and both mode labels using synthetic addresses, metrics, ranks, traces and times. They check tolerated drift and reject corrupt restores, altered resident state, changed schedules, incomplete rank evidence and invalid replay or execution records. No student forward, real teacher, device, collective or training archive is involved.
