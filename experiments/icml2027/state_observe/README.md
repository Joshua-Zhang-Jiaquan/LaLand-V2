# Observing paired predictive-state updates

These helpers supply the per-rank observations required by [state_measure](../state_measure/README.md). They register no trainer, dispatch no work and grant no training credit. Only generated CPU inputs have been exercised. Treat the raw records, typed hashes and input commitments as private.

## Before either treatment

The custodian verifies the teacher, parent checkpoint, eight devices, allocator, precision, immutable software and data releases. Independently derive the live recipe and model settings and compare them with `state_measure.spec`. Freeze the two modes and order, identity, initial state and sampler. Keep external witnesses for the plan and both receipts. A copied plan cannot establish the worker identity.

For each of the 120 ordered updates in one width, use its actual starting row and the already verified map from `training.config.releases`. Compute the expectations separately from the timed runs.

```python
from state_observe import Address, expected, sampler

schedule = []
for step, begin, bundle in verified_updates:
    at = Address.reviewed(bundle, releases, step=step, begin=begin)
    schedule.append((at, [expected(bundle, at, r) for r in range(8)]))
sampler_pin = sampler(schedule)
```

Each digest binds the packet release, step, cumulative positions, packet start and row offset. It includes the two ordered members and their seeds, typed IDs, masks, AR times, loss weights, absolute target offsets and linked label counts. The independent CPU calculation reconstructs active slots from the packet annotations. The observed calculation uses tensors at the row call, checks input versions through backward and verifies each candidate segment's selector against the actual AR weights. Rank order matters even when two rows contain identical text.

Use `fingerprints(model, opt, step, gradients=False)` on the unwrapped student immediately after each authenticated load. First clear stale gradients and retain restored optimizer settings until after hashing. Require the full records to agree across all ranks and match the relevant prior witness. The return is a pair of the state dictionary of hashes and an optional sample digest. The gradient-bearing path also checks the 11,523 native sample values and fingerprints 3,762 clipped gradient values using the same stride. All 237 AdamW counters must equal the update step.

[Typed model, group, moment and gradient hashing](../stream_update/state.py) includes complete tensors. When a model has nonpersistent buffers, the model digest is the canonical digest of a dictionary containing `state_dict` and `nonpersistent`, each a typed fingerprint. This covers the [fixed teacher target projection](../architecture/refinement.py) omitted from serialized weights. Use the same procedure for the witnessed initial state. Call `teacher_hash(teacher)` before and after each treatment and check the frozen teacher on every rank.

## Measurement boundary

Create one `Clock()` at worker entry. Use the actual event index in `state_measure.EVENTS`, including both discarded probes and the second-update trace. At each update construct a fresh address from the observed bundle and independently verify the identity. The live path checks the running process group, indexed H100, default stream and device record. It expects a single eight-card node with local device index equal to rank.

```python
from state_observe import Clock, RankUpdate, assemble, memory

capture = RankUpdate(plan, identity=observed_identity, mode=mode,
                     index=index, rank=rank, address=at)
```

Synchronize all ranks, then call `clock.begin(reset_peaks)` with the local allocator peak reset callback. Include batch planning, transfers, teacher computation, both student rows, reductions, clipping and AdamW. Inside the existing DDP synchronization context use the same objects that participate in the actual row call.

```python
with capture.row(net, members, rows, linked, seeds, options["teacher"]):
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        result = net(*rows, **options)
        loss, chunk = combine(result, linked, batch, recipe, world)
    loss.backward()
```

Keep native trace and loss accumulation intact. The context owns [state_device.row_scope](../state_device/README.md) for the candidate and reads its lease and derivative counters. Do not wrap that row twice. Logical tile counts come from the verified active offsets. Candidate counters also witness actual vocabulary operations. Teacher positions count the passed hidden-state rows. The caller must still witness real teacher execution and protect the entire training path.

Immediately after AdamW call `seconds = clock.stop(synchronize)` with the local device synchronization callback. Collect the allocator statistics and end-of-update free and total bytes before any fingerprints. Pass missing utilization as `None`. Reduce the **same** local seconds with FP64 MAX across ranks and use the result for the native global seconds and throughput. Use a single elapsed mark after that reduction.

```python
reading = memory(stats, free=free, total=total, capacity=observed_device["memory"],
                 busy_percent=busy_percent)
elapsed_ns = clock.mark(metrics["seconds"])
part = capture.finish(opt, metrics, seconds=seconds, memory=reading)
parts = gather(part)
event = assemble(plan, mode, index, parts, expected=schedule[offset - 1][1],
                 elapsed_ns=elapsed_ns)
```

Here `offset` is the one-based credit offset of that event, including repeated offsets. `metrics` contains the original global objective report, gradient norm before clipping and full synchronized update fields. Gather in rank order and retain rank zero's event. Hashing and assembly occur after the update timer and contribute to overall worker time. Input references live through the memory reading. At width 524,288 the two rows can retain about 13.31 MiB in logical tensor bytes before allocator rounding. Teacher activations are never retained by this observer. The extra checks, timing callbacks and retained references can affect memory and throughput. Neither board sampling nor peak resets capture every external or between-update allocation.

The caller remains responsible for rank-consistent error handling and actual [restart ordering](../cycle_four/replay.py), both parent reads, the first-credit save and restore, snapshot hashes and independent receipts. Use `clock.finish()` after teardown for worker clock fields. Keep failures separately and verify complete receipts with `state_measure.compare`. These helpers cannot reconstruct missing observations from aggregate logs, certify scheduler evidence, demonstrate H100 performance or make an admission decision.

## Generated checks

From `experiments/icml2027` with the repository dependencies installed, run

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s state_observe/tests -v
```

The tests include a tiny D2 CPU candidate backward, generated AR packet rows, a small 237-tensor AdamW state, clock and allocator mocks, and both complete synthetic receipt layouts from the verifier fixtures. Reassembling synthetic records checks serialization and corruption handling. It makes no distributed or device measurement.
