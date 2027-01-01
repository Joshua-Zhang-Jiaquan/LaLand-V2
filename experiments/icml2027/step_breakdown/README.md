# Where does a generated D2 update spend time?

This offline verifier covers warmup counts 9–16 of the [strict 131K recipe](../sustained_step/RUNNER.md). Those eight counts rotate 32 linked rows across both serial slots and all eight ranks. It admits only a complete rotation. No device, model, scheduler or user data is needed to check the arithmetic.

## Collect in a separate instrumented run

Preserve [the outer section clock](../sustained_step/sections.py), [update](../state_trial/update.py), row lease, teacher and synchronization. Before the timed update, preallocate and materialize 768 distinct timing events per rank. Inside that lease, bracket only the current student's bound `prepare`, `denoise` and `copy_head.loss` calls. Leave the guarded segment and CE methods intact. Restore all instance bindings in a finally block. Do not retain arguments, change outputs, add tensor hooks, read scalar tensors or synchronize inside a row.

The optional `Visit(mark)` helper holds one row and direction. The caller supplies a function that checks the current default stream, records the next private event and returns that event. Choose the forward or replay visitor using `net._lease.forward_done`. Use `with visitor.prepare(index)`, `with visitor.denoise()` and `with visitor.loss()` around their respective original calls. The zero-based segment index comes from the incoming prefix length in pages divided by 256. The first prefix is absent. Closing each pair in `finally` preserves a non-reentrant checkpoint's early-stop exception. A missing loss visit fails verification. Any actual update exception invalidates the attempt.

After the ordinary update synchronization, call `visitor.finish(lambda e: start.elapsed_time(e) / 1000.)` with that row's **forward** start or **backward** start, respectively. Keep the raw markers private. Confirm equal inputs, objective and optimizer fingerprints with the uninstrumented recipe independently. The marks themselves consume time. A separate graph path would need different instrumentation because replay need not re-enter Python.

## Private input contract

`verify_rank(count, rank, seconds, sections, breakdown)` checks one rank-update or raises `ValueError`. `summarize(updates)` accepts eight dictionaries in count order, validates the entire input before returning any aggregate, and never writes a file.

* Each update supplies integer `count`, rank-ordered `workers` with integer `rank` and float `seconds`, and rank-ordered `sections` and `breakdown`. If present, update `seconds` must equal the maximum worker clock. Other outer or worker fields are ignored.
* Per rank, `sections` holds ten float seconds. Inputs, teacher targets, forward and backward occur twice, followed by clip and optimizer. `breakdown` contains the two slot records in the same order.
* Each slot has exactly `linked` (bool from generated metadata), `forward`, `replay` and `ce`. The CE witness has five integers from the lease counts and per-row counter deltas, ordered as forward calls, replay calls, empty forward calls, empty replay calls, and table derivatives. Plain gives `[512,512,0,0,512]`, linked gives `[32,32,31,31,1]`.
* Each direction has 32 visits in chronological order. Each visit contains an integer index and six relative float seconds for the three start/end pairs. Every segment appears once. Forward requires increasing index order. Replay allows any permutation.

All clocks are finite and within the two-hour study limit. Markers must be monotone with no overlap. Adjacent timestamps can coincide. Each child's summed time must be positive across the row. Starting from a common event limits rounding drift. Permit a final endpoint discrepancy of at most the larger of 2 µs and 2⁻²⁰ times the enclosing seconds. Report the maximum absolute closure discrepancy. The outer sum uses [the existing warmup tolerance](../sustained_rate/phases.py) of 10 ms or 1%, whichever is larger. Signed wall minus event time stays visible.

## Interpret the result

The [actual segment](../target_offsets/model.py) determines four disjoint intervals per visit.

| Field suffix | Scope |
|---|---|
| `prepare` | Local writer, history, lookup, state refinement and pointer preparation |
| `decoder_alignment` | Shifted embedding, decoder, final RMS and alignment adjustment |
| `vocabulary_ce` | Denoise return to loss entry, including zero routing terms, target selection, vocabulary projections, FP32 CE and scatter |
| `pointer_loss` | Copy-head loss call |

`forward_` covers original calls. `replay_` covers these calls during backward. The forward remainder and **backward remainder** contain all intervening gaps, including work before the first and after the last visit. Backward remainder can include gradients, accumulation, synchronization waits and host dispatch gaps. These intervals cannot identify pure gradient time, NCCL overlap, utilization or isolated kernel speed. Input and teacher sections remain separate. Clip and optimizer appear only at rank-update level.

`all` averages 64 rank-updates. `slowest` selects one rank per update by largest wall time, breaking ties by first rank. `by_slot` splits plain and linked rows for both slots. Slot two synchronizes gradients. Empty subsets have only a count. `work` counts logical operations over both slots of all ranks and all eight updates. It uses the verified row types and CE witnesses plus fixed geometry. It cannot determine bytes moved or kernel execution counts.

Run the generated checks from `experiments/icml2027` with

```sh
python -BS -m unittest discover -s step_breakdown/tests -v
```

## Opt-in collection

[The runtime adapter](runtime.py) keeps the existing generated D2 path. It has no launcher and does not import Torch until a caller invokes the study. The caller retains responsibility for the [strict settings](../stable_device/settings.py), device capacity, arithmetic and release checks, source pinning, admission and accounting. It should check the complete kernel settings and numerical trajectory against the uninstrumented control. Treat the instrumented run as a diagnostic with zero training credit.

```python
from step_breakdown.runtime import run

original_report, private = run(device, emit, arithmetic=prior)
aggregate = private.summary()
```

The wrapper uses [the same engine](../sustained_step/engine.py) with two serial rows per rank. Its ordinary event callback and returned report keep their existing coarse format. The observer privately binds only warmup counts 9–16. All 768 events are materialized before the existing device synchronization. Per rank it appends raw timing detail to the same post-clock gather, then validates and removes that detail before normal progress emission. This increases the gather payload and can affect elapsed time between updates. Never publish `private.samples`. Discard partial samples after a failure.

A caller owning the generated loop can pass `Profile().update` in place of the engine's `_update`. Keep that same profile object throughout the trial. It checks one contiguous set of sampled counts. The normal engine's full execution and prechecks remain the reference. CPU mode uses 96 monotonic-clock markers per rank-update for structural testing only. The public timing summary requires the complete eight-rank geometry.

## Tiny trajectory check

The optional [CPU rehearsal](rehearse.py) uses the existing two-rank Gloo helper and fresh tiny models. It compares the original and observed first 16 updates, including the full row rotation, generated input digests, metrics, RNG, teacher identity, and clipped gradient, parameter and optimizer fingerprints after **every update**. It never reports CPU timings. The checks do not establish CUDA event behavior or hardware parity.

Run the independent fake-clock suite first with the earlier standard-library command. For the model check use the training environment on a Linux host with sufficient memory for two isolated CPU workers. From `experiments/icml2027` run

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES='' GLOO_SOCKET_IFNAME=lo
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B - <<'PY'
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

def worker(rank, store):
    from generated_step import driver
    from confirmation_training.binding import bind
    from step_breakdown.rehearse import check_cpu
    output = SimpleNamespace(value=b"")
    bind(driver._rank, run=check_cpu)(rank, store, output)
    if rank == 0:
        print(output.value.decode(), flush=True)

with TemporaryDirectory() as folder:
    store = (Path(folder).resolve() / "rendezvous").as_uri()
    children = []
    try:
        for rank in (0, 1):
            child = get_context("fork").Process(target=worker, args=(rank, store))
            child.start()
            children.append(child)
        for child in children:
            child.join(360)
            if child.exitcode != 0:
                raise RuntimeError("CPU rehearsal failed or timed out")
    finally:
        for child in children:
            if child.is_alive():
                child.kill()
            child.join()
PY
```
