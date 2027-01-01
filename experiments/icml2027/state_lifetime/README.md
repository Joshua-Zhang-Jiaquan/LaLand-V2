# Accounting for all ranks in a disposable student comparison

A rank can finish after the writer. The writer's clock also misses startup, shutdown and time between modes. This optional review joins both [controller audits](../state_receipts/README.md), both [memory records](../state_peaks/README.md), sixteen process lifetimes, the supervisor and **one** terminal allocation charge. It leaves the training recipe and timing measurements unchanged.

## Worker collection

Use two successive groups of eight fresh processes on the same allocated node. All processes and their supervisor must share a PID namespace and the same host monotonic clock. Keep individual witnesses private. The following calls extend the existing memory procedure. The custodian supplies the reviewed plan pin and the external sealing operation.

```python
clock = state_observe.Clock()
opening = state_lifetime.start(plan, plan_pin=plan_pin, slot=slot, rank=rank, clock=clock)
opening_pin = seal_independently(opening)
# Use this clock for the complete state_peaks procedure through teardown.
part = monitor.finish()
closing = state_lifetime.finish(
    opening, start_pin=opening_pin, clock=clock, peak=part, audit=audit
)
closing_pin = seal_independently(closing)
if rank == 0:
    body.update(closing["clock"])
```

Seal the opening before device initialization. Finish calls `clock.finish()` once on every rank after the final memory reading. Preserve each opening, closing, peak record and its independent pin. Match every rank's audit to the same mode audit. Keep both clocked receipts, controller audits, and ordered lists of eight peak records separately sealed.

## Supervisor and charge

The supervisor brackets its whole lifetime and each process group. In every bracket record Unix `start_ns` then monotonic `origin_ns` on entry, and monotonic `stop_ns` then Unix `end_ns` on exit. Use integer nanoseconds. The worker clock's two-second drift limit also applies here. Record each rank's monotonic `spawn_ns` immediately before creation and `reaped_ns` after waiting for that process. Close the group only when all eight exits are known. A process that misses this bracket holds the review even when the writer reported success.

| Private object | Required fields |
|---|---|
| Supervisor | Four clock fields, `version="state-lifetime-v1"`, plan digest `plan`, plan identity's `allocation` and device `node` digests, chronological `windows` |
| Window | Four clock fields, `mode`, rank-ordered `exits` |
| Exit | `rank`, fresh `pid`, `exit_code=0`, `spawn_ns`, `reaped_ns`, independently sealed digests `opening` and `closing` |
| Terminal | `allocation`, SHA-256 of the private close bytes as `raw`, `status="job_succeeded"`, `cards=8`, integer `running_time_ms` and `max_running_time_ms` |
| Charge | Supervisor digest `supervisor`, the complete `terminal` object, integer `charged_h100_ms` equal to eight times the terminal running time |

The custodian authenticates the request, close, project, device assignment, billing and unique ledger entry externally. Pin the normalized terminal independently of the charge. Require the entire supervisor span to fit the paid time. Keep failed attempts and their costs separately. The verifier reads no scheduler or ledger and cannot detect reuse across separate reviews.

## Offline review

```python
result = state_lifetime.verify(
    plan, first, second, audits=audits, peaks=peaks, starts=starts, ends=ends,
    supervisor=supervisor, charge=charge, pins=pins,
)
```

All arrays are lists in plan order and then rank order. Use canonical `state_measure.digest` for private objects. Reject duplicate keys when decoding. The independent `pins` dictionary contains `parent_meta` from the [parent review](../state_score/README.md), `plan`, `supervisor`, `terminal`, `charge`, two digests each for `receipts`, `audits` and `peaks`, and two lists of eight digests each for `starts` and `ends`. Each peak digest covers a complete eight-rank list. Retrospectively hashing a supplied bundle cannot establish independent custody.

At updates 2, 3, 4 and 123 the existing lifecycle records expose elapsed marks. The latest previous mark precedes the next update barrier. The earliest next mark follows the reduction of the slowest rank time. The common interval must therefore cover the sum of these slowest times, allowing the existing one-nanosecond rounding allowance per update. This checks four boundaries without reconstructing individual rank event timelines.

Only the aggregate return is suitable for sharing. The two supervisor windows, before, between, after and outside-supervisor intervals sum to billed time. Each rank span includes time before and after the writer. These are nested diagnostics. **Only `charged_h100_hours` contributes to cost**, once. The original paired worker hours and update times must never be added again. The review reports numerical equality and separate update and lifecycle memory flags. It grants no approval, training credit or evidence of speed on its own.

## Generated checks

From `experiments/icml2027` run

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  python -B -m unittest discover -s state_lifetime/tests -v
```

These tests exercise the real timing and memory validators with synthetic records. Six clock and memory tests can also run with the standard library alone using `python -BS -m unittest state_lifetime.tests.test_lifetime`. Two further tests run the real disposable controller and its receipt verifier with a tiny optimizer, scripted update measurements and synthetic clocks. Their adapter permits only synthetic input. It also verifies rejection of a different parent commitment. Production verification requires a worker plan and the unchanged controller verifier with its training dependencies. No real allocation or model measurement was performed.
