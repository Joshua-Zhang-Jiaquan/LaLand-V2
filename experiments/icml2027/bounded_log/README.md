# Bounded JSONL logging control

The QR7 rank-zero loop opens, appends, flushes and closes its metrics
file on every update. The supplied QR7 H2 summary from 03:30 to 03:35
UTC shows 15 unscheduled post-update gaps longer than one second,
within 45.74 seconds of gaps. The interval had zero scheduled decisions. The
five known console steps account for 0.004 seconds combined. These
observations leave the cause unresolved.

This CPU reference is independent of the workers. Synchronous mode is
the default. The [generated delay control](CONTROL.md) compares two
dispatch strategies using the same persistent unbuffered handle and a
flush per row. It does not reproduce the worker's per-update open and
close costs.

## Contract

```python
from bounded_log import Journal

with Journal(path, asynchronous=True, capacity=8) as log:
    accepted = log.append({"step": 1, "loss": 3.25})
    confirmed = log.barrier()
    log.append({"event": "control", "step": 1}, kind="control")
    # Finalize and verify the actual checkpoint separately before recording it.
    log.append({"event": "checkpoint", "step": 1}, kind="checkpoint", fsync=True)
    log.append({"event": "end", "step": 1}, kind="terminal")
local_counters = log.metrics()
```

* Give the path to a single owner. Only the creating thread may append,
  issue barriers or close. The caller must exclude other handles,
  processes, file rotation and forks for the lifetime of this journal.
  No interprocess lock is acquired.
* Pass plain dictionaries with string keys and plain JSON values.
  Serialization on the caller snapshots nested values before admission.
  Do not mutate the input during serialization. Invalid types, nonfinite
  floats, nesting beyond 64 levels and rows over `max_record_bytes`
  (default 1 MiB including the newline) fail before admission.
* One writer handles admitted requests in order. Capacity includes
  the operation in flight, waiting records and flush requests. The
  producer blocks at the limit. Allow memory for one more producer
  snapshot and temporary encoding work. No records are silently dropped
  to make room. There is no per-update thread or list of measurements.
* `append` returns the session-local record number. An ordinary
  asynchronous metric return confirms admission only. Use `barrier()`
  to wait until every preceding record has flushed. The returned number
  identifies that exact prefix. A plain `Journal(path)` performs each
  write and flush on the caller before returning.
* Pass `kind` explicitly for control, checkpoint and terminal records.
  These calls wait for the preceding prefix and their own flush. The
  API adds no fields to the payload. A terminal event prevents further
  appends. `fsync=True` also waits for file synchronization. A successful
  log call cannot certify model state, directory persistence or remote
  filesystem behavior. Publish a saved event only after the model files
  have independently passed their required checks.
* Always use a context manager or `close()`. Close drains, joins the
  optional non-daemon writer and closes the handle. Use
  `close(fsync=True)` when the final prefix requires a sync. A stuck
  operating-system write can still block admissions, barriers or close.
  Keep pause, stop and deadline decisions on the existing control path
  at their existing cadence. Never delegate those checks to this queue.

## Recovery

A short write, flush, synchronization or close error raises `LogFailure`
with the original cause. In asynchronous mode a failure becomes visible
at the next admission, barrier or close. It wakes waiting callers, stops
the writer and discards unconfirmed queued successors. The error stays
latched. Do not replay automatically. A complete record may have reached
disk even if its acknowledgment failed. Reconcile stable application IDs
against the complete on-disk prefix before deliberately retrying missing
events. The session counter resets on reopen.

By default an existing file without a final newline raises `TailError`
and stays unchanged. Only after exclusive ownership, backup and
reconciliation, `repair_tail=True` may be used to truncate everything
after the last newline and sync the repair. This can remove a valid JSON
object lacking its newline, or the entire file if no newline exists.
The scan uses bounded blocks. Earlier complete lines are preserved
without authenticating or parsing them.

## Local measurements

`metrics()` returns a fixed-size snapshot. Durations are monotonic
wall-clock nanoseconds.

| Counter | Scope |
|---|---|
| `serialization_ns` | Caller validation and serialization, including rejected encoding attempts |
| `backpressure_events`, `backpressure_ns` | Producer waits for capacity |
| `barriers`, `barrier_wait_ns` | Explicit and event barriers including close, and caller time waiting after async admission |
| `writer_service_ns`, `writer_max_ns` | Total and longest write, flush or sync service request, including failed attempts |
| `queue_delay_ns` | Sum of admission-to-service delays across requests |
| `accepted`, `flushed`, `synced` | Session record count and last confirmed flush and sync prefixes |
| `accepted_bytes`, `peak_outstanding` | Encoded bytes admitted and peak number of outstanding requests |
| `tail_bytes_removed` | Bytes removed by an explicitly requested repair |

Writer service runs on the caller in synchronous mode. Concurrent waits,
queue delays and service times can overlap. Measure end-to-end wall
time separately. Opening, final handle close and thread startup or join
are outside the service counters.

From `experiments/icml2027` run the generated checks with

```bash
python -BS -m unittest discover -s bounded_log/tests -v
python -BS -m bounded_log.intervention
```
