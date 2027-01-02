# Injected write-delay control

This local standard-library test uses temporary files and 24 generated
metric dictionaries followed by a terminal event. Before each metric the
caller sleeps for 2 ms. Each write sleeps for 3 ms. Both modes use the
same JSON encoder, persistent handle, per-row flush and final drain. The
asynchronous capacity is four including the active request. These
sleeps are scheduling requests. Their observed wall time can differ.

Every pair produced identical ordered records and bytes. The 25 records
occupy 703 bytes with SHA-256
`f6db94a99e8d3870efdd003c30191f03e4830a367d62aeb39e81fedfbb9d1121`.

In an initial check before adding a size precheck, synchronous and
asynchronous elapsed times were 126.550 and 158.978 ms. The asynchronous
writer's longest service time was 39.053 ms. Caller backpressure reached
95.930 ms. This exploratory run is separate from the six alternating
pairs below using the final validation path.

All times are milliseconds. Wait columns and longest service refer to
the asynchronous run. Elapsed times include startup and close.

| Pair | First mode | Sync elapsed | Async elapsed | Capacity wait | Barrier wait | Longest service |
|---|---|---:|---:|---:|---:|---:|
| 1 | Async | 126.668 | 92.851 | 15.921 | 25.471 | 3.173 |
| 2 | Sync | 126.521 | 82.674 | 19.924 | 12.322 | 3.111 |
| 3 | Async | 126.587 | 277.723 | 153.013 | 12.323 | 73.048 |
| 4 | Sync | 278.931 | 79.698 | 16.978 | 12.676 | 3.375 |
| 5 | Async | 126.498 | 79.218 | 16.834 | 12.284 | 3.095 |
| 6 | Sync | 126.352 | 180.606 | 52.956 | 12.333 | 39.286 |
| Median | | 126.554 | 87.762 | 18.451 | 12.328 | 3.274 |

The asynchronous path finished sooner in four of six pairs. Pair 3 shows
how a full queue can still stall the caller. The observed spread and
the artificial sleeps preclude a training speed estimate. The cause of
the QR7 gaps remains open. To assess it, separately time serialization,
per-update open, append, flush and close alongside the other work
between updates under matched conditions.

To repeat the ordering from `experiments/icml2027`, use

```python
from bounded_log.intervention import run

for pair in range(6):
    print(run(async_first=pair % 2 == 0))
```

The control compares bytes and parsed records on each invocation.
Timings vary with local load and filesystem behavior.
