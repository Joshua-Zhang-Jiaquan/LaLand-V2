# Synchronized serving protocol

`evaluation.serving.measure` accepts an approved evaluation model, an aligned batch of clean token IDs and a checkpoint digest. Run the candidate and efficient control on identical hardware, prompts, seeds, precision, warmups and repeat counts. No worker is submitted by the module. CPU measurements exercise invariants only.

| Cell | Measurement |
| --- | --- |
| Batch | 1 or 8 real requests with equal prompt lengths |
| Span | 16,384, 65,536, 131,072, 262,144 or 524,288 |
| Full prefill | A distinct pass that commits the entire span |
| Served request | Fresh prefill of span minus 256, followed by exactly 256 generated tokens |
| First return | Time from request start through delivery of the first output block |
| Total latency | Time from request start through delivery of the complete output |
| Decode latency | Time from completed request prefill through delivery of the complete output |

The two passes keep even the final 524,288-position measurement within the model limit. The displayed TTFT is the first user-visible block return. It includes any work the decoder does before returning that block. Tokenization, input staging and output grading are outside the synchronized timer. Every warmup, repeat and separate instrumented replay must emit identical tokens. The procedure charges all scheduled output slots without an early EOS stop. Predeclare the number of repetitions and retain raw timings when interpreting noisy upper quantiles.

The report includes p50 and p95 timings, GPU-seconds per generated token with and without prefill, optional GPU-seconds per correct answer on supplied exact prefixes, and allocator high-water marks. Host process peak RSS is a lifetime counter. The optional NVML cumulative energy reading refers to the entire board. Missing readings are left unavailable. Share the device with no unrelated workload during timing.

The separate `controls.meter.instrument` replay counts application-level state, K/V, archive and index storage, page insertion, queries, staging and transfers. State storage already includes its components. Summing overlapping component peaks double-counts memory. Counters unavailable on a given architecture remain absent. Logical page loads and transfers do not establish measured hardware-bandwidth utilization.

`compare` requires the complete ten-cell H100 BF16 grid for distinct predeclared checkpoint digests. It recomputes every summary from raw observations, verifies matched workload commitments and reports the request-time ratio against 1.30 in each cell. It fits the slope of log median full-prefill seconds against log length at each batch size, with a target of 1.2. Inspect the individual lengths and memory counters before drawing a scaling conclusion. The comparison does not promote a model.
