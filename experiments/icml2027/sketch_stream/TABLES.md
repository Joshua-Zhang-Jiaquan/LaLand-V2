# CPU replay cost of the shared GR index

The correctness panel covers 64 development histories. Timing uses the first 16, four per domain, with one single-thread CPU replay each. Every request starts with 12,288 older IDs and 3,840 local prompt tokens, then scores 256 tokens. Only the local 4,096 positions supply pre-emission states.

## Complete requests

All times are milliseconds. Each total sums the same 16 requests. The median averages the eighth and ninth sorted request times.

| Clock | Total ms | Mean ms/request | Median ms/request | Zero ticks |
| --- | ---: | ---: | ---: | ---: |
| Process CPU | 13556.793954 | 847.299622125 | 846.4238895 | 0 |
| Thread CPU | 13556.745873 | 847.2966170625 | 846.4204215 | 0 |
| Wall | 47914.663753 | 2994.6664845625 | 3045.4697635 | 0 |

## Time by stage

Prefill runs from initialization through local ingestion. Serial work starts with the native score row and ends after recording each accepted token. Closing covers index release and the return to the caller.

| Clock | Prefill ms | Serial ms | Closing ms |
| --- | ---: | ---: | ---: |
| Process CPU | 769.120188 | 12787.249091 | 0.424675 |
| Thread CPU | 769.093761 | 12787.228247 | 0.423865 |
| Wall | 2930.877054 | 44983.363321 | 0.423378 |

## Phase totals

Calls and times sum over all timed requests. Each clock includes synchronous marking overhead. A zero tick means the clock did not advance during a call, so that interval remains unresolved. Shared-host contention can affect wall time.

| Phase | Calls | Process CPU ms | Process zeros | Thread CPU ms | Thread zeros | Wall ms | Wall zeros |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `init` | 16 | 24.088390 | 0 | 24.070445 | 0 | 24.065450 | 0 |
| `trace_setup` | 16 | 4.659366 | 0 | 4.646238 | 0 | 79.596764 | 0 |
| `prompt_projection` | 240 | 709.441694 | 0 | 709.468526 | 0 | 2719.156453 | 0 |
| `global_prefill` | 16 | 20.083084 | 0 | 20.057847 | 0 | 20.056309 | 0 |
| `local_prefill` | 16 | 10.847654 | 0 | 10.850705 | 0 | 88.002078 | 0 |
| `native_row` | 4,096 | 303.333496 | 0 | 303.759821 | 0 | 1300.463988 | 0 |
| `query_projection` | 4,096 | 307.729692 | 0 | 307.903781 | 0 | 1238.362793 | 0 |
| `global_retrieval` | 4,096 | 190.538409 | 0 | 190.103731 | 0 | 553.204845 | 0 |
| `global_lexical` | 4,096 | 2283.626498 | 0 | 2286.614022 | 0 | 9569.757472 | 0 |
| `local_retrieval` | 4,096 | 186.332304 | 0 | 183.506859 | 0 | 830.393725 | 0 |
| `local_lexical` | 4,096 | 2182.478162 | 0 | 2184.436379 | 0 | 5475.500979 | 0 |
| `first_prediction` | 4,096 | 2148.259750 | 0 | 2148.559658 | 0 | 8454.488279 | 0 |
| `feedback` | 4,096 | 636.240026 | 0 | 634.953637 | 0 | 3175.262832 | 0 |
| `second_retrieval` | 4,096 | 221.949208 | 0 | 221.048947 | 0 | 1101.790579 | 0 |
| `second_prediction` | 4,096 | 2293.711795 | 0 | 2295.922633 | 0 | 5772.983683 | 0 |
| `composition` | 4,096 | 1599.892672 | 0 | 1599.384786 | 0 | 6717.536948 | 0 |
| `observe` | 4,096 | 306.759447 | 0 | 305.087100 | 0 | 593.843557 | 0 |
| `commit` | 4,096 | 31.618665 | 0 | 30.982472 | 0 | 31.009691 | 0 |
| `trace_commit` | 4,096 | 18.494335 | 0 | 18.344812 | 0 | 18.224606 | 0 |
| `record` | 4,096 | 76.284632 | 0 | 76.619609 | 0 | 150.539344 | 0 |
| `release` | 16 | 0.248013 | 0 | 0.247308 | 0 | 0.247135 | 0 |
| `return` | 16 | 0.176662 | 0 | 0.176557 | 0 | 0.176243 | 0 |

Each clock's phase total equals the sum of its request times. Per-request reconciliation and mark order require the original recorder.

## Checks across 64 documents

The reference comparison covers exact discrete decisions and a 1e-12 absolute tolerance for continuous values. The supplied maximum absolute errors are 4.44089e-15 for the forecast and 2.66454e-15 nats for target loss.

| Quantity | Count |
| --- | ---: |
| Accepted predictions | 16,384 |
| Projected local states | 262,144 |
| Revised codes differing from the initial code | 14,290 |
| Eligible global postings | 193,147 |
| Eligible local postings across both reads | 861,065 |
| Listed words across all final forecasts | 602,843 |
| Largest final candidate list | 77 |
| Clipped log corrections | 33 |
| Forecasts with clipped corrections | 33 |
| Forecasts with a native mass repair | 0 |

Posting counts exclude padding and the reserved native ID. They can include the same position in multiple channels. Final lists deduplicate words. A changed code need not change the retrieved evidence.

## Storage per request

| Component | Bytes |
| --- | ---: |
| Shared native index including header and unused slots | 7,333,976 |
| Offline ID-to-column resolver | 992,280 |
| Reusable signs, transform and four heads | 2,314,544 |
| Supplied 16K uint32 IDs | 65,536 |
| Supplied 4K states at width 640 in BF16 | 5,242,880 |
| Supplied FP32 dictionary | 1,024 × U |
| Supplied word IDs and first positions | 8 × U |
| Other replay trace fields | 58,368 |
| Four returned result arrays | 3,584 |
| Temporary 3,840 prompt codes | 30,720 |
| Temporary FP64 projection input block | 1,310,720 |
| Temporary FP64 projection output block | 131,072 |

U counts distinct IDs before the final token. The dictionary has 256 rows and U columns. The aggregate omits the actual column counts. The trace figures use the crossed capture layout and count only fields consumed by replay. FP32 states would use 10,485,760 bytes in place of BF16.

Projection processes 15 blocks of 256 prompt states. The arrays above have different lifetimes. Temporary conversion buffers, candidate arrays, object overhead and allocator costs are outside this inventory. The table cannot establish peak memory.

## Scope

The clock covers replay with per-step retention disabled, including trace adaptation, index construction, prediction, scoring, acceptance, recording and release. Compilation, warm-up, retained-step checks, neural state creation, vocabulary projection, entropy and top-16 selection are outside the clock. This single implementation on precomputed inputs cannot establish serving latency, GPU throughput or a speedup over earlier unpaired runs.
