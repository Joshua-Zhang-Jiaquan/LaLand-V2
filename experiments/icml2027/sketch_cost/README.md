# CPU overhead of reading a bounded 16K index

[Four policies](REGISTERED.md) · [Two optimizations](OPTIMIZED.md) · [Quality protocol](../sketch_trial/DESIGN.md) · [Frozen fits](../sketch_fit/README.md)

**The faster implementation cut single-search CPU time in half.** Feedback still costs another 138.73 ms per request after both changes. That increment is about 0.542 ms per prediction when amortized over these 256 predictions. It includes the second lookup, feature construction, scoring, record keeping and feedback.

![Prompt projection and feature packing account for most of the savings](phases.svg)

## What was measured

Both experiments use the first 16 fixed development documents, four per domain. One process with one numerical thread receives precomputed F2 states and native scores. Every request starts with a new bounded index, processes 16,128 prompt tokens, accepts 256 observed tokens in sequence and releases the index. The two schedules each include one pass per cell. Every document contributes. Compilation, warm-up and independent verification are outside the clocks.

The [first experiment](../sketch_clock/DESIGN.md) compares four fitted policies using the registered implementation. The process CPU means count all 64 requests.

| Policy | Second address | Mean ms per request |
| --- | --- | ---: |
| L, lexical only | None | 410.567 |
| S, first contextual read | None | 415.984 |
| F, additional candidates | Unchanged | 581.118 |
| R, feedback | Revised | 621.899 |

R cost 49.50% more CPU time than S and 7.02% more than F. It used more process CPU time on each of the 16 documents in both comparisons. Wall time differed from CPU time by more than 5% on **all 64 requests**. In six R versus F pairs the wall and CPU clocks disagreed on which was faster. The overall direction agreed. The full tables retain each clock, phase totals and the warnings.

The [second experiment](../sketch_speed/DESIGN.md) times S and R afresh with four implementations. Its separate original runs supply its baselines. One change projects eligible prompt rows with a matrix multiplication after an exactness check. The other packs single-row features in native code. The combinations preserve discrete results and meet the numerical check against independent replay.

| Policy | Original ms | Projection ms | Packing ms | Both ms | Original / both | Faster with both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 415.843 | 284.759 | 340.319 | 208.148 | 1.998× | 16 of 16 |
| R | 621.315 | 488.046 | 478.213 | 346.874 | 1.791× | 16 of 16 |

All 258,048 prompt positions across the 16 documents qualified for the guarded path. For R, mean prompt projection time fell from 185.96 to 53.24 ms and the two feature phases together fell from 233.06 to 99.41 ms. The feedback phase itself took 38.95 ms in the optimized path. Maximum absolute discrepancies against the independent replay were 4.45 × 10⁻¹⁵ or less for the probability law and 1.78 × 10⁻¹⁵ or less for target loss. The limit was 10⁻¹². The native index uses 7,424,072 bytes per sequence at 16K. The [storage inventory](OPTIMIZED.md#array-inventory) lists other arrays separately. Peak memory was unmeasured.

These costs exclude neural inference, vocabulary normalization and native leading-ID search. They do not measure service latency, GPU efficiency, training throughput or scaling to longer inputs. The schedules balance request positions. Earlier requests and other processes on the host may still affect timings. Quality must be judged separately on the complete development panel.

## Verify the tables and chart

From `experiments/icml2027` run

```bash
python -BS -m sketch_cost
```

The standard-library command verifies both aggregate digests and the original measurement receipt reference. It reproduces both tables and the phase chart byte for byte from [registered.json](registered.json) and [optimized.json](optimized.json). Only aggregate measurements are included. Rechecking the raw request timings and forecasts requires authorized access to their records. The two complete measurement receipts have SHA-256 digests `c9a4e131de509e3bcae856b7ae5c34babc75692fead7a90f290f5dcc05726b60` and `482f5f44374b2f7985a408d54ba916933807ec2dc6ae6156d2be20b9ae3db51c` in study order. Their saved-record replays produced identical summaries.
