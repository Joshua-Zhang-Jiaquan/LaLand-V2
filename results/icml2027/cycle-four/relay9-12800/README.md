# The second external read helps all four trained readers

[Earlier report at 6,400](../relay9-6400/README.md) · [Confidence intervals](TABLES.md) · [Aggregate](summary.json) · [53 checks](trajectory.csv) · [Replay instructions](../../../../experiments/icml2027/screen_ingest/README.md)

At **12,800** updates, each reader has processed **5,033,164,800** additional training positions. This includes repeated presentations of ordinary text. All four started from the same original F2 step 11,778 checkpoint, then trained their backbone, pointer and reader jointly. This screen measures 16K next-token prediction on the same 64 development histories at each check.

Credit has the lowest observed loss and the most correct predictions. Its lead over Follow is **0.000952 nats** and **24 correct predictions out of 16,384**. Both simultaneous intervals include zero. Credit leads Plain by **0.020441 nats** and **73 correct predictions**. Both intervals against Plain exclude zero.

| Reader | Loss after one read | Loss after two | Correct after two | Top one | Loss above Credit with joint 95% interval |
|---|---:|---:|---:|---:|---:|
| Plain | 2.707879 | 2.683838 | 8,377 | 51.1292% | 0.020441 [0.013665, 0.027216] |
| Confidence | 2.687856 | 2.667835 | 8,426 | 51.4282% | 0.004437 [−0.000858, 0.009733] |
| Follow | 2.686776 | 2.664349 | 8,426 | 51.4282% | 0.000952 [−0.004587, 0.006492] |
| Credit | 2.689488 | 2.663397 | 8,450 | 51.5747% | Reference |

![Improvements over native and the first read through 12,800 updates](trajectory.svg)

## How much does the second read add?

At this step each second output gives a lower mean loss than its own first output. The initial-to-final loss gains range from **0.020021** for Confidence to **0.026091** for Credit. The joint lower limits exceed 0.01 nats in all four cases. For Credit, the second read also adds 0.4211 percentage points of top-one accuracy [0.0303, 0.8120].

Treat this as a difference between the two trained outputs. The training objective gives 70% of its weight to the final output, 10% to the initial output and 20% to the native prediction. Even Plain gains 0.024041 nats. A separate single-read model trained for the same final objective could close some or all of the gap. The second external read changes the scores of retrieved locations. The [internal query intervention](../../../../experiments/icml2027/query_profile/README.md) changes a different operation. The [bounded address experiment](../../../../experiments/icml2027/sketch_trial/DESIGN.md) tests whether a revised search itself helps.

## Progress since 6,400

Credit had the smallest loss at 20 of the 25 later checks. Follow led at the other five. These are correlated observations on the same 64 histories. At 12,800, Follow has lower loss than Credit on English and math. Credit has lower loss on Chinese and QA. Confidence has the same number of correct predictions as Follow.

All four final losses improved by 0.0117–0.0133 nats since 6,400. Meanwhile native loss decreased by 0.0152–0.0163 nats. The native deterioration relative to step zero is now only 0.0039–0.0052 nats and each interval includes zero. Use the matched endpoint comparison to assess how much progress survives on a shared frozen decoder. Keep the [earlier transferred mixture](../../../../experiments/icml2027/mixture_transfer/README.md) fixed. It uses a different head checkpoint, decoder and execution path.

## Cost and verification

The last 128 updates per job processed 306,433–306,780 positions per elapsed second on eight H100s, excluding the following development check. The four observed mean occupancies were 72.93–72.99 GiB per GPU including reservations. The lowest sampled per-device means were 98.30% busy and 91.56% occupied. The Plain window had a **10.05-second sampling gap**, above the 10-second coverage limit. Only three of the four windows meet the complete-coverage requirement. GPU busy counters include communication.

Two reductions from the live histories gave identical trajectories, tables and aggregates. The 112 earlier trajectory rows also match the report through 6,400. An independent calculation from document records checked all eight overall and domain means at all 212 arm-checkpoint combinations. Frequency-weighted resampling reproduced 36 simultaneous and 144 domain-specific pointwise intervals. Aggregate SHA-256 is `0518d0f3a8623a3084c96e0451312c1aa7d87624274945cf5d06e4afec7e1413`.

Intervals reflect variation among familiar documents at this checkpoint. They exclude repeated monitoring, model selection and training-seed variation. This screen provides no evidence on new domains, inputs beyond 16K or generated continuations.
