# Follow catches Credit at step 6,400

[Previous comparison](../relay9-4096/README.md) · [All paired intervals](TABLES.md) · [Aggregate](summary.json) · [28 checkpoints](trajectory.csv) · [Replay instructions](../../../../experiments/icml2027/screen_ingest/README.md)

Follow has the lowest mean loss. Credit has 13 more correct predictions in 16,384 targets. Neither difference resolves the ordering. Both beat Plain on loss. Each reader has processed 2,516,582,400 additional positions, including repeated training packets.

| Reader | Final loss in nats | Top one | Loss above Credit | Simultaneous 95% |
|---|---:|---:|---:|---:|
| Plain | 2.695525 | 51.0315% | 0.018853 | [0.012561, 0.025144] |
| Confidence | 2.680149 | 51.1902% | 0.003477 | [−0.001053, 0.008007] |
| Follow | 2.676200 | 51.2451% | −0.000473 | [−0.004410, 0.003464] |
| Credit | 2.676673 | 51.3245% | — | — |

![Loss gains from both reads and from the second read alone](trajectory.svg)

## What changed

From 4,096 through 6,144, Credit had the lowest loss at each of nine consecutive checks. Follow reduced its loss by 0.010545 nats between 4,096 and 6,400, while Credit reduced its loss by 0.004152. At 6,400, Follow has the lower loss in English, mathematics and QA. Credit retains a 0.005644 advantage in Chinese. Each domain contains 16 documents.

The second external read reduces Credit's loss by **0.025760** [0.018108, 0.033412] nats and adds **0.415** [0.065, 0.765] percentage points of accuracy. Even Plain improves by 0.022819 [0.015904, 0.029734] nats on the second read. Both have access to information produced during the first read. This comparison alone cannot establish an advantage from changing the address or repeating the internal neural query.

All four native predictions have deteriorated by 0.0191–0.0207 nats relative to step zero. For Credit the increase is **0.020173** [0.003413, 0.036933]. This motivates [evaluating the trained head on the frozen original decoder](../../../../experiments/icml2027/mixture_transfer/README.md). The transfer uses an earlier head selected on training data. Keep its selection fixed.

## Cost and scope

Each eight-H100 job processed 306,500–306,879 positions per elapsed second over its last 128 updates, excluding the development pass that followed. Every device averaged at least 98% busy and 91.56% occupied memory. These counters include communication and reservations. They cannot establish inference cost.

Each paired comparison uses the same 64 development documents and one seed. The simultaneous intervals adjust within a comparison family at this step. Repeated monitoring and method selection on these documents remain sources of optimism. The evidence does not establish generalization to new documents or use of distant evidence.

Two independent reductions of the same private captures produced identical aggregates, tables and trajectories. The aggregate SHA-256 is `acdea03f84b9cd72600abca847d89e669f167045f4a1c4f840d5e9e00178ed0d`.
