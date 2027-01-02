# Credit leads the four trained readers on loss at step 4,096

[Previous comparison](../relay9-2048/README.md) · [All paired intervals](TABLES.md) · [Aggregate](summary.json) · [19 checkpoints](trajectory.csv) · [Replay instructions](../../../../experiments/icml2027/screen_ingest/README.md)

Credit recorded the lowest loss at all nine scheduled checks from 2,048 through 4,096. At step 4,096 its loss lead survived simultaneous adjustment across the six pairs. The accuracy comparisons remain uncertain. Each reader processed 1,610,612,736 additional positions in repeated ordinary training packets.

| Reader | Final NLL | Top one | Loss above Credit | Simultaneous 95% |
|---|---:|---:|---:|---:|
| Plain | 2.697745 | 50.989% | 0.016920 | [0.011081, 0.022760] |
| Confidence | 2.688884 | 51.202% | 0.008060 | [0.002875, 0.013244] |
| Follow | 2.686745 | 51.202% | 0.005921 | [0.001339, 0.010502] |
| Credit | 2.680824 | 51.422% | Reference | |

![Loss reductions from both reads and from the second read alone](trajectory.svg)

## What is contributing

Credit's second external read reduced loss by **0.024723** [0.017442, 0.032003] nats and gained **0.513** [0.045, 0.981] percentage points of top-one accuracy. The native loss before either external read rose by 0.011960 [−0.004809, 0.028728] nats relative to the starting model. This leaves the direction of native drift unresolved.

Chinese accounts for the largest absolute difference in loss between Follow and Credit at this step. The two readers are within 0.00003 nats on English. Each domain contains only 16 documents. Their relative strengths need testing on fresh text.

Over the last 128 complete updates through this cut, elapsed throughput ranged from 306,677 to 307,052 positions per second per eight-GPU job. Every GPU exceeded 98% busy and 91% occupied memory on its own corresponding interval. These rates include between-update delays and exclude the development check immediately after 4,096.

## Interpretation

The paired unit is one of 64 development documents. The 19 checks share those documents and the same training seed. The intervals account for simultaneous comparisons within this step. They do not account for repeated inspection or choices made on the development set. The second external read uses evidence and features produced by the first. This screen cannot establish that repeating the internal neural query improves predictions, or that any gain needs evidence beyond 4K. See the [independent reader comparison](../../../../experiments/icml2027/relay_pair/step-2048/README.md) for what changed relative to frozen F2.

Two reductions of the private captures produced identical aggregates, tables and trajectories. The aggregate SHA-256 is `3329e28134acb13eedcfebdd94d99792cf08736ea0d934870790877544b86dc0`.
