# Does H improve the Nex-N3 pilot?

2026-12-25 11:17 UTC · [Methods and scripts](../../experiments/hl-nex-pilot/controls/README.md) · [Training audit](../hl-nex-pilot/REVIEW.md)

The H/L checkpoint at step 1,250 reached **4.068223** macro development CE. The two comparisons below address different questions. Disabling H feedback tests whether the trained model uses it at inference. Training the L-only control tests whether the extra H path helped at the same number of training positions.

## Run status

The independent eight-H100 control allocation is **queuing** at priority 4. Its latest stage is **awaiting allocation**. The ongoing H/L trajectory reached step 1,532 of 3,815 at this snapshot. The latest saved checkpoint is step 1,500 with development CE 3.912572.

| Measurement | Progress |
|---|---:|
| H/L step 1,250, full vs zero gate, H100 BF16 | 0 / 8 worker outputs |
| H/L step 1,250, full vs zero gate, CPU FP32 | 14 / 32 windows |
| L-only qualification profile | 0 / 120 updates |
| L-only continuation from step 954 | 0 / 296 updates |
| L-only step 1,250, H100 BF16 | 0 / 8 worker outputs |

Both original checkpoint manifests, weights and optimizer shards passed checksum checks. The 296 matched updates add 155,189,248 positions to a common foundation of 500,170,752. Both arms then cover 655,360,000 positions. The qualification profile is separate from this count.

## Estimates

Positive differences favor full H/L. Each estimate uses the same 32 development windows. The 95% intervals use 10,000 paired document bootstrap draws within domains. Each domain has equal weight in the macro mean. Single-seed results have limited scope.

No complete paired panel was available at this snapshot. Partial panels are excluded.

The repository contains aggregate metrics only. Model weights, individual document records and cluster identifiers stay on the training infrastructure.
