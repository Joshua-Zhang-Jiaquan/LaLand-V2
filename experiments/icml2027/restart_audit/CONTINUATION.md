# Verified checkpoints after the interruption

[Aggregate with SHA-256 records](checked-10752.json) · [Earlier inventory](RECOVERY.md) · [Four-way matched results](../cycle_four_findings/EVIDENCE.md)

Two passes agree on **29 checkpoint records**, 69,811,328,429 bytes, 3,712 updates and 117.7468 saved optimizer H100-hours. Each update is counted once from step 9,729. At each save we checked the binary SHA-256. Replays rehash retained files. When automatic rotation removes a binary, the replay compares its earlier observation with the current sidecar, size record and development report. Historical receipts do not restore model weights. The totals here exclude every earlier attempt. Eligibility still requires successful closure and the independent training review.

| Reader | Saved step | Positions | 16K development NLL | Positions/s over last 128 | Saved optimizer H100-hours |
|---|---:|---:|---:|---:|---:|
| F1 | 10,752 | 6,642,459,648 | 3.81889 | 74,962 | 31.7969 |
| F2 | 10,752 | 6,642,459,648 | 3.80078 | 74,581 | 31.9803 |
| H1 | 10,752 | 6,642,459,648 | 3.96444 | 72,467 | 32.8009 |
| H2 | 10,368 | 6,239,806,464 | 4.05308 | 70,465 | 21.1687 |

The most recent common checkpoint here is 10,368. Compare rows at matching steps. These development scores measure up to 16K even during 65K training. They cannot show an advantage from 65K context.

## Matched flat readers

Each entry gives the paired mean difference in nats per target and a 95% interval. The lead is F1 minus F2. Context gain is the 4K loss minus 16K loss. The last column measures F2's additional context gain over F1. All rows reuse 256 development documents. The 10,000 paired draws use seed 42 and preserve four equal domain weights. Avoid treating successive checkpoints as independent replications.

| Step | F2 lead | F2 context gain | Difference in context gain |
|---|---:|---:|---:|
| 9,856 | +0.01610 [+0.00729, +0.02517] | +0.00107 [-0.00764, +0.01153] | +0.00048 [-0.00154, +0.00254] |
| 9,984 | +0.01581 [+0.00723, +0.02431] | +0.00194 [-0.00665, +0.01221] | +0.00118 [-0.00084, +0.00327] |
| 10,112 | +0.01914 [+0.01044, +0.02803] | +0.00179 [-0.00674, +0.01178] | +0.00152 [-0.00033, +0.00337] |
| 10,240 | +0.01309 [+0.00584, +0.02036] | +0.00165 [-0.00678, +0.01179] | +0.00043 [-0.00134, +0.00227] |
| 10,368 | +0.01718 [+0.01025, +0.02418] | +0.00251 [-0.00592, +0.01264] | +0.00134 [-0.00038, +0.00304] |
| 10,496 | +0.01718 [+0.00962, +0.02453] | +0.00131 [-0.00707, +0.01143] | +0.00167 [-0.00003, +0.00342] |
| 10,624 | +0.01554 [+0.00792, +0.02299] | +0.00180 [-0.00630, +0.01177] | +0.00107 [-0.00057, +0.00274] |
| 10,752 | +0.01811 [+0.01070, +0.02533] | +0.00266 [-0.00554, +0.01271] | +0.00133 [-0.00041, +0.00305] |

## Verify

Run the original packet audit with the [recovery procedure](RECOVERY.md). Point `RECEIPTS` to the private per-checkpoint observations from the time of each save. Regenerate the table with the pinned aggregate.

```sh
python -B -m restart_audit.payloads --root "$CYCLE_FOUR" --through 10752 10752 10752 10368 --receipts "$RECEIPTS" | cmp - restart_audit/checked-10752.json
python -BS -m restart_audit.inventory checked-10752.json b07502b53f9e5c26a8cf34b77f083d19a58dd69bf7395959d78a37554fda82d7 | cmp - restart_audit/CONTINUATION.md
```
