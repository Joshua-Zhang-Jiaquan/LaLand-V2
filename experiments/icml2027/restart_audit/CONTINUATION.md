# Verified checkpoints after the interruption

[Aggregate with SHA-256 records](checked-10624.json) · [Earlier inventory](RECOVERY.md) · [Four-way matched results](../cycle_four_findings/EVIDENCE.md)

Two passes agree on **25 checkpoint records**, 60,182,178,345 bytes, 3,200 updates and 101.4202 saved optimizer H100-hours. Each update is counted once from step 9,729. At each save we checked the binary SHA-256. Replays rehash retained files. When automatic rotation removes a binary, the replay compares its earlier observation with the current sidecar, size record and development report. Historical receipts do not restore model weights. The totals here exclude every earlier attempt. Eligibility still requires successful closure and the independent training review.

| Reader | Saved step | Positions | 16K development NLL | Positions/s over last 128 | Saved optimizer H100-hours |
|---|---:|---:|---:|---:|---:|
| F1 | 10,624 | 6,508,241,920 | 3.80428 | 75,026 | 27.8180 |
| F2 | 10,624 | 6,508,241,920 | 3.78874 | 74,593 | 27.9811 |
| H1 | 10,624 | 6,508,241,920 | 3.94993 | 72,635 | 28.6851 |
| H2 | 10,240 | 6,105,588,736 | 4.06352 | 70,438 | 16.9359 |

The most recent common checkpoint here is 10,240. Compare rows at matching steps. These development scores measure up to 16K even during 65K training. They cannot show an advantage from 65K context.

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

## Verify

Run the original packet audit with the [recovery procedure](RECOVERY.md). Point `RECEIPTS` to the private per-checkpoint observations from the time of each save. Regenerate the table with the pinned aggregate.

```sh
python -B -m restart_audit.payloads --root "$CYCLE_FOUR" --through 10624 10624 10624 10240 --receipts "$RECEIPTS" | cmp - restart_audit/checked-10624.json
python -BS -m restart_audit.inventory checked-10624.json a75d79721bd7e4e750280c621251a1da4850a931df95c2a6d1dbbe7df08c3f3d | cmp - restart_audit/CONTINUATION.md
```
