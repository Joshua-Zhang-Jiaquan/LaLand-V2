# All four 65K readers have resumed

On December 31 at 12:47 UTC, the scheduler showed **four running eight-card jobs** on the authorized AI-Infra allocation at priority four. H2 began running at 12:32 UTC after roughly two hours in the queue. All four are continuing from update 9,728 with the original training release and seed 42. Each current allocation stops by 10,882 and has an eight-hour runtime limit. Advancement requires the registered development checks and a new hardware qualification.

## Latest receipt comparison

At 13:14 UTC all four jobs were running. F1, F2 and H1 had saved step 10,240 at 6,105,588,736 positions apiece. H2's latest receipt was 9,856. The [two identical audits](checked-10240.json) cover all 13 saved post-restart checkpoints, totaling 31,294,730,461 bytes in the original binary observations. This amounts to 1,664 optimizer updates and 52.4883 saved optimizer H100-hours. Apply the original eligibility and closure criteria separately.

| Reader | Saved step | 16K development loss | Positions/s in last saved 128 | Optimizer H100-hours saved since restart |
|---|---:|---:|---:|---:|
| F1 | 10,240 | 3.82452 | 74,965 | 15.89655 |
| F2 | 10,240 | 3.81143 | 74,622 | 15.98554 |
| H1 | 10,240 | 3.97998 | 72,828 | 16.37891 |
| H2 | 9,856 | 4.11655 | 70,556 | 4.22733 |

All three readers with matched 10,240 checkpoints improved from 10,112. At 10,240 F2's average advantage over F1 is 0.01309 nats [0.00584, 0.02036]. The English, Chinese, math and QA means are +0.02281, +0.02192, +0.00831 and −0.00068. Extending 4K to 16K lowers F2's loss by 0.00165 [−0.00678, +0.01179]. Its extra gain over F1 is 0.00043 [−0.00134, +0.00227]. The two longer-context intervals include zero. For the earlier verification command use `--through 10240 10240 10240 9856` and compare with `restart_audit/checked-10240.json`. The independent [four-reader aggregate](../cycle_four_findings/EVIDENCE.md) ends at the last common step.

## First common post-restart checkpoint

On December 31 at 13:07 UTC, all four attempts had saved at least step 9,856 with 5,702,935,552 positions per reader. The [paired development comparison](../window_gain/evidence/ordinary-9856.json) gives F2 a 0.01610 nat lead over F1 at 16K [0.00729, 0.02517]. Their difference in gain from extending 4K to 16K is +0.00048 [−0.00154, +0.00254]. Each interval uses whole documents and the same single training seed.

The [prespecified diagnostic](DESIGN.md) matched all 401 discarded updates to the corresponding steps of the continuation. Training prefixes, schedule fields, learning rates, data cursors and label counts agreed. The two independent copies of the archived worker logs gave the same [aggregate](repetition-9856.json) with the original projected scheduler and execution records.

| Reader | Repeated updates | Objective outside tolerance | Answer loss outside tolerance | Gradient norm outside tolerance | Optimizer H100-hours in saved 128 |
|---|---:|---:|---:|---:|---:|
| F1 | 126 | 0 | 42 | 96 | 3.98490 |
| F2 | 105 | 0 | 42 | 82 | 3.98856 |
| H1 | 90 | 0 | 56 | 72 | 4.09125 |
| H2 | 80 | 0 | 20 | 63 | 4.22733 |

Across the repeated work the largest absolute objective shift was 0.006761 or less. Every objective and denoising loss met the scalar tolerance (relative 0.002 or absolute 0.00001). The answer loss exceeded that tolerance in 160 comparisons and the gradient norm in 313. The immediate two-step replay below and this longer comparison measure different things. Neither establishes equal optimizer trajectories.

The saved 512 new updates across the four readers contributed 16.2920 optimizer H100-hours. The 420,478,976 abandoned positions are counted once on successful replay. The 12.7616 hours of discarded optimizer work remain separate from progress. The 247.098 hours in the [through-step timing record](../efficiency_v4/through-9856.json) include work excluded from the round floor. Credit for open allocations is provisional until closure and reconciliation.

```sh
python -BS -m restart_audit.repetition --private "$CUT" --root "$ROUND" \
 --report window_gain/evidence/ordinary-9856.json \
 --pin abde5268805b58473be6ca0319408fd473f1b8ba0e3321c26aa79f23df112c7d \
 | cmp - restart_audit/repetition-9856.json
```

## Earlier snapshot at 12:47 UTC

[Verified binary checkpoint receipts](checked-10112.json) · [All four restart checks](recovery-9728.json) · [Earlier snapshot](CHECKPOINTS.md)

The first three-reader comparison in this snapshot uses step 10,112. H2 had passed its restart check but had yet to save its first new checkpoint. The first three readers have 5,971,371,008 positions each through this observation. The training width is 65,536. These scores cover the same 256 ordinary development suffixes of 256 labels each with 16,384 visible and predicted positions per document.

| Reader | Loss at 9,728 | Loss at 9,984 | Loss at 10,112 | Positions/s at last 128 updates | Post-restart optimizer H100-hours saved |
|---|---:|---:|---:|---:|---:|
| F1 | 3.87297 | 3.86920 | 3.87886 | 75,218 | 11.9179 |
| F2 | 3.85942 | 3.85339 | 3.85972 | 74,590 | 11.9886 |
| H1 | 4.04194 | 4.03448 | 4.03698 | 72,777 | 12.2835 |
| H2 | 4.12055 | Pending | Pending | Pending | Pending |

All three losses rose from 9,984 to 10,112. F2's advantage at 10,112 is **0.01914 nats per target** [0.01044, 0.02803]. The English, Chinese, math and QA means are +0.02647, +0.02957, +0.00981 and +0.01072. At this step the gain for F2 from extending 4K to 16K is +0.00179 [−0.00674, +0.01178]. The extra length gain over F1 is +0.00152 [−0.00033, +0.00337]. Intervals use 10,000 paired whole-document draws stratified by domain at seed 42. They quantify variability on reused development inputs only.

## Restart evidence

The prescribed two-update replay returned 64 rank-update records, 11,523 sampled values per record. Scalar loss and gradient summaries matched in these immediate checks. No sampled vector was bitwise identical. The largest absolute element discrepancy was 1.87 × 10⁻⁹ or less. A separate comparison with the earlier interrupted execution covers a longer horizon and can differ. Repeated, discarded work earns no additional progress.

The nine new checkpoint files through this snapshot totaled 21,665,581,913 bytes. Two passes over the saved observations produced identical aggregate reports. The 1,152 retained new updates contributed 36.1899 saved optimizer H100-hours. The [admission baseline](README.md) remains separate. Active allocations are charged or reserved under the scheduler budget and still require successful closure before their optimizer hours can count toward the round minimum.

## Verification

Use `ROUND` for the existing shared round directory and `CUT` for the archived interruption state containing one folder per reader. Supply earlier payload observations in `RECEIPTS` as documented in the [snapshot instructions](CHECKPOINTS.md). A rotated checkpoint requires the original size and hash receipt and is checked against metadata without claiming a new binary read.

```sh
set -euo pipefail
python -BS -m restart_audit.recovery --root "$ROUND" --interrupted "$CUT" | cmp - restart_audit/recovery-9728.json
python -B -m restart_audit.payloads --root "$ROUND" --through 10112 10112 10112 9728 --receipts "$RECEIPTS" | cmp - restart_audit/checked-10112.json
```
