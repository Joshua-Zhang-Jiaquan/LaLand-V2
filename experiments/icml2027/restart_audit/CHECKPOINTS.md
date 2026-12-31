# Three readers saved update 9,984 after the interruption

At the 12:13 UTC snapshot on 31 December 2026, F1, F2 and H1 had each saved **5,837,153,280 physical positions**. H2 still had its recovery checkpoint at step 9,728. The scheduler confirmed 24 H100s running and eight queued, all at priority four. The [new receipts](checked-9984.json) are an intentionally incomplete four-reader comparison.

| Reader | NLL at 9,728 | NLL at 9,856 | NLL at 9,984 | Positions/s, last 128 updates | Verified binary checkpoints since restart |
|---|---:|---:|---:|---:|---:|
| F1 | 3.87297 | 3.86865 | 3.86920 | 75,173 | 2 |
| F2 | 3.85942 | 3.85256 | 3.85339 | 74,540 | 2 |
| H1 | 4.04194 | 4.03333 | 4.03448 | 72,854 | 2 |
| H2 | 4.12055 | Pending | Pending | Pending | 0 |

Each model trains on 65,536-position rows. These development values score the same last 256 targets in a **16K** view of 256 documents, 64 per domain. Lower is better. The [earlier common panel](../window_gain/evidence/ordinary-9728.json) fixes the starting values. The three observed losses all rose slightly on the last interval. A single interval is insufficient evidence of a lasting reversal.

| Paired difference | At 9,856 [95%] | At 9,984 [95%] |
|---|---:|---:|
| F1 minus F2 at 16K | +0.01610 [+0.00729, +0.02517] | +0.01581 [+0.00723, +0.02431] |
| F2 at 4K minus F2 at 16K | +0.00107 [−0.00764, +0.01153] | +0.00194 [−0.00665, +0.01221] |
| Extra gain from length on F2 over F1 | +0.00048 [−0.00154, +0.00254] | +0.00118 [−0.00084, +0.00327] |

The F2 advantage at 9,984 was 0.02729 in English, 0.02930 in Chinese, 0.00507 in math and 0.00159 in QA. These are domain means. The row intervals use 10,000 document bootstrap draws stratified by domain with seed 42. The apparent language advantage remains distinguishable from the unresolved context effect. A matched F1 and F2 comparison measures the entire training path, including differences in learned parameters.

## Recovery evidence

- All six new checkpoint files were hashed while retained. Their 14,443,720,998 bytes matched the six trainer commitments. No model, optimizer or token data are in this report.
- The [verifier](payloads.py) checked the uninterrupted optimizer index, positions, finite scalars, starting prefix, step records, development identities and report normalizations. A second run reproduced the output exactly. It also matched the independent interim pair results.
- These six intervals cover 768 saved updates and **24.1277 H100-hours** of optimizer time. They do not alter the admission credit until an allocation closes successfully. Discarded updates remain excluded. Cost to the project includes more than optimizer time.
- The [repetition check](repetition.py) is a separate test of stochastic continuation versus the discarded tail. It requires a new checkpoint from all four jobs. The [recovery admission](README.md) remains the appropriate reference for budgets.

## Reproduce

Run from `experiments/icml2027`. At the time of the check, the private root held all six checkpoint files. Retention can rotate older files. A fresh check without any saved receipts fails if a payload is missing. The optional directory of contemporaneous observations lets a later analysis verify linked metadata for rotated payloads. The tool explicitly reports those cases and never reconstructs a missing file.

```bash
set -euo pipefail
python -B -m restart_audit.payloads --root "$ROUND" --through 9984 9984 9984 9728 | cmp - restart_audit/checked-9984.json
```

A single private observation can be recorded at save time with `--payload F2 9984`. The optional `--receipts` folder uses filenames such as `sha-reader-F2-9984.json`.
