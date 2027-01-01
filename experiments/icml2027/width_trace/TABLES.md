# Matrix work and restart checks at longer widths

The [review inventory](pins.json) contains 24 of 24 possible reader and stop combinations. Missing records carry no decision. A completed profile alone gives no development approval.

## Logical matrix work

We compare the traced second update with the same reader’s [65,536 reference](../width_checks/profile-8954.json) at step 8,836. The expected multiplier uses the recorded linked target count and omits the final segment of each group during outer replay. A compatible total does not establish operator order, hardware efficiency or elapsed time.

| Reader | Width | Step | Linked targets | Compatible replay | Expected ×/update | Observed ×/update | Observed ×/position |
|---|---:|---:|---:|---|---:|---:|---:|
| [F1](evidence/F1-11002.json) | 131,072 | 10,884 | 239 | Skip last | 2.39044 | 2.39044 | 1.19522 |
| [F2](evidence/F2-11002.json) | 131,072 | 10,884 | 239 | Skip last | 2.39047 | 2.39047 | 1.19523 |
| [H1](evidence/H1-11002.json) | 131,072 | 10,884 | 239 | Skip last | 2.39051 | 2.39051 | 1.19526 |
| [H2](evidence/H2-11002.json) | 131,072 | 10,884 | 239 | Skip last | 2.39054 | 2.39054 | 1.19527 |
| [F1](evidence/F1-11514.json) | 262,144 | 11,396 | 256 | Skip last | 4.78080 | 4.78080 | 1.19520 |
| [F2](evidence/F2-11514.json) | 262,144 | 11,396 | 256 | Skip last | 4.78086 | 4.78086 | 1.19522 |
| [H1](evidence/H1-11514.json) | 262,144 | 11,396 | 256 | Skip last | 4.78095 | 4.78095 | 1.19524 |
| [H2](evidence/H2-11514.json) | 262,144 | 11,396 | 256 | Skip last | 4.78101 | 4.78101 | 1.19525 |
| [F1](evidence/F1-11770.json) | 524,288 | 11,652 | 256 | Skip last | 9.56151 | 9.56151 | 1.19519 |
| [F2](evidence/F2-11770.json) | 524,288 | 11,652 | 256 | Skip last | 9.56164 | 9.56164 | 1.19520 |
| [H1](evidence/H1-11770.json) | 524,288 | 11,652 | 256 | Skip last | 9.56181 | 9.56181 | 1.19523 |
| [H2](evidence/H2-11770.json) | 524,288 | 11,652 | 256 | Skip last | 9.56194 | 9.56194 | 1.19524 |

## Replay diagnostics

Exact counts cover 11,523 sampled values and six scalar checks per rank and update. Each allocation restarts on two updates across eight ranks. Each width has one eight-rank trace per reader. Stage ends reuse that trace. The maximum differences and alarm cover both checks. A difference above 0.00001 raises an alarm even when the relative bound suffices.

| Reader | Stop | Restart exact /16 | Trace exact /8 | Max sample Δ | Max scalar Δ | Alarm | Sufficient bounds |
|---|---:|---:|---:|---:|---:|---|---|
| [F1](evidence/F1-11002.json) | 11,002 | 0 | 0 | 3.71e-10 | 0 | No | Yes |
| [F2](evidence/F2-11002.json) | 11,002 | 0 | 0 | 9.31e-10 | 0 | No | Yes |
| [H1](evidence/H1-11002.json) | 11,002 | 0 | 0 | 1.86e-09 | 0 | No | Yes |
| [H2](evidence/H2-11002.json) | 11,002 | 0 | 0 | 1.35e-10 | 0 | No | Yes |
| [F1](evidence/F1-11394.json) | 11,394 | 0 | 0 | 3.71e-10 | 5.96e-08 | No | Yes |
| [F2](evidence/F2-11394.json) | 11,394 | 0 | 0 | 7.45e-10 | 0 | No | Yes |
| [H1](evidence/H1-11394.json) | 11,394 | 0 | 0 | 9.31e-10 | 0 | No | Yes |
| [H2](evidence/H2-11394.json) | 11,394 | 0 | 0 | 2.23e-11 | 0 | No | Yes |
| [F1](evidence/F1-11514.json) | 11,514 | 0 | 0 | 3.72e-10 | 5.96e-08 | No | Yes |
| [F2](evidence/F2-11514.json) | 11,514 | 0 | 0 | 1.97e-10 | 0 | No | Yes |
| [H1](evidence/H1-11514.json) | 11,514 | 0 | 0 | 1.86e-10 | 0 | No | Yes |
| [H2](evidence/H2-11514.json) | 11,514 | 0 | 0 | 1.85e-10 | 0 | No | Yes |
| [F1](evidence/F1-11650.json) | 11,650 | 0 | 0 | 5.96e-08 | 5.96e-08 | No | Yes |
| [F2](evidence/F2-11650.json) | 11,650 | 0 | 0 | 4.66e-10 | 0 | No | Yes |
| [H1](evidence/H1-11650.json) | 11,650 | 0 | 0 | 1.86e-10 | 0 | No | Yes |
| [H2](evidence/H2-11650.json) | 11,650 | 0 | 0 | 1.53e-10 | 0 | No | Yes |
| [F1](evidence/F1-11770.json) | 11,770 | 0 | 0 | 1.14e-10 | 0 | No | Yes |
| [F2](evidence/F2-11770.json) | 11,770 | 0 | 0 | 1.86e-10 | 0 | No | Yes |
| [H1](evidence/H1-11770.json) | 11,770 | 0 | 0 | 4.22e-10 | 0 | No | Yes |
| [H2](evidence/H2-11770.json) | 11,770 | 0 | 0 | 1.46e-10 | 0 | No | Yes |
| [F1](evidence/F1-11778.json) | 11,778 | 0 | 0 | 9.37e-11 | 0 | No | Yes |
| [F2](evidence/F2-11778.json) | 11,778 | 0 | 0 | 1.89e-10 | 0 | No | Yes |
| [H1](evidence/H1-11778.json) | 11,778 | 0 | 0 | 1.86e-09 | 0 | No | Yes |
| [H2](evidence/H2-11778.json) | 11,778 | 0 | 0 | 1.98e-10 | 0 | No | Yes |

## Allocation clocks

Times are H100-hours. Trainer time runs from one clean exit to the next and equals synchronized optimizer time plus other work. The trace is part of other work and appears only at the profile stop. Stop links open the boundary receipts. The trainer’s gate status requires separate review. Rates cover synchronized training updates. Scheduler billing and eligibility for a training budget require independent accounting.

| Reader | Stop | Status | Updates | Positions/s | Optimizer | Other | Trace within other | Trainer |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| F1 | [11,002](../boundary_snapshot/evidence/F1-11002.json) | Profile | 120 | 59,564 | 9.3890 | 0.6557 | 0.1652 | 10.0446 |
| F2 | [11,002](../boundary_snapshot/evidence/F2-11002.json) | Profile | 120 | 59,049 | 9.4708 | 0.6348 | 0.1636 | 10.1056 |
| H1 | [11,002](../boundary_snapshot/evidence/H1-11002.json) | Profile | 120 | 58,353 | 9.5837 | 0.6385 | 0.1680 | 10.2222 |
| H2 | [11,002](../boundary_snapshot/evidence/H2-11002.json) | Profile | 120 | 57,334 | 9.7541 | 0.6293 | 0.1670 | 10.3833 |
| F1 | [11,394](../boundary_snapshot/evidence/F1-11394.json) | Reported pass | 392 | 59,963 | 30.4662 | 0.4659 | 0.0000 | 30.9321 |
| F2 | [11,394](../boundary_snapshot/evidence/F2-11394.json) | Reported pass | 392 | 58,420 | 31.2710 | 0.4827 | 0.0000 | 31.7537 |
| H1 | [11,394](../boundary_snapshot/evidence/H1-11394.json) | Reported pass | 392 | 57,607 | 31.7125 | 0.4941 | 0.0000 | 32.2067 |
| H2 | [11,394](../boundary_snapshot/evidence/H2-11394.json) | Reported pass | 392 | 56,810 | 32.1571 | 0.4971 | 0.0000 | 32.6542 |
| F1 | [11,514](../boundary_snapshot/evidence/F1-11514.json) | Profile | 120 | 59,534 | 18.7873 | 0.9615 | 0.3292 | 19.7488 |
| F2 | [11,514](../boundary_snapshot/evidence/F2-11514.json) | Profile | 120 | 58,820 | 19.0154 | 0.9514 | 0.3271 | 19.9669 |
| H1 | [11,514](../boundary_snapshot/evidence/H1-11514.json) | Profile | 120 | 57,692 | 19.3872 | 1.0312 | 0.3342 | 20.4183 |
| H2 | [11,514](../boundary_snapshot/evidence/H2-11514.json) | Profile | 120 | 57,835 | 19.3390 | 1.0282 | 0.3450 | 20.3672 |
| F1 | [11,650](../boundary_snapshot/evidence/F1-11650.json) | Reported pass | 136 | 60,024 | 21.1185 | 0.7265 | 0.0000 | 21.8450 |
| F2 | [11,650](../boundary_snapshot/evidence/F2-11650.json) | Reported pass | 136 | 58,862 | 21.5353 | 0.7436 | 0.0000 | 22.2790 |
| H1 | [11,650](../boundary_snapshot/evidence/H1-11650.json) | Reported pass | 136 | 58,250 | 21.7616 | 0.9199 | 0.0000 | 22.6815 |
| H2 | [11,650](../boundary_snapshot/evidence/H2-11650.json) | Reported pass | 136 | 57,844 | 21.9143 | 1.0930 | 0.0000 | 23.0073 |
| F1 | [11,770](../boundary_snapshot/evidence/F1-11770.json) | Profile | 120 | 59,609 | 37.5273 | 1.8881 | 0.6560 | 39.4154 |
| F2 | [11,770](../boundary_snapshot/evidence/F2-11770.json) | Profile | 120 | 58,669 | 38.1282 | 1.7364 | 0.6603 | 39.8646 |
| H1 | [11,770](../boundary_snapshot/evidence/H1-11770.json) | Profile | 120 | 57,929 | 38.6155 | 1.8526 | 0.6624 | 40.4681 |
| H2 | [11,770](../boundary_snapshot/evidence/H2-11770.json) | Profile | 120 | 55,221 | 40.5090 | 1.9520 | 0.7277 | 42.4610 |
| F1 | [11,778](../boundary_snapshot/evidence/F1-11778.json) | Reported pass | 8 | 59,590 | 2.5026 | 0.8828 | 0.0000 | 3.3854 |
| F2 | [11,778](../boundary_snapshot/evidence/F2-11778.json) | Reported pass | 8 | 59,087 | 2.5239 | 0.8980 | 0.0000 | 3.4219 |
| H1 | [11,778](../boundary_snapshot/evidence/H1-11778.json) | Reported pass | 8 | 57,674 | 2.5858 | 1.1048 | 0.0000 | 3.6906 |
| H2 | [11,778](../boundary_snapshot/evidence/H2-11778.json) | Reported pass | 8 | 57,057 | 2.6137 | 1.1119 | 0.0000 | 3.7256 |
