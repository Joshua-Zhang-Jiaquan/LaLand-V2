# Paired pilot to step 3,815

2026-12-27 13:58 UTC

[Decision at 2,000](DECISION.md) · [Recovery and FP8](RUN.md) · [Method](../../experiments/hl-nex-pilot/endpoint/README.md)

The first endpoint allocation failed at import before training. The retry bundles the missing comparison helper. The H/L parent is the verified step-2,120 replay endpoint. L-only continued from 2,000, encountered a storage quota failure during the 2,500 save and uses its verified 2,250 checkpoint for the restart. The series excludes the interrupted attempt’s 249 unsaved updates. Both arms use eight H100s sequentially, 8 windows per GPU and two accumulation rounds. The step column includes the parent. Throughput and peak board estimates cover only the current continuation. The common target is 2,000,158,720 scheduled positions.

| Arm | Phase | Step | Positions/s | Peak GiB |
|---|---|---:|---:|---:|
| iterative | complete | 3,815 | 29,552 | 71.06 |
| low | low train | 3,758 | 43,607 | 68.85 |

[Continuation updates](endpoint-updates.csv)

| Step | H/L CE | L-only CE | L-only minus H/L |
|---:|---:|---:|---:|
| 2,250 | 3.5873553 | 3.5871865 | -0.0001688 |
| 2,500 | 3.5110546 | 3.5107329 | -0.0003217 |
| 2,750 | 3.4451655 | 3.4450197 | -0.0001458 |
| 3,000 | 3.4042671 | 3.4027662 | -0.0015009 |
| 3,250 | 3.3429958 | 3.3430255 | 0.0000297 |
| 3,500 | 3.3055008 | 3.3050702 | -0.0004306 |
| 3,750 | 3.2345146 | 3.2343065 | -0.0002081 |
| 3,815 | 3.2243763 | — | — |

[L-only layout check](low-layout.json) · Relative gradient error 0.369%.
