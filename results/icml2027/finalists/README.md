# Four 16K development continuations

[Plan](../NEXT-ROUND.md) · [Seed-42 baseline table](../LATEST.md) · [Shortlist calculation](../qualification/shortlist-38.json) · [Admission record](admission.json)

**December 30 at 08:19 UTC.** The scheduler accepted all four jobs at priority 4. It showed 32 H100s queued, zero running and zero other commitments. Each request is for eight H100s. The 112 H100-hours reserved at admission cover four maximum 210-minute allocations. The scheduler had billed zero finalist hours at that point.

![Shared-scale development losses and answer counts for the four nominees at step 512](../../../experiments/icml2027/finalist_figure/nominees.svg)

[CSV](../../../experiments/icml2027/finalist_figure/nominees.csv) · [Regenerate the figure](../../../experiments/icml2027/finalist_figure/README.md)

## What was verified before launch

1. Two isolated reads of the complete register rechecked every component checkpoint, decoded report and clock against its original release. The complete proposal had canonical digest `8a2aa73e13e201eff55a1d03cc0b11bd79482114bd5d7c08790d7208aeb698b8`. The independently recomputed public order, target and timing estimates matched the private proposal.
2. The approved seed-42 shortlist had canonical digest `8d17d9f1594f5af8cbbf645e656ed67b4fb7ce5939262f73bebed8be050815fb`. Its 13 protected steps run from 512 through 2,048 inclusive at intervals of 128. An additional clean pause must be protected before any restart.
3. Each [intake](../../../experiments/icml2027/phase_c_intake/README.md) verified the recipe, AdamW moments and counters, release, data commitments, budget and scheduler capacity. The loads immediately before the four admissions were 0, 8, 16 and 24 H100s. Two separate ledger readers reconciled 61 allocations, including earlier work. The [case-free admission record](admission.json) reproduced twice with file SHA-256 `f02d04e7983239ad6b0dfcbce5e02d5255b2e2e3988ba893e5b7871b585dcd1b`.
4. The local S37 preview first encountered a PyTorch import cycle while reconstructing the optimizer layout on the meta device. Preloading the existing controls module at process start fixed the preview. The reviewed operation, dry run and launch used the same code as the other arms. The failed preview issued no training request.

The first checkpoint published at or above 4.83780277559881 cumulative trainer H100-hours must stay at or below 4.934558831110786. Use the [clock policy](../../../experiments/icml2027/crossing_review/README.md) even when validation falls near the boundary. Compare the resulting checkpoint and step 2,048 on development cases only. Await [measurement and reconciliation](../../../experiments/icml2027/phase_c_handoff/README.md) before selecting a pair. The confirmation and test panels remain sealed.

## Cost risk before confirmation

All four possible combinations have been [priced separately](../../../experiments/icml2027/finalist_budget/README.md) under common rate assumptions. The final stage covers only 1,073,741,824 of 10B positions. Different processing rates or a long evaluation during the first cost crossing can prevent a common target even when total cost fits. Before registration, replay the winner's measured clocks and identify assumptions about the later widths. Keep the originally selected pair and tolerance fixed. A timing forecast alone cannot authorize a run.
