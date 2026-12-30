# Four 16K development continuations

[Plan](../NEXT-ROUND.md) · [Seed-42 baseline table](../LATEST.md) · [Shortlist calculation](../qualification/shortlist-38.json) · [Admission record](admission.json)

**December 30 at 09:04 UTC.** All four models passed update 768. S27 resumed from its protected save. S28's restart is queued. S30 and S37 are training. The ledger counted 24 H100s running and eight queued. The first two cost checkpoints still need independent scoring.

## Four models at equal positions

All four models completed 768 updates, or **402,653,184 training positions each**. The [four-way audit](all-four-768.json) includes the same S27 and S28 measurements as the [earlier two-arm snapshot](matched-768.json). Across the 256 development documents, S37 had the lowest strict causal loss in each domain. It had also recovered zero of 512 linked answers at step 512. No model improved text loss by extending the context from 4K to 16K on these suffixes.

| Model | 16K loss at 512 | At 640 | At 768 | 4K loss at 768 | 16K minus 4K | Positions/s |
|---|---:|---:|---:|---:|---:|---:|
| S37 sparse, one update | 6.01062 | 5.68542 | **5.42349** | 5.41599 | +0.00750 | 472,222 |
| S30 AR, two updates | 6.62710 | 6.46641 | 6.27608 | 6.25170 | +0.02438 | 355,938 |
| S28 masked, two updates | 6.96724 | 6.89786 | 6.84353 | 6.82778 | +0.01575 | 409,233 |
| S27 masked, one update | 6.97573 | 6.90145 | 6.84511 | 6.82950 | +0.01561 | 416,697 |

Rates average updates 641–768. S37 trained fastest and reduced its own 16K loss by 9.77% since step 512. This comparison changes architecture and readout. S27 versus S28 is the closer test of repeated state computation. At this checkpoint S28's 0.00158-nat lead is smaller than its 0.00849-nat lead at step 512. Short checks at these new grid points do not measure exact recovery.

## First two matched-cost saves

Both masked readers needed a clean pause between regular saves. Their [first eligible publications](crossings-27-28.json) differed by 0.035% in cumulative trainer cost. Each stopped after completing an update, saved the optimizer and exited cleanly. The receipt check and new launch protected that checkpoint as well as the entire original 128-update grid. The stored weights have no automatic development score from the off-grid step. The [scoring protocol](../../../experiments/icml2027/phase_c_handoff/README.md) will measure them alongside the terminal checkpoints.

| Model | Save step | Training positions | Trainer H100-hours | Above target | Seconds before upper limit |
|---|---:|---:|---:|---:|---:|
| S27 | 1,205 | 631,767,040 | 4.848888 | 0.2291% | 38.55 |
| S28 | 1,182 | 619,708,416 | 4.847174 | 0.1937% | 39.32 |

The time limit for these comparisons is relative to 4.83780277559881 H100-hours. The first saved state above the target must be at most 2% above it. All real payloads are verified locally. Only their commitments and aggregate measurements are public. These receipts remain subject to the terminal review.

~~~bash
export PYTHONPATH=experiments/icml2027
python -BS scripts/icml2027-finalist-progress.py --private "$PRIVATE" --through 768 --slots 27 28 30 37 \
  | cmp - results/icml2027/finalists/all-four-768.json
python -BS scripts/icml2027-finalist-pause.py --private "$PRIVATE" --slots 27 28 \
  | cmp - results/icml2027/finalists/crossings-27-28.json
~~~

## Initial admissions

**December 30 at 08:19 UTC.** The scheduler accepted all four jobs at priority 4. It showed 32 H100s queued, zero running and zero other commitments. Each request is for eight H100s. The 112 H100-hours reserved at admission cover four maximum 210-minute allocations. The scheduler had billed zero finalist hours at that point.

![Shared-scale development losses and answer counts for the four nominees at step 512](../../../experiments/icml2027/finalist_figure/nominees.svg)

[CSV](../../../experiments/icml2027/finalist_figure/nominees.csv) · [Regenerate the figure](../../../experiments/icml2027/finalist_figure/README.md)

## Matched positions at step 768

S27 and S28 each reached **402,653,184 positions**. On the same 256 suffixes, the two-update S28 led by 0.00158 nats per token. Its advantage was 0.00849 at step 512. The new gap is small and comes mainly from Chinese. Both models still predicted the same tokens better with the 4K prefix. The fresh retrieval score and first matched-cost comparison are pending.

| Model | 16K loss at 512 | At 640 | At 768 | 4K loss at 768 | Trainer H100-hours at 768 |
|---|---:|---:|---:|---:|---:|
| S27 masked, one update | 6.97573 | 6.90145 | 6.84511 | 6.82950 | 3.25589 |
| S28 masked, two updates | 6.96724 | 6.89786 | 6.84353 | 6.82778 | 3.29866 |

Both sets of checkpoints preserve the same seed, optimizer history, ordered documents, 256-token suffixes and original releases. These are strict causal NLLs from ordinary development checks. None of the 640 or 768 checks ran the binding suite. This comparison alone cannot justify a repeated state update.

| Model | Positions/s | GPU activity | Memory fraction | High-water estimate, GiB |
|---|---:|---:|---:|---:|
| S27 | 416,697 | 100.00% | 89.49% | 70.86 |
| S28 | 409,233 | 100.00% | 90.27% | 71.47 |

Each entry averages trainer measurements from updates 641–768. Activity and memory fractions are averaged across cards, with activity rounded. The last column averages each update's largest per-card [allocator high-water estimate](../../../experiments/icml2027/training/qualification.py), including external use. The rates omit validation and checkpoint time. The scheduler is the authority for the whole allocation.

The [aggregate and original checkpoint digests](matched-768.json) come from a read-only replay of the pinned logs and payloads. From the repository root with the reviewed private receipt tree, use the following command. A worker appending a new update can interrupt a snapshot. Repeat the complete command on stable logs.

~~~bash
PYTHONPATH=experiments/icml2027 python -BS scripts/icml2027-finalist-progress.py \
  --private "$PRIVATE" --through 768 --slots 27 28 | cmp - results/icml2027/finalists/matched-768.json
~~~

The [evaluation timing study](../../../experiments/icml2027/eval_timing/README.md) separates fixed 16K work from the growing long prompts. Both the price of a full check and the overlap between the two final stages matter for confirmation. The scenarios have no influence on the ranking.

## What was verified before launch

1. Two isolated reads of the complete register rechecked every component checkpoint, decoded report and clock against its original release. The complete proposal had canonical digest `8a2aa73e13e201eff55a1d03cc0b11bd79482114bd5d7c08790d7208aeb698b8`. The independently recomputed public order, target and timing estimates matched the private proposal.
2. The approved seed-42 shortlist had canonical digest `8d17d9f1594f5af8cbbf645e656ed67b4fb7ce5939262f73bebed8be050815fb`. Its 13 protected steps run from 512 through 2,048 inclusive at intervals of 128. An additional clean pause must be protected before any restart.
3. Each [intake](../../../experiments/icml2027/phase_c_intake/README.md) verified the recipe, AdamW moments and counters, release, data commitments, budget and scheduler capacity. The loads immediately before the four admissions were 0, 8, 16 and 24 H100s. Two separate ledger readers reconciled 61 allocations, including earlier work. The [case-free admission record](admission.json) reproduced twice with file SHA-256 `f02d04e7983239ad6b0dfcbce5e02d5255b2e2e3988ba893e5b7871b585dcd1b`.
4. The local S37 preview first encountered a PyTorch import cycle while reconstructing the optimizer layout on the meta device. Preloading the existing controls module at process start fixed the preview. The reviewed operation, dry run and launch used the same code as the other arms. The failed preview issued no training request.

The first checkpoint published at or above 4.83780277559881 cumulative trainer H100-hours must stay at or below 4.934558831110786. Use the [clock policy](../../../experiments/icml2027/crossing_review/README.md) even when validation falls near the boundary. Compare the resulting checkpoint and step 2,048 on development cases only. Await [measurement and reconciliation](../../../experiments/icml2027/phase_c_handoff/README.md) before selecting a pair. The confirmation and test panels remain sealed.

## Cost risk before confirmation

All four possible combinations have been [priced separately](../../../experiments/icml2027/finalist_budget/README.md) under common rate assumptions. The final stage covers only 1,073,741,824 of 10B positions. Different processing rates or a long evaluation during the first cost crossing can prevent a common target even when total cost fits. Before registration, replay the winner's measured clocks and identify assumptions about the later widths. Keep the originally selected pair and tolerance fixed. A timing forecast alone cannot authorize a run.
