# Step 2,000 experiment log

Initial launch on December 26, 2026 at 05:55 UTC · [Design and decision rules](README.md) · [Launch and verification](../../experiments/hl-nex-pilot/milestone/README.md)

The eight-H100 allocation started at priority 4. The L-only import and H/L feedback evaluation finished. The L-only restart probe followed. Both original manifests and all 20 payload hashes passed verification. Qualification updates do not count toward the continuation.

## Latest recorded event · 2026-12-26 12:46 UTC

| Experiment | Phase | Logged continuation updates |
|---|---|---:|
| L-only control | Completed | 750 / 750 |
| H/L recovery | Completed | 120 / 120 |
| BF16 and FP8 | Completed | 24 and 24 of 24 each |

[Per-update training metrics](continuation.csv). Probe and profile updates are excluded.

| Arm | Step | Development CE |
|---|---:|---:|
| low | 1,500 | 3.9124203 |
| low | 1,750 | 3.7710599 |
| low | 2,000 | 3.7032322 |
| iterative | 2,120 | 3.6316816 |

**[Matched comparison](comparison.json)** · L-only 3.7032322, H/L 3.7025430. L-only minus H/L was +0.0006892 with paired 95% interval [-0.0008735, +0.0015836]. The difference is unresolved on this single-seed development panel. The matched suffix consumed 18.44 L-only and 24.21 H/L GPU-hours.

**[Recovery](replay.json)** · Step 2,032 used an estimated 67.35 GiB. Peak board estimate across the replay was 67.84 GiB. The step-2,120 checkpoint passed verification.

**[Precision trial](precision.json)** · FP8 throughput was 0.949× BF16. FP8 minus BF16 development CE was -0.000680 over the short trial.

## First result · H feedback at step 2,000

| BF16 development CE | Full H/L | Feedback disabled | Disabled minus full | Paired 95% interval |
|---|---:|---:|---:|---:|
| English | 4.350473 | 4.350507 | +0.000034 | [−0.000082, +0.000167] |
| Chinese | 4.931485 | 4.931497 | +0.000012 | [−0.000091, +0.000126] |
| Math | 3.192486 | 3.192506 | +0.000020 | [−0.000120, +0.000166] |
| QA | 2.335727 | 2.335733 | +0.000005 | [−0.000137, +0.000113] |
| **Macro** | **3.702543** | **3.702560** | **+0.000018** | **[−0.000046, +0.000081]** |

All four point estimates favor full feedback by a small amount. All five intervals include zero. This panel cannot resolve an inference benefit. Disabling feedback at inference cannot tell us whether training with H helped L learn.

[Aggregate scores and intervals](gate2000.json) use 10,000 paired document bootstrap draws within domains on the same 32 development windows. The H100 re-evaluation reproduced the earlier [checkpoint sweep](../hl-nex-checkpoint-eval/scores.csv). The intervals describe sampling uncertainty within seed 42.

## Launch protocol

The primary comparison continues L-only for 750 updates from step 1,250. The H/L logs agree with the training ledger on all 750 per-source counts and active target totals. The comparison must reproduce 393,216,000 scheduled positions and 392,670,583 active targets. H/L used 24.21 H100-hours for the matched suffix including validation and saves.

The recovery rehearsal preserved the H/L checkpoint payloads with the proposed 8 × 2 layout. GPU gradient agreement, the restart probe and the 120-step replay across step 2,032 are evaluated separately. The independent [FP8 restore repair](../../experiments/hl-nex-pilot/fp8/README.md) passed 17 CPU tests. The combined controls, recovery checks and FP8 suite passed 23 CPU tests. The three allocations are scheduled sequentially, with later submissions conditional on successful predecessor checks.
