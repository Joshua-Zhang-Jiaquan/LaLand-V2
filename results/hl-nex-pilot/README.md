# Nex-N3 pilot on eight H100s

Snapshot **2026-12-25 11:11 UTC** · [H/L design and training guide](../../HL.md) · [Step metrics](training.csv) · [Run index](runs.csv) · [Recovery and H-path audit](REVIEW.md) · [Exact pilot trainer](../../experiments/hl-nex-pilot/README.md)

[**Training team response on H gradients, feedback and scaling**](RESPONSE.md)

**H/L training resumed with candidate I.** The first update after restore was step 1,251. The latest logged step was 1,507 of 3,815 (790,102,016 positions). The run passed the update where K ran out of memory. The recovery profile logged 120 of 120 updates at 36,550 positions/s after warmup.

The latest saved training checkpoint is **step 1,500** (786,432,000 positions). The target is 3,815 cumulative updates, or 2,000,158,720 positions. Qualification runs are separate from this count.

## Learning progress

The L-only foundation reached **4.3668** mean development cross-entropy at step 954. The iterative H/L model reached **4.0682** at step 1,250. Loss decreased in all four domains. H/L also received 155,189,248 more positions. The [paired controls](../hl-nex-controls/README.md) compare the models at equal token budgets. Candidate I subsequently reached **3.912572** at step **1,500**.

![Training loss and development loss by cumulative step, with the H/L transition at step 954](loss.svg)

| Step | Stage | Positions (M) | English | Chinese | Math | QA | Mean CE |
|---:|---|---:|---:|---:|---:|---:|---:|
| 250 | L only | 131.07 | 6.3479 | 7.5794 | 5.2868 | 4.3391 | **5.8883** |
| 500 | L only | 262.14 | 5.5926 | 6.7384 | 4.4180 | 3.5047 | **5.0634** |
| 750 | L only | 393.22 | 5.1941 | 6.2199 | 4.0192 | 3.1056 | **4.6347** |
| 954 | L only | 500.17 | 4.9826 | 5.8661 | 3.7773 | 2.8414 | **4.3668** |
| 1,000 | H/L | 524.29 | 4.9365 | 5.7822 | 3.7338 | 2.8065 | **4.3148** |
| 1,250 | H/L | 655.36 | 4.7150 | 5.4595 | 3.5133 | 2.5851 | **4.0682** |
| 1,500 | H/L | 786.43 | 4.5645 | 5.2332 | 3.3782 | 2.4744 | **3.9126** |

Each row uses the same 32 development windows. The trainer averages token loss within each domain, then gives the four domains equal weight. Lower is better. QA here measures token prediction loss on QA text. This pilot has no zero-shot QA accuracy, held-out test score or matched Qwen comparison yet.

## Training speed and memory

| Training run | Logged updates | Positions/s | s/update | Peak live GiB | Peak board GiB |
|---|---:|---:|---:|---:|---:|
| L only · K | 954 | 47,719 | 10.99 | 69.34 | 72.83 |
| H/L · K | 307 | 36,871 | 14.22 | 69.49 | 72.84 |
| H/L · I | 257 | 36,745 | 14.27 | 69.49 | 72.83 |

Throughput is total positions divided by summed update time over the logged steps. Validation and checkpoint writes contribute to `wall_seconds` separately. The interrupted K run includes 11 completed updates replayed by I. Peak live memory counts active PyTorch tensors. Peak board memory estimates the busiest worker's peak reservation plus memory outside the allocator, in GiB.

Over the approximate training intervals of attempt a05, telemetry averaged **69.75 GiB per GPU at 97.0% utilization** for L only and **70.14 GiB at 95.0% utilization** for H/L. These intervals include validation and saves. They end at the last log write and extend back by the sum of recorded step wall times. The H/L interval ends before the timeout.

## Checkpoint and recovery history

- **Dec 24 · L only.** The lower model trained for 954 steps on 500,170,752 positions. The H/L branch loaded its weights and AdamW state at step 954.
- **Dec 24 · H/L.** K saved step 1,250, then logged through step 1,261. On the next backward pass a worker requested another 3.79 GiB and hit the 71.25 GiB PyTorch allocation limit. Other workers subsequently timed out during gradient synchronization. The 72.84 GiB training peak covers completed updates only. It excludes the failed allocation.
- **Dec 25 · Recovery.** Both model files and all eight optimizer shards passed checksum verification at steps 954 and 1,250. The recovery setup preserved the step-1,250 model, optimizer, random state, data cursor (160,000 windows), and learning-rate schedule. Candidate I reduces the activation retention budget from 46 to 40 GiB, reduces the live-memory threshold for caching cross-entropy from 59 to 54 GiB, and groups short documents up to 128 tokens. Candidate H is the fallback for another memory failure.
- The recovery probe and profile start at step 954 on a separate copy of the foundation. I resumed at 1,251 and completed the formerly failing step 1,262. The original 1,251–1,261 rows are marked `discarded` to avoid counting 5,767,168 positions twice.

## Configuration search

The final screening round used the same 12 updates per candidate within each stage, with two warmup steps and ten timed steps. The table reports peak board estimates over all 12. The first three numeric columns are settings. Activation retention is a budget and the CE threshold is a limit on total live tensor memory. They do not add together.

| Candidate | Activation GiB | CE limit GiB | Minimum bucket width | L positions/s | L peak GiB | H/L positions/s | H/L peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| G | 32 | 0 | 128 | 43,967 | 54.66 | 35,276 | 64.08 |
| H | 38 | 0 | 256 | 43,924 | 61.10 | 35,336 | 65.71 |
| I | 40 | 54 | 128 | 45,121 | 68.98 | 35,776 | 70.43 |
| J | 44 | 57 | 128 | 45,273 | 71.88 | 36,074 | 72.26 |
| K | 46 | 59 | 256 | 44,931 | 72.81 | 35,841 | 72.83 |

J had the highest throughput in both short screens. The selection rule favored the highest memory use under 73 GiB among candidates within 3% of the fastest valid result, subject to a maximum CE deviation of 0.03 from G. That selected K. Its longer H/L run exposed the memory risk of this tie-breaker.

### Full-length profiles

Each profile runs 20 warmup updates and 100 timed updates, including a checkpoint restart. L-only profiles evaluate at step 120 and iterative profiles at step 1,074. A profile is a qualification run, so its development score is excluded from the training curve. Cache share counts active targets whose CE intermediates were kept for the backward pass during timed updates.

| Profile | Positions/s | Peak board GiB | Cache share | Final mean dev CE |
|---|---:|---:|---:|---:|
| L only · K | 47,065 | 72.83 | 82.3% | 7.3941 |
| H/L · K | 36,786 | 72.84 | 73.1% | 4.2286 |
| H/L · I | 36,550 | 72.50 | 74.0% | 4.2282 |

### Experiment history

| Attempt | Change and outcome |
|---|---|
| a01 | The original L-only profile ran for 54 steps and averaged 8,603 positions/s over its 34 post-warmup steps. |
| a02 | Larger microbatches and CE chunks. B reached 27,358 positions/s. The original control stopped before a logged step. |
| a03 | Deferred gradient synchronization and grouped recurrent scans. D reached 39,842 positions/s. Its probe stopped before a logged step. |
| a04 | Activation retention and short-document grouping. G reached 44,008 positions/s. F stopped after one warmup update. |
| a05 | Selective CE caching. K completed both 120-step profiles and trained through the interruption described above. |
| a06 | Imported the verified checkpoint into a fresh output directory and repeated hardware qualification. The data manifest, split counts and training schedule matched. |

Only compare timing within a controlled screen. Sample counts and warmup periods vary across attempts. The local implementation passed 100 H/L tests. Masked CE and gradient comparisons across cache settings passed on CPU and CUDA in a05 and a06.

## Model and data

- The lower model has 297,911,232 parameters and the upper model has 244,742,217. The combined pilot has 542,653,449. The second stage uses iterative refinement with history, stride 8 and two rounds.
- Training used eight H100 SXM 80 GB GPUs, data parallelism, BF16 with FP32 recurrent scans, seed 42, 4,096-token context and 128 windows per update. Each rank processed 16 windows per training update.
- The Nex-N3 pilot uses Qwen3.5 token IDs, 248,070 assigned IDs and 248,320 physical embedding rows. The input sample contained 2,220,145,234 positions. Filtering excluded 3,045,763 duplicate positions and 12,266 benchmark positions. The training split contained 2,184,037,831 positions before truncation to the pilot schedule.
- Planned shares of the 2,000,158,720 positions are English 27.60%, Chinese 22.61%, math 27.58% and QA 22.21%. [Source counts](mixture.csv) distinguish the plan from consumed positions.
- The code was based on [fe920d6](https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/commit/fe920d6899290edfbb8cb756f9fa76aed5f18ec3eb7780ed61809c755592d923) with local performance changes. The run index records the source fingerprint for each version. The [pilot source and recovery helpers](../../experiments/hl-nex-pilot/README.md) reproduce the a05 and a06 trainer fingerprint.

## How to read the files

| File | Contents |
|---|---|
| [runs.csv](runs.csv) | 30 runs with logged updates across six attempts. Each ID combines attempt, stage, candidate and phase. Trials with no completed updates have no row. |
| [training.csv](training.csv) | 1,518 logged updates. Filter out `discarded` for the current trajectory. `committed` means covered by a saved checkpoint. `in_progress` means completed since the latest save. |
| [trials.csv](trials.csv) | 639 updates from screens, restart probes and throughput profiles. Profile timing skips 20 warmup updates. |
| [validation.csv](validation.csv) | Every recorded development evaluation, including trials. Use run IDs ending in `-train` for the table above. |
| [checkpoints.csv](checkpoints.csv) | Retained training steps, validation scores and SHA-256 digests of paired weights. Imported copies are excluded. |
| [gpu-minutes.csv](gpu-minutes.csv) | Per-minute telemetry pooled across GPU samples, including setup, checkpointing and idle intervals. Sampling frequency varies by attempt. |
| [mixture.csv](mixture.csv) | Scheduled and consumed positions across 11 data sources. |
| [REVIEW.md](REVIEW.md) · [audit.py](audit.py) | Recovery evidence, memory thresholds and H-path diagnostics with a reproducible calculation. |
| [SHA256SUMS](SHA256SUMS) | File checksums for this snapshot. |

Per-step memory values in the two step files are bytes. Blank fields indicate unavailable measurements or domains absent from a batch. At step 1,089 all positions were math. CE uses active next-token targets, whereas throughput counts all scheduled positions. GPU hours in the step files measure update wall time across eight devices. Allocation and queue time are outside that measure.

This archive contains aggregate metrics and configuration settings. Training examples, device and account identifiers, infrastructure logs, and checkpoint binaries remain off GitHub.
