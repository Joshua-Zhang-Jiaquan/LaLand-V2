# H/L 200M training and performance

[Trainer](../../experiments/hl-block200/README.md) · [Training updates](updates.csv) · [Development metrics](development.json) · [Resume receipt](handoff.json) · [Inventory](inventory.json)

## December 29, 05:38 UTC · 16K continuation

The [step 2,944 checkpoint](step-2944.json) passed independent CPU reload with its optimizer, source identity, data releases and cursor at 1,543,503,872 positions. Median training throughput over the last 100 updates was 417,530 positions/s. Across [900 samples per H100](telemetry-2944.json) over 30 minutes, mean GPU busy time was 97.25% with a per-card minimum of 93.69%. Memory averaged 92.75% on every card.

| Step | Masked development CE | First-slot CE | Linked training answer CE, prior 128 updates |
|---:|---:|---:|---:|
| 1,024 | 7.23253 | 6.94941 | 7.1121 |
| 2,048 | 6.97597 | 6.23392 | 7.4220 |
| 2,816 | 6.86645 | 5.74638 | 7.5760 |
| 2,944 | 6.86732 | 5.72757 | 7.6227 |

Step 2,816 remains the lowest observed masked development CE. The linked training loss is rising on changing batches. This merits checking the normalization caveat below. No new retrieval evaluation has run since the screen. Promotion still requires the end-of-stage checks.

## Both utilization targets met at 16K

The [second calibration](calibration-923.json) chose 12 retained encoder layers, 1,536 target rows per CE chunk and a 64 GiB retention threshold. The [per-device report](packed-923.json) covers 60 samples per H100 over two minutes, with training updates 939–1,023 completed during the sample. The lowest individual mean GPU busy rate was 92.95%. Every card averaged 92.75% memory use, about 73.87 GiB including allocator cache. The [measurement script](measure.py) uses nvidia-smi device counters. Busy time measures the fraction of time a GPU kernel runs. It does not measure the fraction of theoretical FLOPs achieved.

| Worker | GPU busy | Memory used | Median training positions/s |
|---|---:|---:|---:|
| Original | 50.21% | 10.53% | 78,270 |
| First packed | 96.19% | 83.96% | 408,159 |
| Retuned | 97.25% | 92.75% | 417,743 |

The retuned median is 5.34× the original. Update timing excludes validation and saves. The results apply to this measured 16K window. Longer stages use the separate streaming path. After resuming at step 923, the run reached [step 1,024](step-1024.json) with 536,870,912 positions and masked development CE 7.232530. Independent CPU reload verified the SHA-256, model weights, optimizer state and data cursor.

## Screen and continuation

Each variant saw 67,108,864 positions in the same 128 updates. B had lower fully masked 16K development CE by 0.147612. The paired 95% interval was [0.118006, 0.179287] over 256 documents. The interval measures document variation at one seed. B continued from its own optimizer state.

| Variant | 16K masked CE | First-slot CE | English coarse hits | Chinese coarse hits | Net exact recovery |
|---|---:|---:|---:|---:|---:|
| A · original calibration | 7.801036 | 7.728682 | 1/20 | 1/20 | 0/40 |
| B · length-adjusted | 7.653423 | 7.540948 | 0/20 | 3/20 | 0/40 |

The screen provides no evidence of useful distant recall yet. At step 815, B reached 427,294,720 positions and development CE 7.337917. Both screens and the continuation used the same plain row-sum objective. See the [normalization caveat](../../experiments/hl-block200/README.md#position-ledger) before interpreting the linked task weight.

## December 29, 2026 · 16K worker replacement

The first eight-H100 worker averaged 50.2% GPU utilization and 10.5% device memory usage in a 20-minute scheduler sample ending around 04:20 UTC. Median throughput over its final 100 training updates was 78,270 positions/s. Step 815 closed cleanly. CPU readback verified the checkpoint digest, model, 208 optimizer state entries, token cursor and release hashes.

The replacement passed 16 CPU tests, serial versus two-rank DDP gradient checks and reduced-width 4 × 16K BF16 backward checks for both variants. The replacement was submitted at 04:24 UTC to calibrate throughput and memory on the same eight-H100 configuration. It resumed successfully at step 816.

### First measured performance

The [first calibration](calibration-816.json) chose to retain 12 encoder layers, chunk CE by 1,024 rows and keep CE activations up to 60 GiB allocated. On [60 samples per GPU](packed-816.json) at two-second intervals, mean GPU busy time reached 96.19% and device memory averaged 83.96%. Median update throughput was 408,159 positions/s over steps 831–913, 5.21× the median over 716–815. This compares consecutive runs on separate allocations. Hardware placement may also affect speed. The old utilization baseline uses the scheduler's coarser samples. GPU busy time measures kernel activity, not peak FLOP utilization.

The worker saved [step 922](handoff-922.json) and exited successfully. CPU readback verified 483,393,536 positions, model, optimizer and data lineage. To reach the memory target, the next worker tests higher activation retention budgets with a warmup before each timed sample. Reproduce the measurement on a live worker with `python measure.py "$W/run" sample.json FIRST_PACKED_STEP` after setting W to the private run root and replacing FIRST_PACKED_STEP with the first update on that worker. It takes the next 60 samples per GPU once ten warmup steps have passed. Require both averages above 90% on each GPU.

The inventory audit verified payload hashes, IDs, label alignment, global composition and position counts for 111 releases covering the full 10B schedule. Data readiness does not establish long-context quality.

Confirmation and test remain sealed. The independent 524K diagnostic remains held.
