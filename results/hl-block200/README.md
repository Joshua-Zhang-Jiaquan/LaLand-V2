# H/L 200M training and performance

[Trainer](../../experiments/hl-block200/README.md) · [Training updates](updates.csv) · [Development metrics](development.json) · [Resume receipt](handoff.json) · [Inventory](inventory.json)

## Screen and continuation

Each variant saw 67,108,864 positions in the same 128 updates. B had lower fully masked 16K development CE by 0.147612. The paired 95% interval was [0.118006, 0.179287] over 256 documents. The interval measures document variation at one seed. B continued from its own optimizer state.

| Variant | 16K masked CE | First-slot CE | English coarse hits | Chinese coarse hits | Net exact recovery |
|---|---:|---:|---:|---:|---:|
| A · original calibration | 7.801036 | 7.728682 | 1/20 | 1/20 | 0/40 |
| B · length-adjusted | 7.653423 | 7.540948 | 0/20 | 3/20 | 0/40 |

The screen provides no evidence of useful distant recall yet. At step 815, B reached 427,294,720 positions and development CE 7.337917. Both screens and the continuation used the same plain row-sum objective. See the [normalization caveat](../../experiments/hl-block200/README.md#position-ledger) before interpreting the linked task weight.

## December 29, 2026 · 16K worker replacement

The first eight-H100 worker averaged 50.2% GPU utilization and 10.5% device memory usage in a 20-minute scheduler sample ending around 04:20 UTC. Median throughput over its final 100 training updates was 78,270 positions/s. Step 815 closed cleanly. CPU readback verified the checkpoint digest, model, 208 optimizer state entries, token cursor and release hashes.

The replacement passed 16 CPU tests, serial versus two-rank DDP gradient checks and reduced-width 4 × 16K BF16 backward checks for both variants. The replacement was submitted at 04:24 UTC to calibrate throughput and memory on the same eight-H100 configuration. Neither target is established until measured on actual training updates.

Confirmation and test remain sealed. The independent 524K diagnostic remains held.
