# Teacher capture and decoder refresh on eight H100s

[Registration](../combined_device/DESIGN.md) · [Earlier graph trial](../graph_device/TABLES.md)

D2 uses generated rows of 131,072 positions, seed 42, a fresh student and a frozen teacher. Control n uses decoder graph replay. Candidate c adds teacher continuation capture and a BF16 weight refresh per row. Each r repeats step two after restart.

| Comparison | Within limits | Exact scalars | Exact tensors | Max scalar error | Max tensor error |
|---|---|---|---|---:|---:|
| nr vs n2 | yes | yes | yes | 0 | 0 |
| c1 vs n1 | yes | yes | yes | 0 | 0 |
| c2 vs n2 | yes | yes | yes | 0 | 0 |
| cr vs n2 | yes | yes | yes | 0 | 0 |
| cr vs c2 | yes | yes | yes | 0 | 0 |

Initialization, recipe, steps and software match — yes. Precision policy matches — yes. Device configuration matches — yes.

| Update | Earlier graph | Objective | Full record exact | Reserved GiB |
|---|---|---:|---|---:|
| n1 | c1 | 12.37296676 | yes | 18.40 |
| n2 | c2 | 12.37185624 | yes | 19.91 |
| nr | cr | 12.37185624 | yes | 19.99 |
| c1 | c1 | 12.37296676 | yes | 19.28 |
| c2 | c2 | 12.37185624 | yes | 20.56 |
| cr | cr | 12.37185624 | yes | 20.93 |

Full records cover inputs, losses, eight local gradients, synchronized gradients before and after clipping, weights, buffers and AdamW state. The numerical run checks each teacher target against native extraction.

All five internal comparisons and six historical records were exact.

## Sustained measurement

After 20 warmups, 100 updates each process 2,097,152 positions. The synchronized clock takes the slowest rank per update. Wall time includes gaps between updates. Both include teacher extraction. Duplicate target audits are disabled.

Setup matches — yes. Exact inputs 120/120 and metrics 120/120. Post-clip states agree at updates 1 yes, 2 yes, 120 yes.

Candidate prefix agrees — yes. Memory caps passed — yes.

| Clock | Path | Positions/s [95%] | s/update | First 40 positions/s | Last 40 positions/s |
|---|---|---:|---:|---:|---:|
| Synchronized | Graph | 137,632.9 [137,445.5, 137,845.1] | 15.2373 | 137,815.2 | 137,538.9 |
| Synchronized | Combined | 158,938.5 [158,854.5, 159,026.4] | 13.1947 | 159,004.5 | 158,887.2 |
| Wall | Graph | 137,288.6 [137,106.0, 137,495.0] | 15.2755 | 137,465.3 | 137,189.7 |
| Wall | Combined | 158,433.5 [158,334.4, 158,535.7] | 13.2368 | 158,520.6 | 158,371.1 |

Intervals resample ten consecutive ten-update blocks within each run. Separate allocations can differ in clocks, temperature and host load. The intervals omit between-allocation variation.

| Clock | Change in positions/s | Rate change | Rate ratio | s saved/update |
|---|---:|---:|---:|---:|
| Synchronized | +21,305.6 | +15.48% | 1.1548× | +2.0425 |
| Wall | +21,144.9 | +15.40% | 1.1540× | +2.0387 |

The synchronized point estimate differs by -10,515.5 positions/s from the optimistic 169,454 positions/s common billing reference. This comparison leaves the 262K rate and other students unmeasured.

| Path | Window | Peak allocated GiB | Peak reserved GiB | Board estimate GiB | Board use |
|---|---|---:|---:|---:|---:|
| Graph | All 120 | 11.59 | 19.07 | 20.61 | 26.03% |
| Graph | Measured 100 | 11.59 | 19.07 | 20.61 | 26.03% |
| Combined | All 120 | 12.06 | 19.50 | 21.05 | 26.59% |
| Combined | Measured 100 | 12.06 | 19.50 | 21.05 | 26.59% |

Board use is estimated. Peak resets can omit transient setup allocations.

## Warmup event times

Updates 9–16 give 64 rank-updates and eight slowest-rank observations. Times are means in ms per rank-update. Savings subtract combined time from graph time. The slowest rank can change between runs.

| Section | Graph | Combined | Saved | Slowest graph | Slowest combined | Saved |
|---|---:|---:|---:|---:|---:|---:|
| Input and setup | 15.442 | 15.457 | -0.015 | 12.885 | 13.357 | -0.471 |
| Teacher targets | 3017.886 | 1144.416 | +1873.470 | 3014.723 | 1143.783 | +1870.940 |
| Student forward | 3185.038 | 3149.223 | +35.815 | 2984.920 | 2910.211 | +74.709 |
| Backward | 8967.742 | 8847.211 | +120.531 | 9174.190 | 9089.818 | +84.372 |
| Clip | 7.792 | 7.274 | +0.518 | 11.081 | 11.141 | -0.060 |
| Optimizer | 2.812 | 2.851 | -0.039 | 2.883 | 2.932 | -0.049 |

These default-stream events can include waits and overlap with work on other streams. Warmup savings cannot be added to the sustained rate or assigned independently to either change.

Generated trials earn zero training credit and establish neither language quality nor readiness for a 10B run.

## Input SHA-256 digests

- Graph arithmetic `c56ca750775ef5ae5c8126a42e1da1ab3687c8fb242978efd131ef74edc32e7b`
- Combined arithmetic `6476582d61396caa18315ca7e546180c461ef56aa28f38b0f568291983e78d65`
- Graph timing `559de73465ecfb3fdd054fa63b9e326336a169eeb79c82fea4323c4a5449ebe1`
- Combined timing `50faf577fa8794fdd356043fb1d019365e8aad14c5ec7df037b3ad975513d487`
- Agreement projection `877905656217530d4a62dac1abc0179a05744634e34768e08ba542eff94d7749`
