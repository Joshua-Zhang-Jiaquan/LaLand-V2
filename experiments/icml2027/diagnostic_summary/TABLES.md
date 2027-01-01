# D2 at 131,072 positions on eight H100s

[Six arithmetic updates](../generated_device/README.md) · [Timing rule](../sustained_protocol/README.md) · [Budget assumptions](../state_admission/README.md)

These diagnostics use generated tokens, seed 42, a fresh two-step DDIM student and a fresh frozen teacher. No training run resumes their weights. They earn zero optimizer hours and supply no language quality score.

## Arithmetic and restart

| Comparison | Pass | Exact | Largest tensor error | Largest tensor error / limit | Largest scalar error / limit |
|---|---|---|---:|---:|---:|
| Native restart vs native 2 | yes | no | 3.27453e-06 | 0.0648593 | 0 |
| Candidate 1 vs native 1 | no | no | 4.8398e-05 | 1.50138 | 0 |
| Candidate 2 vs native 2 | no | no | 0.00195312 | 11.2826 | 0.0697161 |
| Candidate restart vs native 2 | no | no | 0.00195312 | 11.2826 | 0.0697161 |
| Candidate restart vs candidate 2 | yes | no | 3.99537e-06 | 0.233927 | 0 |

Tensor limits use 1e−5 plus 0.002 times the absolute reference. Scalar comparisons use the larger of 1e−5 and 0.002 times the larger magnitude. The largest error and the largest fraction can concern different elements.

| Update | Objective | Peak allocated GiB | Peak reserved GiB | Estimated peak board use |
|---|---:|---:|---:|---:|
| n1 | 12.3729656 | 6.60 | 6.92 | 10.74% |
| n2 | 12.3718546 | 8.09 | 8.41 | 12.63% |
| nr | 12.3718546 | 8.09 | 8.41 | 12.63% |
| c1 | 12.3729656 | 17.31 | 17.74 | 24.41% |
| c2 | 12.3718593 | 18.81 | 19.49 | 26.62% |
| cr | 12.3718593 | 18.81 | 19.39 | 26.49% |

n uses the native implementation. c reuses projections and drops redundant recomputation. r repeats update 2 after a save and restore. These readings include gradient snapshots. Their runtimes cannot measure speedup.

**Arithmetic failed.** Keep the timing study on hold.

## Byte identity by snapshot

| Comparison | First row, ranks equal | Pre-clip | Clipped | Weights and buffers | AdamW |
|---|---:|---|---|---|---|
| Native restart vs native 2 | 0/8 | different | different | different | different |
| Candidate 1 vs native 1 | 0/8 | different | different | different | different |
| Candidate 2 vs native 2 | 0/8 | different | different | different | different |
| Candidate restart vs native 2 | 0/8 | different | different | different | different |
| Candidate restart vs candidate 2 | 0/8 | different | different | different | different |

The first row is measured locally before DDP synchronization. Each later column compares an entire shared inventory. A different hash can reflect a single bit. It says nothing about the size of the discrepancy, the first offending operation or which inventory exceeded tolerance.
