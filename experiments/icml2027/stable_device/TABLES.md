# D2 at 131,072 positions on eight H100s

[Six arithmetic updates](../generated_device/README.md) · [Timing rule](../sustained_protocol/README.md) · [Budget assumptions](../state_admission/README.md)

These diagnostics use generated tokens, seed 42, a fresh two-step DDIM student and a fresh frozen teacher. No training run resumes their weights. They earn zero optimizer hours and supply no language quality score.

## Arithmetic and restart

| Comparison | Pass | Exact | Largest tensor error | Largest tensor error / limit | Largest scalar error / limit |
|---|---|---|---:|---:|---:|
| Native restart vs native 2 | yes | yes | 0 | 0 | 0 |
| Candidate 1 vs native 1 | yes | yes | 0 | 0 | 0 |
| Candidate 2 vs native 2 | yes | yes | 0 | 0 | 0 |
| Candidate restart vs native 2 | yes | yes | 0 | 0 | 0 |
| Candidate restart vs candidate 2 | yes | yes | 0 | 0 | 0 |

Tensor limits use 1e−5 plus 0.002 times the absolute reference. Scalar comparisons use the larger of 1e−5 and 0.002 times the larger magnitude. The largest error and the largest fraction can concern different elements.

| Update | Objective | Peak allocated GiB | Peak reserved GiB | Estimated peak board use |
|---|---:|---:|---:|---:|
| n1 | 12.3729668 | 6.60 | 6.92 | 10.66% |
| n2 | 12.3718562 | 8.09 | 8.41 | 12.55% |
| nr | 12.3718562 | 8.09 | 8.41 | 12.55% |
| c1 | 12.3729668 | 17.31 | 17.88 | 24.51% |
| c2 | 12.3718562 | 18.81 | 19.25 | 26.24% |
| cr | 12.3718562 | 18.81 | 19.39 | 26.41% |

n uses the native implementation. c reuses projections and drops redundant recomputation. r repeats update 2 after a save and restore. These readings include gradient snapshots. Their runtimes cannot measure speedup.

## Sustained candidate rate

Both saved reference updates matched exactly in the reported metrics and post-clip state. The measurement covers updates 21–120. Each update includes 16 rows and 2,097,152 physical positions. The rate includes the teacher. Reported intervals use ten consecutive blocks of ten updates and enumerate all block-count outcomes. They characterize one allocation.

| Clock | Positions/s [95% interval] | Mean s/update | First 40 | Last 40 | H100-hours in window |
|---|---:|---:|---:|---:|---:|
| Synchronized | 78,518 [78,469, 78,565] | 26.709 | 78,590 | 78,493 | 5.9354 |
| Wall | 78,404 [78,355, 78,453] | 26.748 | 78,475 | 78,376 | 5.9440 |

First and last columns count physical positions/s over the first and final 40 measured updates. Wall includes validation of events between optimizer calls. These clocks overlap. Neither replaces the scheduler bill.

Each synchronized second processed 58,889 ordinary targets and 9.58 answer targets on average. Total launcher time was 3286.8 s.

The pre-measurement estimate requires **131,558 positions/s** at 131K for four students sharing the remaining finalist budget. This corresponds to at most 15.941 s/update. **The full interval is below the requirement. Prioritize reducing update time.** The point estimate would need a reduction of 40.32% in update time to reach that rate. Recalculate budget and duration before any admission. The two-width estimate of 169,454 positions/s also depends on the unmeasured 262K rate.

| Span | Peak allocated GiB | Peak reserved GiB | Maximum reserved | Estimated peak board | Mean end board | Sampled busy |
|---|---:|---:|---:|---:|---:|---:|
| All 120 | 17.90 | 18.31 | 23.13% | 25.03% | 25.01% | 93.2% |
| Measured 100 | 17.90 | 18.31 | 23.13% | 25.03% | 25.03% | 93.3% |

Busy samples reflect recent device activity at observation time. External transient memory spikes can escape the peak estimate.

## Where warmup time went

Updates 9–16 cover one row-assignment rotation. Times sum both rows where applicable. Shares use complete rank durations. The final two columns estimate the reduction in summed slowest-rank time if this section alone took half the time or vanished, recomputing the slowest rank for each update.

| Section | Mean rank ms | All ranks | Slowest ranks | Half cost | Zero cost |
|---|---:|---:|---:|---:|---:|
| Input and setup | 21.66 | 0.08% | 0.07% | 0.03% | 0.06% |
| Teacher targets | 3080.79 | 11.54% | 11.47% | 5.69% | 11.37% |
| Student forward | 7175.21 | 26.88% | 26.60% | 13.09% | 26.08% |
| Backward | 16237.26 | 60.82% | 61.07% | 29.87% | 59.67% |
| Clip | 13.61 | 0.05% | 0.14% | 0.07% | 0.14% |
| Optimizer | 2.86 | 0.01% | 0.01% | 0.01% | 0.01% |

Section events cover 99.38% of aggregate warmup rank time. Holding the remaining durations fixed ignores changes in overlap and synchronization. The figures cannot be added and do not predict achieved speedup. There is no sustained native timing control or real-data rate in this comparison.
