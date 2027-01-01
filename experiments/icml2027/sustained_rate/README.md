# Sustained rate on one generated D2 trace

Use Python 3.11 from `experiments/icml2027`. Only generated timing fixtures have exercised this arithmetic.

```python
from sustained_rate import summarize

report = summarize(seconds, wall_seconds)
```

Both lists must contain 120 positive finite Python floats, in global update order, in seconds. Each `seconds` entry is the slowest synchronized duration across eight ranks. Each `wall_seconds` entry is the strictly increasing worker elapsed time at completion, measured from the same origin before update 1. Each increment must enclose that update within the worker's one-nanosecond allowance plus four units in the last place of the mark for conversion to seconds. No duration is clipped. The caller must independently verify the clocks, eight ranks, device type, configuration and identical work.

## Two clocks

The primary window spans updates 21 through 120. It covers 209,715,200 physical input positions at 131,072 positions per row and 16 rows per global update. The `synchronized` rate divides that total by the sum of 100 slowest-rank durations. The `wall` rate divides it by elapsed time between completions 20 and 120, including intervening overhead. Each reports seconds, H100-hours, positions per second, ten chronological block durations, block rate extrema and a 95% interval in positions per second. Physical positions can include unsupervised positions.

`worker_seconds` ends at update 120 and includes setup and warmup. `all_update_seconds` counts only the 120 synchronized updates. All H100-hour fields multiply seconds by eight and divide by 3,600. These overlapping costs must never be added. Teardown, other attempts and allocation time outside the observation require separate accounting.

## Timing uncertainty

Keep ten consecutive ten-update blocks intact. Draw ten blocks with replacement. Each resample carries the same number of positions and recomputes throughput from summed time. Each clock uses the same distribution of block counts. The 92,378 count vectors have multinomial weights summing to 10,000,000,000 ordered draws. Exact integer ticks preserve input clock precision through all sums. For each endpoint use the smallest rate with cumulative probability at least 1/40 or 39/40. Inverting a duration percentile without adjusting its rank can change this answer.

The enumeration eliminates Monte Carlo error. With ten blocks, the percentile intervals remain descriptive and conditional on one trace. They assume exchangeable blocks. Longer serial dependence, thermal drift, warmup effects and differences across allocations can all invalidate coverage. The intervals are marginal for each clock. This analysis cannot measure model quality, predict production performance or authorize work.

```sh
python -BS -m unittest discover -s sustained_rate/tests -v
```

The generated row assignment repeats every eight updates. A ten-update block cuts across this rotation. Report the chronological block durations and the rates for updates 21–60 and 81–120, each covering five whole rotations. A trend between them may indicate drift. The resampling distribution cannot identify a change in device clocks, power limits or temperature. It describes variation among the ten measured blocks on one allocation.

## Which sections account for the time?

[Warmup event accounting](phases.py) uses counts 9–16 only. The six rows in
`phases` describe input setup, teacher targets, forward, backward, gradient
clipping and the optimizer. The first four combine both serial rows.
`share` divides by total recorded section time. `rank_share` divides by the
matching rank wall time. `rows` separates the first row with local gradients
and the second with DDP synchronization. Within a row, generated linked and
ordinary cases use their own rank-update subsets for the denominators.

Report all 64 rank-updates and the eight longest rank times, one per update
with ties going to the lower rank. A small clock discrepancy is allowed
up to the larger of 10 ms and 1% of each rank time. Fail if observed intervals
exceed that tolerance. The signed margin includes uninstrumented work and
clock differences. Default-stream intervals can include launch gaps and waits
on other streams. Row order, labels and synchronization can all affect the
measurements. No phase share alone identifies idle time, network cost or
the achievable speedup.

## Which timing changes could matter?

The sensitivity calculation uses only the eight instrumented warmup updates.
For each rank let W be its elapsed time, E the sum of its ten event intervals
and S the sum over a chosen subset. For fractions f of one half and one
compute W − f × S × min(1, W/E). Scaling only the small event overruns prevents
negative durations. The original readings and signed margins remain intact.
For each update recompute the maximum over all eight ranks before summing
over updates. A different rank can become slowest. Ties use the lower rank.
Report the fraction of this eight-update total removed, the adjusted time,
the number of changes of slowest rank and the count of rank-updates with E > W.

The student subset combines forward and backward on both rows. The combined
subset adds teacher targets. Do not add the separate effects. This arithmetic
holds every unselected interval fixed, including existing waits. It can miss
savings when a collective would finish earlier and overstate them when
communication cannot shrink. These are hypothetical clock changes. They
neither predict throughput nor enter any budget or admission test.
