# When are the GPUs busy?

**At 65K, sampling at the end of an update overstates typical sampled activity by 39–46 percentage points.** The same pattern appears in all four cycle-four seed-42 profiles. For optimization decisions use synchronized positions per second alongside periodic busy and power. Measure individual ranks, compute phases and collective wait times before assigning a cause.

## Matched 65K updates

Each row covers 99 training updates. Periodic means give each update equal weight. Power is the average per card across accepted snapshots. The gap is endpoint minus periodic busy in percentage points.

| Arm | Median seconds | Endpoint | Periodic | Gap [95% interval] | Watts | Last 250 ms busy | Tail updates |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1 | 14.11 | 90.62% | 47.96% | 42.66 [41.52, 43.74] | 243 | 90.11% | 11 |
| F2 | 14.07 | 87.10% | 48.51% | 38.60 [37.29, 39.86] | 245 | 81.81% | 10 |
| H1 | 14.49 | 93.29% | 47.67% | 45.61 [44.86, 46.29] | 238 | 91.38% | 15 |
| H2 | 14.57 | 92.79% | 47.76% | 45.03 [44.38, 45.71] | 238 | 90.68% | 12 |

The monitor sampled 2,821 accepted eight-card snapshots at roughly two-second intervals, 6–8 per update. Pooled busy rose from **65.0%** at 500–1,000 ms before the estimated end (95 snapshots), to **76.3%** at 250–500 ms (38), then **88.9%** in the final 250 ms (48). Only 48 of 396 updates support a direct tail comparison. Within those updates each arm's tail averaged 35–46 points busier and **22–34 W lower** than the rest. Endpoint minus tail still ranged from 0.45 to 5.40 points. Sensor smoothing, offset and sparse coverage limit interpretation.

The mean within-snapshot range across cards was 42.7–45.6 points at 65K. At 16K it was 1.9–4.3 points. The 16K updates took only 1.46–1.50 seconds at the median, with one accepted snapshot on 72–74 of 99 updates per arm. On those updates the endpoint was 100%, periodic busy was 98.71–99.36%, and power was 544–566 W. The 16K comparison has no within-update tail control. The two stages differ in batch and execution as well as length.

## Timing and uncertainty

- The trainer samples GPU busy after synchronized training work. The periodic monitor samples separately. Both may reflect the same underlying counters and different averaging windows. Neither supplies a direct measure of useful FLOPs, continuous occupancy or energy.
- Reconstruct updates 21–120 and 8,855–8,954 using the credited cost event's UTC epoch minus the recorded duration through the epoch. Cross-check the 65K profile before dropping every row containing development evaluation, one per arm and width. Keep the same warmup exclusion and original first-card assignment as [the efficiency audit](../efficiency_v4/measure.py) for replication.
- Require one contiguous attempt and one monitoring stream per profile. The selected windows never overlap. Successive wall-clock deltas differ from charged monotonic deltas by under 0.009 ms. This checks clock progression. The cost event follows trainer sampling, so a constant offset or recording delay remains possible.
- Compare individual card timestamps with the original assignment. The primary estimate requires all eight timestamps in the same window with at most 100 ms spread. H1 had a maximum spread of 1.927 s. Six H1 snapshots exceeded 100 ms and one more crossed an update boundary at 65K. Filtering changed the H1 snapshot mean from 47.81% to 47.77%. Other 65K arms retained all samples.
- The [aggregate](summary.json) lists phase deciles from start to finish using snapshot midpoints, then lag bins nearest the end first. Lag bins require all timestamps inside the bin. A snapshot straddling the tail threshold contributes to overall busy only. The inter-update gap and sample-count triples give minimum, median and maximum.
- Intervals use 4,000 circular moving-block bootstrap resamples of paired differences per arm, seed 42, ten consecutive updates per block with the final block truncated. Missing readings stay missing. Suppress intervals with fewer than five supported updates or fewer than 95% usable draws. These are descriptive within-run intervals conditional on observed cadence. They cannot correct phase aliasing, clock offsets or training-seed variation.

## Reproduce

From `experiments/icml2027`, set `ROUND_FOUR` to the authorized telemetry root. Python 3.10+ needs only the standard library. Inputs are four training and cost logs, their 65K profile summaries and ledger GPU CSV streams.

```sh
python -BS -m unittest discover -s activity_phase/tests -v
python -BS -m activity_phase.audit --root "$ROUND_FOUR" | cmp - activity_phase/summary.json
```
