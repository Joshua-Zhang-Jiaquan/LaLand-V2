# Faster scoring gave a small change in complete request time

[Protocol](DESIGN.md) · [All timings](TABLES.md) · [Aggregate records](summary.json) · [Scoring in isolation](../sketch_stream_fast/README.md)

The optimized implementation of GR used less CPU time through release
in 13 of 16 pairs. Its median reduction was about 0.9%. Through eight
tokens it won 11 pairs, and the interval included a tie. The
preregistered decision required both comparisons to pass. **The joint
speed criterion failed.**

| Process CPU cut | Original median, s | Optimized median, s | Median paired ratio | Interval | Faster pairs |
|---|---:|---:|---:|---:|---:|
| Prompt | 7.114 | 7.027 | 1.00988 | [0.99929, 1.01746] | 10/16 |
| 8 accepted | 7.954 | 7.848 | 1.00928 | [0.99965, 1.01924] | 11/16 |
| 33 accepted and released | 10.549 | 10.369 | 1.00937 | [1.00517, 1.02061] | 13/16 |

Divide the original time by the optimized time within each document,
then take the median. This can differ from dividing the two displayed
medians. Intervals are central 97.5% at both decision points and 95%
for the prompt. The decision requires a lower limit above one and
at least 12 wins at each decision point.

**Order matters to interpretation.** Through eight tokens, the median
ratio was 1.01708 with the original path first and 0.99977 with the
optimized path first. The corresponding release ratios were 1.01709
and 1.00613. There were eight documents per order, balanced by
domain. These splits are descriptive.

## What took time

Both paths still run the network on the prompt to obtain 3,840
pre-emission states. Prompt processing accounted for about two thirds
of total process CPU time in each arm. Faster probability calculations
can affect only part of the remaining work. The [separate prompt
experiment](../stream_keys/README.md) measures the cost and quality of
collecting semantic keys only as the continuation arrives.

## Verification

We used a single prepared CPU BF16 F2 replica at step 11,778, seed 42,
with one numerical thread. Every pair began with fresh request state
and read the same 16,128 prompt IDs and 33 supplied continuation IDs.
Both readers used 7,333,976 bytes of index payload. The 16 development
pairs completed in a single uninterrupted run. The earlier [four-path
measurements](../sketch_service/README.md) supplied no times to these
ratios. Neither experiment establishes GPU speed or generation latency.

All 528 greedy predictions and binary64 losses agreed between the
two implementations. Each had 200 correct predictions and mean loss
3.465813 nats. The largest loss difference against the untimed
reference was below 1.78 × 10⁻¹⁵. Both reductions produced identical
tables and aggregate records. A separate reconstruction checked the
request sequence, dispatch receipts, all recorded times and 370
aggregate quantities using document multiplicities and order statistics.
The largest scaled discrepancy was below 1.3 × 10⁻¹⁶.
