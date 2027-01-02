# Where QR7 H2 loses elapsed throughput

[All 64 GPUs](TABLES.md) · [Aggregate intervals](result.json) · [Parser](measure.py)

From 03:30 to 03:35 UTC on January 2, QR7 H2 completed 171 updates between steps 61,778 and 61,948. Its update clock implies 356,461 positions/s. Elapsed throughput fell to 301,609 positions/s. The difference was 45.74 seconds between updates. Rank zero averaged **78.017% busy time** and 91.231% occupied memory. It missed both the 90% goal and the 80% floor. Each other device in the eight jobs exceeded 90% in both measures during that window.

No scheduled checkpoint or development step occurred inside that span. All five intervals following a scheduled console print took 0.0037 seconds combined. Of the other 165 gaps, 15 lasted more than a second. The longest lasted 4.891 seconds. The same category had zero gaps above one second in each other job. During the following five minutes rank zero rose to 82.186% busy, still below the goal.

The interval between update clocks includes rank-zero metrics handling, host work and a distributed stop check. QR7 opens, appends, flushes and closes its metrics file after each update. Relay9 generally batches records in groups of 16. The jobs differ in several other ways. The current clocks cannot identify a single cause. A fair timing trial should separately measure serialization, file operations, device synchronization and collective waits. Preserve stop conditions, record order, checkpoint flushes and training math in every comparison. Do not increase occupied memory artificially.

## Definition of each window

Use every individual GPU sample in the stated half-open UTC interval of 300 seconds. The report flags a coverage issue if any device is missing or any gap including either endpoint exceeds 10 seconds. Test the strict threshold before rounding. Occupied memory includes allocator reservations and other GPU memory. A device can be busy communicating. Allocated and reserved figures are separate per-update values reported by rank zero.

Use all **complete** updates in a window. Require consecutive steps. The elapsed clock starts at the first complete update and ends when the last one finishes. It excludes the short tails of the window on either side and includes intervening development work where present. The rate counts 524,288 presented positions per QR7 update and 393,216 per Relay9 update. Raw rates for the two tasks have different meanings.

The timing analysis is diagnostic. The intervals were selected while monitoring, including one that showed a utilization miss. They do not estimate a whole-run duty cycle.

## Reproduction

Only update records and device samples enter the reduction. Reader output arrays, checkpoints and private evaluation results are unnecessary. The input directories each contain the corresponding four job folders. Run from the experiment directory. The first command needs authorized copies of the logs. The other two work on the published files alone.

```bash
python -BS -m device_intervals.measure "$QR7" "$RELAY9" | cmp - device_intervals/result.json
python -BS -m device_intervals.table device_intervals/result.json \
  449a62a54309360ee85d60b5f18ca77d88a85cf28ff6f2efaa89e1217b8b5e18 \
  | cmp - device_intervals/TABLES.md
python -BS -m unittest discover -s device_intervals/tests -v
```

Two independent reads of the input files produced the same aggregate. The signature for each job and window covers the GPU lines followed by the complete update lines in file order. The parser contains no scheduler or worker actions.
