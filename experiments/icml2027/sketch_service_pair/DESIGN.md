# How much does faster retrieval save when the network is included?

[Lookup benchmark](../sketch_stream_fast/DESIGN.md) · [Original service protocol](../sketch_service/DESIGN.md) · [Matched inputs](../sketch_local/DESIGN.md)

This follow-up compares two implementations of GR, a reader using the
latest 4K neural window and a 16K lexical index. Both calls run the
network. A large change in lookup time may have a small effect on the
full request. Only development histories and frozen heads are eligible.

## Conditions for running

First finish both earlier protocols unchanged. The original four-path
service run must pass its integrity checks regardless of cost. The
lookup benchmark must retain all 64 histories and attain its registered
recommendation threshold on the 16 timed pairs. Require at least 1.5×
aggregate process CPU speedup and a strict improvement on at least
12 pairs. If any prerequisite fails, withhold the new service run.
This is a decision rule for research time.

There are no timed integrated results at registration. Neither an earlier
GR measurement nor a measurement from another arm enters the new pairs.
This direct comparison cannot change the original GR versus N4 or C16
decisions.

## Two fresh requests per history

Use exactly the same flat F2 step 11,778, full-size adapter, transform,
four fitted heads and single-threaded host settings as the original
service run. Prepare both lookup libraries and exercise both paths on
generated inputs before taking times. Visit development rows 0 through
15 in original order. For row `i` run the original first when
`(i // 4 + i % 4) % 2 == 0`, optimized first otherwise. Each order
occurs twice per domain. Persist a complete checked pair only. Resume at
the first missing pair, disclose any interruption and rerun only the
incomplete pair in full. Never discard a slow pair.

Charge a new cursor on one prepared replica, a fresh index, 3,840 neural
states, lexical ingestion of the 16,128-ID prompt, 33 serial predictions
and acceptances and release, including one clean block commit. Include
one prefill and 33 dispatch checks in both clocks. The two arms have the
same 7,333,976 bytes of index payload each. The independent control,
authentication, native builds, weight preparation, forced collection and
storage are outside each request. Report process CPU and elapsed wall
nanoseconds cumulatively through prefill, acceptances 1, 8, 32 and 33,
then release.

Verify the input prefix, model, frozen arrays, fresh cursors and reader
binding. Generate the direct independent control on the consumed prefix
only. Check the native emissions, greedy IDs, hit counts and all 33
losses. Require exact decisions, maximum absolute loss differences no
larger than 1e−12 from the control and between paths, and increasing
timestamps. Count differences in binary64 losses separately. Replay all
receipts without repeating timed work. A discrepancy blocks the report.

## Analysis fixed before measurement

For each cut and clock report the ratio of total original to total
optimized time, the median of the 16 within-document ratios, the number
of strict wins, results split by execution order, and the median and 95th
percentile milliseconds per arm. A ratio above one favors the optimized
reader. Use 10,000 common document resamples with replacement, four per
domain, PCG64 seed 42 and linear quantiles. Draw a row of 16 slot indices
per resample, arranged as four consecutive slots per domain in domain
order. Preserve each document's two arms and all clocks and cuts together.

The two primary cuts are **process CPU through eight acceptances and
through release**. For each median ratio use a central 97.5% interval
to allow for both comparisons. Call the local CPU reduction supported
only if both lower limits exceed one and both cuts have at least 12
strict wins. All other intervals are descriptive central 95%. Report
unresolved or unfavorable outcomes. These forced 33-step requests on
one host cannot establish GPU latency, free decoding cost or performance
for longer prompts.
