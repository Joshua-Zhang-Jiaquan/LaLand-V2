# Does four-step refinement reduce CPU cost?

[Fixed-head quality](../ridge_binding/README.md) · [Single-path implementation](solve.py) · [Timing summary](report.py)

Four conjugate-gradient steps (C4) nearly matched the exact solution
(E) with the original E scoring head. A numerical approximation can
still take more time. Test whether the current C4 implementation saves
at least 10% of the CPU time of E on a typical development history.
Include two steps (C2) as a descriptive lower-depth control.

## Matched inputs

Use exactly the previous 64 ordinary F2 step 11,778 documents, 16 per
domain, in the original interleaved order. Retain the 16,128-word
prompt, 256 supplied continuation IDs, 64-dimensional projected keys,
already prepared candidate lists and frozen O and E scoring weights.
No training or new evaluation split is involved.

Implement each solver alone. Start from an empty memory for each
invocation. Include the same FP64 prompt ingestion, indexing,
validation, three listed scores, 256 causal reads, and 256 writes.
An update sees the supplied ID only after forming its row of scores.
C4 uses the same double reorthogonalization and stopping rule as the
matched study. Do not charge any solver for calculating a different
solver, retaining its outputs, rotating a binding or checking a
second prefix.

Before timing each history, run every path once in its first registered
order and compare to the earlier joint trajectory. Require byte equality
of the three signal columns and agreement of predictions and scored
losses with the published run. Verify the same signal and forecast
arrays after every timed trial, outside both clocks. Reject a
mismatch. Require the original data, weights, order, labels and
history identities to match the prior aggregate receipts.

## Cost boundaries

Use one numerical thread on CPU. Time each path from the same prepared
input boundaries with a process CPU clock and a monotonic wall clock,
in integer nanoseconds. Use two cumulative cuts.

1. Trace includes prompt ingestion, numerical solution, scoring the
   listed candidates with the resulting direction and appending keys
   and labels to memory. It returns the three signal columns.
2. Score adds the frozen residual features, bounded correction and
   normalized sparse prediction, including the greedy choice.

Both cuts exclude F2 execution, key projection, the upstream sparse
search and O baseline, the reference calculation, data and label I/O,
checking predictions and releasing the returned arrays. Score charges
the batched suffix readout. This is a conditional cost for these
implementations. It does not measure a streaming decoder, GPU speed,
training efficiency or end-to-end generation. Do not infer a speedup
at a different width or sequence length.

## Counterbalancing and decision

For each history run all six permutations of (C2, C4, E) once in
the order from Python's itertools.permutations, with the first
permutation offset by the zero-based history index modulo six.
Each path occurs twice per position. Keep all six trials, including
slow trials. If interrupted, retain completed histories and rerun
only the entire unfinished history. Record any such interruptions.

Within each history take the median time of six trials per path,
clock and cut. Report the median and 95th percentile of these values
across histories. For each execution position average the two trials
per path and history, then report the median across histories.
Compute each paired ratio within history before taking its median.
Report strict wins and two-sided 95% percentile intervals for the
median. Generate 20,000 common bootstrap draws with PCG64 seed 177313,
drawing 16 histories with replacement from each of English, Chinese,
math and QA for each draw. Use linear interpolation. Recompute the
ratios and all intervals independently from the private timings.
Repeat the entire reduction and require identical output bytes.

The only primary comparison is C4/E **CPU through score**. Require
all three of the following on unrounded measurements.

- Median ratio at most 0.90.
- Upper 95% limit strictly below 1.
- C4 faster on at least 48 of 64 histories.

The other eleven clock, cut and pair combinations describe possible
bottlenecks. None can substitute for a missed primary check. Intervals
reflect the mix of familiar histories in a single timing session,
with no guarantee of reproducibility across machines or host load.
