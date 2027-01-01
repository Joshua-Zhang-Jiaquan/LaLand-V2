# One complete decoder row with and without projection refresh

## Scope

Compare [graph replay](../decoder_replay) with [row refresh](../decoder_refresh)
on one synthetic D2 decoder per process, seed 42, one host thread and one
selected strict H100. Ranks 1, 3, 5 and 7 work independently without a process
group. Share the same original FP32 parameters across the two engines.
Capture each engine separately after its three built-in warmups. Keep all
four graphs resident. No data files, training, release decision or external
service enter this study.

Each row has 32 full 4,096-position cuts covering 131,072 positions. Generate
two distinct rows with a private CPU generator seeded once. Stage the inputs
before measurement. Use the [decoder fixture](../decoder_graph/body.py)
distribution with the absolute rotary position, available 16-token pages
up to three, background count and causal masks for each cut. The synthetic
states and historical key/value tensors are independent draws at each cut.
They exercise the shapes and layout without simulating a writer. Supply
strided FP32 hidden derivatives with 640 active channels and pitch 672.

## Qualification before timing

Run both engines on A, B, A with the first QKV master negated in place, and
A again after exact in-place restoration. Require finite byte equality for
every hidden tensor, attention mass, four input derivatives and 197 parameter
derivatives at every cut. Keep the row's hidden outputs until their derivatives
in reverse order. Compare and drop each pair of derivative sets before issuing
the next cut. Keep a small first-cut witness for changes to the input and weight.
Require hidden and input derivatives to change and return to their original
values. Check BF16 payloads against current masters, original parameter
ownership, detached outputs, unmodified inputs, stable RNG and strict policy.
Abort on any mismatch.

## Windows

After restoring the original parameters, warm each path on each row once.
Measure four pairs using A, B, A, B. The first path is graph, refresh, refresh,
graph on ranks 1 and 5 and the reverse on 3 and 7. The same row appears once
in each order per rank. Every window includes both engine checks, any refresh,
all initial calls, output ownership, all explicit reverse calls and release
of returned gradients. Exclude input generation, evidence checks and graph
capture. Synchronize before timing and at the ending event on the default
stream. Report both elapsed host and CUDA event milliseconds per complete row.

Record allocator peaks and endpoint readings for common setup, graph setup,
refresh setup, verification including warmups, and each window. These are
process-wide values with prior allocations still live. They exclude driver
and unrelated allocations. Summarize each clock with both medians, paired
ratios and differences, total graph time divided by total refresh time, and
win, tie and loss counts. Lower elapsed time favors refresh. Retain negative
results. Use a 17-minute internal time guard between phases and rows, with a
20-minute external worker limit for blocked kernels or launcher overhead.

This comparison excludes the teacher, alignment, training data, objective,
gradient accumulation, distributed reduction and optimizer. It cannot
establish an integrated throughput or memory improvement. The CPU mirror
uses the same four qualification rows with four 64-position cuts each and
29 parameter derivatives. CPU timing and allocator fields are omitted via
empty pairs and null summaries.
