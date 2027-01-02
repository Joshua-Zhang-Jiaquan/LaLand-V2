# Matched serial cost without prompt keys

[Quality checks](DESIGN.md) · [Original schedule](../sketch_service/DESIGN.md) · [Baseline checks](../sketch_service_pair/DESIGN.md)

## Question

GR spent about 8.19 CPU seconds at median in prefill. That earlier
timing and the original quality results motivated this change. R0
reuses GL's long lexical search and starts tracking semantic keys at
the first accepted continuation token. Measure whether eliminating the
extra prompt work brings the full request within the original budget.
This is an engineering screen after the earlier failure.

## Lock the inputs

Complete the original four-arm benchmark, the separate optimized GR
experiment and the replay and integrity checks in the language study
before timing R0. Use the same 16 documents in the same order. Test
cost even if the quality decision fails. Success on either axis alone
cannot justify selecting the method.

Use one frozen BF16 F2 weight replica with both internal queries active,
step 11,778, seed 42, on one CPU thread. Use the 16,128-ID prompt, of
which the last 3,840 IDs determine the neural state. Accept only the
first 33 supplied continuation IDs, open two prediction blocks, write
one completed block, and discard the partial block on release. Keep
the [original four-path order](../sketch_service/__init__.py) and
substitute R0 at the **execution position** of GR. Keep N4, C16 and
GL unchanged. Execute all 64 requests afresh. Never reuse earlier
timings. Validate the path name, payload, receipt and input binding
before reduction.

## Cost boundary

| Request | Per-request reader index bytes |
|---|---:|
| N4 | 0 |
| C16 | 262,144 |
| GL | 6,244,416 |
| R0 | 7,295,576 |

Use the accelerated one-row lookup for R0. Use the ordinary neural
prefill that commits 120 clean blocks without exporting prompt
states. Capture the 33 continuation states inside emission. Commit
the global and local addresses only after accepting each ID. Include
all allocations inside the request, full native scores, the trained
pointer, normalization, entropy, lookup, observers, feedback and
release as applicable. Exclude one-time imports, compilation, weights,
a reusable ID map, outside controls, archival writes and a forced
collection before each call. Logical index bytes exclude transient
arrays, decoder state, weights and the vocabulary resolver.

Record cumulative process CPU and elapsed nanoseconds at prefill,
acceptances 1, 8, 32, 33 and release. Check the calibration and
the unmodified arms against their authenticated serial controls.
Independently reproduce the neural and state witnesses for R0.
Require agreement on all native emissions, active states, ID
decisions and greedy hit counts, and errors at most 10⁻¹² in the
audited reader laws and losses. Compute controls outside the clocks.
Do not compare forced serial accuracy directly with offline batch
accuracy, which uses its own neural execution.

Save a complete private group atomically before advancing. On
interruption retain every finished group and restart the incomplete
one in full. Record interruptions and never replace a completed
group for speed. A failed check blocks a positive conclusion.

## Decision

Use the [earlier paired analysis](../sketch_service_report/stats.py)
with R0 as the fourth reader. For each control N4 and C16, compute
the median of the 16 document-wise R0-to-control process CPU time
ratios through acceptance 8 and through release. Take 10,000 paired
resamples of four documents per domain with replacement using PCG64,
seed 42, and linear quantiles. Require both a 98.75% two-sided upper
limit at most 1.30 and at least 12 of 16 individual ratios at most
1.30 for **each** of the four comparisons. Report both clocks, all
other ratios and serial quality changes with descriptive 95%
intervals. Repeat the reduction and independently check the clocks.
These comparisons apply to one batch size and a forced 33-token CPU
continuation. They do not establish GPU latency or free decoding cost.
