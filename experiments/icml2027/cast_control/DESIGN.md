# Does explicit BF16 reuse still help against native caching?

Register this comparison after the earlier [U/R diagnostic](../reader_cast/DESIGN.md)
and before collecting any three-way timings. Its primary endpoint is the
median of the six paired **T/R** whole-request process CPU ratios. Above
one favors the explicit request cache. U/T and U/R provide context.

## Matched conditions

Use the unmodified clean `reader_cast.run.trial` for all requests. Load the
same verified cycle-four F2 step 8,954 once. Recreate the frozen generated
[reader D](../reader_cost/DESIGN.md) sequence, full 65,280-ID neural and
lexical prefix, two reads, batch one, one CPU thread, inference mode and
BF16 autocast. Each fresh reader scores and accepts the same 64 forced
IDs. Require exact decision digest, posterior loss, positions, lexical
matches and query counts against archived D for every trial and warmup.

U disables the native cache. T enables it for the entire request. R uses
explicit linear copies during emission only with native caching disabled.
Use identical timers and hooks. Include reader and index setup, prefill,
emission, commits and cache creation and release. Exclude model loading,
fixture preparation, collection between trials, result checks and I/O.
Do not install phase timers, cast probes or memory samplers.

## Schedule and analysis

Warm U, T, R once each. Measure these six successive triplets.

```text
UTR  TRU  RUT  URT  RTU  TUR
```

Every policy occupies each position twice. Including the last warmup as
the predecessor of the first measured trial, each distinct directed pair
appears exactly three times. Never omit, replace or reorder a slow trial.
Abort on failed parity or an incomplete run.

For process CPU and wall clocks, retain integer nanoseconds for prefill,
first accepted step and subsequent 63 including both commits and teardown.
Derive prefill plus first and whole-request times within each trial. Report
policy medians and ranges, and the six paired ratios with their median
and range for every endpoint. Pair only within triplets. Keep warmups out
of estimates. Require the externally recorded archive digest, exact code
and fixture bindings, and full recomputation for replay.

These repeats share one input and host. Ranges describe observed variation.
No statistical independence, memory savings, GPU performance, language
quality or serving throughput claim follows. Native T may warm weights in
prefill. R may allocate substantial storage on its first emission. Treat
these as complete policy differences, including their overheads.
