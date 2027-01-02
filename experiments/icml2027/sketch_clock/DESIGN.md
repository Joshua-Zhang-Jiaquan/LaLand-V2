# What does a second address cost?

[Training and quality design](../sketch_trial/DESIGN.md) · [Measured phases](README.md) · [Generated check](GENERATED.md)

The initial mechanism check on generated data is known. Use the following measurement procedure for the actual trained heads before inspecting their performance. It covers the incremental search and reader overhead given immutable pre-emission states and recorded native scores. Separately measure full model service before making a cost claim about serving.

## Inputs and order

Only after the training receipts, coefficients and 48-row training-validation report have been frozen, use the **first sixteen** of the same 64 F2 development rows in the fixed order, four per domain. Use one process with one CPU thread for numerical operations. Warm compilation and module initialization with the generated fixture. Discard all warm-up times. Preserve the original weights, native top-16 scores, normalization, precision and all 256 observed outcomes of each document. Initialize a new index and a clean score adapter per request.

For each set of four documents indexed by b and each domain index d in the original interleaving, rotate the four policies L, S, F, R to the left by (b+d) modulo four. Use a separate invocation of `measure` per policy. This balances the operating order within every domain. F and R share the 96-posting limit and each evaluates S once. Only R computes a revised key. No thread or GPU parallelism between requests. Time one pass per slot. No removal of slow cases.

Run `verify` for each measured request outside its timed section. Require exact discrete parity and the documented FP64 checks. An incomplete set or failed identity precludes a timing conclusion. Resume only from an authenticated fully recorded document.

## Descriptive report

Sum all elapsed intervals inside each request, including adapter work, trace commitments and result records. Report process CPU, thread CPU and wall time separately. Include all three comparisons R versus F, R versus S and S versus L, with ratios of summed times, per-document win counts, domain ratios and absolute differences in milliseconds per request. Supply phase totals, any zero-tick counts, and the number of calls. Flag coarse or discordant clocks. Treat wall time as sensitive to other work on this shared host.

Report exact index, fixed arrays, offline dictionary, score-column resolver and retained diagnostic memory separately. Timings omit neural emissions, access outside the supplied trace, vocabulary normalization, native leading-ID search and native entropy. No trained or 524K speedup follows from this partial CPU measure. The quality thresholds are those of the [address design](../sketch_trial/DESIGN.md). No parameter choice can use these timings.
