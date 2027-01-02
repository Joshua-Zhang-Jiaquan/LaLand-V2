# Incremental CPU cost on the same 64 histories

The [original comparison](../context_trial/TABLES.md) timed contextual memory inside a suite of 25 methods. That shared interval cannot be attributed to one reader by dividing or subtracting clocks. This follow-up isolates the full contextual forecast and calibrated copy. It shares inputs with the [explicit-list diagnostic](../repeat_support/DESIGN.md).

## Scope

Use the full 16K F2 history at step 11,778, seed 42. All 64 documents and their final 256 targets are required, in the original interleaved English, Chinese, math and QA order. The digest of the concatenated 16,384 accepted target IDs encoded as little-endian uint32 is `b3f2dfcceaaa136553b8755f9e5b7d0d74e98ad469f3908dede69779f44db772`. Require the previous model, source and trace receipts. This is an offline CPU replay with accepted prefixes. Do not open confirmation data, use an extra corpus index or fetch weights.

Separate precomputed native input access from the per-reader CPU measurements. Read each authenticated trace into memory and verify identities outside the reader clocks. The historical native acquisition clock includes feature capture and file persistence. Its 86.105-second wall median cannot serve as an inference-only baseline. A [different serial experiment](../sketch_service/DESIGN.md) measures complete requests.

* **C** uses [calibrated copy](../context_copy/__init__.py) and a 16K lookup. Include constructing the exact and short index, all prefix updates, greedy prediction and the online calibration step that requires observing the accepted word and its probability.
* **X** uses [the full contextual method](../context_trial/README.md), with 62 explicit observed-word columns and two residual groups. Include all reader-specific preparation, lexical and neural lookup, parent computations, opportunity and context features, projections, probability normalization and the exact greedy decision across seen words and unseen groups. Start from the same in-memory F2 outputs with frozen parameters available. Avoid unrelated competing heads and controls on the clock. Validate the single output against the complete frozen reference outside the clock. State what intermediate checks remain in the implementation.
* C includes loss as part of the causal update. X may compute intermediate losses required by its parents. Exclude purely diagnostic target scoring after a forecast if separate, plus reference replay, aggregation, data transfer, loading static parameters and cleanup. Never reuse a computed search or evidence array between measured calls. Retain immutable input buffers and fixed weights only. Report different preparation costs separately where identifiable. No new training, GPU use or conversion of CPU medians into GPU estimates.

## Execution

Use one CPU thread for Torch, OpenMP, MKL and OpenBLAS. Record environment versions. On each document, run both methods as a correctness warm-up. Require exact accepted identities, full coverage, exact prior greedy correctness and at most 0.000003 absolute NLL discrepancy per target. Require identical warm-up and timed forecasts per reader. Hash inputs and authenticate measured records before aggregation. Preserve selections and receipts on any interruption. Do not retime a completed request to improve a result.

Then make one fresh call per reader per document, counterbalancing order within every domain. C goes first when `(i // 4 + i % 4) % 2 == 0` for zero-based document i. Time synchronous calls in nanoseconds on the monotonic wall, process CPU and thread CPU clocks. Convert each positive elapsed duration to seconds. Report reader totals, per-document medians, paired differences and ratios, and faster counts. Include order and domain breakdowns. X minus C denotes additional time. Distinguish ratio of summed times from the median paired ratio. The warmed comparison is descriptive. One run on a shared CPU cannot establish an acceleration on another host or a complete serving cost.

## Interface

From `experiments/icml2027`, supply a list of 64 private rows in verified order. Each row contains `order` as a list of C and X, then C and X each with `wall`, `process` and `thread` as positive Python float seconds. Recheck the aggregate twice against the same recorded clocks.

```python
from matched_increment import render, summarize

report = summarize(rows)
print(render(report))
```

Only aggregate statistics may leave the measurement workspace. Repeated validation recomputes the statistics, without new clock measurements.
