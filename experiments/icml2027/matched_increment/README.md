# Isolated contextual and calibrated readers

[Clock boundaries](DESIGN.md) · [Counterbalanced measurement](measure.py) · [Aggregate reducer](__init__.py) · [Support diagnosis](../repeat_support/DESIGN.md)

C is calibrated copy over 16K. X is the full contextual reader over 16K. Compare both on the same F2 step 11,778 histories. The existing [grouped timing](../context_trial/TABLES.md) includes competing readers and is insufficient for estimating the CPU cost of X alone.

## Cost of the two forecasts

[All three clocks and order checks](TIMING.md) · [Joint aggregate](../repeat_support/result.json) · [Language scores](../context_trial/TABLES.md)

The contextual reader saved **0.400720 nats** and supplied 713 more
correct first choices than calibrated copy. It also took **39.35 times
as much incremental process CPU time** for the reader stage. Each of
the 64 paired measurements favored calibrated copy for speed.

| Incremental cost | Calibrated copy | Contextual |
|---|---:|---:|
| Mean process CPU per 256 predictions | 40.53 ms | 1,594.89 ms |
| Median process CPU per 256 predictions | 41.36 ms | 1,526.62 ms |
| Mean process CPU per prediction | 158 µs | 6,230 µs |
| Total thread CPU | 2.593 s | 102.072 s |
| Total elapsed on shared host | 9.770 s | 382.300 s |

The median paired process ratio was 38.38. The 39.35 figure divides
the summed times. Adding the neural pass to the times of both methods
would change the comparison. Do not combine these times with the
[serial short-window replay](../sketch_stream_fast/README.md), which
uses different inputs and a different execution path.

### Measurement scope

Both readers used the same in-memory F2 traces, seed 42, step 11,778.
One numerical thread used NumPy 1.26.4 and Python 3.12.3 on an Intel
Xeon CPU Max 9462. Neither timed path used Torch. Before the clocks,
load weights and traces, authenticate the inputs, compute the reference
and warm each path on the same document. Rebuild each reader's own
evidence for the timed call. Alternate first position within each
domain.

* C constructs the index and performs the causal accept and calibration
  steps, including the accepted-token loss.
* X builds the lexical inputs and shared parent prediction, search
  results, read and write features, unseen adjustments, other-word
  ranking and contextual correction. It retains the parent calculations,
  normalizations, output loss and greedy decision of the isolated
  implementation. It also materializes the 64 group probabilities
  for verification. These checks and feature assembly share the same
  call and clock. The other fitted heads and the full reference
  comparison are outside that call.

The input check initially rejected the specified negative infinity
padding. Before any timing, the corrected check validated the legal
mask, required finite active entries and authenticated the complete
arrays. A host memory guard stopped the timing run after 38 saved pairs
and a subsequent verification run after 62. Both resumed at the first
missing record. All 64 timed records were retained without replacing a
completed measurement. Two executions of the reducer on those
clocks matched exactly.

The timed and warm predictions agreed. Both readers also matched the
archived target losses and greedy correctness exactly. The contextual
slots and posterior matched their complete reference, with normalization
error below 7e−16. Native computation, transfer, file reads and setup
of the frozen weights are excluded. This is a CPU cost comparison on
forced text. No GPU allowance or serving speed follows from it.

## Interface

Call `measure(index, calls, verify)` with a mapping from C and X to fresh synchronous CPU calls. The verifier receives the reader key and output, authenticates the predictions against the private records and returns a SHA-256 witness. Each forecast is checked before and after the timed pass. The timed region ends before the second verification. The caller owns document order, source verification, CPU isolation and immutable receipts. Keep clocks from all completed calls.

```python
from matched_increment import render, summarize
from matched_increment.measure import measure

clock, pins = measure(index, calls, verify)
# After validating and ordering all 64 document receipts
report = summarize(rows)
print(render(report))
```

From `experiments/icml2027` run `python -BS -m unittest discover -s matched_increment/tests` to exercise the clock and aggregate checks using generated inputs.
