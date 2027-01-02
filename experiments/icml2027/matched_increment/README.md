# Isolated contextual and calibrated readers

[Clock boundaries](DESIGN.md) · [Counterbalanced measurement](measure.py) · [Aggregate reducer](__init__.py) · [Support diagnosis](../repeat_support/DESIGN.md)

C is calibrated copy over 16K. X is the full contextual reader over 16K. Compare both on the same F2 step 11,778 histories. The existing [grouped timing](../context_trial/TABLES.md) includes competing readers and is insufficient for estimating the CPU cost of X alone.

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
