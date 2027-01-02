# Serial timing reducer

This standard-library package implements the descriptive tables in the
[registered CPU protocol](../sketch_clock/DESIGN.md). It consumes timing
and audit fields after each separate reference replay. It never loads
model states, scores, weights or private prediction arrays.

```python
from sketch_clock import measure, verify
from sketch_timing import order, record, summarize, render

records = []
for i in range(16):
    args = authenticated_inputs[i]
    for mode in order(i):
        run = measure(*args, mode)
        checked = verify(run, *args)
        records.append(record(run, checked))
        del run

summary = summarize(records)
markdown = render(summary)
```

## Admission

The caller controls provenance and execution. Authenticate the first
16 registered development documents, the frozen heads, state and trace
identities before running. Warm compilation separately on the generated
fixture, discard warm-up times and preserve all measured requests.
Use one process with one numerical thread and a fresh index per call.
Resume only from an authenticated, complete document boundary.
Do not persist private Run objects or publish request-level timings.

For zero-based document i, set `b, d = divmod(i, 4)`. Domains rotate
through English, Chinese, math and QA. Rotate L, S, F, R to the left by
`(b + d) % 4` slots. The caller supplies either a flat sequence of 64
dictionaries or 16 consecutive groups of four dictionaries in that
order. Lists and tuples are accepted. The public schema matches
[the generated example](../sketch_clock/generated.json).

* `audit` contains the returned mode, targets, passes, max_abs_law and
  max_abs_nll. Numerical errors must be finite and at most 1e−12.
  A successful verify call is required for exact discrete checks.
* `unit` is `ns`. Supply `calls`, `clocks`, `totals` and `zero_ticks`
  unchanged. All 18 phases and all three clocks are required.
* Supply `index_bytes`, `index_array_bytes`, `fixed_bytes`,
  `resolver_bytes` and `dictionary_bytes` from the Run. Every policy
  within a document must report the same dictionary size.
* `generated` is optional and must be consistently present or absent
  and Boolean when present. Use `record(run, checked, generated=True)`
  for synthetic inputs.

The reducer checks cardinality, order, call counts, exact phase totals,
zero-tick consistency, audits and byte counts. The public dictionaries
contain no document IDs or signatures. They cannot establish identity,
detect a substituted document in the same schedule slot or authenticate
the verification call. The four generated example records alone are
insufficient for the study.

## Summary and interpretation

`summary["policies"]` retains summed phase durations, zero counts, calls,
full clock totals in ns, mean milliseconds per request and aggregate
verification results. The three entries in `summary["comparisons"]`
are R/F, R/S and S/L. Each has separate process CPU, thread CPU and
wall results pooled over all 16 documents and over four per domain.

Ratios divide sums within the group. A win means the numerator policy
took fewer nanoseconds on a paired document. Report the signed
difference of mean times, its magnitude and the mean of absolute paired
differences separately. All comparisons include trace setup, trace
commits, recording and release.

Clock diagnostics retain all observations. A measured zero interval
flags possible clock coarseness. A reversal or tie disagreement on any
clock flags different policy orderings. The additional 5% magnitude
warning is a display aid only. It counts requests where the larger of
two clocks exceeds 1.05 times the smaller. It changes no eligibility,
timing, method choice or quality criterion.

Per-request retained diagnostic payload is derived from the
[Run and log definitions](../sketch_clock/__init__.py). Count NLL,
five Boolean flags, one or two uint64 code arrays and all pass logs.
Each pass has two FP64 matrices, six int32 vectors and four FP64
vectors. Matrix widths are 47 for L, 79 for S, and 79 plus 111 for F
and R. The predicted IDs alias the final log. The report counts each
64-character hex digest separately. Offline dictionary statistics
count each of the 16 input dictionaries once. These figures exclude
container overhead and transient allocations.

## Generated checks

From `experiments/icml2027` run

```bash
nice -n 15 python -BS -m unittest discover -s sketch_timing/tests -v
```

Tests use the public smoke schema and synthetic clock totals. They
check all registered rotations, exact ratios, paired differences, zero ticks,
clock disagreements, memory, invalid records and deterministic
Markdown after a JSON round trip.
