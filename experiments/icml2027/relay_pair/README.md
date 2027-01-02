# Relay9 paired comparisons with frozen references

[Protocol](DESIGN.md) · [Endpoint at 25,344](step-25344/README.md) · [Step 2,048](step-2048/README.md) · [Contributions by history](../history_strata/README.md)

```python
from relay_pair import summarize, render

summary = summarize(step, panels, references)
markdown = render(summary)
```

Use one common checkpoint per call. The early checkpoint is step
2,048 and the endpoint is step 25,344. An intermediate multiple of
256 is labeled as a fallback. The caller identifies the checkpoint,
verifies the reader versions and aligns the same 256 targets in every
document before aggregation.

## Inputs

All arrays are finite NumPy FP64 matrices. Rows rotate through English,
Chinese, math and QA 16 times.

* `panels` contains `plain`, `confidence`, `follow` and `credit`.
  Each value is the single-step (64, 8) matrix from the
  [matched screen](../matched_screen/README.md). The reducer validates
  all eight columns and uses zero-based columns 2 and 7 for the final
  loss and top-one accuracy.
* `references` contains `contextual`, `context_alternative` and
  `calibrated`. Each (64, 2) matrix contains the mean negative log
  likelihood in nats per target and the top-one hit fraction.

Losses must be nonnegative. Probabilities and fractions lie in [0, 1].
Candidate availability and hit fractions are multiples of 1/256.

## Comparisons

The 12 pairs follow the arm order above and the reference order within
each arm. Loss reduction is reference minus trained. Accuracy change
is trained minus reference in percentage points. Positive means favor
the trained arm. Signs count documents with a strictly positive, exactly
zero or strictly negative difference before display rounding.

The [width reducer](../width_trial/README.md) replays the same 20,000
paired resamples for both metrics using NumPy PCG64 seed 177313. Each
draw samples 16 whole documents with replacement per domain. Pointwise
limits use linear 2.5 and 97.5 percentiles. Each metric at each step
has a separate 12-pair simultaneous family. Its critical value is the
95th percentile of the largest absolute centered bootstrap effect
divided by its own bootstrap sample standard deviation. Fixed effects
are descriptive and excluded from that maximum.

The JSON-compatible summary contains only reader levels, aggregate
paired statistics and method metadata. Hit totals cannot identify
token-level corrections, regressions or ties. These estimates do not
adjust for repeated checkpoint selection, compare serving costs or
establish generalization to new data.

## Generated checks

From `experiments/icml2027` with the sibling `width_trial` package, run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s relay_pair/tests -v
```

Generated fixtures check all pairs against independent resampling
frequencies, both interval families, domain signs, malformed inputs,
checkpoint roles, fixed contrasts and Markdown round trips.
