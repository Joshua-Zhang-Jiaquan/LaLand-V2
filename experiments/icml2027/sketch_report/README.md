# Bounded search report

This module reduces the [registered development comparison](../sketch_trial/DESIGN.md)
to aggregate statistics and Markdown. The caller verifies checkpoint,
split, row and target identities before calling it. No fitting, model
loading or trace access occurs here.

```python
from sketch_report import summarize, render

summary = summarize(loss, hit, flags)
markdown = render(summary)
```

## Inputs

Each matrix has shape `(64, 256)`. Each row is one document and each
column is one accepted target. Rows rotate through English, Chinese,
math and QA 16 times. Keep the same order for every input.

* `loss` and `hit` are mappings with keys `native`, `calibrated`,
  `contextual`, `L`, `S`, `F` and `R`. Supply finite nonnegative
  NumPy FP64 losses in nats and Boolean top-one hit matrices.
* `flags` has keys `L`, `S`, `F` and `R`. Each maps `repeated`,
  `reserved` and `offered` to Boolean matrices. Repeated and reserved
  flags must agree across arms. A reserved target cannot be offered.
  The leading native candidates can include words unseen in the prefix.

## Results

`summary["effects"]` follows the seven registered contrasts in order.
Each entry gives left minus right loss. All targets contribute equally,
including targets outside the listed support. Average within each
document before taking the paired means and intervals. The
[width study](../width_trial/DESIGN.md) supplies the common bootstrap
implementation. It uses 20,000 paired draws from NumPy PCG64 seed
177313 and resamples 16 whole documents within each domain. All
contrasts share every draw.

Pointwise limits use linear 2.5 and 97.5 percentiles. The simultaneous
half-width is each contrast's bootstrap sample standard deviation times
the 95th percentile of the largest absolute centered, standardized
contrast in each draw. Fixed contrasts remain descriptive and cannot
pass directional checks.

`summary["checks"]` applies these tests using unrounded means and
simultaneous limits.

| Key | Loss contrast | Required result |
|---|---|---|
| feedback | F − R | Mean at least 0.002 and lower limit above zero |
| calibrated | calibrated − R | Mean at least 0.01 and lower limit above zero |
| retention | R − contextual | Upper limit below 0.05 |

`summary["readers"]` reports losses, hit counts and rates, wins and
regressions relative to native, and accuracy changes in percentage
points. Each entry includes four domain summaries. `summary["diagnostics"]`
reports the same descriptive metrics on repeated, reserved and
unsupported targets for each bounded arm. Unsupported is the complement
of offered and includes reserved targets. Subsets can overlap. Empty
subsets have zero counts and null means and rates.

No token-level or document-level records are returned. The output
describes one development panel and cannot establish serving cost or
generalization to longer contexts.

## Generated checks

From `experiments/icml2027` with the sibling `width_trial` available, run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s sketch_report/tests -v
```

The tests independently reconstruct document frequencies for all
bootstrap draws and verify the seven contrasts, three decisions,
empty and overlapping subsets, input checks and report round trips.
