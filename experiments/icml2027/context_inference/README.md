# Contextual reader on paired documents

Use `summarize(loss, hit, archive=archive_bytes)` for the fixed primary
comparison in [the study design](../context_trial/DESIGN.md). Supply
the original aggregate file as bytes to check its SHA-256 and every
reported field of the six archived comparisons. A caller that has
verified the archive separately can instead supply a parsed mapping.
The optional `verify_archive(summary, archive)` performs the same checks
after aggregation. A bare `summarize(loss, hit)` returns estimates without
certifying reproduction. Withhold the extension until the archive passes.

Each input maps the eight names in `READERS` to an array of shape
`(64, 256)`. Losses are FP64 nats with the original transfer tolerance
of −0.00001 for numerical noise. Hits are Boolean. Rows cycle through
English, Chinese, math and QA sixteen times. Before calling this reducer,
verify the checkpoint, source and target identities, row order and
alignment of all predictions. The reducer sees only losses and hits.
Keep those arrays private.

## Statistics

The document is the paired unit. Positive differences favor the
contextual reader. The archive and extension use identical draws.
The number of controls changes the Holm adjustment.

- `comparison` gives control loss minus contextual loss.
- `accuracy_differences` gives contextual accuracy minus control
  accuracy in fractions, matching the earlier archive.
  `accuracy_points` expresses the means, intervals and domain effects
  in percentage points. Both use the same fractional-scale inference.
- `change` gives each reader's correct count, the number of additional
  answers the contextual reader got right and the number it lost.
  `domain_changes` gives those totals by domain. Each contrast's
  `domains` array contains its four domain means in row-cycle order.
- `reproduction` repeats the original six-control primary analysis.
  It omits secondary readers. The top-level results use seven controls
  including calibrated copy. Only aggregate values leave the reducer.

A win exceeds `1e-10` in the favorable direction. A loss is below
`-1e-10`. Smaller differences count as ties for document counts.
All differences still enter the sign test. A two-sided test counts
absolute signed sums at least as large as the absolute observed sum
minus `1e-12`. The p-value is (extreme draws + 1) / 100,001.

NumPy's default generator uses seed 624179 for 100,000 draws of 64
independent signs via int8 binary choices in batches of 500.
Seed 177313 supplies 20,000 paired bootstrap draws with replacement.
Within each domain in order, each draw samples 16 of its 16 documents
before totaling all domains. Percentiles use linear interpolation at
2.5% and 97.5%. These are pointwise intervals. Adjustment applies
separately to the loss and accuracy p-values in each family.
A loss contrast passes only at a mean gain of at least 0.01 nats, a
strictly positive lower limit and adjusted p below 0.05.

From the experiment directory run the synthetic checks with

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s context_inference/tests -v
```
