# Relay9 paired development screen

Use this aggregate reducer for four arms assessed on the same 64
documents. It reports the latest shared step and exports all checkpoint
means separately. This is an exploratory analysis. Repeated assessments,
selection feedback and shared training conditions limit what it can
establish about a method.

```python
from matched_screen import summarize, render, trajectory_csv

summary = summarize(panels)
markdown = render(summary)
csv_text = trajectory_csv(panels)
```

## Admitted inputs

The caller verifies checkpoint identity, alignment, and the origin of
the inputs. Pass `panels[arm][step]` for every arm in `plain`,
`confidence`, `follow`, `credit`. All must have the same integer steps
0, 16, 64, 256, 512 and every subsequent multiple of 256 through the
frozen cut, which may range from 256 through 38,400. Both functions
that consume inputs reject gaps and unmatched tails.

Each value is a finite NumPy FP64 matrix of shape `(64, 8)`. A row
contains means over the same 256 targets. Rows rotate through English,
Chinese, math and QA, in that order, 16 times. Column order is fixed.

| Column | Field | Unit |
|---|---|---|
| 0 | native | Native NLL, nats per target |
| 1 | initial | NLL after one external read |
| 2 | final | NLL after two external reads |
| 3 | assigned | Mean assigned probability mass |
| 4 | available | Candidate availability fraction |
| 5 | native_top | Native top-one accuracy fraction |
| 6 | initial_top | Top-one accuracy after one read |
| 7 | final_top | Top-one accuracy after two reads |

The last four columns must be multiples of 1/256. All probability and
fraction columns must lie in [0, 1].

## Outputs and signs

The JSON-compatible summary gives pooled arm means with pointwise
intervals, domain means, 12 within-arm comparisons and all six pairs
of final readers. It contains only aggregates. The Markdown renderer
shows every arm, domain, comparison and zero-inclusion flag. Each CSV
row contains one checkpoint and arm, all eight means overall and by
domain, and the three within-arm changes for loss and accuracy.
CSV fraction fields remain on the unit scale.

* Initial to final and native to final use earlier minus final loss
  and final minus earlier accuracy in percentage points.
* Native drift is current minus step zero for both metrics.
  A positive loss drift is worse.
* Pairs follow the listed arm order. Loss is left minus right.
  Accuracy is right minus left in percentage points.

## Paired intervals

The [width reducer](../width_trial/README.md) supplies the paired
bootstrap. Use 20,000 draws of 16 whole documents with replacement per
domain, NumPy PCG64 seed 177313. Reuse the same indices across all arms
and metrics. A document contributes equally to the pooled means.
Domain-specific pointwise intervals use the same draws within each
domain and appear in the summary for each paired comparison.

Pointwise limits are the 2.5 and 97.5 percentiles with linear quantiles.
Four families have separate simultaneous 95% bands. The 12 within-arm
effects share a family for loss and another for accuracy. The six
between-arm effects likewise share two families. Each band uses the 95th
percentile of the largest absolute centered and standardized bootstrap
effect in its family. Use each effect's bootstrap sample standard
deviation for scaling. Fixed effects are marked descriptive and excluded
from that maximum. A family with no variable effects has a null critical
value. Inclusion of zero refers to unrounded limits.

The bands describe this development sample at a single checkpoint.
They do not cover repeated looks over training, method selection,
independent seeds or new evaluation populations.

## Generated checks

From `experiments/icml2027` with the sibling `width_trial` package
available, run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s matched_screen/tests -v
```

The tests reconstruct the paired resamples with independent frequency
weights, check all four families and domain intervals, and cover constant
contrasts, malformed inputs, checkpoint selection, aggregate rendering
and the complete 612-row CSV schedule.
