# Paired development summaries

The [registered design](DESIGN.md) specifies the comparisons. This module
reduces complete paired arrays in memory and returns JSON-compatible
aggregates. The caller verifies checkpoint identities, document order and
target alignment before passing scores. It must retain the same order in
every cell. The aggregate output omits token and document records.

```python
from width_trial import histories, offers, render

history_result = histories(paths)
offer_result = offers(views, reference)
markdown = render(history_result, offer_result)
```

## Inputs

Each loss array is a NumPy FP64 matrix with shape `(64, 256)`. Each hit
array is Boolean with that shape. Rows run through English, Chinese,
math and QA in turn, repeated 16 times. Columns are consecutive accepted
targets. Each view includes all 16,384 targets.

* `paths[model][path]` holds losses. Models are `"F1"` and `"F2"`.
  The eight paths are `N4`, `N16`, `R4`, `R16`, `C4_4`, `C4_16`,
  `C16_4` and `C16_16`. Use [cross_history](../offer_trace/README.md)
  to score C4_16, and [evaluate_with_counts](../context_copy/README.md)
  with `history=4096` on the 16K native trace for C16_4.
* `views[model, width]` holds a triple `(loss, hit, counts)` stacked
  from [offer_trace.evaluate](../offer_trace/README.md). Width is
  the integer 4 or 16. Loss and hit each map `original`, `counts`
  and `expected` to stacked arrays. Keep the 64 counts dictionaries
  in row order.
* `reference[model, width]` holds `(loss, hit, counts)` stacked from
  [context_copy.evaluate_with_counts](../context_copy/README.md)
  at each aligned width. Loss and hit are single arrays. Keep its 64
  counts dictionaries in the same order. Any discrepancy in original
  losses, hits, lookup counts or ambiguity counts raises `ValueError`.

## Calculation

Loss rows give the mean across 64 document means and four domain means.
Effect rows use left minus right losses on each paired target, averaged
within each document. Interactions subtract F1's gain from F2's.
Hit changes use expected minus control in percentage points.

Each call restarts NumPy PCG64 at 177313. The sequence of integer draws
has shape `(20000, 4, 16)` in replicate, domain and within-domain order.
A draw j from 0 through 15 selects row `4*j + domain`. Blocks of 200
replicates bound the temporary storage. The 12 history contrasts share
one simultaneous critical value. The eight offer contrasts share their
own. The four interaction rows use pointwise intervals only.

Pointwise bounds are linear percentile limits at 2.5% and 97.5%. Each
joint interval uses the observed mean plus or minus the family critical
value times that contrast's bootstrap sample standard deviation. Fixed
within-domain effects and other zero-variation contrasts have no
standardized statistic. The reducer flags them as descriptive, omits
them from the maximum and disallows them in directional checks. An
entirely fixed family has a null critical value.

Run the generated fixtures from `experiments/icml2027` with

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s width_trial/tests -v
```

The tests independently reconstruct the resamples with document frequency
weights and check both simultaneous families, the interaction intervals,
fixed effects, practical thresholds, original-reader agreement and table
rendering.
