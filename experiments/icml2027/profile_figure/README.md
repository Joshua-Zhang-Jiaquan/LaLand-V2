# Early 65K profile in cycle four

[Vector figure](profile-8954.svg) · [Full precision CSV](profile-8954.csv)

![Paired loss by context window and GPU activity by sampling time at step 8,954](profile-8954.svg)

**Figure.** Exploratory development results at step 8,954 with one training seed (42).
Panel A compares 4,096 and 65,536 positions for the same 256 scored tokens per row.
It shows mean negative log likelihood (NLL) in nats per target and paired 95% intervals
for 4K loss minus 65K loss. F2 had the lowest 65K loss (4.9393). Its own 4K loss was
lower still (4.9094). All four intervals favor 4K. Panel B shows a separate training
measurement. On the same 99 updates per reader, GPU activity sampled at update end
exceeded the equal-weight periodic estimate by 38.6 to 45.6 percentage points.

## Scope and provenance

- The [window report](../window_gain/evidence/windows-8954.json) supplies the
  constructed development NLLs and paired intervals from 10,000 draws. The bars use
  the reported paired differences. These intervals omit variation across training
  seeds. The figure excludes ordinary 16K and injected retrieval results.
- The [coverage audit](../donor_65/coverage.json) counts 20 English and 20 Chinese
  rows. Only **2 of 40 ending source members** extend across the 4K boundary,
  both Chinese. This uses the `extends` field. The separate `crossing` category
  counts one English row. This construction offers little evidence about
  continuous 65K documents.
- The [training metadata](../continuity/exposure.json) covers steps 8,835–8,954.
  At the 4,096 prior-token threshold, 461 of 1,440 plain rows per reader are
  marked `rows_ending_with_continuation`. These are metadata counts based on a
  supplied step range. The CSV repeats them and the common development coverage
  on each reader row. Keep each denominator separate.
- The [activity audit](../activity_phase/summary.json) links the full 100-update
  endpoint means to the profile. Removing one evaluation update leaves 99 updates
  with both activity estimates. The CSV also preserves the reported activity
  difference intervals in percentage points. Activity depends on sampling time
  and cannot establish model quality or compute efficiency.

## Reproduction

Run from `experiments/icml2027` with the Python standard library. The first
command verifies both files byte for byte. Only the last command writes them.

```sh
python -BS -m profile_figure
python -BS -m unittest discover -s profile_figure/tests
python -BS -m profile_figure --render
```

[The reader](records.py) pins all four aggregate files by SHA-256 and checks
the step, training cursor, reader identities, denominators, domain means, gain
signs and activity arithmetic. It relies on the published aggregates for row
matching, individual measurements and interval calculation.
