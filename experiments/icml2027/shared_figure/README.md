# Loss on 16 shared 4K development texts

[Vector figure](shared-9728.svg) · [Full precision CSV](shared-9728.csv)

![Scores at steps 8,834 and 9,728, remaining gaps to Qwen3.5-4B and paired changes](shared-9728.svg)

**Figure.** Each reader improved on average between steps 8,834 and 9,728.
Qwen3.5-4B still had lower loss on every text at both checkpoints. At step
9,728 the remaining gaps ranged from 0.7886 to 0.8750 bits per byte.
The four readers improved on 12 or 13 of the 16 individual texts.

- **A** shows reader scores at both checkpoints. Within each domain the
  score divides total bits by total target bytes. English, Chinese, math and
  QA receive equal weight. The panel contains 15,312 target bytes.
- **B** subtracts the fixed Qwen3.5-4B score of 0.5645 from each score at
  step 9,728. A positive gap favors Qwen. Its reference interval appears
  separately in the header.
- **C** subtracts the earlier gap from the later gap. A negative change
  means the gap narrowed. The reference is fixed, so this equals the
  change in the reader's own score. The two plots use different scales.

The whiskers use each reported paired 95% interval from 10,000 draws.
Intervals describe this small development panel. The comparison leaves
training budgets uncontrolled and cannot establish a benefit from longer
context. The reference and panel identifiers are the same across reports.
The aggregates omit individual text lengths and training costs.

## Reproduction

[The reader](records.py) pins the public reports for [step 8,834](../shared_text/paired-8834.json)
and [step 9,728](../shared_interruption/paired-9728.json) by SHA-256. It checks the
parent digest, panel, reference, counts, score arithmetic and domain changes.
The CSV preserves reported model intervals, reader gaps, changes and document
counts. Qwen's score repeats in the two step columns as a fixed reference.
Its contrast fields are empty. The reported paired bounds come directly
from `differences` and `paired_change`.

From `experiments/icml2027`, use the Python standard library. The first command
checks both files byte for byte. Only the last command writes them.

```sh
python -BS -m shared_figure
python -BS -m unittest discover -s shared_figure/tests
python -BS -m shared_figure --render
```
