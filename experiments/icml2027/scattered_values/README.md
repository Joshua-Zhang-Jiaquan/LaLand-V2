# Matched changes of value position

This package generates CPU development fixtures and verifies their identities.
It has no fitting, model evaluation or routing policy. Use Python 3.11 from
`experiments/icml2027`.

```bash
python -BS -m unittest discover -s scattered_values/tests
python -BS -c 'from scattered_values import inventory; print(inventory())'
```

The registered SHA-256 is
`0d2b4a1c02cb9b06c2c9483f1e585375c2e129ee30cfbc82e06707219f86579a`.
Call `inventory()` once before a run. It rejects a changed input and returns
the digest only. The commitment includes each quartet in source order with
its permutation and noise, plus view, page and assignment metadata for the
four-record layouts.

* `train(i)` returns an [original Quartet](../equality_probe/design.py)
  for i from 0 through 191. On each of pages 0 and 18, independently draw
  a position from 8 through 15 and swap it with position 15. Keep the same
  two draws across all four assignments, including any coincidence or no-op.
  The seed namespace is `scattered-train-v1/42/{i}`.
* `panel(i, view)` returns four [Question](../equality_probe/binding.py)
  objects for i from 0 through 11. The independent namespace
  `scattered-layout-v1/42/{i}` uses the [five earlier views](../pair_probability/DESIGN.md).
  `VIEWS` contains fresh, common, split, unseen and distractors in order.
  Split assigns slots 8, 10, 12 and 14 without replacement. Unseen changes
  the two value IDs to 82 and 83. Distractors adds both familiar IDs to
  each page at the expense of two fillers.
* Use `q.order` to shuffle each quartet before inference. Restore canonical
  order for scoring. A question's `row_index` maps fixed archive assignments
  to those canonical rows. Neither the expected pages nor assignment metadata
  belongs in the model. The final 32 dummy IDs contain no answer. Use only
  the preceding 640 or 1,280 visible IDs for retrieval.

The audit infers edited positions from changes across rows, reverses the
interventions and verifies archival and query consistency. It checks disjoint
training and development keys, histories and noise and excludes names from
the earlier generated panels. All 1,728 visible histories must match the
[direct lexical reference](../pair_access/lookup.py) in rank order. This
check never changes an example or retries a draw. Independently check the
actual reader's retrieval, shuffled rows and future mutation at inference.
The five views share 12 layouts. Repeated assignments and queries within a
layout provide paired controls and cannot be counted as independent samples.
