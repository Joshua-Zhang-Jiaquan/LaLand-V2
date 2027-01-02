# Repeated words in the bounded and contextual candidate lists

[Analysis plan](DESIGN.md) · [Prior decomposition](../sketch_trial/README.md#where-r-loses-to-contextual-memory) · [Paired contrasts](paired.py) · [Timing scope](../matched_increment/DESIGN.md)

This diagnostic distinguishes two reasons to investigate the 694-hit deficit on repeated words. The correct word may be missing from the explicit candidates, or both readers may list it and assign it different probabilities. The split can set a development priority. It cannot measure the causal effect of making a word available.

The public reducers accept only the fixed dimensions, dtypes and reader keys. A real replay also requires the private source, chronology and forecast receipts. From `experiments/icml2027` run the generated examples and failure checks with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m unittest discover -s repeat_support/tests
```

The paired report uses one family of 40 effects. It includes every target in each denominator and reports accuracy changes in percentage points. The machine-readable paired fractions use units of one.
