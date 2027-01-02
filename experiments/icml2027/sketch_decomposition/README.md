# Which part of the bounded reader changes loss?

This reducer separates changes to the second external address from changes to the fitted coefficients. A second set of comparisons restricts external lookup to the final 4K of a 16K history. The neural states and fitted heads remain fixed for each width comparison. All results describe a paired development panel.

## Interface

Use Python with NumPy and `experiments/icml2027` on the module search path.

```python
from sketch_decomposition import render, summarize

summary = summarize(loss, hit, masks)
markdown = render(summary)
```

Each mapping value is a complete NumPy array of shape `(64, 256)`. Rows cycle through English, Chinese, math and QA. Columns represent aligned predictions. The caller must verify trace identity, history alignment, causality, head provenance and the placebo construction before reduction. The reducer reads no files.

- `loss` contains finite nonnegative FP64 NLLs in nats. `hit` contains Boolean top-one correctness. Both have exactly the keys `L S FF FR RF RR PF PR L4 S4 F4 R4`. For two-letter readers the first letter selects the second address and the last selects the coefficients. F uses the original query, R the revised query and P the matched rotated-flip placebo. L and S are the lexical and single semantic controls. The suffix 4 selects the cropped external index and the corresponding reader's own 16K head.
- `masks` has exactly seven Boolean fields. `early` means the target appeared only before the crop. `recent` covers any crop-prefix appearance. `unseen` covers neither. They must partition all targets. `changed` marks differences in any of the four actual 12-bit second-query keys. `postings` indicates differences in second postings and implies `changed`. The target membership masks `found_f` and `found_r` include native top candidates.
- At each coefficient setting F, R and P must agree exactly on loss and correctness outside `changed`. F and R must also agree outside `postings`, including on target membership.

## Effects and checks

Each effect first averages 256 aligned differences in each document. All 13 columns share [the width trial bootstrap](../width_trial/DESIGN.md) with 20,000 whole-document draws, stratified by domain, PCG64 seed 177313. Summary entries in `effects` carry a one-based number, contrast, pooled and domain means, bootstrap SD, pointwise percentile interval, simultaneous standardized interval and a descriptive flag. Both intervals are 95%. No within-domain variation makes a contrast descriptive only.

| Numbers | Loss contrasts in order |
|---|---|
| 1–4 | FF−RF, FR−RR, PF−RF, PR−RR |
| 5–6 | FF−FR, RF−RR |
| 7–10 | L4−L, S4−S, F4−FF, R4−RR |
| 11 | (R4−RR)−(F4−FF) |
| 12–13 | Effects 10 and 11 with every non-early target replaced by zero before averaging |

`checks.address` requires strictly positive simultaneous lower bounds for effects 1–4. `checks.distant_lookup` requires the same for 10 and 12. Descriptive contrasts cannot satisfy a check. The Shapley address term averages effects 1 and 2. The coefficient term averages effects 5 and 6. Their sum must equal FF−RR for every document within floating-point tolerance. The split is descriptive.

`readers`, `coverage`, `shapley` and `diagnostics` include overall and domain aggregates. Each diagnostic compares reader against control, giving control minus reader loss within a subset, both hit counts and rates, accuracy change in percentage points, newly correct targets and newly incorrect targets. F-only and R-only targets are listed by just one of those readers. Empty subsets have zero counts and null rates and means. Conditional gains use the selected count, while effects 12 and 13 retain the full panel denominator.

Neither a successful check nor a favorable split establishes neural use of distant evidence, generalization or inference cost. No individual scores or document summaries are returned.

## Generated checks

From `experiments/icml2027` run

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -B -m unittest discover -s sketch_decomposition/tests -v
```

The tests reconstruct the bootstrap with document count matrices, check the address and lookup decisions, and exercise one-ULP score mismatches, membership mismatches, empty subsets, fixed effects and report stability after JSON serialization.
