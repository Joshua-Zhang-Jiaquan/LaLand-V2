# P2 edit signal replay

[Results](TABLES.md) · [Aggregate](result.json) · [Loss comparison](../edit_contrast/TABLES.md)

All three fitted readers failed the four-sign test on every background.
The trained Product reader's median signed interaction was about 1.2 × 10⁻⁷.
The scaled variant had a median of zero. The experiment cannot distinguish
a signal of that size from FP32 rounding.

This descriptive follow-up compares changes at the [registered observation
points](DESIGN.md). It uses the historical P2 fits under vocabulary cross
entropy, with and without the Product comparison, and the Product fit with
the [scaled auxiliary loss](../edit_contrast/DESIGN.md). No fit is selected.

From `experiments/icml2027` use Python 3.11 and three privately retained
canonical stdout files from [the original CPU capture](run.py). Supply
`PLAIN`, `PRODUCT` and `SCALED` in that order, with their independently
witnessed SHA-256 digests. Set `OUT` to the destination of the public
aggregate. Only the original capture requires the model environment.

```bash
python -BS -m unittest discover -s edit_signal/tests -p test_summary.py
python -BS -m edit_signal.summary \
  --inputs "$PLAIN" "$PRODUCT" "$SCALED" \
  --sha256 "$PLAIN_PIN" "$PRODUCT_PIN" "$SCALED_PIN" > "$OUT"
python -BS -m edit_signal.table "$OUT" --sha256 "$AGGREGATE_PIN"
```

For each original capture, `python -B -m edit_signal.run --fit NAME --source
FIT --sha256 FIT_PIN` takes the private source fit and its digest. The source
fit pin differs from the capture pin. The [plain](../equality_probe/result.json)
and [Product](../page_comparison/result.json) source identities and final
weight digests come from the pinned public releases. The scaled run's
independent source and state digests are fixed in [summary.py](summary.py).
The reducer verifies common initialization, identical initial Product
observations, the fitted strict counts and the local writer's dilution
factor. The report can reconstruct each anonymous capture digest. Neither
command reads individual predictions or reruns a fit.

A reported ratio is the median of per-background ratios. If any denominator
is zero, the capture returns a missing ratio for that observation. The
capture checks energy conservation on each quartet. That identity need
not hold after taking separate medians. All fits share one training seed
and the same generated evaluation cases.
