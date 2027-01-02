# Where a longer lookup helps

This [one-page summary](overview.svg) and the domain explorer use
six authenticated development aggregates. The comparisons use the
F2 checkpoint at 10B positions and the trained neural pointer.

![Controls, uncertainty and the gap to Qwen](overview.svg)

## Rebuild

Run from the ICML experiment directory with only the standard library.

~~~sh
python -BS -m unittest discover -s calibration_report/tests
python -BS -m calibration_report svg | cmp - calibration_report/overview.svg
python -BS -m calibration_report html > "$OUTPUT.html"
python -BS -m calibration_report csv > "$OUTPUT.csv"
~~~

The standalone HTML contains domain controls, a comparison of context
effects and the common-text language results. The CSV keeps one row per
contrast. The chart and table consume only public aggregate records.
Positive gains favor the calibrated reader unless specified below.
The exported quantities have different denominators and cannot be pooled.

| CSV panel | Input | Definition |
|---|---|---|
| ordinary | [Calibrated F2](../calibrated_cache/TABLES.md) | Control minus calibrated 16K, in nats per target |
| interaction | [Change in effect](../lookup_effect/TABLES.md) | History gain under calibration minus the original history gain |
| rate | [Constant rates](../lookup_effect/TABLES.md) | Fixed-rate minus calibrated loss on intact history |
| packed | [Constructed histories](../archive_calibration/TABLES.md) | Control minus intact calibrated loss |
| tails | [Separate training-source experiment](../distant_opening/TABLES.md) | Control minus the earlier separate distant index |
| shared | [Five readers](../shared_calibration/TABLES.md) | Original minus calibrated bits per target byte |

The [original sparse comparison](../ordinary_backoff/TABLES.md) supplies
the native 16K reference for the domain explorer. Each experiment keeps
its own interval family, including any contrasts omitted from the chart.
The ordinary and packed studies have different populations, sizes and
interval widths. The earlier training-source experiment used a distinct
prediction algorithm. None of the records uses a sealed evaluation split.
