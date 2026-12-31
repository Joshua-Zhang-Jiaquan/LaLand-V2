# What is the ordinary-language advantage at the largest shared training cost?

Fixed December 31, 2026 before the end of 131K training. The [ordinary language observations](../wide_language/README.md) through 11,264 and the [65K cost analysis](../cost_language/README.md) are known. This supplements the [registered 131K comparison](../wide_clock/DESIGN.md), which fixes an intermediate two-read checkpoint and varies the one-read comparator. The symmetric comparison here uses only completed stages. No endpoint or estimate changes scheduling or eligibility.

## Fixed comparisons

The primary pair is F2 against F1 at the end of 524K training, step 11,778. The 131K and 262K stages at 11,394 and 11,650 are interim readings. H2 against H1 is a separate secondary comparison. Use the same seed 42 and equal weight on 64 parents from each of English, Chinese, mathematics and QA. Each model scores the same 256 final tokens per parent with 16,384 and 4,096 positions. This measures ordinary language after longer training. Direct evaluation beyond 262K is a separate question.

Use the whole fixed grid of common saved observations. The first checkpoint in each row is the state immediately before the first update at that width.

| Training width | Start | Subsequent saved steps |
|---|---:|---|
| 131,072 | 10,882 | 11,002, 11,008, 11,136, 11,264, 11,392, 11,394 |
| 262,144 | 11,394 | 11,514, 11,520, 11,648, 11,650 |
| 524,288 | 11,650 | 11,770, 11,778 |

Require the complete four-reader aggregates, clocks, receipt chains and original development evidence. Use only the ordinary rows of development reports. Validate matching labels, positions, model identities, cumulative clocks and retained log segments. No earlier stopped attempt contributes discarded updates to either clock.

## Clocks and interpolation

For each pair separately, set the shared budget to the smaller of the two cumulative costs at the stage end. The primary clock counts every synchronized retained optimizer update since initialization, in hours times eight cards. Repeat with cumulative trainer hours including internal overhead. Both exclude earlier discarded work and neither is the campaign invoice or a serving cost.

Use timings alone to choose the enclosing observations on each curve. Keep an exact observation when possible. Otherwise interpolate per-document losses linearly between consecutive grid points. Report an unavailable estimate if the other reader starts above the common budget. Never extrapolate. At least one reader is exactly at the completed stage. Also report both observed brackets against that reader, their endpoints, costs, positions, interpolation weight and the direct comparison at equal positions. Treat a first-interval interpolation or an estimate with disagreeing observed signs as especially uncertain. A longer training interval can have nonlinear learning even when both signs agree.

## Quantities and limits

The primary estimand is one minus the ratio of equal-domain 16K mean NLLs, two-read divided by one-read. Report the 16K gain in nats, 4K gain and 16K minus 4K gain as well. Positive differences favor the two-read method. Use the same paired stratified draws as the ordinary diagnostic, 10,000 draws at seed 42, with 64 resampled parents per domain. Recompute each ratio inside each draw. Compare the point estimate and lower 95% bound separately with zero and the 0.5% target. Require the pointwise band, realized direct comparisons and cost overhead even when the interpolated estimate is unfavorable.

These intervals describe sample uncertainty for one seed. They ignore timing noise, training variability, model selection, interpolation error and dependence across stages. The 524K grid has a particularly large initial gap. The estimates are not matched checkpoints and cannot substitute for direct confirmation, a retrieval advantage or serving efficiency.
