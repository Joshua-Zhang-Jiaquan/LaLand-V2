# How much weight should old writes keep?

**The combined criterion failed.** At step 11,394 with copying enabled, 1 of five lower bounds exceeded zero. Halving the earlier linear state gave 3.518306 nats per target. The [design](DESIGN.md) fixes recent exact pages and adjusts the effective background count.

A positive contrast favors the half-weight reader. The state and count comparisons add to the full-weight contrast. The last column counts positive, negative and tied reciprocal pairs.

| Alternative or component | Difference [95% CI] | English | Math | Block start | Later | + / − / tied |
|---|---:|---:|---:|---:|---:|---:|
| Full weight on old writes | +0.000392 [-0.000066, +0.000869] | +0.000137 | +0.000415 | -0.000298 | +0.000415 | 23 / 13 / 0 |
| Erase old writes | -0.000583 [-0.001224, +0.000054] | +0.000311 | -0.000665 | -0.001921 | -0.000540 | 16 / 20 / 0 |
| Exchange distant text | +0.001623 [+0.000302, +0.002877] | +0.004125 | +0.001396 | +0.001878 | +0.001615 | 26 / 10 / 0 |
| Crop to 65K | -0.000201 [-0.001362, +0.000998] | +0.001150 | -0.000324 | -0.000982 | -0.000176 | 19 / 17 / 0 |
| Global 131K reader | +0.001463 [-0.004271, +0.006602] | -0.015189 | +0.002977 | -0.000089 | +0.001513 | 25 / 11 / 0 |
| State at fixed count | -0.006182 [-0.008167, -0.004245] | -0.009935 | -0.005840 | -0.010026 | -0.006058 | 5 / 31 / 0 |
| Count at fixed state | +0.006574 [+0.004660, +0.008541] | +0.010072 | +0.006256 | +0.009728 | +0.006472 | 31 / 5 / 0 |

## With copying

| Alternative or component | Step 10,882 | Step 11,394 | Paired change |
|---|---:|---:|---:|
| Full weight on old writes | +0.000981 [+0.000567, +0.001406] | +0.000392 [-0.000066, +0.000869] | -0.000588 [-0.001153, +0.000023] |
| Erase old writes | -0.000240 [-0.000766, +0.000305] | -0.000583 [-0.001224, +0.000054] | -0.000344 [-0.000834, +0.000179] |
| Exchange distant text | +0.001630 [+0.000585, +0.002659] | +0.001623 [+0.000302, +0.002877] | -0.000006 [-0.001006, +0.001007] |
| Crop to 65K | -0.000036 [-0.001316, +0.001237] | -0.000201 [-0.001362, +0.000998] | -0.000165 [-0.000995, +0.000666] |
| Global 131K reader | +0.002312 [-0.003208, +0.007341] | +0.001463 [-0.004271, +0.006602] | -0.000849 [-0.001611, -0.000053] |
| State at fixed count | -0.003179 [-0.004909, -0.001545] | -0.006182 [-0.008167, -0.004245] | -0.003002 [-0.004150, -0.001826] |
| Count at fixed state | +0.004160 [+0.002448, +0.005939] | +0.006574 [+0.004660, +0.008541] | +0.002414 [+0.001401, +0.003410] |

## Without copying

| Alternative or component | Step 10,882 | Step 11,394 | Paired change |
|---|---:|---:|---:|
| Full weight on old writes | +0.000999 [+0.000561, +0.001453] | +0.000442 [-0.000015, +0.000910] | -0.000557 [-0.001150, +0.000071] |
| Erase old writes | -0.000290 [-0.000823, +0.000271] | -0.000753 [-0.001468, -0.000031] | -0.000463 [-0.001040, +0.000134] |
| Exchange distant text | +0.001805 [+0.000744, +0.002902] | +0.001703 [+0.000045, +0.003367] | -0.000102 [-0.001422, +0.001344] |
| Crop to 65K | -0.000721 [-0.002104, +0.000663] | -0.000884 [-0.002274, +0.000464] | -0.000163 [-0.001045, +0.000708] |
| Global 131K reader | +0.002583 [+0.001279, +0.004077] | +0.002123 [+0.000744, +0.003747] | -0.000460 [-0.001178, +0.000295] |
| State at fixed count | -0.003142 [-0.005217, -0.001138] | -0.006605 [-0.008966, -0.004274] | -0.003463 [-0.004753, -0.002123] |
| Count at fixed state | +0.004142 [+0.002126, +0.006220] | +0.007048 [+0.004769, +0.009400] | +0.002906 [+0.001714, +0.004042] |

Each F2 snapshot predates these scheduled training examples. The same 72 histories have 18,432 scored targets. Percentile intervals use 10,000 draws within three English and 33 math pairs with equal weight per pair. Math dominates the result. Intervals omit multiplicity and training-seed variation. This one boundary rescaling provides no direct timing, model selection or held-out evidence. The [aggregate](comparison.json) includes all domain and position splits.

Aggregate SHA-256 `7d87596fca899d42940e86d2de31e6e2b85cb8709198b83c17078a9927a2b55f`.
