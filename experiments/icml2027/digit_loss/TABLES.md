# First error in a three-digit answer

[Design](DESIGN.md) · [Matched arithmetic task](../sums_262/TABLES.md) · [Aggregate replay](errors.json)

Each row covers the same 160 prompts in 40 families. Entries D1 to D3 count the first wrong digit by position. The number in parentheses counts first errors outside the digit alphabet, included in the preceding count. Exact requires all three tokens.

| Reader | Mode | D1 | D2 | D3 | Exact | Ten-way | Four-way |
|---|---|---:|---:|---:|---:|---:|---:|
| F1 | Intact | 46 (0) | 81 (0) | 25 (0) | 8 | 115.00 | 139.50 |
| F1 | No pointer | 46 (0) | 106 (0) | 8 (0) | 0 | 115.00 | 139.50 |
| F1 | No feedback | 46 (0) | 81 (0) | 25 (0) | 8 | 115.00 | 139.50 |
| F1 | No linear | 71 (0) | 57 (0) | 25 (0) | 7 | 90.50 | 127.50 |
| F1 | No sparse or pointer | 160 (160) | 0 (0) | 0 (0) | 0 | 8.50 | 40.00 |
| F1 | No memory | 160 (160) | 0 (0) | 0 (0) | 0 | 2.00 | 40.00 |
| F2 | Intact | 79 (0) | 77 (0) | 4 (0) | 0 | 81.00 | 118.00 |
| F2 | No pointer | 79 (0) | 77 (0) | 4 (0) | 0 | 82.50 | 118.00 |
| F2 | No feedback | 78 (0) | 78 (0) | 4 (0) | 0 | 82.00 | 118.00 |
| F2 | No linear | 101 (0) | 55 (0) | 4 (0) | 0 | 59.00 | 105.00 |
| F2 | No sparse or pointer | 160 (118) | 0 (0) | 0 (0) | 0 | 0.00 | 39.83 |
| F2 | No memory | 160 (160) | 0 (0) | 0 (0) | 0 | 0.00 | 40.00 |

Ten-way and four-way credit restrict only the leading digit after generation and divide ties. The four-way set uses the family answers.

## Leading digit loss in nats

The digit, set and answer columns sum to the total before rounding. They measure loss for selecting a digit, then a member of the family set conditional on a digit, then the correct answer within that set.

| Reader | Mode | Digit | Set | Answer | Total |
|---|---|---:|---:|---:|---:|
| F1 | Intact | 0.00068 | 0.31587 | 0.29279 | 0.60934 |
| F1 | No pointer | 0.00069 | 0.31413 | 0.29279 | 0.60760 |
| F1 | No feedback | 0.00068 | 0.31587 | 0.29279 | 0.60934 |
| F1 | No linear | 0.00155 | 0.41881 | 0.43431 | 0.85467 |
| F1 | No sparse or pointer | 8.31510 | 1.59799 | 1.57764 | 11.49073 |
| F1 | No memory | 5.71428 | 3.04285 | 1.76022 | 10.51735 |
| F2 | Intact | 0.00057 | 0.47081 | 0.51099 | 0.98238 |
| F2 | No pointer | 0.00055 | 0.47066 | 0.51099 | 0.98221 |
| F2 | No feedback | 0.00057 | 0.46990 | 0.51241 | 0.98288 |
| F2 | No linear | 0.00054 | 0.77440 | 0.68152 | 1.45646 |
| F2 | No sparse or pointer | 3.15029 | 2.15599 | 1.58412 | 6.89040 |
| F2 | No memory | 4.63170 | 2.90645 | 1.72814 | 9.26630 |

## Paired effects

Positive values favor the first model or the intact reader. Accuracy differences are in percentage points. Loss reductions are in nats. The 95% intervals condition on this reused panel, with 10,000 resamples of whole families within language. This follow-up uses seed 42 for the draws. The original arithmetic table uses 2027. Intervals are pointwise and exploratory.

| Comparison | First correct | All correct | First-digit NLL saved |
|---|---:|---:|---:|
| F2 vs F1 | -20.6250 [-30.6250, -10.0000] | -5.0000 [-12.5000, +0.0000] | -0.3730 [-0.5613, -0.1966] |
| F1 vs no pointer | +0.0000 [+0.0000, +0.0000] | +5.0000 [+0.0000, +12.5000] | -0.0017 [-0.0025, -0.0011] |
| F1 vs no feedback | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| F1 vs no linear | +15.6250 [+7.5000, +23.7500] | +0.6250 [-1.8750, +3.7500] | +0.2453 [+0.1564, +0.3321] |
| F1 vs no sparse or pointer | +71.2500 [+61.8750, +80.0000] | +5.0000 [+0.0000, +12.5000] | +10.8814 [+10.3474, +11.4011] |
| F1 vs no memory | +71.2500 [+61.8750, +80.0000] | +5.0000 [+0.0000, +12.5000] | +9.9080 [+9.6752, +10.1311] |
| F2 vs no pointer | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0002 [-0.0002, -0.0001] |
| F2 vs no feedback | -0.6250 [-1.8750, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0005 [-0.0035, +0.0043] |
| F2 vs no linear | +13.7500 [+5.6250, +22.5000] | +0.0000 [+0.0000, +0.0000] | +0.4741 [+0.3494, +0.6089] |
| F2 vs no sparse or pointer | +50.6250 [+39.3750, +61.8750] | +0.0000 [+0.0000, +0.0000] | +5.9080 [+5.5973, +6.2068] |
| F2 vs no memory | +50.6250 [+39.3750, +61.8750] | +0.0000 [+0.0000, +0.0000] | +8.2839 [+8.0740, +8.4779] |
