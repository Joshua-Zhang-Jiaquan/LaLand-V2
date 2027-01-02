# Cost of reading the prefix once and accepting eight tokens

[Fixed design](DESIGN.md) · [Reproduction](README.md) · [Timing data](result.json)

The median paired N16/A16 CPU ratio is **1.303×** (95% interval 1.182 to 1.429). The prespecified test supports a CPU saving on these generated requests. The comparison includes the trained pointer, native greedy choice, index construction on adaptive paths and all eight updates.

N4 and N16 run the trained F2 directly on 3,840 and 16,128 prefix IDs. A4 and A16 use the 3,840-ID neural suffix with adaptive lookup over 3,840 and 16,128 IDs respectively. All four sessions receive the same eight accepted IDs. The generated requests cover one full match, one short match and one miss on the initial long lookup.

## Median time per request

Milliseconds. First includes the greedy decision and acceptance after prefill. Later covers the next seven acceptances. Medians are computed separately.

| Clock | Path | Prefill | First | Later | Through first | Through eight |
|---|---|---:|---:|---:|---:|---:|
| CPU | N4 | 156.27 | 323.27 | 2336.60 | 480.20 | 2816.80 |
| CPU | N16 | 653.90 | 432.59 | 2479.46 | 1110.80 | 3566.78 |
| CPU | A4 | 159.68 | 380.83 | 2252.18 | 550.72 | 2801.11 |
| CPU | A16 | 164.99 | 368.24 | 2330.83 | 539.20 | 2885.76 |
| WALL | N4 | 406.82 | 908.18 | 6447.22 | 1325.01 | 7705.05 |
| WALL | N16 | 1837.79 | 1309.32 | 7245.48 | 3329.76 | 10798.14 |
| WALL | A4 | 404.16 | 1061.07 | 5901.66 | 1575.76 | 7493.34 |
| WALL | A16 | 540.63 | 1114.69 | 7083.10 | 1709.80 | 8995.33 |

## Paired time ratios

The denominator is faster above one. Each cell gives the median and range over 12 matched blocks. Counts give faster total times for the denominator.

| Clock | Ratio | Prefill | Through first | Through eight | Faster |
|---|---|---:|---:|---:|---:|
| CPU | N16/A16 | 3.852 [2.714, 5.390] | 1.966 [1.575, 4.870] | 1.303 [1.098, 1.974] | 12/12 |
| CPU | N4/A4 | 0.976 [0.614, 1.439] | 0.970 [0.709, 1.676] | 1.032 [0.761, 1.215] | 7/12 |
| CPU | A4/A16 | 0.970 [0.660, 1.375] | 0.934 [0.678, 1.310] | 1.012 [0.834, 1.398] | 7/12 |
| CPU | N4/A16 | 0.878 [0.673, 1.097] | 0.925 [0.597, 1.456] | 1.039 [0.819, 1.207] | 9/12 |
| WALL | N16/A16 | 3.688 [1.950, 7.818] | 2.026 [1.459, 4.787] | 1.331 [0.972, 1.926] | 11/12 |
| WALL | N4/A4 | 1.018 [0.500, 1.558] | 0.894 [0.700, 1.714] | 1.005 [0.786, 1.451] | 7/12 |
| WALL | A4/A16 | 0.753 [0.557, 1.485] | 0.878 [0.591, 1.432] | 0.967 [0.639, 1.296] | 6/12 |
| WALL | N4/A16 | 0.735 [0.508, 1.618] | 0.790 [0.483, 1.396] | 1.081 [0.720, 1.294] | 7/12 |

Both packed implementations agreed with the reference on every decision and accepted-token loss. Adaptive paths also reproduced N4 native outputs. All 48 measured requests reproduced their controls.

The estimate resamples four matched repetitions within each of three generated conditions. It addresses timing variation on this CPU workload. Conditions share a suffix. Wall time includes contention. Neither longer generations nor batched H100 inference were measured here. Accuracy on actual text is evaluated [separately](../ordinary_backoff/TABLES.md).
