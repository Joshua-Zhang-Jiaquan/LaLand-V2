# CPU inference on ordinary text

[Design](DESIGN.md) · [Reproduction](README.md) · [Language comparison](../calibrated_cache/TABLES.md)

One prepared F2 at step 11,778, seed 42. We measured 64 requests from 16 development documents. Each reader accepted 33 supplied tokens, including the first token after a complete 32-slot block. The original native reader and each matching neural prefix agreed exactly on greedy choices and accepted-token losses. The largest calibration error against independent probability products was 1.78e-15 nats.

## Preparation

| Preparation | CPU ms | Wall ms | FP32 source bytes | Added replica bytes |
|---|---:|---:|---:|---:|
| 1 | 1334.12 | 2183.52 | 802,773,132 | 401,567,110 |

Each recorded preparation precedes at least one completed block. Setup, checkpoint I/O and compilation are outside the request clocks. Weight bytes exclude workspaces, transient buffers and index arrays.

## Timed requests

Sixteen familiar development texts, 33 supplied tokens each, one CPU thread. Times are median cumulative milliseconds. Closed includes release. The 33rd token follows the first block commit. Wall time includes contention.

| Clock | Path | Prefill | First | Eight | 32 | 33 | Closed |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU | N4 | 143.981 | 246.724 | 916.255 | 3172.304 | 3273.696 | 3277.298 |
| CPU | N16 | 598.684 | 703.141 | 1354.801 | 3645.775 | 3746.335 | 3750.815 |
| CPU | C4 | 146.817 | 250.312 | 915.492 | 3188.851 | 3288.839 | 3292.531 |
| CPU | C16 | 147.923 | 251.401 | 908.600 | 3198.181 | 3297.725 | 3301.363 |
| WALL | N4 | 145.160 | 250.521 | 916.281 | 3179.322 | 3276.170 | 3279.684 |
| WALL | N16 | 605.544 | 710.815 | 1365.990 | 3652.617 | 3750.735 | 3755.087 |
| WALL | C4 | 146.835 | 250.323 | 915.525 | 3189.077 | 3289.065 | 3292.757 |
| WALL | C16 | 149.347 | 261.838 | 908.771 | 3198.291 | 3297.836 | 3301.474 |

## Paired time ratios

Each entry is the median of within-text ratios. Above one favors the denominator. Wins count strictly faster C16 requests against N16. Both CPU decisions require an unrounded lower limit above one and at least 12 wins. Each uses a two-sided 97.5% interval. Other intervals are descriptive pointwise 95% limits.

| Clock | Cut | N16/C16 | N4/C4 | C4/C16 | N4/C16 | N16/C16 interval | Wins | CPU criterion |
|---|---|---:|---:|---:|---:|---:|---:|---|
| CPU | prefill | 4.0941 | 0.9705 | 1.0000 | 0.9973 | [4.0141, 4.2469] | 16/16 | — |
| CPU | first | 2.8092 | 0.9904 | 1.0103 | 0.9943 | [2.4973, 2.9400] | 16/16 | — |
| CPU | eight | 1.5136 | 0.9982 | 1.0238 | 0.9980 | [1.4430, 1.5558] | 16/16 | met |
| CPU | 32 | 1.1404 | 1.0012 | 0.9950 | 0.9917 | [1.1099, 1.1609] | 16/16 | — |
| CPU | 33 | 1.1360 | 1.0007 | 0.9944 | 0.9900 | [1.1073, 1.1530] | 16/16 | — |
| CPU | closed | 1.1360 | 1.0006 | 0.9944 | 0.9899 | [1.1074, 1.1531] | 16/16 | met |
| WALL | prefill | 4.0944 | 0.9705 | 1.0000 | 0.9903 | [4.0129, 4.2471] | 16/16 | — |
| WALL | first | 2.8085 | 0.9961 | 1.0103 | 0.9943 | [2.5497, 2.9400] | 16/16 | — |
| WALL | eight | 1.5136 | 0.9968 | 1.0162 | 0.9930 | [1.4599, 1.5356] | 16/16 | — |
| WALL | 32 | 1.1459 | 0.9997 | 0.9924 | 0.9881 | [1.1238, 1.1609] | 16/16 | — |
| WALL | 33 | 1.1413 | 0.9999 | 0.9915 | 0.9859 | [1.1206, 1.1531] | 16/16 | — |
| WALL | closed | 1.1412 | 0.9999 | 0.9916 | 0.9859 | [1.1206, 1.1531] | 16/16 | — |

Ten thousand paired bootstrap draws resample four texts per domain. The intervals omit variation across machines and training seeds.

## Serial checks

Mean loss and greedy accuracy over 528 accepted tokens per path are descriptive. The index allocation is per request.

| Path | Index bytes | Nats per token | Greedy hits | Accuracy |
|---|---:|---:|---:|---:|
| N4 | 0 | 3.324807 | 195/528 | 36.93% |
| N16 | 0 | 3.400002 | 190/528 | 35.98% |
| C4 | 65,536 | 3.122970 | 219/528 | 41.48% |
| C16 | 262,144 | 3.090039 | 218/528 | 41.29% |

The small development panel, serial CPU kernels and shared host limit the inference. Timings cover controlled inputs with fixed continuations. Free generation, longer histories and GPU serving remain open.
