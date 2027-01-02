# Serial CPU cost of the second internal query

[Protocol](DESIGN.md) · [Reproduction](README.md)

Frozen F2 at step 11,778, 16 familiar development documents, 33 supplied IDs each. Untimed controls checked every raw neural emission byte. The two predictive blocks used two projections in q1 and four in q2 per request. Prefill and the clean commit used zero. The maximum decimal calibration error was 1.78e-15 nats.

## Preparation

| Before request group | CPU ms | Wall ms | Source bytes | Added replica bytes |
|---:|---:|---:|---:|---:|
| 1 | 1721.922 | 4709.698 | 802,773,132 | 401,567,110 |
| 11 | 945.667 | 3001.438 | 802,773,132 | 401,567,110 |
| 15 | 1595.900 | 4897.332 | 802,773,132 | 401,567,110 |

## Cumulative time

Median milliseconds including reader entry. Closed includes release. Setup is separate. Wall clocks include machine contention.

| Clock | Path | Prefill | First | Eight | 32 | 33 | Closed |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU | N4q1 | 192.538 | 306.324 | 997.277 | 3338.914 | 3439.700 | 3443.702 |
| CPU | N4q2 | 191.043 | 305.313 | 976.233 | 3331.874 | 3433.607 | 3438.141 |
| CPU | C16q1 | 204.295 | 335.295 | 1020.623 | 3401.916 | 3505.766 | 3510.238 |
| CPU | C16q2 | 196.808 | 308.511 | 987.209 | 3319.341 | 3423.546 | 3427.314 |
| WALL | N4q1 | 691.065 | 1081.452 | 3288.791 | 11144.105 | 11495.678 | 11499.889 |
| WALL | N4q2 | 733.453 | 1103.054 | 3359.615 | 11457.272 | 11841.076 | 11844.535 |
| WALL | C16q1 | 707.132 | 1138.635 | 3605.585 | 12054.248 | 12412.153 | 12448.027 |
| WALL | C16q2 | 615.158 | 996.390 | 3400.490 | 11487.185 | 11832.133 | 11836.040 |

## Paired q2/q1 time ratios

Above one favors q1. Wins are strict within-document q1 wins. C16 CPU eight and closed use 97.5% intervals. Each criterion requires a lower bound above one and at least 12 wins. Other intervals are pointwise 95% descriptions. Opening cuts subtract prefill from first and 32 from 33.

| Clock | Path | Cut | Median | Interval | Wins | CPU criterion |
|---|---|---|---:|---:|---:|---|
| CPU | C16 | prefill | 0.951324 | [0.794803, 1.049419] | 6/16 | — |
| CPU | C16 | first | 0.924326 | [0.867209, 1.014277] | 6/16 | — |
| CPU | C16 | eight | 0.982514 | [0.947234, 1.017267] | 6/16 | unmet |
| CPU | C16 | 32 | 0.985071 | [0.978911, 1.004385] | 6/16 | — |
| CPU | C16 | 33 | 0.985350 | [0.979618, 1.003176] | 6/16 | — |
| CPU | C16 | closed | 0.985400 | [0.977784, 1.004775] | 6/16 | unmet |
| CPU | C16 | open_1 | 1.000191 | [0.783205, 1.046669] | 8/16 | — |
| CPU | C16 | open_33 | 0.998786 | [0.976423, 1.016867] | 7/16 | — |
| CPU | N4 | prefill | 0.969511 | [0.893797, 1.043907] | 6/16 | — |
| CPU | N4 | first | 0.977083 | [0.900442, 1.002129] | 5/16 | — |
| CPU | N4 | eight | 0.986192 | [0.959644, 1.001375] | 6/16 | — |
| CPU | N4 | 32 | 1.000891 | [0.988004, 1.007820] | 9/16 | — |
| CPU | N4 | 33 | 1.000477 | [0.988526, 1.007784] | 9/16 | — |
| CPU | N4 | closed | 1.000496 | [0.988458, 1.007874] | 9/16 | — |
| CPU | N4 | open_1 | 1.021274 | [0.973282, 1.071551] | 9/16 | — |
| CPU | N4 | open_33 | 1.025181 | [0.984483, 1.053267] | 10/16 | — |
| WALL | C16 | prefill | 0.985285 | [0.866122, 1.031621] | 6/16 | — |
| WALL | C16 | first | 0.975952 | [0.831965, 1.036692] | 8/16 | — |
| WALL | C16 | eight | 0.976931 | [0.945741, 1.051286] | 6/16 | — |
| WALL | C16 | 32 | 0.981977 | [0.959348, 1.041339] | 7/16 | — |
| WALL | C16 | 33 | 0.992403 | [0.954917, 1.040009] | 7/16 | — |
| WALL | C16 | closed | 0.989717 | [0.960349, 1.037283] | 7/16 | — |
| WALL | C16 | open_1 | 0.947954 | [0.887475, 1.093893] | 7/16 | — |
| WALL | C16 | open_33 | 0.977659 | [0.832979, 1.137895] | 7/16 | — |
| WALL | N4 | prefill | 1.111815 | [0.807736, 1.199189] | 9/16 | — |
| WALL | N4 | first | 1.009549 | [0.921908, 1.155872] | 10/16 | — |
| WALL | N4 | eight | 0.971915 | [0.910766, 1.054765] | 7/16 | — |
| WALL | N4 | 32 | 0.972160 | [0.948396, 1.007409] | 6/16 | — |
| WALL | N4 | 33 | 0.974437 | [0.955040, 1.008371] | 7/16 | — |
| WALL | N4 | closed | 0.977663 | [0.955100, 1.002556] | 7/16 | — |
| WALL | N4 | open_1 | 1.039095 | [0.957109, 1.205179] | 9/16 | — |
| WALL | N4 | open_33 | 1.023137 | [0.980857, 1.037768] | 10/16 | — |

## Supplied-token predictions

| Path | Index bytes | Nats per token | Hits | Accuracy |
|---|---:|---:|---:|---:|
| N4q1 | 0 | 3.323833 | 196/528 | 37.12% |
| N4q2 | 0 | 3.324807 | 195/528 | 36.93% |
| C16q1 | 262,144 | 3.089390 | 219/528 | 41.48% |
| C16q2 | 262,144 | 3.090039 | 218/528 | 41.29% |

C16 mean q1 minus q2 loss was -0.000648 nats per token with a descriptive 95% interval of [-0.002324, 0.001039].

N4 mean q1 minus q2 loss was -0.000974 nats per token with a descriptive 95% interval of [-0.003141, 0.001218].

Intervals use 10,000 paired resamples stratified by domain on one host. This short CPU panel does not establish equivalence, free generation quality, longer-history behavior or GPU cost.
