# Per-device activity and gaps between updates

[Interpretation](README.md) · [Aggregate](result.json)

January 2, 2027 UTC. Each job has eight H100s. Busy and occupied are the lowest individual GPU means, computed separately. Allocated and reserved are mean GiB reported by rank zero. Rates count presentations per second. Between is elapsed seconds outside the update clocks. The last column lists ranks that did not exceed both 90% thresholds.

## 03:05 to 03:10

| Job | Steps | Busy % | Occupied % | Allocated | Reserved | Peak board GiB | Positions/s during updates | Elapsed positions/s | Between (s) | Missed 90% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qr7-f1 | 60,891–61,087 | 97.933 | 91.913 | 69.54 | 71.62 | 73.21 | 351,872 | 345,178 | 5.69 | None |
| qr7-f2 | 60,396–60,580 | 92.831 | 91.596 | 69.26 | 71.36 | 72.95 | 345,348 | 324,398 | 18.14 | None |
| qr7-h1 | 61,961–62,165 | 98.650 | 91.471 | 70.15 | 71.75 | 73.34 | 359,650 | 359,506 | 0.12 | None |
| qr7-h2 | 60,907–61,070 | 80.203 | 91.182 | 69.87 | 71.07 | 72.66 | 351,581 | 290,817 | 51.10 | 0 |
| relay9-plain | 2,529–2,760 | 99.441 | 91.562 | 70.12 | 71.34 | 72.93 | 306,873 | 305,033 | 1.79 | None |
| relay9-confidence | 2,515–2,746 | 97.483 | 91.636 | 70.12 | 71.40 | 72.99 | 307,099 | 305,274 | 1.78 | None |
| relay9-follow | 2,184–2,415 | 99.567 | 91.562 | 70.12 | 71.34 | 72.93 | 307,099 | 305,282 | 1.77 | None |
| relay9-credit | 1,713–1,944 | 98.814 | 91.562 | 70.12 | 71.34 | 72.93 | 306,688 | 304,981 | 1.66 | None |

## 03:30 to 03:35

| Job | Steps | Busy % | Occupied % | Allocated | Reserved | Peak board GiB | Positions/s during updates | Elapsed positions/s | Between (s) | Missed 90% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qr7-f1 | 61,863–62,056 | 96.317 | 91.913 | 69.54 | 71.62 | 73.21 | 352,663 | 340,271 | 10.50 | None |
| qr7-f2 | 61,357–61,546 | 94.627 | 91.596 | 69.26 | 71.36 | 72.95 | 349,649 | 334,666 | 12.76 | None |
| qr7-h1 | 62,965–63,151 | 91.450 | 91.471 | 70.15 | 71.75 | 73.34 | 337,638 | 329,779 | 6.92 | None |
| qr7-h2 | 61,778–61,948 | 78.017 | 91.182 | 69.87 | 71.07 | 72.66 | 356,461 | 301,609 | 45.74 | 0 |
| relay9-plain | 3,693–3,923 | 99.333 | 91.562 | 70.12 | 71.34 | 72.93 | 307,013 | 304,706 | 2.24 | None |
| relay9-confidence | 3,680–3,910 | 98.000 | 91.636 | 70.12 | 71.40 | 72.99 | 306,924 | 304,164 | 2.69 | None |
| relay9-follow | 3,345–3,578 | 99.133 | 91.562 | 70.12 | 71.34 | 72.93 | 306,996 | 306,905 | 0.09 | None |
| relay9-credit | 2,876–3,106 | 99.533 | 91.562 | 70.12 | 71.34 | 72.93 | 306,802 | 304,851 | 1.89 | None |

## 03:35 to 03:40

| Job | Steps | Busy % | Occupied % | Allocated | Reserved | Peak board GiB | Positions/s during updates | Elapsed positions/s | Between (s) | Missed 90% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qr7-f1 | 62,058–62,252 | 98.267 | 91.913 | 69.54 | 71.62 | 73.21 | 350,166 | 341,638 | 7.29 | None |
| qr7-f2 | 61,548–61,736 | 95.932 | 91.596 | 69.26 | 71.36 | 72.95 | 343,637 | 331,765 | 10.32 | None |
| qr7-h1 | 63,153–63,352 | 98.217 | 91.471 | 70.15 | 71.75 | 73.34 | 358,535 | 349,908 | 7.21 | None |
| qr7-h2 | 61,950–62,111 | 82.186 | 91.182 | 69.87 | 71.07 | 72.66 | 354,786 | 284,950 | 58.67 | 0 |
| relay9-plain | 3,925–4,156 | 99.638 | 91.562 | 70.12 | 71.34 | 72.93 | 307,135 | 305,358 | 1.73 | None |
| relay9-confidence | 3,912–4,142 | 98.783 | 91.636 | 70.12 | 71.40 | 72.99 | 306,968 | 305,127 | 1.79 | None |
| relay9-follow | 3,580–3,810 | 99.133 | 91.562 | 70.12 | 71.34 | 72.93 | 306,903 | 304,972 | 1.87 | None |
| relay9-credit | 3,108–3,339 | 99.533 | 91.562 | 70.12 | 71.34 | 72.93 | 306,742 | 304,994 | 1.70 | None |

## QR7 H2 by preceding step

Each gap starts after one complete update and ends before the next. Decision includes multiples of 256. Print covers the remaining multiples of 32 for QR7. Other includes the per-update metrics append, loop bookkeeping and distributed stop checks. Its timing cannot distinguish these causes.

| Window start | Category | Gaps | Over 1 s | Total s | Median s | Longest s |
|---|---|---:|---:|---:|---:|---:|
| 03:05 | decision | 1 | 1 | 7.9645 | 7.964478 | 7.9645 |
| 03:05 | print | 4 | 1 | 1.1364 | 0.000738 | 1.1342 |
| 03:05 | other | 158 | 12 | 41.9986 | 0.000686 | 7.9906 |
| 03:30 | decision | 0 | 0 | 0.0000 | — | — |
| 03:30 | print | 5 | 0 | 0.0037 | 0.000722 | 0.0008 |
| 03:30 | other | 165 | 15 | 45.7377 | 0.000684 | 4.8907 |
| 03:35 | decision | 1 | 1 | 10.2365 | 10.236488 | 10.2365 |
| 03:35 | print | 4 | 0 | 0.2752 | 0.000700 | 0.2731 |
| 03:35 | other | 156 | 14 | 48.1605 | 0.000684 | 7.3553 |
