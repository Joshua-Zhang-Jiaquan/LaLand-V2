# Recomputing and saving lexical choices on generated CPU inputs

Times are milliseconds of process time, one thread. Each arm is the median of four measured calls after warmup. Each ratio is the median of the four paired saved/native time ratios. The two repetitions used fresh processes for each length. A ratio below one favors preparing the choices once. Visits count complete sweeps, independent of autograd early exits. Saved times include construction. The [scope and traffic discussion](README.md) limits the interpretation to this operator.

| Positions | IDs | Cut | Visits | Native A | Saved A | Median ratio A | Native B | Saved B | Median ratio B |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16384 | mixed | 2048 | 2 | 112.51 | 44.10 | 0.391 | 114.24 | 43.42 | 0.381 |
| 16384 | mixed | 4096 | 2 | 86.05 | 42.58 | 0.495 | 86.15 | 43.41 | 0.503 |
| 16384 | repeated | 2048 | 2 | 112.34 | 43.84 | 0.390 | 112.82 | 43.92 | 0.388 |
| 16384 | repeated | 4096 | 2 | 86.55 | 43.57 | 0.502 | 88.09 | 43.75 | 0.500 |
| 65536 | mixed | 2048 | 2 | 505.30 | 172.11 | 0.347 | 507.34 | 177.09 | 0.351 |
| 65536 | mixed | 4096 | 2 | 414.54 | 175.13 | 0.425 | 405.26 | 175.68 | 0.434 |
| 65536 | repeated | 2048 | 2 | 506.49 | 176.13 | 0.348 | 503.16 | 177.57 | 0.353 |
| 65536 | repeated | 4096 | 2 | 414.39 | 174.41 | 0.420 | 404.83 | 175.75 | 0.434 |
| 131072 | mixed | 2048 | 2 | 996.15 | 341.94 | 0.342 | 1028.87 | 348.34 | 0.339 |
| 131072 | mixed | 4096 | 2 | 799.52 | 353.35 | 0.442 | 860.91 | 350.88 | 0.407 |
| 131072 | mixed | 4096 | 3 | 1172.20 | 353.88 | 0.302 | 1215.43 | 345.15 | 0.284 |
| 131072 | repeated | 2048 | 2 | 1017.67 | 349.40 | 0.343 | 1014.45 | 346.54 | 0.341 |
| 131072 | repeated | 4096 | 2 | 865.55 | 350.36 | 0.406 | 829.26 | 338.30 | 0.408 |
| 131072 | repeated | 4096 | 3 | 1221.43 | 349.46 | 0.286 | 1186.36 | 339.62 | 0.286 |
| 262144 | mixed | 2048 | 2 | 2066.45 | 683.42 | 0.331 | 2068.92 | 686.29 | 0.331 |
| 262144 | mixed | 4096 | 2 | 1656.03 | 671.84 | 0.406 | 1701.08 | 678.42 | 0.398 |
| 262144 | mixed | 4096 | 3 | 2347.63 | 674.20 | 0.287 | 2405.01 | 674.27 | 0.280 |
| 262144 | repeated | 2048 | 2 | 2059.57 | 681.23 | 0.331 | 2027.82 | 679.35 | 0.335 |
| 262144 | repeated | 4096 | 2 | 1686.18 | 670.62 | 0.398 | 1679.41 | 673.24 | 0.401 |
| 262144 | repeated | 4096 | 3 | 2388.59 | 672.40 | 0.282 | 2388.96 | 673.80 | 0.282 |
| 524288 | mixed | 2048 | 2 | 4170.10 | 1388.28 | 0.333 | 4129.74 | 1369.91 | 0.332 |
| 524288 | mixed | 4096 | 2 | 3558.84 | 1421.76 | 0.398 | 3486.60 | 1362.94 | 0.391 |
| 524288 | mixed | 4096 | 3 | 5113.46 | 1439.57 | 0.282 | 4922.98 | 1360.96 | 0.277 |
| 524288 | repeated | 2048 | 2 | 4159.06 | 1403.89 | 0.337 | 4006.28 | 1364.34 | 0.339 |
| 524288 | repeated | 4096 | 2 | 3476.59 | 1394.81 | 0.401 | 3415.78 | 1343.72 | 0.393 |
| 524288 | repeated | 4096 | 3 | 4995.96 | 1390.76 | 0.278 | 4937.57 | 1350.91 | 0.274 |
