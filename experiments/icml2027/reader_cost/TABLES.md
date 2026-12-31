# Timing a single F2 request on generated IDs

Each entry reports the median of four measured requests, in milliseconds. First includes one complete predict and append after prefill. The other 63 steps include both block commits. The median total is computed on entire requests.

## Process CPU time

| Setup | Neural prefix | Queries per block | Prefill | First | Prefill + first | Following 63 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 16,128 | 1 | 589.73 | 280.91 | 869.88 | 16,492.67 | 17,368.90 |
| B | 16,128 | 2 | 589.39 | 281.96 | 871.35 | 16,454.45 | 17,319.06 |
| C | 65,280 | 1 | 2,261.03 | 274.00 | 2,536.84 | 16,100.65 | 18,655.70 |
| D | 65,280 | 2 | 2,297.69 | 278.86 | 2,585.15 | 16,208.19 | 18,777.82 |

| Paired total time ratio | Each of the four orders | Median |
|---|---|---:|
| B / A | 1.005, 0.984, 1.003, 0.995 | 0.999 |
| C / A | 1.117, 1.077, 1.083, 1.069 | 1.080 |
| D / A | 1.054, 1.093, 1.152, 1.070 | 1.081 |
| D / B | 1.048, 1.110, 1.149, 1.075 | 1.093 |
| D / C | 0.944, 1.014, 1.064, 1.001 | 1.008 |

## Elapsed time

| Setup | Neural prefix | Queries per block | Prefill | First | Prefill + first | Following 63 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 16,128 | 1 | 646.07 | 304.20 | 973.01 | 19,772.14 | 20,736.33 |
| B | 16,128 | 2 | 627.04 | 345.02 | 972.06 | 18,404.89 | 19,337.54 |
| C | 65,280 | 1 | 2,338.37 | 291.90 | 2,631.93 | 20,310.39 | 22,877.89 |
| D | 65,280 | 2 | 3,087.23 | 439.43 | 3,527.29 | 19,955.53 | 23,394.36 |

| Paired total time ratio | Each of the four orders | Median |
|---|---|---:|
| B / A | 0.963, 0.877, 0.991, 0.972 | 0.967 |
| C / A | 0.972, 1.182, 1.340, 1.006 | 1.094 |
| D / A | 0.966, 1.236, 1.445, 1.002 | 1.119 |
| D / B | 1.004, 1.409, 1.458, 1.030 | 1.220 |
| D / C | 0.994, 1.046, 1.079, 0.996 | 1.021 |
