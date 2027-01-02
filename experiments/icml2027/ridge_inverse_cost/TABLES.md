# CPU cost of updating the ridge inverse

**Pass** for CPU time through scoring. The median I1/E ratio was 0.785423, the upper 95% limit was 0.788887 and I1 was faster on 64 of 64 histories. Passing requires an unrounded median ≤ 0.90, upper limit < 1 and at least 48 strict wins. The other 23 comparisons are descriptive.

C2 takes two conjugate gradient steps. I0 updates the inverse with fixed prompt regularization. I1 adds one correction for the changing regularization. E solves directly. Both timing cuts are cumulative. Score includes tracing. The times cover the measured reader work and cannot establish end-to-end model latency.

## Cumulative time in milliseconds

Each history uses eight orders. Each path runs twice in each position, and each ordered pair of distinct paths occurs twice in adjacent positions within trials. The median and 95th percentile summarize the 64 per-history medians over eight repetitions. The final four columns show the median across histories of the mean of the two times in each execution position.

| Clock | Through | Path | Median | P95 | First | Second | Third | Fourth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cpu | trace | C2 | 29.729181 | 30.838217 | 29.802848 | 29.687855 | 29.772703 | 29.620126 |
| cpu | trace | I0 | 27.058443 | 28.366612 | 27.101130 | 27.035115 | 27.206708 | 27.191971 |
| cpu | trace | I1 | 27.778761 | 29.007177 | 27.852117 | 27.913203 | 27.875305 | 27.772319 |
| cpu | trace | E | 36.283146 | 37.219022 | 36.360564 | 36.321070 | 36.128973 | 36.285837 |
| cpu | score | C2 | 33.066673 | 34.647758 | 33.195515 | 33.121783 | 33.324427 | 33.171046 |
| cpu | score | I0 | 30.470079 | 32.237784 | 30.532828 | 30.465638 | 30.615246 | 30.616955 |
| cpu | score | I1 | 31.223063 | 32.854232 | 31.257047 | 31.332336 | 31.193824 | 31.249475 |
| cpu | score | E | 39.797832 | 41.212919 | 39.833118 | 39.752051 | 39.695528 | 39.811455 |
| wall | trace | C2 | 29.730262 | 30.838734 | 29.806362 | 29.688691 | 29.776222 | 29.625928 |
| wall | trace | I0 | 27.062545 | 28.367046 | 27.102120 | 27.036292 | 27.211513 | 27.193263 |
| wall | trace | I1 | 27.779671 | 29.008341 | 27.855063 | 27.922140 | 27.881317 | 27.773546 |
| wall | trace | E | 36.308056 | 37.324234 | 36.361040 | 36.374246 | 36.169882 | 36.287032 |
| wall | score | C2 | 33.073371 | 34.666707 | 33.197036 | 33.123511 | 33.398170 | 33.217161 |
| wall | score | I0 | 30.474919 | 32.239285 | 30.585521 | 30.467797 | 30.617029 | 30.618476 |
| wall | score | I1 | 31.224857 | 32.855592 | 31.283696 | 31.343794 | 31.195892 | 31.251127 |
| wall | score | E | 39.800409 | 41.214532 | 39.833348 | 39.884109 | 39.734108 | 39.813083 |

## Paired ratios

Each ratio divides the two medians for the same history. Ratios below one favor the numerator. Ties do not count as faster. The 95% intervals use linear percentiles of bootstrap medians. All rows share 20,000 draws with PCG64 seed 177313, sampling 16 histories with replacement in each of English, Chinese, math and QA.

| Clock | Through | Pair | Median ratio | 95% interval | Faster of 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cpu | trace | I1/E | 0.766226 | [0.765305, 0.769066] | 64 |
| cpu | trace | I0/E | 0.748101 | [0.745821, 0.749686] | 64 |
| cpu | trace | C2/E | 0.818253 | [0.816690, 0.819546] | 64 |
| cpu | trace | I1/C2 | 0.937558 | [0.935687, 0.939136] | 64 |
| cpu | trace | I0/C2 | 0.913624 | [0.912856, 0.914909] | 64 |
| cpu | trace | I1/I0 | 1.025551 | [1.024188, 1.026676] | 0 |
| cpu | score | I1/E | 0.785423 | [0.783523, 0.788887] | 64 |
| cpu | score | I0/E | 0.768421 | [0.765327, 0.770200] | 64 |
| cpu | score | C2/E | 0.831778 | [0.829700, 0.836242] | 64 |
| cpu | score | I1/C2 | 0.943220 | [0.940895, 0.945567] | 64 |
| cpu | score | I0/C2 | 0.921638 | [0.920317, 0.923310] | 64 |
| cpu | score | I1/I0 | 1.023298 | [1.021212, 1.024181] | 0 |
| wall | trace | I1/E | 0.766246 | [0.764957, 0.768082] | 64 |
| wall | trace | I0/E | 0.747532 | [0.745297, 0.749319] | 64 |
| wall | trace | C2/E | 0.818117 | [0.816092, 0.819538] | 64 |
| wall | trace | I1/C2 | 0.937226 | [0.935658, 0.938854] | 64 |
| wall | trace | I0/C2 | 0.913633 | [0.912854, 0.914888] | 64 |
| wall | trace | I1/I0 | 1.025540 | [1.024231, 1.026571] | 0 |
| wall | score | I1/E | 0.785428 | [0.783514, 0.788907] | 64 |
| wall | score | I0/E | 0.767810 | [0.765183, 0.770111] | 64 |
| wall | score | C2/E | 0.831189 | [0.829270, 0.836106] | 64 |
| wall | score | I1/C2 | 0.943207 | [0.940855, 0.945525] | 64 |
| wall | score | I0/C2 | 0.921637 | [0.920319, 0.923173] | 64 |
| wall | score | I1/I0 | 1.023346 | [1.021361, 1.024194] | 0 |
