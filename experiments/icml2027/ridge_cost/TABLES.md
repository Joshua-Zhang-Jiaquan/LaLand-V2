# Cost of the ridge solve

**Fail** for the primary CPU comparison through scoring. The median C4/E ratio was 1.061571, the upper 95% limit was 1.063224 and C4 was faster on 0 of 64 histories. Passing requires an unrounded median ≤ 0.90, upper limit < 1 and at least 48 strict wins. All other comparisons are descriptive.

C2 and C4 use two and four conjugate gradient steps. E uses the exact solve. Each history includes all six path orders. Both timing cuts are cumulative. The score cut includes tracing. These measurements cover only the timed reader work and cannot establish end-to-end model latency.

## Cumulative time in milliseconds

Each path contributes its median over six repetitions per history. The table reports the median and 95th percentile across the 64 history medians. The last three columns show the median across histories of the mean of the two repetitions in each execution position.

| Clock | Through | Path | Median | P95 | First | Second | Third |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cpu | trace | C2 | 29.522506 | 30.569213 | 29.607444 | 29.543482 | 29.576192 |
| cpu | trace | C4 | 38.510010 | 39.556662 | 38.434868 | 38.509418 | 38.443709 |
| cpu | trace | E | 36.092318 | 37.018018 | 36.196948 | 36.183349 | 36.054584 |
| cpu | score | C2 | 32.917369 | 34.593728 | 32.931106 | 33.007108 | 32.993211 |
| cpu | score | C4 | 41.975686 | 43.738672 | 41.859112 | 42.114380 | 41.961853 |
| cpu | score | E | 39.489559 | 41.133055 | 39.584094 | 39.530305 | 39.345411 |
| wall | trace | C2 | 29.524197 | 30.570720 | 29.608973 | 29.544943 | 29.580337 |
| wall | trace | C4 | 38.511471 | 39.561389 | 38.439754 | 38.528987 | 38.445071 |
| wall | trace | E | 36.102273 | 37.024124 | 36.198625 | 36.184865 | 36.056189 |
| wall | score | C2 | 32.929272 | 34.595790 | 32.946501 | 33.009014 | 32.995418 |
| wall | score | C4 | 41.996938 | 43.740919 | 41.861125 | 42.116317 | 41.964069 |
| wall | score | E | 39.500653 | 41.134907 | 39.586967 | 39.532089 | 39.347381 |

## Paired ratios

Each ratio divides the two medians for the same history. Ratios below one favor the numerator. Ties do not count as faster. The 95% intervals use linear percentiles of bootstrap medians. All rows share 20,000 draws with PCG64 seed 177313, sampling 16 histories with replacement in each of English, Chinese, math and QA.

| Clock | Through | Pair | Median ratio | 95% interval | Faster of 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cpu | trace | C4/E | 1.066495 | [1.063999, 1.067876] | 0 |
| cpu | trace | C2/E | 0.817639 | [0.815707, 0.819839] | 64 |
| cpu | trace | C4/C2 | 1.302962 | [1.300965, 1.304597] | 0 |
| cpu | score | C4/E | 1.061571 | [1.060428, 1.063224] | 0 |
| cpu | score | C2/E | 0.832992 | [0.831731, 0.835386] | 64 |
| cpu | score | C4/C2 | 1.273912 | [1.270965, 1.275993] | 0 |
| wall | trace | C4/E | 1.066717 | [1.064352, 1.068245] | 0 |
| wall | trace | C2/E | 0.817313 | [0.815726, 0.819961] | 64 |
| wall | trace | C4/C2 | 1.303158 | [1.301053, 1.304586] | 0 |
| wall | score | C4/E | 1.061771 | [1.060959, 1.063627] | 0 |
| wall | score | C2/E | 0.833216 | [0.831790, 0.835409] | 64 |
| wall | score | C4/C2 | 1.273962 | [1.271324, 1.275826] | 0 |
