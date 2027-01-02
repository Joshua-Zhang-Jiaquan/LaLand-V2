# Causal odds adjustments on the 16K panel

64 reused documents, 256 predictions each. Lower loss and higher top one are better. Only accepted outcomes since the first scored position update a state. Separate uses the alternative address scores.

## Absolute scores

Observed first appearances account for 7.568359% of targets. The unseen column gives predicted probability in percent. Between-group loss plus within-group loss equals total loss. All losses are in nats.

| Source | Policy | Loss | Top one (%) | Between | Within | Unseen (%) | Loss on unseen | State bytes |
|---|---|---|---|---|---|---|---|---|
| Contextual | Original | 2.640240 | 50.366211 | 0.382341 | 2.257898 | 7.012589 | 8.202167 | 0 |
| Contextual | Static tree | 2.640080 | 50.366211 | 0.382182 | 2.257898 | 7.760611 | 8.097603 | 0 |
| Contextual | Listed | 2.641623 | 50.390625 | 0.383725 | 2.257898 | 7.323188 | 8.168223 | 56 |
| Contextual | Novel | 2.641611 | 50.384521 | 0.383713 | 2.257898 | 7.627300 | 8.133807 | 56 |
| Contextual | Tree | 2.642499 | 50.396729 | 0.384601 | 2.257898 | 7.563143 | 8.132635 | 112 |
| Separate | Original | 2.642820 | 50.317383 | 0.383790 | 2.259030 | 6.905433 | 8.216168 | 0 |
| Separate | Static tree | 2.642266 | 50.317383 | 0.383236 | 2.259030 | 7.665864 | 8.107781 | 0 |
| Separate | Listed | 2.643282 | 50.317383 | 0.384252 | 2.259030 | 7.308899 | 8.170251 | 56 |
| Separate | Novel | 2.643738 | 50.335693 | 0.384708 | 2.259030 | 7.643808 | 8.127411 | 56 |
| Separate | Tree | 2.643872 | 50.317383 | 0.384843 | 2.259030 | 7.561109 | 8.130104 | 112 |

## Decisions from the stated thresholds

| Source | Useful Tree vs Original | Improves over Static tree |
|---|---|---|
| Contextual | No | No |
| Separate | No | No |

## Loss reduction in nats

Positive means the right policy improves on the left. The simultaneous intervals cover all ten comparisons for this metric. Fixed contrasts remain descriptive.

| Source | Left | Right | Gain | Pointwise 95% | Simultaneous 95% | Fixed | English | Chinese | math | QA |
|---|---|---|---|---|---|---|---|---|---|---|
| Contextual | Original | Static tree | 0.000159 | [-0.001027, 0.001385] | [-0.001481, 0.001799] | No | 0.001557 | 0.001834 | -0.002564 | -0.000191 |
| Contextual | Original | Listed | -0.001383 | [-0.002021, -0.000556] | [-0.002404, -0.000362] | No | -0.000604 | -0.001836 | -0.001492 | -0.001599 |
| Contextual | Original | Novel | -0.001371 | [-0.001794, -0.000863] | [-0.002012, -0.000730] | No | -0.001782 | -0.001198 | -0.001251 | -0.001253 |
| Contextual | Original | Tree | -0.002259 | [-0.003200, -0.001178] | [-0.003654, -0.000865] | No | -0.000607 | -0.002961 | -0.002788 | -0.002681 |
| Contextual | Static tree | Tree | -0.002418 | [-0.003674, -0.001132] | [-0.004174, -0.000663] | No | -0.002164 | -0.004795 | -0.000224 | -0.002490 |
| Separate | Original | Static tree | 0.000554 | [-0.000695, 0.001852] | [-0.001189, 0.002297] | No | 0.002515 | 0.001017 | -0.001834 | 0.000518 |
| Separate | Original | Listed | -0.000462 | [-0.001492, 0.000765] | [-0.002009, 0.001085] | No | 0.000500 | -0.000674 | -0.000227 | -0.001446 |
| Separate | Original | Novel | -0.000918 | [-0.001585, -0.000035] | [-0.001991, 0.000155] | No | -0.001254 | -0.001024 | -0.000367 | -0.001027 |
| Separate | Original | Tree | -0.001052 | [-0.002539, 0.000820] | [-0.003378, 0.001273] | No | 0.000895 | -0.001129 | -0.001583 | -0.002392 |
| Separate | Static tree | Tree | -0.001606 | [-0.003258, 0.000214] | [-0.003992, 0.000779] | No | -0.001620 | -0.002146 | 0.000251 | -0.002911 |

## Top-one increase in percentage points

Positive means the right policy improves on the left. The simultaneous intervals cover all ten comparisons for this metric. Fixed contrasts remain descriptive.

| Source | Left | Right | Gain | Pointwise 95% | Simultaneous 95% | Fixed | English | Chinese | math | QA |
|---|---|---|---|---|---|---|---|---|---|---|
| Contextual | Original | Static tree | 0.000000 | [-0.030518, 0.030518] | [-0.041918, 0.041918] | No | -0.024414 | 0.000000 | 0.024414 | 0.000000 |
| Contextual | Original | Listed | 0.024414 | [-0.006104, 0.054932] | [-0.020005, 0.068833] | No | -0.024414 | 0.048828 | 0.097656 | -0.024414 |
| Contextual | Original | Novel | 0.018311 | [-0.012207, 0.048828] | [-0.024414, 0.061035] | No | -0.024414 | 0.073242 | 0.048828 | -0.024414 |
| Contextual | Original | Tree | 0.030518 | [0.000000, 0.061035] | [-0.016283, 0.077319] | No | -0.024414 | 0.073242 | 0.097656 | -0.024414 |
| Contextual | Static tree | Tree | 0.030518 | [-0.006104, 0.073242] | [-0.029108, 0.090143] | No | 0.000000 | 0.073242 | 0.073242 | -0.024414 |
| Separate | Original | Static tree | 0.000000 | [-0.018311, 0.018311] | [-0.023701, 0.023701] | No | 0.024414 | 0.000000 | 0.000000 | -0.024414 |
| Separate | Original | Listed | 0.000000 | [-0.030518, 0.030518] | [-0.047276, 0.047276] | No | 0.000000 | 0.000000 | 0.048828 | -0.048828 |
| Separate | Original | Novel | 0.018311 | [-0.024414, 0.061035] | [-0.041681, 0.078302] | No | 0.000000 | 0.048828 | 0.073242 | -0.048828 |
| Separate | Original | Tree | 0.000000 | [-0.030518, 0.030518] | [-0.047851, 0.047851] | No | 0.000000 | 0.024414 | 0.024414 | -0.048828 |
| Separate | Static tree | Tree | 0.000000 | [-0.030518, 0.030518] | [-0.048352, 0.048352] | No | -0.024414 | 0.024414 | 0.024414 | -0.024414 |

## Corrections and history

The four contributions sum to the overall loss gain. The last column instead divides by the number of previously unseen targets. The short boundary is 4K including the 256 scored tokens. The most recent previous occurrence sets the category.

| Source | Left | Right | Corrections | Regressions | Older only | Retained prompt | Suffix | Unseen | Per unseen |
|---|---|---|---|---|---|---|---|---|---|
| Contextual | Original | Static tree | 3 | 3 | 0.002047 | -0.002275 | -0.007527 | 0.007914 | 0.104564 |
| Contextual | Original | Listed | 6 | 2 | 0.000189 | -0.001826 | -0.002316 | 0.002569 | 0.033944 |
| Contextual | Original | Novel | 7 | 4 | -0.000925 | -0.002931 | -0.002689 | 0.005174 | 0.068361 |
| Contextual | Original | Tree | 7 | 2 | -0.001338 | -0.003529 | -0.002655 | 0.005262 | 0.069533 |
| Contextual | Static tree | Tree | 9 | 4 | -0.003385 | -0.001254 | 0.004872 | -0.002651 | -0.035032 |
| Separate | Original | Static tree | 1 | 1 | 0.001997 | -0.002195 | -0.007451 | 0.008203 | 0.108388 |
| Separate | Original | Listed | 4 | 4 | 0.000003 | -0.001846 | -0.002094 | 0.003475 | 0.045917 |
| Separate | Original | Novel | 8 | 5 | -0.001055 | -0.003454 | -0.003127 | 0.006717 | 0.088758 |
| Separate | Original | Tree | 4 | 4 | -0.001547 | -0.003609 | -0.002410 | 0.006514 | 0.086064 |
| Separate | Static tree | Tree | 4 | 4 | -0.003544 | -0.001414 | 0.005040 | -0.001690 | -0.022323 |

## Maximum excess loss by sequence

Excess is cumulative adjusted loss minus cumulative original loss. The prefix maximum includes every nonempty scored prefix. A fixed prior reapplied at each token has no document-level guarantee of this form.

| Source | Policy | Prefix maximum | At 256 | Bound |
|---|---|---|---|---|
| Contextual | Original | 0.000000 | 0.000000 | 0.000000 |
| Contextual | Static tree | 2.606633 | 2.606633 | — |
| Contextual | Listed | 0.693135 | 0.693126 | 0.693147 |
| Contextual | Novel | 0.693132 | 0.693132 | 0.693147 |
| Contextual | Tree | 1.382928 | 1.382897 | 1.386294 |
| Separate | Original | 0.000000 | 0.000000 | 0.000000 |
| Separate | Static tree | 3.399449 | 3.238595 | — |
| Separate | Listed | 0.693084 | 0.693026 | 0.693147 |
| Separate | Novel | 0.693129 | 0.693127 | 0.693147 |
| Separate | Tree | 1.382402 | 1.382223 | 1.386294 |

## State update timings

Five complete process CPU sweeps in microseconds per token. The rows include state construction, reading grouped inputs, prediction and update. Delta subtracts the Original adapter. No model execution, search, or forecast extraction enters this clock. These are development timings on prepared arrays.

| Source | Policy | Mean | Median sweep | 90th percentile | Delta |
|---|---|---|---|---|---|
| Contextual | Original | 5.939259 | 5.929846 | 5.960569 | 0.000000 |
| Contextual | Static tree | 13.886165 | 13.894333 | 14.016039 | 7.946906 |
| Contextual | Listed | 14.418065 | 14.440445 | 14.466311 | 8.478806 |
| Contextual | Novel | 14.367459 | 14.378965 | 14.469737 | 8.428200 |
| Contextual | Tree | 17.881825 | 17.866211 | 18.036943 | 11.942566 |
| Separate | Original | 5.998201 | 5.981118 | 6.066799 | 0.000000 |
| Separate | Static tree | 13.898842 | 13.923274 | 13.952795 | 7.900641 |
| Separate | Listed | 14.513080 | 14.586106 | 14.646531 | 8.514879 |
| Separate | Novel | 14.542459 | 14.561036 | 14.666958 | 8.544257 |
| Separate | Tree | 17.972907 | 18.008992 | 18.091559 | 11.974705 |

Intervals use 20,000 document bootstrap draws stratified by the four domains. Seed 177313 is shared across policies. Resampling holds the fitted readers and the development history fixed.
