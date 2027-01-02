# Incremental CPU time for calibrated copy and contextual prediction

This offline CPU comparison uses the final 256 teacher-forced targets of each of 64 familiar 16K histories, for 16,384 targets per reader. C is calibrated copy. X is the isolated contextual reader. Precomputed native outputs and prefix data are in memory. These clocks cover incremental reader work only. They exclude the native pass and cannot establish deployment latency or generation speed.

Each document contributes one pair. Each reader runs first on eight documents per domain. Order and domain rows separately partition the same 64 pairs. Wall time can include scheduling delays. Process and thread CPU times are separate clocks.

Totals are seconds. Medians and means are milliseconds per 256-target document. Microseconds per token divide total time by the number of scored targets.

Paired medians use each document’s X minus C time and X/C ratio. The ratio of totals divides summed X time by summed C time. Positive differences and ratios above one favor C. Faster counts use exact comparisons before rounding.

## Wall time

| Group | Docs | Reader | Total s | Median ms/doc | Mean ms/doc | Mean µs/token |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| All | 64 | C | 9.770285681 | 176.121064 | 152.660714 | 596.330913 |
| All | 64 | X | 382.300217294 | 5558.188224 | 5973.440895 | 23333.753497 |
| C first | 32 | C | 4.842106125 | 145.617483 | 151.315816 | 591.077408 |
| C first | 32 | X | 186.427970700 | 5475.625303 | 5825.874084 | 22757.320642 |
| X first | 32 | C | 4.928179556 | 184.416302 | 154.005611 | 601.584418 |
| X first | 32 | X | 195.872246594 | 5796.823320 | 6121.007706 | 23910.186352 |
| English | 16 | C | 2.558825542 | 187.153462 | 159.926596 | 624.713267 |
| English | 16 | X | 100.080389372 | 5847.004769 | 6255.024336 | 24433.688812 |
| Chinese | 16 | C | 2.362567968 | 112.608949 | 147.660498 | 576.798820 |
| Chinese | 16 | X | 106.517183656 | 6148.594708 | 6657.323978 | 26005.171791 |
| math | 16 | C | 2.239623303 | 116.199162 | 139.976456 | 546.783033 |
| math | 16 | X | 88.866665450 | 5306.907421 | 5554.166591 | 21695.963245 |
| QA | 16 | C | 2.609268868 | 182.482664 | 163.079304 | 637.028532 |
| QA | 16 | X | 86.835978816 | 5365.736106 | 5427.248676 | 21200.190141 |

| Group | Totals X/C | Median X − C (ms) | Median X/C | C faster | Ties | X faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 39.128868 | 5443.210813 | 42.204940 | 64 | 0 | 0 |
| C first | 38.501422 | 5347.375996 | 39.547456 | 32 | 0 | 0 |
| X first | 39.745355 | 5645.483791 | 42.600155 | 32 | 0 | 0 |
| English | 39.111846 | 5691.907107 | 38.430138 | 16 | 0 | 0 |
| Chinese | 45.085342 | 6038.302740 | 47.205060 | 16 | 0 | 0 |
| math | 39.679291 | 5117.984439 | 43.147262 | 16 | 0 | 0 |
| QA | 33.279813 | 5200.848117 | 30.188370 | 16 | 0 | 0 |

## Process CPU time

| Group | Docs | Reader | Total s | Median ms/doc | Mean ms/doc | Mean µs/token |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| All | 64 | C | 2.593701566 | 41.363670 | 40.526587 | 158.306980 |
| All | 64 | X | 102.072948705 | 1526.623744 | 1594.889824 | 6230.038373 |
| C first | 32 | C | 1.298575580 | 41.196869 | 40.580487 | 158.517527 |
| C first | 32 | X | 50.596925608 | 1526.623744 | 1581.153925 | 6176.382521 |
| X first | 32 | C | 1.295125986 | 41.849170 | 40.472687 | 158.096434 |
| X first | 32 | X | 51.476023097 | 1539.658560 | 1608.625722 | 6283.694226 |
| English | 16 | C | 0.659741903 | 42.184988 | 41.233869 | 161.069801 |
| English | 16 | X | 26.657102826 | 1628.674817 | 1666.068927 | 6508.081745 |
| Chinese | 16 | C | 0.646960936 | 40.681990 | 40.435059 | 157.949447 |
| Chinese | 16 | X | 28.465847300 | 1827.885742 | 1779.115456 | 6949.669751 |
| math | 16 | C | 0.646298687 | 40.745727 | 40.393668 | 157.787765 |
| math | 16 | X | 24.569159322 | 1497.194883 | 1535.572458 | 5998.329913 |
| QA | 16 | C | 0.640700040 | 41.710743 | 40.043753 | 156.420908 |
| QA | 16 | X | 22.380839257 | 1405.477140 | 1398.802454 | 5464.072084 |

| Group | Totals X/C | Median X − C (ms) | Median X/C | C faster | Ties | X faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 39.354161 | 1484.384668 | 38.382261 | 64 | 0 | 0 |
| C first | 38.963405 | 1484.384668 | 38.286682 | 32 | 0 | 0 |
| X first | 39.745958 | 1496.873707 | 38.382261 | 32 | 0 | 0 |
| English | 40.405350 | 1588.733547 | 39.175825 | 16 | 0 | 0 |
| Chinese | 43.999329 | 1787.235299 | 43.785875 | 16 | 0 | 0 |
| math | 38.015178 | 1456.602433 | 37.362353 | 16 | 0 | 0 |
| QA | 34.931852 | 1365.661685 | 34.645518 | 16 | 0 | 0 |

## Thread CPU time

| Group | Docs | Reader | Total s | Median ms/doc | Mean ms/doc | Mean µs/token |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| All | 64 | C | 2.593179148 | 41.356867 | 40.518424 | 158.275094 |
| All | 64 | X | 102.072471023 | 1526.618195 | 1594.882360 | 6230.009218 |
| C first | 32 | C | 1.298269366 | 41.188533 | 40.570918 | 158.480147 |
| C first | 32 | X | 50.596726787 | 1526.618195 | 1581.147712 | 6176.358250 |
| X first | 32 | C | 1.294909782 | 41.843300 | 40.465931 | 158.070042 |
| X first | 32 | X | 51.475744236 | 1539.650786 | 1608.617007 | 6283.660185 |
| English | 16 | C | 0.659619277 | 42.175883 | 41.226205 | 161.039863 |
| English | 16 | X | 26.656976825 | 1628.668570 | 1666.061052 | 6508.050983 |
| Chinese | 16 | C | 0.646808137 | 40.675232 | 40.425509 | 157.912143 |
| Chinese | 16 | X | 28.465735711 | 1827.880400 | 1779.108482 | 6949.642508 |
| math | 16 | C | 0.646177454 | 40.738943 | 40.386091 | 157.758167 |
| math | 16 | X | 24.569051259 | 1497.187544 | 1535.565704 | 5998.303530 |
| QA | 16 | C | 0.640574280 | 41.701765 | 40.035893 | 156.390205 |
| QA | 16 | X | 22.380707228 | 1405.470855 | 1398.794202 | 5464.039851 |

| Group | Totals X/C | Median X − C (ms) | Median X/C | C faster | Ties | X faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 39.361905 | 1484.387410 | 38.387824 | 64 | 0 | 0 |
| C first | 38.972441 | 1484.387410 | 38.294676 | 32 | 0 | 0 |
| X first | 39.752379 | 1496.872269 | 38.387824 | 32 | 0 | 0 |
| English | 40.412671 | 1588.736388 | 39.181061 | 16 | 0 | 0 |
| Chinese | 44.009551 | 1787.235521 | 43.792820 | 16 | 0 | 0 |
| math | 38.022143 | 1456.603049 | 37.367621 | 16 | 0 | 0 |
| QA | 34.938504 | 1365.664564 | 34.651532 | 16 | 0 | 0 |
