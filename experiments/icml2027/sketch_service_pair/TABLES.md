# Paired CPU cost of serial GR lookup

**Local CPU criterion missed.** At both eight accepted tokens and release, the lower limit of the process CPU interval must exceed 1 and the optimized reader must win at least 12 of 16 pairs. The decision uses unrounded values.

Each reader made 16 fresh requests on one CPU thread with one prepared model. Within each pair, both readers used the same 12,288 older lexical IDs, 3,840-token neural prompt and 33 supplied continuation tokens. The clocks include dispatch checks and the full neural and lookup work through each cut. Release includes cleanup.

## Paired speedup

All ratios divide original time by optimized time. Values above 1 favor the optimized reader. Total compares sums. Median uses the 16 within-pair ratios. Wins count strictly lower optimized times. Each order column reports total / median ratios and wins for its eight pairs.

| Clock | Through | Total | Median | Median interval | Wins | Ties | Original first | Optimized first |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Process CPU | prefill | 1.006708 | 1.009879 | 95% [0.999295, 1.017456] | 10/16 | 0 | 1.01274 / 1.01475 (7/8) | 1.00075 / 0.99929 (3/8) |
| Process CPU | 1 | 1.007178 | 1.010136 | 95% [0.997574, 1.016858] | 10/16 | 0 | 1.01308 / 1.01465 (7/8) | 1.00136 / 0.99757 (3/8) |
| Process CPU | 8 | 1.008555 | 1.009281 | 97.5% [0.999651, 1.019245] | 11/16 | 0 | 1.01408 / 1.01708 (7/8) | 1.00310 / 0.99977 (4/8) |
| Process CPU | 32 | 1.010336 | 1.009095 | 95% [1.005260, 1.019801] | 13/16 | 0 | 1.01626 / 1.01715 (7/8) | 1.00449 / 1.00597 (6/8) |
| Process CPU | 33 | 1.010607 | 1.009360 | 95% [1.005385, 1.020452] | 13/16 | 0 | 1.01633 / 1.01709 (7/8) | 1.00496 / 1.00613 (6/8) |
| Process CPU | release | 1.010598 | 1.009366 | 97.5% [1.005168, 1.020605] | 13/16 | 0 | 1.01633 / 1.01709 (7/8) | 1.00495 / 1.00613 (6/8) |
| Wall | prefill | 1.010832 | 1.015145 | 95% [0.994356, 1.028023] | 10/16 | 0 | 1.03042 / 1.02474 (6/8) | 0.99170 / 0.99840 (4/8) |
| Wall | 1 | 1.010659 | 1.015594 | 95% [0.990260, 1.027934] | 10/16 | 0 | 1.02980 / 1.02486 (6/8) | 0.99196 / 0.99764 (4/8) |
| Wall | 8 | 1.012152 | 1.014947 | 95% [0.999423, 1.027634] | 11/16 | 0 | 1.02886 / 1.02432 (6/8) | 0.99574 / 1.00354 (5/8) |
| Wall | 32 | 1.015282 | 1.018470 | 95% [1.000816, 1.028382] | 12/16 | 0 | 1.02879 / 1.02250 (7/8) | 1.00200 / 1.00372 (5/8) |
| Wall | 33 | 1.016041 | 1.018425 | 95% [1.001034, 1.030360] | 12/16 | 0 | 1.02988 / 1.02230 (7/8) | 1.00244 / 1.00402 (5/8) |
| Wall | release | 1.016030 | 1.018412 | 95% [1.001024, 1.030339] | 12/16 | 0 | 1.02987 / 1.02227 (7/8) | 1.00243 / 1.00401 (5/8) |

All cuts share 10,000 paired bootstrap samples from PCG64 seed 42. Each sample draws four histories with replacement in each domain. Linear percentile limits give central 97.5% intervals for the two primary process CPU cuts and descriptive 95% intervals elsewhere. They measure variation across sampled histories. Wall time can also reflect host contention.

## Cumulative times in milliseconds

| Clock | Through | Original total | p50 | p95 | Optimized total | p50 | p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Process CPU | prefill | 113916.435241 | 7113.838534 | 7386.031085 | 113157.378156 | 7026.774702 | 7390.989130 |
| Process CPU | 1 | 115751.542683 | 7222.931375 | 7520.275635 | 114926.637476 | 7134.534335 | 7498.950620 |
| Process CPU | 8 | 127352.941431 | 7954.430613 | 8247.394781 | 126272.693263 | 7847.852499 | 8203.247414 |
| Process CPU | 32 | 167180.664176 | 10436.610827 | 10743.318537 | 165470.409511 | 10259.175574 | 10703.986816 |
| Process CPU | 33 | 168930.931384 | 10544.904055 | 10851.516077 | 167157.950027 | 10364.422014 | 10808.841621 |
| Process CPU | release | 168999.486439 | 10549.264102 | 10855.809597 | 167227.259622 | 10368.936259 | 10813.089009 |
| Wall | prefill | 115986.582434 | 7202.173545 | 7665.636453 | 114743.687702 | 7128.481948 | 7720.670823 |
| Wall | 1 | 117823.704040 | 7310.225098 | 7780.963289 | 116581.075278 | 7254.146335 | 7833.876772 |
| Wall | 8 | 129790.465930 | 8034.756873 | 8678.756449 | 128232.199537 | 7997.217229 | 8542.230583 |
| Wall | 32 | 170502.370016 | 10627.718394 | 11254.262864 | 167935.912764 | 10449.406506 | 11143.933931 |
| Wall | 33 | 172364.822907 | 10738.487789 | 11362.456204 | 169643.556312 | 10555.562515 | 11264.991801 |
| Wall | release | 172433.364184 | 10742.652426 | 11366.759200 | 169712.848431 | 10559.797728 | 11269.337150 |

## Equivalence across 528 predictions per reader

| Reader | Correct | Accuracy | Total NLL in nats | Nats/token | Max NLL error vs oracle |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 200/528 | 37.879% | 1829.949021450 | 3.465812541 | 1.77636e-15 |
| optimized | 200/528 | 37.879% | 1829.949021450 | 3.465812541 | 1.77636e-15 |

The untimed original reader and batch oracle differed by at most 3.55271e-15 on the checked forecast fields. The largest absolute NLL difference between readers was 0 nats. The two readers differed in the FP64 representation of 0 of 528 NLL values. Both matched all oracle greedy choices. Each index used 7,333,976 bytes, excluding the model and temporary buffers.

Only fresh paired measurements enter this comparison. Compilation, warm-up, shared model preparation and independent checks are outside the clocks. This local check does not establish GPU speed, free generation performance or quality at longer contexts.
