# Same texts, different neural read counts

[Findings](README.md) · [Fixed-weight study](../refinement_trial/TABLES.md) · [Supplement design](DESIGN.md) · [Supplement data](result.json)

Both checkpoints were trained to 10B positions. The single-query F2 column uses the weights from the two-query run. NLL is in nats per accepted token. Each cell contains 16,384 predictions from 64 reused documents. The rightmost differences are loss reductions, so their sum gives the full F1 to F2 change.

| Width | Reader | F1 | Single F2 | Intact F2 | F1 − single | Single − intact | F1 − intact |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | Native | 3.4908939 | 3.4810023 | 3.4807584 | +0.0098916 | +0.0002439 | +0.0101355 |
| 4K | Calibrated | 3.1276651 | 3.1210960 | 3.1208260 | +0.0065691 | +0.0002700 | +0.0068391 |
| 4K | Contextual | 2.7974750 | 2.7934740 | 2.7931356 | +0.0040010 | +0.0003384 | +0.0043394 |
| 4K | Separate confidence | 2.7967782 | 2.7928876 | 2.7928529 | +0.0038906 | +0.0000347 | +0.0039253 |
| 16K | Native | 3.4939167 | 3.4798720 | 3.4798435 | +0.0140447 | +0.0000286 | +0.0140733 |
| 16K | Calibrated | 3.0458536 | 3.0409551 | 3.0409598 | +0.0048985 | -0.0000047 | +0.0048938 |
| 16K | Contextual | 2.6467214 | 2.6402099 | 2.6402395 | +0.0065115 | -0.0000296 | +0.0064819 |
| 16K | Separate confidence | 2.6492409 | 2.6427553 | 2.6428200 | +0.0064855 | -0.0000646 | +0.0064209 |
| 16K | 4K calibrated index | 3.1287799 | 3.1204605 | 3.1204774 | +0.0083194 | -0.0000169 | +0.0083026 |

## Effect of adding the second neural query

This is the [original family of twelve](../refinement_trial/DESIGN.md). A positive interaction means the second query helps more with that reader than it does with native prediction. The four domain means are descriptive.

| Width | Effect | Mean | Simultaneous 95% | English | Chinese | math | QA |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | Native | +0.0002439 | [-0.0002088, +0.0006966] | +0.0000361 | +0.0007314 | -0.0001994 | +0.0004075 |
| 4K | Calibrated | +0.0002700 | [-0.0001107, +0.0006508] | +0.0001924 | +0.0006365 | -0.0000370 | +0.0002882 |
| 4K | Contextual | +0.0003384 | [-0.0003652, +0.0010421] | -0.0002023 | +0.0011504 | +0.0002259 | +0.0001797 |
| 4K | Separate confidence | +0.0000347 | [-0.0004643, +0.0005337] | -0.0006930 | +0.0004857 | +0.0002950 | +0.0000512 |
| 4K | Calibrated − native | +0.0000261 | [-0.0001940, +0.0002462] | +0.0001563 | -0.0000950 | +0.0001625 | -0.0001193 |
| 4K | Contextual − native | +0.0000945 | [-0.0006045, +0.0007935] | -0.0002384 | +0.0004190 | +0.0004253 | -0.0002278 |
| 16K | Native | +0.0000286 | [-0.0004328, +0.0004900] | +0.0002620 | -0.0006888 | +0.0004264 | +0.0001147 |
| 16K | Calibrated | -0.0000047 | [-0.0003872, +0.0003778] | +0.0003353 | -0.0007003 | +0.0003161 | +0.0000301 |
| 16K | Contextual | -0.0000296 | [-0.0006379, +0.0005787] | +0.0001702 | -0.0012024 | +0.0009823 | -0.0000684 |
| 16K | Separate confidence | -0.0000646 | [-0.0006779, +0.0005486] | +0.0003792 | -0.0013431 | +0.0007939 | -0.0000884 |
| 16K | Calibrated − native | -0.0000333 | [-0.0002199, +0.0001533] | +0.0000733 | -0.0000115 | -0.0001103 | -0.0000846 |
| 16K | Contextual − native | -0.0000582 | [-0.0006535, +0.0005372] | -0.0000918 | -0.0005136 | +0.0005559 | -0.0001831 |

## Which trained checkpoint at one query?

This exploratory family of twelve keeps its own simultaneous intervals. The first eight rows use F1 minus single F2. The last four use the gain of a second query at 16K minus that gain at 4K. No pooling of the two families or independent replication is implied.

| Comparison | Reader | Mean | Simultaneous 95% | Pointwise 95% | English | Chinese | math | QA |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K, one query | Native | +0.0098916 | [-0.0084547, +0.0282379] | [-0.0040851, +0.0236531] | -0.0025558 | +0.0395930 | -0.0022545 | +0.0047837 |
| 4K, one query | Calibrated | +0.0065691 | [-0.0096884, +0.0228266] | [-0.0059724, +0.0186692] | +0.0066248 | +0.0225923 | -0.0044100 | +0.0014691 |
| 4K, one query | Contextual | +0.0040010 | [-0.0107211, +0.0187230] | [-0.0073285, +0.0148352] | +0.0089808 | +0.0109563 | -0.0043211 | +0.0003879 |
| 4K, one query | Separate confidence | +0.0038906 | [-0.0111297, +0.0189108] | [-0.0076891, +0.0150255] | +0.0055987 | +0.0142783 | -0.0028228 | -0.0014918 |
| 16K, one query | Native | +0.0140447 | [-0.0025978, +0.0306872] | [+0.0014845, +0.0266284] | +0.0060161 | +0.0411279 | -0.0021285 | +0.0111633 |
| 16K, one query | Calibrated | +0.0048985 | [-0.0103620, +0.0201590] | [-0.0067547, +0.0162053] | +0.0104184 | +0.0141044 | -0.0089994 | +0.0040706 |
| 16K, one query | Contextual | +0.0065115 | [-0.0064927, +0.0195157] | [-0.0034914, +0.0161065] | +0.0107998 | +0.0132605 | -0.0034103 | +0.0053959 |
| 16K, one query | Separate confidence | +0.0064855 | [-0.0068100, +0.0197811] | [-0.0036613, +0.0162982] | +0.0115390 | +0.0098076 | -0.0000534 | +0.0046490 |
| Change in gain | Native | -0.0002154 | [-0.0008559, +0.0004252] | [-0.0006916, +0.0002691] | +0.0002258 | -0.0014203 | +0.0006258 | -0.0002928 |
| Change in gain | Calibrated | -0.0002747 | [-0.0008394, +0.0002900] | [-0.0006939, +0.0001568] | +0.0001428 | -0.0013368 | +0.0003531 | -0.0002581 |
| Change in gain | Contextual | -0.0003680 | [-0.0013458, +0.0006098] | [-0.0011037, +0.0003599] | +0.0003725 | -0.0023529 | +0.0007564 | -0.0002481 |
| Change in gain | Separate confidence | -0.0000993 | [-0.0008645, +0.0006659] | [-0.0006706, +0.0004738] | +0.0010722 | -0.0018288 | +0.0004989 | -0.0001396 |

## Document loss and greedy accuracy

Each group of three rows follows the same path through the checkpoints. A win means lower average loss for the document after the change. Fixed and lost refer to individual greedy predictions under the observed prefix. Counts of corrections can overlap across changes. Only their net differences add.

| Width | Reader | Change | Wins | Ties | Losses | Fixed | Lost | Net | Top one after |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | Native | F1 to single | 40 | 0 | 24 | 653 | 642 | +11 | 38.806% |
| 4K | Native | Single to intact | 37 | 0 | 27 | 22 | 16 | +6 | 38.843% |
| 4K | Native | F1 to intact | 41 | 0 | 23 | 652 | 635 | +17 | 38.843% |
| 4K | Calibrated | F1 to single | 37 | 0 | 27 | 444 | 476 | -32 | 44.635% |
| 4K | Calibrated | Single to intact | 38 | 0 | 26 | 16 | 16 | +0 | 44.635% |
| 4K | Calibrated | F1 to intact | 37 | 0 | 27 | 440 | 472 | -32 | 44.635% |
| 4K | Contextual | F1 to single | 34 | 0 | 30 | 524 | 470 | +54 | 48.621% |
| 4K | Contextual | Single to intact | 37 | 0 | 27 | 20 | 24 | -4 | 48.596% |
| 4K | Contextual | F1 to intact | 36 | 0 | 28 | 523 | 473 | +50 | 48.596% |
| 4K | Separate confidence | F1 to single | 31 | 0 | 33 | 496 | 492 | +4 | 48.138% |
| 4K | Separate confidence | Single to intact | 36 | 0 | 28 | 26 | 23 | +3 | 48.157% |
| 4K | Separate confidence | F1 to intact | 31 | 0 | 33 | 496 | 489 | +7 | 48.157% |
| 16K | Native | F1 to single | 42 | 0 | 22 | 617 | 639 | -22 | 38.831% |
| 16K | Native | Single to intact | 32 | 0 | 32 | 17 | 18 | -1 | 38.824% |
| 16K | Native | F1 to intact | 42 | 0 | 22 | 622 | 645 | -23 | 38.824% |
| 16K | Calibrated | F1 to single | 38 | 0 | 26 | 406 | 437 | -31 | 46.021% |
| 16K | Calibrated | Single to intact | 34 | 0 | 30 | 14 | 15 | -1 | 46.014% |
| 16K | Calibrated | F1 to intact | 39 | 0 | 25 | 407 | 439 | -32 | 46.014% |
| 16K | Contextual | F1 to single | 34 | 0 | 30 | 490 | 461 | +29 | 50.403% |
| 16K | Contextual | Single to intact | 34 | 0 | 30 | 21 | 27 | -6 | 50.366% |
| 16K | Contextual | F1 to intact | 34 | 0 | 30 | 492 | 469 | +23 | 50.366% |
| 16K | Separate confidence | F1 to single | 36 | 0 | 28 | 494 | 460 | +34 | 50.287% |
| 16K | Separate confidence | Single to intact | 32 | 0 | 32 | 25 | 20 | +5 | 50.317% |
| 16K | Separate confidence | F1 to intact | 36 | 0 | 28 | 502 | 463 | +39 | 50.317% |
| 16K | 4K calibrated index | F1 to single | 41 | 0 | 23 | 435 | 461 | -26 | 44.781% |
| 16K | 4K calibrated index | Single to intact | 31 | 0 | 33 | 16 | 14 | +2 | 44.794% |
| 16K | 4K calibrated index | F1 to intact | 41 | 0 | 23 | 439 | 463 | -24 | 44.794% |

## Which targets move when the second query runs?

Read the groups using the full 16K history at both widths. Inside means the most recent occurrence is in the last 4K crop. Boundary means outside that crop but at most 4,096 positions back. Far means more than 4,096 back. Unseen means no prior occurrence. These labels use the accepted token only after prediction. A contribution is the sum of loss reductions in that group divided by all 16,384 targets. The four contributions add to the fixed-weight effect.

| Width | Reader | Group | Targets | Within group | Contribution | Fixed | Lost |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4K | Native | inside | 14,174 | +0.0000870 | +0.0000753 | 21 | 13 |
| 4K | Native | boundary | 24 | +0.0052440 | +0.0000077 | 0 | 0 |
| 4K | Native | far | 946 | +0.0023083 | +0.0001333 | 1 | 1 |
| 4K | Native | unseen | 1,240 | +0.0003659 | +0.0000277 | 0 | 2 |
| 4K | Calibrated | inside | 14,174 | +0.0001090 | +0.0000943 | 15 | 14 |
| 4K | Calibrated | boundary | 24 | +0.0052668 | +0.0000077 | 0 | 0 |
| 4K | Calibrated | far | 946 | +0.0024427 | +0.0001410 | 1 | 1 |
| 4K | Calibrated | unseen | 1,240 | +0.0003565 | +0.0000270 | 0 | 1 |
| 4K | Contextual | inside | 14,174 | +0.0001304 | +0.0001128 | 18 | 24 |
| 4K | Contextual | boundary | 24 | +0.0095283 | +0.0000140 | 0 | 0 |
| 4K | Contextual | far | 946 | +0.0026029 | +0.0001503 | 2 | 0 |
| 4K | Contextual | unseen | 1,240 | +0.0008108 | +0.0000614 | 0 | 0 |
| 4K | Separate confidence | inside | 14,174 | -0.0002089 | -0.0001807 | 24 | 22 |
| 4K | Separate confidence | boundary | 24 | +0.0103151 | +0.0000151 | 0 | 0 |
| 4K | Separate confidence | far | 946 | +0.0024089 | +0.0001391 | 2 | 1 |
| 4K | Separate confidence | unseen | 1,240 | +0.0008090 | +0.0000612 | 0 | 0 |
| 16K | Native | inside | 14,174 | +0.0000575 | +0.0000497 | 15 | 17 |
| 16K | Native | boundary | 24 | +0.0034428 | +0.0000050 | 0 | 0 |
| 16K | Native | far | 946 | +0.0005101 | +0.0000295 | 1 | 0 |
| 16K | Native | unseen | 1,240 | -0.0007353 | -0.0000556 | 1 | 1 |
| 16K | Calibrated | inside | 14,174 | +0.0000028 | +0.0000024 | 11 | 14 |
| 16K | Calibrated | boundary | 24 | +0.0043816 | +0.0000064 | 0 | 0 |
| 16K | Calibrated | far | 946 | +0.0006527 | +0.0000377 | 2 | 0 |
| 16K | Calibrated | unseen | 1,240 | -0.0006765 | -0.0000512 | 1 | 1 |
| 16K | Contextual | inside | 14,174 | -0.0000386 | -0.0000334 | 20 | 26 |
| 16K | Contextual | boundary | 24 | -0.0040863 | -0.0000060 | 0 | 0 |
| 16K | Contextual | far | 946 | +0.0011024 | +0.0000637 | 0 | 1 |
| 16K | Contextual | unseen | 1,240 | -0.0007112 | -0.0000538 | 1 | 0 |
| 16K | Separate confidence | inside | 14,174 | -0.0000882 | -0.0000763 | 21 | 20 |
| 16K | Separate confidence | boundary | 24 | +0.0013203 | +0.0000019 | 0 | 0 |
| 16K | Separate confidence | far | 946 | +0.0011085 | +0.0000640 | 3 | 0 |
| 16K | Separate confidence | unseen | 1,240 | -0.0007165 | -0.0000542 | 1 | 0 |
| 16K | 4K calibrated index | inside | 14,174 | +0.0000077 | +0.0000067 | 14 | 13 |
| 16K | 4K calibrated index | boundary | 24 | +0.0034196 | +0.0000050 | 0 | 0 |
| 16K | 4K calibrated index | far | 946 | +0.0004419 | +0.0000255 | 1 | 0 |
| 16K | 4K calibrated index | unseen | 1,240 | -0.0007146 | -0.0000541 | 1 | 1 |

The 4K calibrated index on a 16K neural prefix is descriptive throughout. It changes only the calibrated copy lookup. Neither a repeated token nor a large distance alone proves that a prediction used that occurrence.

The two 95% critical values are 2.7938111 and 2.6138428. Each uses 20,000 paired resamples of documents, stratified equally over the four domains. The uncertainty is conditional on the two checkpoints, one seed and these development histories.
