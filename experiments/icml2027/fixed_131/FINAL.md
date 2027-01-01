# Prediction at 131K as training width increases

[Analysis plan](DESIGN.md) · [Aggregate](evidence/step-11650.json) · [Training gates](../gate_margins/DECISIONS.md)

## Same 40 histories and same targets at every checkpoint

Gain is 4K minus 131K NLL in nats per target. Negative values favor cropping. First covers the first slot in each 32-token block and later covers the other 31. Brackets give paired 95% intervals by history.

| Step | Reader | 4K | 131K | Gain [95%] | First | Later |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10,882 | F1 | 4.56257 | 4.58652 | -0.02394 [-0.03538, -0.01352] | -0.00471 | -0.02456 |
| 10,882 | F2 | 4.53446 | 4.55712 | -0.02266 [-0.03622, -0.01084] | +0.02624 | -0.02424 |
| 10,882 | H1 | 4.75221 | 4.79918 | -0.04697 [-0.06582, -0.02968] | +0.02252 | -0.04921 |
| 10,882 | H2 | 4.84126 | 4.87738 | -0.03612 [-0.05037, -0.02296] | -0.00600 | -0.03709 |
| 11,394 | F1 | 4.56578 | 4.58931 | -0.02353 [-0.03517, -0.01312] | -0.01883 | -0.02368 |
| 11,394 | F2 | 4.54182 | 4.56422 | -0.02241 [-0.03463, -0.01157] | +0.01850 | -0.02373 |
| 11,394 | H1 | 4.75514 | 4.79632 | -0.04117 [-0.05935, -0.02454] | -0.00410 | -0.04237 |
| 11,394 | H2 | 4.83774 | 4.87760 | -0.03986 [-0.05427, -0.02667] | -0.04895 | -0.03957 |
| 11,650 | F1 | 4.49588 | 4.51607 | -0.02019 [-0.03219, -0.00915] | -0.00390 | -0.02072 |
| 11,650 | F2 | 4.47043 | 4.48994 | -0.01951 [-0.03174, -0.00862] | +0.02632 | -0.02099 |
| 11,650 | H1 | 4.68432 | 4.71978 | -0.03546 [-0.05269, -0.01958] | +0.01391 | -0.03705 |
| 11,650 | H2 | 4.76093 | 4.79460 | -0.03367 [-0.04814, -0.02103] | -0.01715 | -0.03420 |

## Does training with a second query improve that gain?

Each band covers four comparisons in one family and time interval. Absolute and change use the two-query reader. Advantage subtracts its one-query control at the later step. Interaction subtracts the earlier advantage. A positive gain from the additional query can occur while both readers still perform better on cropped inputs.

| Steps | Pair | Contrast | Estimate [95% band] | Pointwise 95% |
| --- | --- | --- | ---: | ---: |
| 10882-11650 | F2 vs F1 | absolute | -0.01951 [-0.03099, -0.00802] | [-0.03174, -0.00862] |
| 10882-11650 | F2 vs F1 | change | +0.00315 [-0.00833, +0.01464] | [-0.00088, +0.00724] |
| 10882-11650 | F2 vs F1 | advantage | +0.00068 [-0.01080, +0.01217] | [-0.00310, +0.00473] |
| 10882-11650 | F2 vs F1 | interaction | -0.00060 [-0.01208, +0.01089] | [-0.00468, +0.00358] |
| 10882-11650 | H2 vs H1 | absolute | -0.03367 [-0.04720, -0.02013] | [-0.04814, -0.02103] |
| 10882-11650 | H2 vs H1 | change | +0.00245 [-0.01108, +0.01599] | [-0.00193, +0.00669] |
| 10882-11650 | H2 vs H1 | advantage | +0.00179 [-0.01174, +0.01533] | [-0.00525, +0.00885] |
| 10882-11650 | H2 vs H1 | interaction | -0.00906 [-0.02259, +0.00448] | [-0.01526, -0.00312] |
| 11394-11650 | F2 vs F1 | absolute | -0.01951 [-0.03099, -0.00802] | [-0.03174, -0.00862] |
| 11394-11650 | F2 vs F1 | change | +0.00290 [-0.00858, +0.01438] | [-0.00024, +0.00627] |
| 11394-11650 | F2 vs F1 | advantage | +0.00068 [-0.01080, +0.01217] | [-0.00310, +0.00473] |
| 11394-11650 | F2 vs F1 | interaction | -0.00044 [-0.01192, +0.01105] | [-0.00305, +0.00230] |
| 11394-11650 | H2 vs H1 | absolute | -0.03367 [-0.04720, -0.02013] | [-0.04814, -0.02103] |
| 11394-11650 | H2 vs H1 | change | +0.00619 [-0.00734, +0.01973] | [+0.00237, +0.01041] |
| 11394-11650 | H2 vs H1 | advantage | +0.00179 [-0.01174, +0.01533] | [-0.00525, +0.00885] |
| 11394-11650 | H2 vs H1 | interaction | +0.00048 [-0.01306, +0.01401] | [-0.00373, +0.00484] |

## Two lengths at the same weights

Positive differences favor the longer view. For each evaluation length the prefix ends at the same 256 targets. The steps cover different length comparisons.

| Step | Difference | Reader | All slots [95%] | First | Later |
| ---: | --- | --- | ---: | ---: | ---: |
| 10,882 | 65K minus 131K | F1 | -0.00313 [-0.00608, -0.00022] | -0.00265 | -0.00314 |
| 10,882 | 65K minus 131K | F2 | -0.00099 [-0.00430, +0.00220] | +0.00120 | -0.00106 |
| 10,882 | 65K minus 131K | H1 | -0.00694 [-0.01016, -0.00368] | +0.01813 | -0.00775 |
| 10,882 | 65K minus 131K | H2 | -0.00027 [-0.00368, +0.00320] | +0.01544 | -0.00078 |
| 11,650 | 131K minus 262K | F1 | -0.00722 [-0.01675, -0.00059] | +0.01237 | -0.00785 |
| 11,650 | 131K minus 262K | F2 | -0.00619 [-0.01560, +0.00054] | +0.01947 | -0.00702 |
| 11,650 | 131K minus 262K | H1 | -0.00695 [-0.01684, +0.00039] | +0.01467 | -0.00765 |
| 11,650 | 131K minus 262K | H2 | -0.00870 [-0.01844, -0.00174] | +0.01205 | -0.00936 |

## Fixed injection cases

Each row counts 40 separate cases. Gained and lost count switches into and out of the latest answer. The last two outcomes compare answering with and without evidence at the later checkpoint. An exact answer can come from copying.

| Steps | Reader | Latest before | Latest after | Gained | Lost | Stale after | Exact | Removed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10882-11650 | F1 | 19 | 20 | 1 | 0 | 20 | 40 | 0 |
| 10882-11650 | F2 | 23 | 22 | 3 | 4 | 18 | 40 | 0 |
| 10882-11650 | H1 | 26 | 33 | 8 | 1 | 7 | 40 | 0 |
| 10882-11650 | H2 | 33 | 34 | 2 | 1 | 6 | 40 | 0 |
| 11394-11650 | F1 | 20 | 20 | 1 | 1 | 20 | 40 | 0 |
| 11394-11650 | F2 | 26 | 22 | 0 | 4 | 18 | 40 | 0 |
| 11394-11650 | H1 | 33 | 33 | 2 | 2 | 7 | 40 | 0 |
| 11394-11650 | H2 | 34 | 34 | 1 | 1 | 6 | 40 | 0 |

All estimates use one seed and repeatedly inspected constructed development data. Time, learning rate, data and training width changed together.
