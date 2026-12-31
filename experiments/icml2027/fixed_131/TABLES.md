# Prediction at 131K as training width increases

[Analysis plan](DESIGN.md) · [Aggregate](evidence/step-11394.json) · [Training gates](../gate_margins/DECISIONS.md)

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

## Does training with a second query improve that gain?

Each band covers four comparisons in one family and time interval. Absolute and change use the two-query reader. Advantage subtracts its one-query control at the later step. Interaction subtracts the earlier advantage. A positive gain from the additional query can occur while both readers still perform better on cropped inputs.

| Steps | Pair | Contrast | Estimate [95% band] | Pointwise 95% |
| --- | --- | --- | ---: | ---: |
| 10882-11394 | F2 vs F1 | absolute | -0.02241 [-0.03390, -0.01091] | [-0.03463, -0.01157] |
| 10882-11394 | F2 vs F1 | change | +0.00025 [-0.01124, +0.01175] | [-0.00439, +0.00488] |
| 10882-11394 | F2 vs F1 | advantage | +0.00112 [-0.01038, +0.01262] | [-0.00261, +0.00488] |
| 10882-11394 | F2 vs F1 | interaction | -0.00016 [-0.01166, +0.01134] | [-0.00440, +0.00426] |
| 10882-11394 | H2 vs H1 | absolute | -0.03986 [-0.05361, -0.02610] | [-0.05427, -0.02667] |
| 10882-11394 | H2 vs H1 | change | -0.00374 [-0.01750, +0.01001] | [-0.00801, +0.00047] |
| 10882-11394 | H2 vs H1 | advantage | +0.00132 [-0.01244, +0.01507] | [-0.00694, +0.00941] |
| 10882-11394 | H2 vs H1 | interaction | -0.00954 [-0.02329, +0.00422] | [-0.01556, -0.00363] |

## Two lengths at the same weights

Positive differences favor the longer view. For each evaluation length the prefix ends at the same 256 targets. The steps cover different length comparisons.

| Step | Difference | Reader | All slots [95%] | First | Later |
| ---: | --- | --- | ---: | ---: | ---: |
| 10,882 | 65K minus 131K | F1 | -0.00313 [-0.00608, -0.00022] | -0.00265 | -0.00314 |
| 10,882 | 65K minus 131K | F2 | -0.00099 [-0.00430, +0.00220] | +0.00120 | -0.00106 |
| 10,882 | 65K minus 131K | H1 | -0.00694 [-0.01016, -0.00368] | +0.01813 | -0.00775 |
| 10,882 | 65K minus 131K | H2 | -0.00027 [-0.00368, +0.00320] | +0.01544 | -0.00078 |

## Fixed injection cases

Each row counts 40 separate cases. Gained and lost count switches into and out of the latest answer. The last two outcomes compare answering with and without evidence at the later checkpoint. An exact answer can come from copying.

| Steps | Reader | Latest before | Latest after | Gained | Lost | Stale after | Exact | Removed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10882-11394 | F1 | 19 | 20 | 1 | 0 | 20 | 40 | 0 |
| 10882-11394 | F2 | 23 | 26 | 4 | 1 | 14 | 40 | 0 |
| 10882-11394 | H1 | 26 | 33 | 8 | 1 | 7 | 40 | 0 |
| 10882-11394 | H2 | 33 | 34 | 2 | 1 | 6 | 40 | 0 |

All estimates use one seed and repeatedly inspected constructed development data. Time, learning rate, data and training width changed together.
