# Comparing two retrieved pages

Six generated CPU fits share 58,851 starting parameters, seed 42 and 192 updates. P1 uses one state transition and P2 uses two. The copy head stays off.

## Does P2 Product solve more four-record layouts?

Each of 12 layouts requires all 16 answers. Greedy scoring uses the entire vocabulary. Strict scoring requires all binary signs to be correct, with ties counted as failures.

| Rule | P2 Sum | P2 Squares | P2 Product | More than both? | Product alone in P2 | P1 Product | More than P1 Product? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| greedy | 0 | 0 | 0 | no | 0 | 0 | no |
| strict | 0 | 0 | 0 | no | 0 | 0 | no |

No intact reader solved a full layout by greedy decoding. The mechanism remains unresolved even if two-record answers improve.

## Four-record results at 1,280 tokens

A fixed query crosses four assignments. A fixed archive crosses four queries. The last column summarizes the 12 minimum signed margins as minimum, mean and maximum. Hits count intact reads selecting both requested pages. Misses remain in every score.

Residual off removes only the new term at fitted weights. For modified P2, the feedback check restores that term and disables state feedback. Original fits are separate.

| Fit | Pass | Correct /192 | NLL | Hits /192 | Fixed queries /48 | Fixed archives /48 | Greedy /12 | Strict /12 | Layout minima |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1 original | intact | 96 | 0.6932060 | 192 | 0 | 0 | 0 | 0 | -0.01732, -0.01668, -0.01613 |
| P1 original | no memory | 96 | 0.6932093 | — | 0 | 0 | 0 | 0 | -0.018, -0.01732, -0.01676 |
| P1 sum | intact | 96 | 0.6932023 | 192 | 0 | 0 | 0 | 0 | -0.0161, -0.01554, -0.01504 |
| P1 sum | no memory | 96 | 0.6932043 | — | 0 | 0 | 0 | 0 | -0.01651, -0.01592, -0.01539 |
| P1 sum | residual off | 96 | 0.6932023 | — | 0 | 0 | 0 | 0 | -0.0161, -0.01554, -0.01504 |
| P1 squares | intact | 96 | 0.6932046 | 192 | 0 | 0 | 0 | 0 | -0.01654, -0.01602, -0.01556 |
| P1 squares | no memory | 96 | 0.6932059 | — | 0 | 0 | 0 | 0 | -0.01685, -0.01628, -0.01575 |
| P1 squares | residual off | 96 | 0.6932046 | — | 0 | 0 | 0 | 0 | -0.01654, -0.01602, -0.01556 |
| P1 product | intact | 96 | 0.6931882 | 192 | 0 | 0 | 0 | 0 | -0.01195, -0.01133, -0.0108 |
| P1 product | no memory | 96 | 0.6931890 | — | 0 | 0 | 0 | 0 | -0.01221, -0.01151, -0.01091 |
| P1 product | residual off | 96 | 0.6931882 | — | 0 | 0 | 0 | 0 | -0.01195, -0.01133, -0.0108 |
| P2 original | intact | 96 | 0.6932120 | 192 | 0 | 0 | 0 | 0 | -0.01876, -0.01808, -0.01751 |
| P2 original | no memory | 96 | 0.6932143 | — | 0 | 0 | 0 | 0 | -0.01924, -0.01851, -0.0179 |
| P2 sum | intact | 96 | 0.6932030 | 192 | 0 | 0 | 0 | 0 | -0.01627, -0.01567, -0.01514 |
| P2 sum | no memory | 96 | 0.6932043 | — | 0 | 0 | 0 | 0 | -0.01655, -0.01591, -0.01535 |
| P2 sum | residual off | 96 | 0.6932030 | — | 0 | 0 | 0 | 0 | -0.01627, -0.01567, -0.01514 |
| P2 sum | no feedback | 96 | 0.6932030 | — | 0 | 0 | 0 | 0 | -0.01628, -0.01568, -0.01514 |
| P2 squares | intact | 96 | 0.6932062 | 192 | 0 | 0 | 0 | 0 | -0.01693, -0.01641, -0.01594 |
| P2 squares | no memory | 96 | 0.6932075 | — | 0 | 0 | 0 | 0 | -0.01723, -0.01667, -0.01615 |
| P2 squares | residual off | 96 | 0.6932062 | — | 0 | 0 | 0 | 0 | -0.01693, -0.01641, -0.01594 |
| P2 squares | no feedback | 96 | 0.6932062 | — | 0 | 0 | 0 | 0 | -0.01693, -0.01642, -0.01594 |
| P2 product | intact | 96 | 0.6932571 | 192 | 0 | 0 | 0 | 0 | -0.02681, -0.02641, -0.02525 |
| P2 product | no memory | 96 | 0.6932584 | — | 0 | 0 | 0 | 0 | -0.02703, -0.02659, -0.02534 |
| P2 product | residual off | 96 | 0.6932570 | — | 0 | 0 | 0 | 0 | -0.02679, -0.02639, -0.02523 |
| P2 product | no feedback | 96 | 0.6932572 | — | 0 | 0 | 0 | 0 | -0.02681, -0.02641, -0.02525 |

<details><summary>Matched differences across all 12 layouts</summary>

Counts give both successful, left only, right only and neither. Differences subtract the right condition from the left. Both original readers had zero successes by either rule, so each original comparison has a known pairing. These counts are descriptive.

| Contrast | Greedy | Strict | Δ correct | Δ NLL |
| --- | --- | --- | --- | --- |
| P1 product - P1 sum | 0/0/0/12 | 0/0/0/12 | +0 | -1.4103e-05 |
| P1 product - P1 squares | 0/0/0/12 | 0/0/0/12 | +0 | -1.6414e-05 |
| P1 squares - P1 sum | 0/0/0/12 | 0/0/0/12 | +0 | +2.3109e-06 |
| P2 product - P2 sum | 0/0/0/12 | 0/0/0/12 | +0 | +5.4164e-05 |
| P2 product - P2 squares | 0/0/0/12 | 0/0/0/12 | +0 | +5.0941e-05 |
| P2 squares - P2 sum | 0/0/0/12 | 0/0/0/12 | +0 | +3.223e-06 |
| P2 sum - P1 sum | 0/0/0/12 | 0/0/0/12 | +0 | +6.7273e-07 |
| P2 squares - P1 squares | 0/0/0/12 | 0/0/0/12 | +0 | +1.5848e-06 |
| P2 product - P1 product | 0/0/0/12 | 0/0/0/12 | +0 | +6.894e-05 |
| P2 original - P1 original | 0/0/0/12 | 0/0/0/12 | +0 | +5.9931e-06 |
| P1 sum - no memory | 0/0/0/12 | 0/0/0/12 | +0 | -1.9874e-06 |
| P1 sum - residual off | 0/0/0/12 | 0/0/0/12 | +0 | +1.6764e-08 |
| P1 squares - no memory | 0/0/0/12 | 0/0/0/12 | +0 | -1.2834e-06 |
| P1 squares - residual off | 0/0/0/12 | 0/0/0/12 | +0 | -1.5522e-08 |
| P1 product - no memory | 0/0/0/12 | 0/0/0/12 | +0 | -8.4409e-07 |
| P1 product - residual off | 0/0/0/12 | 0/0/0/12 | +0 | -9.0028e-09 |
| P2 sum - no memory | 0/0/0/12 | 0/0/0/12 | +0 | -1.3023e-06 |
| P2 sum - residual off | 0/0/0/12 | 0/0/0/12 | +0 | +1.8006e-08 |
| P2 sum - no feedback | 0/0/0/12 | 0/0/0/12 | +0 | +1.5212e-08 |
| P2 squares - no memory | 0/0/0/12 | 0/0/0/12 | +0 | -1.3414e-06 |
| P2 squares - residual off | 0/0/0/12 | 0/0/0/12 | +0 | +1.7695e-08 |
| P2 squares - no feedback | 0/0/0/12 | 0/0/0/12 | +0 | +1.2418e-09 |
| P2 product - no memory | 0/0/0/12 | 0/0/0/12 | +0 | -1.2564e-06 |
| P2 product - residual off | 0/0/0/12 | 0/0/0/12 | +0 | +1.8657e-07 |
| P2 product - no feedback | 0/0/0/12 | 0/0/0/12 | +0 | -2.0179e-08 |
| P1 original - no memory | 0/0/0/12 | 0/0/0/12 | +0 | -3.2783e-06 |
| P2 original - no memory | 0/0/0/12 | 0/0/0/12 | +0 | -2.2895e-06 |
| P1 sum - P1 original | 0/0/0/12 | 0/0/0/12 | +0 | -3.716e-06 |
| P1 squares - P1 original | 0/0/0/12 | 0/0/0/12 | +0 | -1.4051e-06 |
| P1 product - P1 original | 0/0/0/12 | 0/0/0/12 | +0 | -1.7819e-05 |
| P2 sum - P2 original | 0/0/0/12 | 0/0/0/12 | +0 | -9.0363e-06 |
| P2 squares - P2 original | 0/0/0/12 | 0/0/0/12 | +0 | -5.8133e-06 |
| P2 product - P2 original | 0/0/0/12 | 0/0/0/12 | +0 | +4.5128e-05 |

</details>

## Two-record results

Each count group gives correct answers out of 96, then complete greedy and strict quartets out of 24. Hits give both pages selected out of 96 at each length.

| Fit | Pass | 640 counts | NLL | Signed margin | 1,280 counts | NLL | Signed margin | Hits at 640 and 1,280 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1 original | intact | 48, 0, 0 | 0.6932053 | 9.9341e-09 | 48, 0, 0 | 0.6932052 | -3.9736e-08 | 96, 96 |
| P1 original | no linear | 48, 0, 0 | 0.6932057 | 6.4572e-08 | 48, 0, 0 | 0.6932052 | 2.9802e-08 | — |
| P1 original | no sparse | 48, 0, 0 | 0.6932088 | 4.9671e-09 | 48, 0, 0 | 0.6932087 | 9.9341e-09 | — |
| P1 original | no memory | 48, 0, 0 | 0.6932084 | 0 | 48, 0, 0 | 0.6932084 | 0 | — |
| P1 sum | intact | 48, 0, 0 | 0.6932018 | 9.9341e-09 | 48, 0, 0 | 0.6932017 | 4.9671e-09 | 96, 96 |
| P1 sum | no linear | 48, 0, 0 | 0.6932011 | -4.4703e-08 | 48, 0, 0 | 0.6932011 | 1.9868e-08 | — |
| P1 sum | no sparse | 48, 0, 0 | 0.6932034 | 9.9341e-09 | 48, 0, 0 | 0.6932035 | -9.4374e-08 | — |
| P1 sum | no memory | 48, 0, 0 | 0.6932037 | 0 | 48, 0, 0 | 0.6932037 | 0 | — |
| P1 sum | residual off | 48, 0, 0 | 0.6932017 | 1.9868e-08 | 48, 0, 0 | 0.6932017 | 8.444e-08 | — |
| P1 squares | intact | 48, 0, 0 | 0.6932040 | 1.4901e-08 | 48, 0, 0 | 0.6932040 | 0 | 96, 96 |
| P1 squares | no linear | 48, 0, 0 | 0.6932031 | -4.4703e-08 | 48, 0, 0 | 0.6932031 | -9.9341e-08 | — |
| P1 squares | no sparse | 48, 0, 0 | 0.6932056 | -9.4374e-08 | 48, 0, 0 | 0.6932055 | 0 | — |
| P1 squares | no memory | 48, 0, 0 | 0.6932053 | 0 | 48, 0, 0 | 0.6932053 | 0 | — |
| P1 squares | residual off | 48, 0, 0 | 0.6932040 | 9.4374e-08 | 48, 0, 0 | 0.6932040 | -2.9802e-08 | — |
| P1 product | intact | 48, 0, 0 | 0.6931877 | -3.9736e-08 | 48, 0, 0 | 0.6931877 | 9.9341e-09 | 96, 96 |
| P1 product | no linear | 48, 0, 0 | 0.6931869 | -3.9736e-08 | 48, 0, 0 | 0.6931868 | 1.3411e-07 | — |
| P1 product | no sparse | 48, 0, 0 | 0.6931890 | -5.4638e-08 | 48, 0, 0 | 0.6931890 | -3.9736e-08 | — |
| P1 product | no memory | 48, 0, 0 | 0.6931885 | 0 | 48, 0, 0 | 0.6931885 | 0 | — |
| P1 product | residual off | 48, 0, 0 | 0.6931877 | -5.4638e-08 | 48, 0, 0 | 0.6931877 | 8.444e-08 | — |
| P2 original | intact | 48, 0, 0 | 0.6932112 | -9.9341e-09 | 48, 0, 0 | 0.6932111 | 1.9868e-08 | 96, 96 |
| P2 original | no linear | 48, 0, 0 | 0.6932113 | -1.4901e-08 | 48, 0, 0 | 0.6932109 | 2.4835e-08 | — |
| P2 original | no sparse | 48, 0, 0 | 0.6932141 | 2.9802e-08 | 48, 0, 0 | 0.6932141 | -9.9341e-08 | — |
| P2 original | no memory | 48, 0, 0 | 0.6932133 | 0 | 48, 0, 0 | 0.6932133 | 0 | — |
| P2 original | no feedback | 48, 0, 0 | 0.6932112 | 1.9868e-08 | 48, 0, 0 | 0.6932111 | 7.9473e-08 | — |
| P2 sum | intact | 48, 0, 0 | 0.6932024 | -1.9868e-08 | 48, 0, 0 | 0.6932024 | -5.4638e-08 | 96, 96 |
| P2 sum | no linear | 48, 0, 0 | 0.6932016 | 4.9671e-08 | 48, 0, 0 | 0.6932015 | 3.4769e-08 | — |
| P2 sum | no sparse | 48, 0, 0 | 0.6932036 | -4.9671e-09 | 48, 0, 0 | 0.6932037 | -9.9341e-09 | — |
| P2 sum | no memory | 48, 0, 0 | 0.6932037 | 0 | 48, 0, 0 | 0.6932037 | 0 | — |
| P2 sum | no feedback | 48, 0, 0 | 0.6932024 | -9.9341e-09 | 48, 0, 0 | 0.6932024 | 3.9736e-08 | — |
| P2 sum | residual off | 48, 0, 0 | 0.6932024 | 0 | 48, 0, 0 | 0.6932023 | 4.4703e-08 | — |
| P2 squares | intact | 48, 0, 0 | 0.6932056 | -2.9802e-08 | 48, 0, 0 | 0.6932056 | 1.0431e-07 | 96, 96 |
| P2 squares | no linear | 48, 0, 0 | 0.6932048 | 4.4703e-08 | 48, 0, 0 | 0.6932048 | -1.9868e-08 | — |
| P2 squares | no sparse | 48, 0, 0 | 0.6932073 | -9.9341e-09 | 48, 0, 0 | 0.6932073 | -5.4638e-08 | — |
| P2 squares | no memory | 48, 0, 0 | 0.6932069 | 0 | 48, 0, 0 | 0.6932069 | 0 | — |
| P2 squares | no feedback | 48, 0, 0 | 0.6932056 | -1.4901e-08 | 48, 0, 0 | 0.6932056 | 2.4835e-08 | — |
| P2 squares | residual off | 48, 0, 0 | 0.6932056 | 2.4835e-08 | 48, 0, 0 | 0.6932056 | 1.4901e-08 | — |
| P2 product | intact | 48, 0, 0 | 0.6932585 | 6.9539e-08 | 48, 0, 0 | 0.6932586 | -4.9671e-08 | 96, 96 |
| P2 product | no linear | 48, 0, 0 | 0.6932619 | 3.9736e-08 | 48, 0, 0 | 0.6932621 | 2.4835e-08 | — |
| P2 product | no sparse | 48, 0, 0 | 0.6932557 | -1.1424e-07 | 48, 0, 0 | 0.6932557 | -6.9539e-08 | — |
| P2 product | no memory | 48, 0, 0 | 0.6932600 | 0 | 48, 0, 0 | 0.6932600 | 0 | — |
| P2 product | no feedback | 48, 0, 0 | 0.6932586 | -1.9868e-08 | 48, 0, 0 | 0.6932586 | 4.4703e-08 | — |
| P2 product | residual off | 48, 0, 0 | 0.6932584 | -4.9671e-09 | 48, 0, 0 | 0.6932585 | -4.9671e-08 | — |

<details><summary>Paired differences across all 24 families</summary>

Pointwise 95% intervals resample 24 whole families 10,000 times at seed 42. They describe case variation conditional on seed 42. The aggregate also contains intervals for complete quartets and signed margins. Differences between new fits and originals have no interval because the original family scores are unavailable.

| Contrast | 640 Δ accuracy | 640 Δ NLL | 1,280 Δ accuracy | 1,280 Δ NLL |
| --- | --- | --- | --- | --- |
| P1 product - P1 sum | +0 [0, 0] | -1.402e-05 [-1.413e-05, -1.39e-05] | +0 [0, 0] | -1.403e-05 [-1.414e-05, -1.393e-05] |
| P1 product - P1 squares | +0 [0, 0] | -1.63e-05 [-1.641e-05, -1.618e-05] | +0 [0, 0] | -1.632e-05 [-1.645e-05, -1.619e-05] |
| P1 squares - P1 sum | +0 [0, 0] | +2.28e-06 [2.213e-06, 2.346e-06] | +0 [0, 0] | +2.292e-06 [2.217e-06, 2.366e-06] |
| P2 product - P2 sum | +0 [0, 0] | +5.613e-05 [5.428e-05, 5.773e-05] | +0 [0, 0] | +5.622e-05 [5.437e-05, 5.781e-05] |
| P2 product - P2 squares | +0 [0, 0] | +5.289e-05 [5.103e-05, 5.449e-05] | +0 [0, 0] | +5.306e-05 [5.122e-05, 5.465e-05] |
| P2 squares - P2 sum | +0 [0, 0] | +3.247e-06 [3.156e-06, 3.333e-06] | +0 [0, 0] | +3.163e-06 [3.086e-06, 3.239e-06] |
| P2 sum - P1 sum | +0 [0, 0] | +6.271e-07 [5.445e-07, 7.134e-07] | +0 [0, 0] | +6.457e-07 [5.507e-07, 7.438e-07] |
| P2 squares - P1 squares | +0 [0, 0] | +1.593e-06 [1.522e-06, 1.663e-06] | +0 [0, 0] | +1.517e-06 [1.438e-06, 1.594e-06] |
| P2 product - P1 product | +0 [0, 0] | +7.078e-05 [6.902e-05, 7.228e-05] | +0 [0, 0] | +7.09e-05 [6.916e-05, 7.239e-05] |
| P2 original - P1 original | +0 [0, 0] | +5.879e-06 [5.762e-06, 5.998e-06] | +0 [0, 0] | +5.879e-06 [5.785e-06, 5.98e-06] |
| P1 sum - no linear | +0 [0, 0] | +6.103e-07 [5.172e-07, 7.078e-07] | +0 [0, 0] | +6.693e-07 [5.433e-07, 7.842e-07] |
| P1 sum - no sparse | +0 [0, 0] | -1.696e-06 [-1.784e-06, -1.614e-06] | +0 [0, 0] | -1.747e-06 [-1.825e-06, -1.667e-06] |
| P1 sum - no memory | +0 [0, 0] | -1.974e-06 [-2.019e-06, -1.926e-06] | +0 [0, 0] | -1.984e-06 [-2.053e-06, -1.92e-06] |
| P1 sum - residual off | +0 [0, 0] | +6.209e-09 [-5.215e-08, 6.519e-08] | +0 [0, 0] | +4.098e-08 [-3.912e-08, 1.236e-07] |
| P1 squares - no linear | +0 [0, 0] | +9.245e-07 [8.45e-07, 1.009e-06] | +0 [0, 0] | +9.195e-07 [8.171e-07, 1.02e-06] |
| P1 squares - no sparse | +0 [0, 0] | -1.527e-06 [-1.58e-06, -1.476e-06] | +0 [0, 0] | -1.486e-06 [-1.566e-06, -1.404e-06] |
| P1 squares - no memory | +0 [0, 0] | -1.221e-06 [-1.29e-06, -1.152e-06] | +0 [0, 0] | -1.222e-06 [-1.288e-06, -1.155e-06] |
| P1 squares - residual off | +0 [0, 0] | +4.595e-08 [-1.119e-08, 1.012e-07] | +0 [0, 0] | -1.242e-08 [-8.196e-08, 5.34e-08] |
| P1 product - no linear | +0 [0, 0] | +8.463e-07 [7.773e-07, 9.115e-07] | +0 [0, 0] | +9.493e-07 [8.761e-07, 1.019e-06] |
| P1 product - no sparse | +0 [0, 0] | -1.298e-06 [-1.366e-06, -1.226e-06] | +0 [0, 0] | -1.313e-06 [-1.361e-06, -1.26e-06] |
| P1 product - no memory | +0 [0, 0] | -7.674e-07 [-8.295e-07, -7.028e-07] | +0 [0, 0] | -7.904e-07 [-8.562e-07, -7.277e-07] |
| P1 product - residual off | +0 [0, 0] | -6.83e-09 [-6.955e-08, 5.712e-08] | +0 [0, 0] | +2.918e-08 [-2.484e-08, 8.32e-08] |
| P2 sum - no linear | +0 [0, 0] | +7.854e-07 [6.861e-07, 8.885e-07] | +0 [0, 0] | +8.487e-07 [7.612e-07, 9.382e-07] |
| P2 sum - no sparse | +0 [0, 0] | -1.26e-06 [-1.326e-06, -1.183e-06] | +0 [0, 0] | -1.272e-06 [-1.358e-06, -1.188e-06] |
| P2 sum - no memory | +0 [0, 0] | -1.297e-06 [-1.362e-06, -1.231e-06] | +0 [0, 0] | -1.293e-06 [-1.354e-06, -1.236e-06] |
| P2 sum - no feedback | +0 [0, 0] | -2.67e-08 [-9.499e-08, 3.789e-08] | +0 [0, 0] | +1.118e-08 [-7.078e-08, 9.066e-08] |
| P2 sum - residual off | +0 [0, 0] | +1.676e-08 [-4.408e-08, 8.754e-08] | +0 [0, 0] | +4.719e-08 [-2.421e-08, 1.142e-07] |
| P2 squares - no linear | +0 [0, 0] | +7.947e-07 [7.022e-07, 8.854e-07] | +0 [0, 0] | +7.196e-07 [6.203e-07, 8.121e-07] |
| P2 squares - no sparse | +0 [0, 0] | -1.651e-06 [-1.747e-06, -1.557e-06] | +0 [0, 0] | -1.749e-06 [-1.828e-06, -1.67e-06] |
| P2 squares - no memory | +0 [0, 0] | -1.272e-06 [-1.324e-06, -1.219e-06] | +0 [0, 0] | -1.354e-06 [-1.417e-06, -1.291e-06] |
| P2 squares - no feedback | +0 [0, 0] | +4.967e-09 [-5.526e-08, 6.519e-08] | +0 [0, 0] | -4.905e-08 [-1.285e-07, 2.235e-08] |
| P2 squares - residual off | +0 [0, 0] | +2.608e-08 [-4.47e-08, 1.055e-07] | +0 [0, 0] | -3.849e-08 [-1.062e-07, 2.98e-08] |
| P2 product - no linear | +0 [0, 0] | -3.412e-06 [-3.584e-06, -3.223e-06] | +0 [0, 0] | -3.45e-06 [-3.63e-06, -3.247e-06] |
| P2 product - no sparse | +0 [0, 0] | +2.818e-06 [2.664e-06, 2.959e-06] | +0 [0, 0] | +2.922e-06 [2.752e-06, 3.065e-06] |
| P2 product - no memory | +0 [0, 0] | -1.476e-06 [-1.596e-06, -1.348e-06] | +0 [0, 0] | -1.38e-06 [-1.511e-06, -1.242e-06] |
| P2 product - no feedback | +0 [0, 0] | -4.346e-08 [-1.254e-07, 4.595e-08] | +0 [0, 0] | +5.898e-08 [-2.421e-08, 1.385e-07] |
| P2 product - residual off | +0 [0, 0] | +1.068e-07 [5.588e-09, 2.123e-07] | +0 [0, 0] | +1.558e-07 [9.003e-08, 2.241e-07] |
| P1 original - no linear | +0 [0, 0] | -3.44e-07 [-4.309e-07, -2.663e-07] | +0 [0, 0] | -9.313e-09 [-1.018e-07, 8.259e-08] |
| P1 original - no sparse | +0 [0, 0] | -3.411e-06 [-3.497e-06, -3.323e-06] | +0 [0, 0] | -3.53e-06 [-3.623e-06, -3.435e-06] |
| P1 original - no memory | +0 [0, 0] | -3.1e-06 [-3.163e-06, -3.037e-06] | +0 [0, 0] | -3.255e-06 [-3.316e-06, -3.191e-06] |
| P2 original - no linear | +0 [0, 0] | -1.031e-07 [-1.9e-07, -2.794e-08] | +0 [0, 0] | +1.894e-07 [7.637e-08, 3.011e-07] |
| P2 original - no sparse | +0 [0, 0] | -2.86e-06 [-2.926e-06, -2.793e-06] | +0 [0, 0] | -3.045e-06 [-3.108e-06, -2.983e-06] |
| P2 original - no memory | +0 [0, 0] | -2.074e-06 [-2.153e-06, -2.002e-06] | +0 [0, 0] | -2.236e-06 [-2.307e-06, -2.166e-06] |
| P2 original - no feedback | +0 [0, 0] | -1.118e-08 [-6.395e-08, 3.787e-08] | +0 [0, 0] | +1.863e-09 [-6.209e-08, 6.147e-08] |

</details>

## Fit diagnostics

| Fit | Training misses /768 | Clipped /192 | Mean NLL on final 32 updates | Largest control error |
| --- | --- | --- | --- | --- |
| P1 original | 0 | 42 | 0.6931960 | 0 |
| P1 sum | 0 | 43 | 0.6931964 | 0 |
| P1 squares | 0 | 43 | 0.6931960 | 0 |
| P1 product | 0 | 41 | 0.6931940 | 0 |
| P2 original | 0 | 42 | 0.6931972 | 0 |
| P2 sum | 0 | 43 | 0.6931966 | 0 |
| P2 squares | 0 | 43 | 0.6931963 | 0 |
| P2 product | 0 | 41 | 0.6931916 | 0 |

This single-seed exercise reuses generated layouts with known keys and matched offsets. It cannot establish language quality, general reasoning, 524K behavior or speed. It gives no production training credit.

Original aggregate SHA256 `2827792843bd9872afb74029e14b6ff00f64bc0f401a0195486b967bc580ee5c`.
