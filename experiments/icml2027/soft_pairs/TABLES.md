# Coupling two retrieved pages for next-token prediction

[Registered design](DESIGN.md) · [Reproduction](README.md) · [Full aggregate](result.json)

**P2 primary split-offset test — fail.** Joint must have strictly positive lower limits for both loss gains and solve more complete layouts than each separately trained control. P1 repeats the criteria descriptively.

| Student | Native /12 | Marginal /12 | Joint /12 | Both lower limits positive | More complete | Test |
|---|---:|---:|---:|---|---|---|
| P2 | 0 | 0 | 0 | no | no | fail |
| P1 | 0 | 0 | 0 | yes | no | fail |

## Matched fits

NLL uses all 96 vocabulary tokens in nats per answer. Greedy counts top-one wins. Strict counts correct signs against the other answer, with ties failing. Complete requires all 16 greedy answers on a layout. Hits count both requested pages. Every row contributes, even on a miss. Each view reuses the same 12 layouts.

| View | Fit | NLL | Hits /192 | Greedy /192 | Strict /192 | Complete /12 | All strict /12 |
|---|---|---:|---:|---:|---:|---:|---:|
| fresh | P1-native | 0.693194 | 192 | 96 | 96 | 0 | 0 |
| fresh | P1-marginal | 0.693212 | 192 | 96 | 96 | 0 | 0 |
| fresh | P1-joint | 0.693152 | 192 | 96 | 96 | 0 | 0 |
| fresh | P2-native | 0.693197 | 192 | 96 | 96 | 0 | 0 |
| fresh | P2-marginal | 0.693409 | 192 | 96 | 96 | 0 | 0 |
| fresh | P2-joint | 0.693222 | 192 | 96 | 96 | 0 | 0 |
| common | P1-native | 0.693194 | 192 | 96 | 96 | 0 | 0 |
| common | P1-marginal | 0.693212 | 192 | 96 | 96 | 0 | 0 |
| common | P1-joint | 0.693152 | 192 | 96 | 96 | 0 | 0 |
| common | P2-native | 0.693197 | 192 | 96 | 96 | 0 | 0 |
| common | P2-marginal | 0.693409 | 192 | 96 | 96 | 0 | 0 |
| common | P2-joint | 0.693222 | 192 | 96 | 96 | 0 | 0 |
| split | P1-native | 0.693194 | 192 | 96 | 96 | 0 | 0 |
| split | P1-marginal | 0.693212 | 192 | 96 | 96 | 0 | 0 |
| split | P1-joint | 0.693152 | 192 | 96 | 96 | 0 | 0 |
| split | P2-native | 0.693197 | 192 | 96 | 96 | 0 | 0 |
| split | P2-marginal | 0.693409 | 192 | 96 | 96 | 0 | 0 |
| split | P2-joint | 0.693222 | 192 | 96 | 96 | 0 | 0 |
| unseen | P1-native | 0.693194 | 192 | 96 | 96 | 0 | 0 |
| unseen | P1-marginal | 0.693212 | 192 | 96 | 96 | 0 | 0 |
| unseen | P1-joint | 0.693152 | 192 | 96 | 96 | 0 | 0 |
| unseen | P2-native | 0.693197 | 192 | 96 | 96 | 0 | 0 |
| unseen | P2-marginal | 0.693409 | 192 | 96 | 96 | 0 | 0 |
| unseen | P2-joint | 0.693222 | 192 | 96 | 96 | 0 | 0 |
| distractors | P1-native | 0.693194 | 192 | 96 | 96 | 0 | 0 |
| distractors | P1-marginal | 0.693212 | 192 | 96 | 96 | 0 | 0 |
| distractors | P1-joint | 0.693152 | 192 | 96 | 96 | 0 | 0 |
| distractors | P2-native | 0.693197 | 192 | 96 | 96 | 0 | 0 |
| distractors | P2-marginal | 0.693409 | 192 | 96 | 96 | 0 | 0 |
| distractors | P2-joint | 0.693222 | 192 | 96 | 96 | 0 | 0 |

Positive loss gains and extra complete layouts favor the second fit. Signs count layouts with positive, negative or exactly zero loss differences. The last three comparisons per view test P2 against P1 for each branch.

| View | First − second | NLL gain [95%] | Layouts + / − / tied | Extra complete |
|---|---|---:|---:|---:|
| fresh | P1-native − P1-joint | +4.19276e-05 [+4.14239e-05, +4.242e-05] | 12 / 0 / 0 | +0 |
| fresh | P1-marginal − P1-joint | +5.9113e-05 [+5.87493e-05, +5.94187e-05] | 12 / 0 / 0 | +0 |
| fresh | P2-native − P2-joint | -2.59197e-05 [-2.63084e-05, -2.55214e-05] | 0 / 12 / 0 | +0 |
| fresh | P2-marginal − P2-joint | +0.000186551 [+0.000184724, +0.000188441] | 12 / 0 / 0 | +0 |
| fresh | P1-native − P2-native | -2.19498e-06 [-2.27108e-06, -2.12153e-06] | 0 / 12 / 0 | +0 |
| fresh | P1-marginal − P2-marginal | -0.00019748 [-0.000199781, -0.000195337] | 0 / 12 / 0 | +0 |
| fresh | P1-joint − P2-joint | -7.00423e-05 [-7.02632e-05, -6.98152e-05] | 0 / 12 / 0 | +0 |
| common | P1-native − P1-joint | +4.19513e-05 [+4.14373e-05, +4.2465e-05] | 12 / 0 / 0 | +0 |
| common | P1-marginal − P1-joint | +5.9178e-05 [+5.88589e-05, +5.94921e-05] | 12 / 0 / 0 | +0 |
| common | P2-native − P2-joint | -2.59067e-05 [-2.62508e-05, -2.55448e-05] | 0 / 12 / 0 | +0 |
| common | P2-marginal − P2-joint | +0.000186497 [+0.00018465, +0.000188406] | 12 / 0 / 0 | +0 |
| common | P1-native − P2-native | -2.27173e-06 [-2.35424e-06, -2.18398e-06] | 0 / 12 / 0 | +0 |
| common | P1-marginal − P2-marginal | -0.000197448 [-0.000199702, -0.000195332] | 0 / 12 / 0 | +0 |
| common | P1-joint − P2-joint | -7.01297e-05 [-7.03824e-05, -6.98769e-05] | 0 / 12 / 0 | +0 |
| split | P1-native − P1-joint | +4.18595e-05 [+4.13852e-05, +4.23247e-05] | 12 / 0 / 0 | +0 |
| split | P1-marginal − P1-joint | +5.9131e-05 [+5.87756e-05, +5.94523e-05] | 12 / 0 / 0 | +0 |
| split | P2-native − P2-joint | -2.58795e-05 [-2.62674e-05, -2.54786e-05] | 0 / 12 / 0 | +0 |
| split | P2-marginal − P2-joint | +0.000186637 [+0.000184817, +0.000188483] | 12 / 0 / 0 | +0 |
| split | P1-native − P2-native | -2.23914e-06 [-2.31056e-06, -2.1686e-06] | 0 / 12 / 0 | +0 |
| split | P1-marginal − P2-marginal | -0.000197484 [-0.000199764, -0.000195341] | 0 / 12 / 0 | +0 |
| split | P1-joint − P2-joint | -6.99782e-05 [-7.02209e-05, -6.97341e-05] | 0 / 12 / 0 | +0 |
| unseen | P1-native − P1-joint | +4.19434e-05 [+4.14657e-05, +4.24108e-05] | 12 / 0 / 0 | +0 |
| unseen | P1-marginal − P1-joint | +5.92824e-05 [+5.88955e-05, +5.96055e-05] | 12 / 0 / 0 | +0 |
| unseen | P2-native − P2-joint | -2.58264e-05 [-2.61902e-05, -2.54583e-05] | 0 / 12 / 0 | +0 |
| unseen | P2-marginal − P2-joint | +0.000186677 [+0.000184753, +0.000188626] | 12 / 0 / 0 | +0 |
| unseen | P1-native − P2-native | -2.23199e-06 [-2.29813e-06, -2.16274e-06] | 0 / 12 / 0 | +0 |
| unseen | P1-marginal − P2-marginal | -0.000197396 [-0.000199738, -0.000195199] | 0 / 12 / 0 | +0 |
| unseen | P1-joint − P2-joint | -7.00018e-05 [-7.01872e-05, -6.98064e-05] | 0 / 12 / 0 | +0 |
| distractors | P1-native − P1-joint | +4.19304e-05 [+4.14901e-05, +4.23714e-05] | 12 / 0 / 0 | +0 |
| distractors | P1-marginal − P1-joint | +5.9209e-05 [+5.88121e-05, +5.95731e-05] | 12 / 0 / 0 | +0 |
| distractors | P2-native − P2-joint | -2.58785e-05 [-2.62556e-05, -2.5499e-05] | 0 / 12 / 0 | +0 |
| distractors | P2-marginal − P2-joint | +0.000186646 [+0.000184786, +0.000188531] | 12 / 0 / 0 | +0 |
| distractors | P1-native − P2-native | -2.22498e-06 [-2.2756e-06, -2.17477e-06] | 0 / 12 / 0 | +0 |
| distractors | P1-marginal − P2-marginal | -0.000197471 [-0.00019977, -0.000195275] | 0 / 12 / 0 | +0 |
| distractors | P1-joint − P2-joint | -7.00339e-05 [-7.0223e-05, -6.98377e-05] | 0 / 12 / 0 | +0 |

## Fixed-weight interventions on split offsets

Here the comparison is intervention minus intact NLL on the same fitted model. Positive favors intact. Off suppresses only the residual branch. Marginal replaces joint weights by the product of their marginals at inference. No feedback resets the second update to the initial state. No memory disables both history routes. These changes differ from independently training a control.

| Fit | Intervention | NLL | Greedy /192 | Strict /192 | Complete /12 | Intact gain [95%] | Layouts + / − / tied | Extra complete |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| P1-native | no memory | 0.693194 | 96 | 96 | 0 | -3.46622e-07 [-4.07038e-07, -2.89738e-07] | 0 / 12 / 0 | +0 |
| P1-marginal | no memory | 0.741469 | 96 | 96 | 0 | +0.0482577 [+0.0477409, +0.0487757] | 12 / 0 / 0 | +0 |
| P1-marginal | off | 0.737017 | 96 | 96 | 0 | +0.0438054 [+0.0435234, +0.0440876] | 12 / 0 / 0 | +0 |
| P1-joint | no memory | 0.735830 | 96 | 96 | 0 | +0.042678 [+0.0421948, +0.043161] | 12 / 0 / 0 | +0 |
| P1-joint | off | 0.738777 | 96 | 96 | 0 | +0.0456243 [+0.0452749, +0.0459702] | 12 / 0 / 0 | +0 |
| P1-joint | marginal | 0.693152 | 96 | 96 | 0 | -1.24191e-08 [-3.97397e-08, +1.49017e-08] | 4 / 8 / 0 | +0 |
| P2-native | no memory | 0.693195 | 96 | 96 | 0 | -1.0715e-06 [-1.1112e-06, -1.03267e-06] | 0 / 12 / 0 | +0 |
| P2-native | no feedback | 0.693197 | 96 | 96 | 0 | +4.34351e-08 [+1.1306e-08, +7.45186e-08] | 8 / 4 / 0 | +0 |
| P2-marginal | no memory | 0.741462 | 96 | 96 | 0 | +0.048053 [+0.0473414, +0.0487793] | 12 / 0 / 0 | +0 |
| P2-marginal | off | 0.736772 | 96 | 96 | 0 | +0.0433634 [+0.0429582, +0.043776] | 12 / 0 / 0 | +0 |
| P2-marginal | no feedback | 0.693409 | 96 | 96 | 0 | +1.6954e-07 [+7.55169e-08, +2.54045e-07] | 10 / 2 / 0 | +0 |
| P2-joint | no memory | 0.733719 | 96 | 96 | 0 | +0.0404963 [+0.0400934, +0.0408978] | 12 / 0 / 0 | +0 |
| P2-joint | off | 0.737995 | 96 | 96 | 0 | +0.0447723 [+0.0444774, +0.045064] | 12 / 0 / 0 | +0 |
| P2-joint | marginal | 0.693222 | 96 | 96 | 0 | -1.0052e-08 [-5.4698e-08, +3.20214e-08] | 6 / 6 / 0 | +0 |
| P2-joint | no feedback | 0.693222 | 96 | 96 | 0 | -1.20501e-08 [-8.03346e-08, +5.66566e-08] | 6 / 6 / 0 | +0 |

<details>
<summary>Query changes at a fixed archive</summary>

The first two counts require all four answers at a fixed question or archive. Changing one name flips the target and changing two preserves it. Flips count greedy answer changes. Both requires two correct endpoints. Edges overlap.

| Panel | Fit | Question /48 | Archive /48 | One name flips /192 | Both /192 | Two names flips /96 | Both /96 |
|---|---|---:|---:|---:|---:|---:|---:|
| fresh | P1-joint | 0 | 0 | 56 | 28 | 56 | 20 |
| fresh | P1-marginal | 0 | 0 | 0 | 0 | 0 | 48 |
| fresh | P1-native | 0 | 0 | 0 | 0 | 0 | 48 |
| fresh | P2-joint | 0 | 0 | 0 | 0 | 0 | 48 |
| fresh | P2-marginal | 0 | 0 | 0 | 0 | 0 | 48 |
| fresh | P2-native | 0 | 0 | 0 | 0 | 0 | 48 |
| common | P1-joint | 0 | 0 | 56 | 28 | 56 | 20 |
| common | P1-marginal | 0 | 0 | 0 | 0 | 0 | 48 |
| common | P1-native | 0 | 0 | 0 | 0 | 0 | 48 |
| common | P2-joint | 0 | 0 | 0 | 0 | 0 | 48 |
| common | P2-marginal | 0 | 0 | 0 | 0 | 0 | 48 |
| common | P2-native | 0 | 0 | 0 | 0 | 0 | 48 |
| split | P1-joint | 0 | 0 | 56 | 28 | 56 | 20 |
| split | P1-marginal | 0 | 0 | 0 | 0 | 0 | 48 |
| split | P1-native | 0 | 0 | 0 | 0 | 0 | 48 |
| split | P2-joint | 0 | 0 | 0 | 0 | 0 | 48 |
| split | P2-marginal | 0 | 0 | 0 | 0 | 0 | 48 |
| split | P2-native | 0 | 0 | 0 | 0 | 0 | 48 |
| unseen | P1-joint | 0 | 0 | 56 | 28 | 56 | 20 |
| unseen | P1-marginal | 0 | 0 | 0 | 0 | 0 | 48 |
| unseen | P1-native | 0 | 0 | 0 | 0 | 0 | 48 |
| unseen | P2-joint | 0 | 0 | 0 | 0 | 0 | 48 |
| unseen | P2-marginal | 0 | 0 | 0 | 0 | 0 | 48 |
| unseen | P2-native | 0 | 0 | 0 | 0 | 0 | 48 |
| distractors | P1-joint | 0 | 0 | 56 | 28 | 56 | 20 |
| distractors | P1-marginal | 0 | 0 | 0 | 0 | 0 | 48 |
| distractors | P1-native | 0 | 0 | 0 | 0 | 0 | 48 |
| distractors | P2-joint | 0 | 0 | 0 | 0 | 0 | 48 |
| distractors | P2-marginal | 0 | 0 | 0 | 0 | 0 | 48 |
| distractors | P2-native | 0 | 0 | 0 | 0 | 0 | 48 |
| split, marginal | P1-joint | 0 | 0 | 56 | 28 | 56 | 20 |
| split, no_memory | P1-joint | 0 | 0 | 0 | 0 | 0 | 48 |
| split, off | P1-joint | 0 | 0 | 0 | 0 | 0 | 48 |
| split, no_memory | P1-marginal | 0 | 0 | 0 | 0 | 0 | 48 |
| split, off | P1-marginal | 0 | 0 | 0 | 0 | 0 | 48 |
| split, no_memory | P1-native | 0 | 0 | 0 | 0 | 0 | 48 |
| split, marginal | P2-joint | 0 | 0 | 0 | 0 | 0 | 48 |
| split, no_feedback | P2-joint | 0 | 0 | 0 | 0 | 0 | 48 |
| split, no_memory | P2-joint | 0 | 0 | 0 | 0 | 0 | 48 |
| split, off | P2-joint | 0 | 0 | 0 | 0 | 0 | 48 |
| split, no_feedback | P2-marginal | 0 | 0 | 0 | 0 | 0 | 48 |
| split, no_memory | P2-marginal | 0 | 0 | 0 | 0 | 0 | 48 |
| split, off | P2-marginal | 0 | 0 | 0 | 0 | 0 | 48 |
| split, no_feedback | P2-native | 0 | 0 | 0 | 0 | 0 | 48 |
| split, no_memory | P2-native | 0 | 0 | 0 | 0 | 0 | 48 |

</details>

## Training and controls

One seed, 192 AdamW updates and 768 generated training answers per fit. NLL columns average successive 32-update blocks. Clipped counts gradient norms above one.

| Fit | Parameters | Extra | Misses /768 | Clipped | 1–32 | 33–64 | 65–96 | 97–128 | 129–160 | 161–192 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P1-native | 58,851 | 0 | 0 | 41 | 3.31244 | 0.72305 | 0.69360 | 0.69322 | 0.69319 | 0.69319 |
| P1-marginal | 60,131 | 1,280 | 0 | 56 | 2.86186 | 0.70399 | 0.69346 | 0.69317 | 0.69320 | 0.69318 |
| P1-joint | 60,131 | 1,280 | 0 | 54 | 2.84826 | 0.70392 | 0.69346 | 0.69317 | 0.69320 | 0.69319 |
| P2-native | 58,851 | 0 | 0 | 42 | 3.31267 | 0.72320 | 0.69361 | 0.69322 | 0.69320 | 0.69319 |
| P2-marginal | 60,131 | 1,280 | 0 | 55 | 2.86095 | 0.70397 | 0.69346 | 0.69317 | 0.69321 | 0.69318 |
| P2-joint | 60,131 | 1,280 | 0 | 54 | 2.84674 | 0.70393 | 0.69346 | 0.69317 | 0.69320 | 0.69319 |

Maximum logit changes were 0 under future mutation and 0 under permutation of the first quartet of each intact panel. With memory removed, the largest within-quartet range was 0 across all split cases. The tolerance was 0.00002.

Intervals are pointwise paired percentiles using the same 10,000 draws of 12 whole layouts with PCG64 seed 42. They omit training variation and multiple comparisons. Familiar values, offset changes, unfamiliar IDs and distractors probe different failure modes on one synthetic template. A joint advantage alone cannot identify a benefit of another transition. These results establish neither a language gain nor a speedup and confer no scaling approval.

Aggregate SHA-256 `1043c7281ae8501086d1724ca424362fc53230bacd79ceaf5c4f3230952874af`
