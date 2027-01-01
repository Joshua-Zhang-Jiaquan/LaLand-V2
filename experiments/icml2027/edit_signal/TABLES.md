# Two remote edits through the P2 reader

[Protocol](DESIGN.md) · [Reproduction](README.md) · [Aggregate](result.json)

**None of the three fitted readers obtained four strict signs on any of the 24 generated backgrounds.** The comparison follows earlier failures. Each fit started from the same weights and used 192 updates at seed 42. All measurements use the same 640-token histories, one CPU thread and no copy head.

## Answer gap

The gap is logit 91 minus logit 90. For assignments 00, 01, 10, 11, the signed interaction adds the first and fourth gaps, subtracts the middle two and divides by four. Positive favors the equality rule. Spread is the population standard deviation within a quartet. Both columns report medians over backgrounds. Strict requires four correct binary signs, with ties counted as failures. This check does not guarantee a correct choice over all 96 tokens.

| Reader | Stage | Signed interaction | Gap spread | Strict /24 |
|---|---|---:|---:|---:|
| Plain P2 | initial | -2.91038e-09 | 1.74967e-06 | 0 |
| Plain P2 | final | +0 | 3.95372e-07 | 0 |
| P2 Product | initial | +2.20025e-08 | 3.80008e-06 | 0 |
| P2 Product | final | +1.19209e-07 | 3.66274e-07 | 0 |
| P2 Product with scaled contrast | initial | +2.20025e-08 | 3.80008e-06 | 0 |
| P2 Product with scaled contrast | final | +0 | 3.66274e-07 | 0 |

## Where the representation changes

Total is activation RMS. Main combines both single-edit effects in quadrature. Joint measures the magnitude of their interaction, so its sign is lost. Parentheses show the median fraction of total RMS. A dash means at least one background had zero total. Each column takes its own median. Dividing the displayed medians or adding their squares need not recover another column.

Selected pages include all 32 historical slots. Edited slots include only their two final positions. Every query-dependent measurement uses the first answer slot. Product adds a comparison of the pooled page vectors. Scaled changes the training objective and retains the same inference model.

### Plain P2

| Point | Initial total | Main (fraction) | Joint (fraction) | Fitted total | Main (fraction) | Joint (fraction) |
|---|---:|---:|---:|---:|---:|---:|
| Selected pages | 0.09932 | 0.01205 (0.121) | 0 (0) | 0.7283 | 0.0007647 (0.00105) | 0 (0) |
| Edited slots | 0.09313 | 0.04821 (0.556) | 0 (0) | 0.724 | 0.003059 (0.00422) | 0 (0) |
| Exact read | 0.03669 | 0.001296 (0.0319) | 1.079e-05 (0.00029) | 0.7276 | 9.009e-05 (0.000124) | 3.801e-08 (5.22e-08) |
| Condition | 1.21 | 0.01689 (0.0142) | 0.000219 (0.000174) | 1.734 | 2.687e-05 (1.55e-05) | 6.796e-08 (3.92e-08) |
| First velocity | 6.852e-05 | 1.175e-06 (0.0156) | 2.852e-08 (0.000332) | 0.00787 | 2.676e-08 (3.4e-06) | 4.758e-10 (6.04e-08) |
| Second velocity | 6.81e-05 | 1.122e-06 (0.0162) | 2.599e-08 (0.00035) | 0.007529 | 2.655e-08 (3.53e-06) | 4.307e-10 (5.71e-08) |
| Correction | 0.003768 | 5.983e-05 (0.0175) | 1.301e-06 (0.000312) | 0.1886 | 2.19e-07 (1.16e-06) | 6.495e-09 (3.44e-08) |
| Corrected plan | 0.888 | 8.547e-05 (0.000103) | 1.3e-06 (1.44e-06) | 1.9 | 3.417e-06 (1.8e-06) | 4.807e-08 (2.53e-08) |
| Decoder hidden | 1 | 0.0001905 (0.000191) | 1.537e-06 (1.54e-06) | 1.134 | 1.594e-06 (1.41e-06) | 4.171e-08 (3.68e-08) |
| 96 logits | 0.01562 | 2.002e-06 (0.000114) | 1.379e-08 (9.01e-07) | 7.277 | 2.994e-07 (4.11e-08) | 1.829e-07 (2.51e-08) |
| Answer gap | 0.01486 | 1.749e-06 (0.00012) | 1.246e-08 (5.18e-07) | 0.01762 | 3.571e-07 (1.99e-05) | 1.192e-07 (6.88e-06) |

### P2 Product

| Point | Initial total | Main (fraction) | Joint (fraction) | Fitted total | Main (fraction) | Joint (fraction) |
|---|---:|---:|---:|---:|---:|---:|
| Selected pages | 0.09932 | 0.01205 (0.121) | 0 (0) | 0.7178 | 0.0003877 (0.00054) | 0 (0) |
| Edited slots | 0.09313 | 0.04821 (0.556) | 0 (0) | 0.7183 | 0.001551 (0.00216) | 0 (0) |
| Exact read | 0.03669 | 0.001296 (0.0319) | 1.079e-05 (0.00029) | 0.7175 | 4.559e-05 (6.35e-05) | 3.432e-08 (4.78e-08) |
| Product before projection | 1.123 | 0.07531 (0.0742) | 0.005519 (0.00482) | 1.184 | 0.0001728 (0.000146) | 4.429e-08 (3.74e-08) |
| Condition | 1.43 | 0.05311 (0.0371) | 0.003774 (0.00268) | 2.236 | 3.878e-05 (1.73e-05) | 7.098e-08 (3.17e-08) |
| First velocity | 8.652e-05 | 3.615e-06 (0.049) | 3.32e-07 (0.00388) | 0.01156 | 6.262e-09 (5.42e-07) | 5.91e-10 (5.11e-08) |
| Second velocity | 8.279e-05 | 3.958e-06 (0.0549) | 3.118e-07 (0.00371) | 0.01163 | 5.059e-09 (4.35e-07) | 4.934e-10 (4.24e-08) |
| Correction | 0.004526 | 0.0002123 (0.0486) | 1.557e-05 (0.00381) | 0.1974 | 2.943e-08 (1.49e-07) | 7.016e-09 (3.55e-08) |
| Corrected plan | 0.8878 | 0.0002188 (0.000252) | 1.557e-05 (1.78e-05) | 1.876 | 7.018e-07 (3.74e-07) | 4.384e-08 (2.33e-08) |
| Decoder hidden | 1 | 0.0002995 (0.0003) | 1.769e-05 (1.77e-05) | 1.134 | 1.562e-06 (1.38e-06) | 4.187e-08 (3.69e-08) |
| 96 logits | 0.01563 | 3.063e-06 (0.000187) | 1.863e-07 (1.28e-05) | 7.277 | 3.492e-07 (4.8e-08) | 1.935e-07 (2.66e-08) |
| Answer gap | 0.01495 | 3.78e-06 (0.000245) | 2.172e-07 (1.74e-05) | 0.02639 | 2.384e-07 (9.09e-06) | 1.192e-07 (4.56e-06) |

### P2 Product with scaled contrast

| Point | Initial total | Main (fraction) | Joint (fraction) | Fitted total | Main (fraction) | Joint (fraction) |
|---|---:|---:|---:|---:|---:|---:|
| Selected pages | 0.09932 | 0.01205 (0.121) | 0 (0) | 0.7448 | 0.0006315 (0.000848) | 0 (0) |
| Edited slots | 0.09313 | 0.04821 (0.556) | 0 (0) | 0.7427 | 0.002526 (0.0034) | 0 (0) |
| Exact read | 0.03669 | 0.001296 (0.0319) | 1.079e-05 (0.00029) | 0.7444 | 7.437e-05 (9.98e-05) | 3.685e-08 (4.95e-08) |
| Product before projection | 1.123 | 0.07531 (0.0742) | 0.005519 (0.00482) | 1.251 | 0.0001938 (0.000155) | 5.873e-08 (4.7e-08) |
| Condition | 1.43 | 0.05311 (0.0371) | 0.003774 (0.00268) | 2.528 | 5.752e-05 (2.27e-05) | 7.137e-08 (2.82e-08) |
| First velocity | 8.652e-05 | 3.615e-06 (0.049) | 3.32e-07 (0.00388) | 0.01269 | 1.121e-08 (8.82e-07) | 7.114e-10 (5.61e-08) |
| Second velocity | 8.279e-05 | 3.958e-06 (0.0549) | 3.118e-07 (0.00371) | 0.01284 | 1.015e-08 (7.91e-07) | 8.136e-10 (6.34e-08) |
| Correction | 0.004526 | 0.0002123 (0.0486) | 1.557e-05 (0.00381) | 0.1869 | 3.028e-08 (1.62e-07) | 7.017e-09 (3.76e-08) |
| Corrected plan | 0.8878 | 0.0002188 (0.000252) | 1.557e-05 (1.78e-05) | 1.886 | 2.641e-06 (1.4e-06) | 4.999e-08 (2.65e-08) |
| Decoder hidden | 1 | 0.0002995 (0.0003) | 1.769e-05 (1.77e-05) | 1.135 | 2.453e-06 (2.16e-06) | 4.107e-08 (3.62e-08) |
| 96 logits | 0.01563 | 3.063e-06 (0.000187) | 1.863e-07 (1.28e-05) | 7.276 | 3.405e-07 (4.68e-08) | 2.415e-07 (3.32e-08) |
| Answer gap | 0.01495 | 3.78e-06 (0.000245) | 2.172e-07 (1.74e-05) | 0.01565 | 2.384e-07 (1.55e-05) | 1.192e-07 (7.63e-06) |

## Interpretation limits

The local writer sees at most 255 preceding tokens. Each edit is at the end of a selected page, so only two of 32 historical slots change. Averaging over all slots reduces main RMS fourfold by construction. The capture uses FP32 activations and FP64 contrasts. Tiny interactions can reflect rounding. A small intermediate signal can be amplified later.

The capture checked the fitted weights, objectives, page selections, repeated condition and instrumented logits. This report binds those summaries and checks aggregate consistency. Medians cannot reconstruct individual responses, show causal necessity or support claims about language quality and longer contexts.

Aggregate SHA-256 `a760924dfc771610609d64a5d47a9e19310c3f3383597b90c8a180eff8bd79b8`
