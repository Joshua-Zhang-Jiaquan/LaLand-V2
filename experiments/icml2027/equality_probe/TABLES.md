# Can a short predictive loop compare two retrieved bits?

[Design](DESIGN.md) · [Fixed counts and competing records](BINDING.md) · [Implementation and limitations](README.md)

Each reader has 58,851 parameters including the unused pointer. It received 192 generated four-row batches with a single supervised token per row. The four fits start from identical parameters. P starts each prediction at zero. D starts at Gaussian noise and uses DDIM. The digit is the count of state transitions. All runs use one CPU thread, FP32 and training seed 42.

## Training loss by successive blocks of 32 updates

| Arm | 1–32 | 33–64 | 65–96 | 97–128 | 129–160 | 161–192 | Clipped updates | Retrieval misses / 768 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 | 3.3112 | 0.7229 | 0.6936 | 0.6932 | 0.6932 | 0.6932 | 42 | 0 |
| P2 | 3.3114 | 0.7230 | 0.6936 | 0.6932 | 0.6932 | 0.6932 | 42 | 0 |
| D1 | 3.3114 | 0.7233 | 0.6936 | 0.6932 | 0.6932 | 0.6932 | 43 | 0 |
| D2 | 3.3224 | 0.7247 | 0.6936 | 0.6932 | 0.6932 | 0.6932 | 43 | 0 |

## New backgrounds

Hits require both edited page addresses. Greedy uses all 96 logits. A family passes Greedy 4/4 when all four answers are exact and Signs 4/4 when all four binary comparisons are strictly correct. Mean signed margin measures the interaction of the two values. A larger margin favors the equality rule. NLL is in nats per predicted answer token.

### 640 prefix positions

| Reader | Condition | Both pages / 96 | NLL | Greedy / 96 | Greedy 4/4 / 24 | Signs 4/4 / 24 | Margin |
|---|---|---:|---:|---:|---:|---:|---:|
| P1 | Intact | 96 | 0.69321 | 48 | 0 | 0 | +9.93e-09 |
| P1 | Linear off | — | 0.69321 | 48 | 0 | 0 | +6.46e-08 |
| P1 | Sparse off | — | 0.69321 | 48 | 0 | 0 | +4.97e-09 |
| P1 | Neither | — | 0.69321 | 48 | 0 | 0 | +0 |
| P2 | Intact | 96 | 0.69321 | 48 | 0 | 0 | -9.93e-09 |
| P2 | Linear off | — | 0.69321 | 48 | 0 | 0 | -1.49e-08 |
| P2 | Sparse off | — | 0.69321 | 48 | 0 | 0 | +2.98e-08 |
| P2 | Neither | — | 0.69321 | 48 | 0 | 0 | +0 |
| P2 | Feedback off | — | 0.69321 | 48 | 0 | 0 | +1.99e-08 |
| D1 | Intact | 96 | 0.69320 | 48 | 0 | 0 | +1.49e-08 |
| D1 | Linear off | — | 0.69320 | 48 | 0 | 0 | +5.96e-08 |
| D1 | Sparse off | — | 0.69320 | 48 | 0 | 0 | -1.09e-07 |
| D1 | Neither | — | 0.69320 | 48 | 0 | 0 | +0 |
| D2 | Intact | 96 | 0.69320 | 48 | 0 | 0 | -1.49e-08 |
| D2 | Linear off | — | 0.69320 | 48 | 0 | 0 | +2.48e-08 |
| D2 | Sparse off | — | 0.69320 | 48 | 0 | 0 | +9.93e-09 |
| D2 | Neither | — | 0.69320 | 48 | 0 | 0 | +0 |
| D2 | Feedback off | — | 0.69320 | 48 | 0 | 0 | +9.44e-08 |

### 1,280 prefix positions

| Reader | Condition | Both pages / 96 | NLL | Greedy / 96 | Greedy 4/4 / 24 | Signs 4/4 / 24 | Margin |
|---|---|---:|---:|---:|---:|---:|---:|
| P1 | Intact | 96 | 0.69321 | 48 | 0 | 0 | -3.97e-08 |
| P1 | Linear off | — | 0.69321 | 48 | 0 | 0 | +2.98e-08 |
| P1 | Sparse off | — | 0.69321 | 48 | 0 | 0 | +9.93e-09 |
| P1 | Neither | — | 0.69321 | 48 | 0 | 0 | +0 |
| P2 | Intact | 96 | 0.69321 | 48 | 0 | 0 | +1.99e-08 |
| P2 | Linear off | — | 0.69321 | 48 | 0 | 0 | +2.48e-08 |
| P2 | Sparse off | — | 0.69321 | 48 | 0 | 0 | -9.93e-08 |
| P2 | Neither | — | 0.69321 | 48 | 0 | 0 | +0 |
| P2 | Feedback off | — | 0.69321 | 48 | 0 | 0 | +7.95e-08 |
| D1 | Intact | 96 | 0.69320 | 48 | 0 | 0 | +1.09e-07 |
| D1 | Linear off | — | 0.69320 | 48 | 0 | 0 | +2.48e-08 |
| D1 | Sparse off | — | 0.69320 | 48 | 0 | 0 | -3.48e-08 |
| D1 | Neither | — | 0.69320 | 48 | 0 | 0 | +0 |
| D2 | Intact | 96 | 0.69320 | 48 | 0 | 0 | +3.48e-08 |
| D2 | Linear off | — | 0.69320 | 48 | 0 | 0 | -6.46e-08 |
| D2 | Sparse off | — | 0.69320 | 48 | 0 | 0 | +6.95e-08 |
| D2 | Neither | — | 0.69320 | 48 | 0 | 0 | +0 |
| D2 | Feedback off | — | 0.69320 | 48 | 0 | 0 | -9.93e-09 |

## Paired effects

Differences subtract the right-hand condition from the left. Negative NLL and positive accuracy favor the left. The last two comparisons use the same trained weights on each side. Intervals are pointwise over generated backgrounds, conditional on one training seed. Accuracy uses percentage points.

| Prefix | Comparison | NLL difference [95%] | Accuracy difference [95%] | Margin difference [95%] |
|---:|---|---:|---:|---:|
| 640 | P2 minus P1 | +5.88e-06 [+5.76e-06, +6e-06] | 0 [0, 0] | -1.99e-08 [-1.69e-07, +1.34e-07] |
| 640 | D2 minus D1 | -2.76e-06 [-3.29e-06, -2.24e-06] | 0 [0, 0] | -2.98e-08 [-1.79e-07, +1.29e-07] |
| 640 | P2 minus feedback off | -1.12e-08 [-6.4e-08, +3.79e-08] | 0 [0, 0] | -2.98e-08 [-1.19e-07, +5.96e-08] |
| 640 | D2 minus feedback off | +5.84e-08 [-2.73e-08, +1.44e-07] | 0 [0, 0] | -1.09e-07 [-2.78e-07, +5.96e-08] |
| 1,280 | P2 minus P1 | +5.88e-06 [+5.79e-06, +5.98e-06] | 0 [0, 0] | +5.96e-08 [-5.96e-08, +1.79e-07] |
| 1,280 | D2 minus D1 | -2.61e-06 [-3.04e-06, -2.17e-06] | 0 [0, 0] | -7.45e-08 [-1.89e-07, +3.97e-08] |
| 1,280 | P2 minus feedback off | +1.86e-09 [-6.21e-08, +6.15e-08] | 0 [0, 0] | -5.96e-08 [-1.59e-07, +4.47e-08] |
| 1,280 | D2 minus feedback off | -7.45e-09 [-7.14e-08, +5.84e-08] | 0 [0, 0] | +4.47e-08 [-8.94e-08, +1.74e-07] |

## Four records with invariant counts

For each of 12 fresh layouts, the same archive is queried four ways. Each query is repeated with four assignments. Each assignment keeps both value counts at two. A perfect layout requires all 16 greedy answers. Strict layouts require the correct binary sign throughout. The per-layout minimum signs are reported as signed logit margins below.

| Reader | Condition | Hits / 192 | NLL | Greedy / 192 | Fixed query 4/4 / 48 | Fixed archive 4/4 / 48 | Perfect / 12 | Strict / 12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| P1 | Intact | 192 | 0.69321 | 96 | 0 | 0 | 0 | 0 |
| P1 | Neither | — | 0.69321 | 96 | 0 | 0 | 0 | 0 |
| P2 | Intact | 192 | 0.69321 | 96 | 0 | 0 | 0 | 0 |
| P2 | Neither | — | 0.69321 | 96 | 0 | 0 | 0 | 0 |
| D1 | Intact | 192 | 0.69320 | 96 | 0 | 0 | 0 | 0 |
| D1 | Neither | — | 0.69320 | 96 | 0 | 0 | 0 | 0 |
| D2 | Intact | 192 | 0.69320 | 96 | 0 | 0 | 0 | 0 |
| D2 | Neither | — | 0.69320 | 96 | 0 | 0 | 0 | 0 |

| Minimum per layout | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P1, Intact | -0.017 | -0.017 | -0.016 | -0.016 | -0.017 | -0.017 | -0.016 | -0.016 | -0.016 | -0.017 | -0.016 | -0.017 |
| P1, Neither | -0.018 | -0.018 | -0.017 | -0.017 | -0.018 | -0.018 | -0.017 | -0.017 | -0.017 | -0.017 | -0.017 | -0.017 |
| P2, Intact | -0.019 | -0.019 | -0.018 | -0.018 | -0.019 | -0.019 | -0.018 | -0.018 | -0.018 | -0.018 | -0.018 | -0.018 |
| P2, Neither | -0.019 | -0.019 | -0.018 | -0.018 | -0.019 | -0.019 | -0.018 | -0.018 | -0.018 | -0.019 | -0.018 | -0.019 |
| D1, Intact | -0.016 | -0.016 | -0.015 | -0.015 | -0.016 | -0.016 | -0.015 | -0.015 | -0.015 | -0.016 | -0.015 | -0.016 |
| D1, Neither | -0.016 | -0.016 | -0.015 | -0.015 | -0.016 | -0.016 | -0.016 | -0.015 | -0.015 | -0.016 | -0.015 | -0.016 |
| D2, Intact | -0.015 | -0.015 | -0.014 | -0.014 | -0.015 | -0.015 | -0.015 | -0.015 | -0.014 | -0.015 | -0.014 | -0.014 |
| D2, Neither | -0.015 | -0.015 | -0.014 | -0.014 | -0.015 | -0.015 | -0.014 | -0.014 | -0.014 | -0.015 | -0.014 | -0.014 |

The layouts differ from the two-record fits in offset, cue distribution and number of records. A positive two-record result alone can reflect a counting shortcut. These synthetic tests never use an evaluation document or campaign checkpoint. They cannot justify longer training, predict 524K accuracy or estimate device cost.
