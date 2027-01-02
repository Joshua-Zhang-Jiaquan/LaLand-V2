# Using prompt bits to adjust lexical scores

All seven readers score the final 256 targets of the same 64 familiar histories with F2 at step 11,778. The new coefficients were fitted on 16K traces. Evaluation uses 4K neural traces with 16K lexical history.

GL uses lexical lookup alone. A adds six coefficients to GL’s raw score using prompt bit agreements. It adjusts only words already offered by lexical matches in the last 3,840 prompt positions. C uses six coefficients on lexical variables alone. B fits its own coefficients after rotating the prompt keys left by 16 bits. F uses B’s rotated features with A’s coefficients. GS uses neural prompt states. PS substitutes predicted prompt codes directly.

## Development decisions

All checks use unrounded simultaneous limits. Constant effects (†) cannot pass an interval check. The exclusion check asks whether the gain over GL falls below the target. It is separate from the decision to advance.

| Check | Rows | Requirement | Met |
| --- | ---: | ---: | ---: |
| Gain over GL | 1 | Mean ≥ 0.010, lower > 0 and A hits ≥ GL hits | No |
| Gain over lexical variables | 2 | Mean ≥ 0.005 and lower > 0 | No |
| Prompt bit alignment | 3–4 | Row 3 mean ≥ 0.005 and both lower limits > 0 | No |
| Retention against GS | 5 | Lower > −0.020 | No |
| Advance A | 1–5 | All four preceding checks | No |
| Target excluded | 1 | Upper < 0.010 | Yes |

## Paired loss differences

Positive values favor the right reader. Wins, ties and losses compare mean loss per history. Corrections and regressions count changes in top-one correctness. All eight effects share 20,000 draws of 16 whole histories per domain with replacement (PCG64 seed 177313). Pointwise limits use percentiles. Joint limits use the 95th percentile of the maximum absolute standardized deviation, 2.5928327.

| Row | Left − right | Nats per target | Pointwise 95% | Joint 95% | Wins / ties / losses | Corrections / regressions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | GL − A | +0.003984073 | [+0.0021274357, +0.0059070059] | [+0.0014960665, +0.0064720795] | 40 / 0 / 24 | 61 / 47 |
| 2 | C − A | -0.0052629267 | [-0.0074350074, -0.0033017177] | [-0.0080203855, -0.0025054679] | 18 / 0 / 46 | 48 / 66 |
| 3 | B − A | +0.0032125885 | [+0.0018684135, +0.0046497485] | [+0.0013690349, +0.0050561422] | 42 / 0 / 22 | 58 / 43 |
| 4 | F − A | +0.0064194197 | [+0.0044569011, +0.0083938581] | [+0.0038263125, +0.009012527] | 51 / 0 / 13 | 94 / 87 |
| 5 | GS − A | -0.025828205 | [-0.036801268, -0.0158568] | [-0.039834065, -0.011822344] | 22 / 0 / 42 | 267 / 328 |
| 6 | PS − A | +0.063140406 | [+0.039741727, +0.09163368] | [+0.028221354, +0.098059458] | 50 / 0 / 14 | 475 / 278 |
| 7 | GL − C | +0.0092469996 | [+0.0059252733, +0.012767957] | [+0.0046891472, +0.013804852] | 42 / 0 / 22 | 79 / 47 |
| 8 | GL − B | +0.00077148445 | [-6.727104e-05, +0.0016391826] | [-0.00035741945, +0.0019003884] | 33 / 0 / 31 | 24 / 25 |

## Reader scores

Each domain cell gives mean loss and correct predictions out of 4,096.

| Path | Loss | Correct | Accuracy | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GL | 3.004064932 | 7,522 | 45.911% | 3.435299219 · 1,662 | 3.665660130 · 1,726 | 2.624873802 · 2,040 | 2.290426578 · 2,094 |
| GS | 2.974252654 | 7,597 | 46.368% | 3.422608278 · 1,662 | 3.611927572 · 1,740 | 2.596393688 · 2,063 | 2.266081080 · 2,132 |
| PS | 3.063221265 | 7,339 | 44.794% | 3.481200476 · 1,629 | 3.755948456 · 1,645 | 2.662916115 · 2,015 | 2.352820013 · 2,050 |
| C | 2.994817932 | 7,554 | 46.106% | 3.428557612 · 1,663 | 3.652032226 · 1,738 | 2.618748798 · 2,040 | 2.279933094 · 2,113 |
| B | 3.003293448 | 7,521 | 45.905% | 3.434598150 · 1,656 | 3.664551763 · 1,729 | 2.624078669 · 2,043 | 2.289945207 · 2,093 |
| A | 3.000080859 | 7,536 | 45.996% | 3.433203465 · 1,668 | 3.658411381 · 1,726 | 2.622199927 · 2,040 | 2.286508663 · 2,102 |
| F | 3.006500279 | 7,529 | 45.953% | 3.445263326 · 1,658 | 3.660754859 · 1,736 | 2.627515263 · 2,046 | 2.292467668 · 2,089 |

## Paired gains by domain

Each cell gives loss gain and corrections / regressions.

| Contrast | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: |
| GL − A | +0.0020957541 · 15 / 9 | +0.0072487487 · 12 / 12 | +0.0026738749 · 15 / 15 | +0.0039179141 · 19 / 11 |
| C − A | -0.0046458532 · 15 / 10 | -0.0063791549 · 8 / 20 | -0.0034511291 · 12 / 12 | -0.0065755695 · 13 / 24 |
| B − A | +0.0013946856 · 18 / 6 | +0.0061403821 · 9 / 12 | +0.0018787425 · 10 / 13 | +0.0034365438 · 21 / 12 |
| F − A | +0.012059861 · 27 / 17 | +0.0023434781 · 9 / 19 | +0.005315336 · 20 / 26 | +0.005959004 · 38 / 25 |
| GS − A | -0.010595186 · 74 / 68 | -0.046483809 · 69 / 83 | -0.025806239 · 56 / 79 | -0.020427584 · 68 / 98 |
| PS − A | +0.047997012 · 103 / 64 | +0.097537075 · 144 / 63 | +0.040716188 · 98 / 73 | +0.066311349 · 130 / 78 |
| GL − C | +0.0067416073 · 13 / 12 | +0.013627904 · 21 / 9 | +0.006125004 · 19 / 19 | +0.010493484 · 26 / 7 |
| GL − B | +0.00070106847 · 2 / 8 | +0.0011083666 · 7 / 4 | +0.0007951324 · 10 / 7 | +0.00048137032 · 5 / 6 |

## Groups by previous occurrence

After scoring, the last match in the full prefix determines the group. Inside means within the final 4K crop. Boundary means outside the crop but at most 4,096 positions back. Far means more than 4,096 back. Unseen marks first mentions. Contributions divide by all 16,384 targets and sum to the overall gain before rounding. Within-group means use the counts in the headings. A dash marks an empty group.

Contributions to mean loss reduction

| Contrast | inside (14,174) | boundary (24) | far (946) | unseen (1,240) |
| --- | ---: | ---: | ---: | ---: |
| GL − A | +0.005659 | -0.000019 | -0.000702 | -0.000954 |
| C − A | -0.005021 | +0.000006 | -0.000064 | -0.000184 |
| B − A | +0.003931 | +0.000005 | -0.000299 | -0.000424 |
| F − A | +0.000454 | +0.000091 | +0.002821 | +0.003053 |
| GS − A | -0.032207 | +0.000043 | +0.002729 | +0.003606 |
| PS − A | +0.069061 | -0.000127 | -0.002868 | -0.002925 |
| GL − C | +0.010680 | -0.000025 | -0.000638 | -0.000770 |
| GL − B | +0.001728 | -0.000024 | -0.000403 | -0.000530 |

Within-group mean loss reduction and corrected / lost predictions

| Contrast | inside (14,174) | boundary (24) | far (946) | unseen (1,240) |
| --- | ---: | ---: | ---: | ---: |
| GL − A | +0.006542 · 61 / 47 | -0.013241 · 0 / 0 | -0.012159 · 0 / 0 | -0.012604 · 0 / 0 |
| C − A | -0.005804 · 47 / 66 | +0.003876 · 0 / 0 | -0.001103 · 1 / 0 | -0.002434 · 0 / 0 |
| B − A | +0.004544 · 56 / 43 | +0.003228 · 0 / 0 | -0.005182 · 2 / 0 | -0.005603 · 0 / 0 |
| F − A | +0.000525 · 90 / 87 | +0.062364 · 0 / 0 | +0.048863 · 3 / 0 | +0.040336 · 1 / 0 |
| GS − A | -0.037229 · 264 / 320 | +0.029630 · 0 / 0 | +0.047268 · 3 / 4 | +0.047651 · 0 / 4 |
| PS − A | +0.079829 · 474 / 269 | -0.086875 · 0 / 0 | -0.049679 · 1 / 5 | -0.038647 · 0 / 4 |
| GL − C | +0.012345 · 79 / 46 | -0.017117 · 0 / 0 | -0.011057 · 0 / 1 | -0.010170 · 0 / 0 |
| GL − B | +0.001998 · 24 / 23 | -0.016469 · 0 / 0 | -0.006978 · 0 / 2 | -0.007001 · 0 / 0 |

This reused development panel cannot establish gains on independent text, reliance on distant evidence or a speedup.
