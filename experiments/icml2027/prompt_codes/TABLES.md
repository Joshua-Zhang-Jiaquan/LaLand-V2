# Inferring local prompt codes from earlier tokens

All nine readers score the last 256 tokens of the same 64 familiar 16K histories with F2 at step 11,778. They share the 4K decoder, committed tokens and 16K lexical index. GL uses lexical lookup alone. GS and GR add a sparse correction over the local 4K window with 3,840 neural prompt codes.

S makes one local lookup. F adds a second lookup with the same query. R uses feedback to revise the second query. PS replaces only the 3,840 local prompt codes in GS with linear predictions from tokens at lags 1, 2–4 and 5–16. P1 uses only the previous token. B rotates the PS prompt bits by 16 positions while keeping the active query fixed.

PF and PR use the PS prompt codes with the F and R policies. A uses F lookup with R scoring weights. A − PR isolates query revision at a fixed readout.

## Development decisions

The primary decision concerns PS. The history, alignment and refinement checks are separate and cannot replace a missed primary requirement. Loss checks use unrounded simultaneous limits and exclude constant effects (†).

| Check | Rows | Requirement | Met |
| --- | ---: | ---: | ---: |
| Gain over GL | 1 | Mean ≥ 0.010 and lower > 0 | No |
| Retention against GS | 2 | Lower > −0.020 | No |
| Greedy hits | 1 | PS hits ≥ GL hits | No |
| PS quality | 1–2 | All three preceding checks | No |
| More than one prior token | 3 | Lower > 0 | Yes |
| Prompt bit alignment | 4 | Mean ≥ 0.005 and lower > 0 | Yes |
| Query refinement | 6–7 | Both means ≥ 0.002 and both lower limits > 0 | No |

## Paired loss differences

Positive values favor the right reader. Wins, ties and losses compare mean loss per history. Corrections and regressions count changes in top-one correctness. All nine effects share 20,000 draws of 16 whole histories per domain with replacement (PCG64 seed 177313). Pointwise limits use percentiles. Joint limits use the 95th percentile of the largest absolute standardized deviation, 2.6055250.

| Row | Left − right | Nats per target | Pointwise 95% | Joint 95% | Wins / ties / losses | Corrections / regressions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | GL − PS | -0.059156333 | [-0.086698437, -0.036926699] | [-0.092827484, -0.025485182] | 12 / 0 / 52 | 254 / 437 |
| 2 | GS − PS | -0.088968611 | [-0.11991994, -0.061467592] | [-0.12826096, -0.049676265] | 13 / 0 / 51 | 242 / 500 |
| 3 | P1 − PS | +0.019848767 | [+0.014426064, +0.026002843] | [+0.012182543, +0.027514992] | 53 / 0 / 11 | 124 / 73 |
| 4 | B − PS | +0.079999736 | [+0.056705307, +0.10882974] | [+0.045143689, +0.11485578] | 56 / 0 / 8 | 378 / 168 |
| 5 | PS − PF | -0.00019319708 | [-0.0034207584, +0.0029868069] | [-0.0044373081, +0.0040509139] | 29 / 0 / 35 | 94 / 131 |
| 6 | PF − PR | -0.00035279001 | [-0.0025339548, +0.0019021707] | [-0.0032936737, +0.0025880937] | 26 / 0 / 38 | 62 / 53 |
| 7 | A − PR | +0.00094590557 | [-0.0012408997, +0.003213584] | [-0.0020178028, +0.0039096139] | 32 / 0 / 32 | 57 / 43 |
| 8 | GL − PR | -0.05970232 | [-0.088269447, -0.036739041] | [-0.094483579, -0.024921061] | 11 / 0 / 53 | 273 / 484 |
| 9 | GR − PR | -0.094223965 | [-0.12493166, -0.066504652] | [-0.13349511, -0.054952823] | 14 / 0 / 50 | 266 / 511 |

## Reader scores

Each domain cell gives mean loss and correct predictions out of 4,096.

| Path | Loss | Correct | Accuracy | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GL | 3.004064932 | 7,522 | 45.911% | 3.435299219 · 1,662 | 3.665660130 · 1,726 | 2.624873802 · 2,040 | 2.290426578 · 2,094 |
| GS | 2.974252654 | 7,597 | 46.368% | 3.422608278 · 1,662 | 3.611927572 · 1,740 | 2.596393688 · 2,063 | 2.266081080 · 2,132 |
| GR | 2.969543287 | 7,556 | 46.118% | 3.420024341 · 1,639 | 3.603479373 · 1,740 | 2.589890473 · 2,055 | 2.264778962 · 2,122 |
| P1 | 3.083070033 | 7,288 | 44.482% | 3.493433583 · 1,623 | 3.789401186 · 1,625 | 2.672498240 · 2,000 | 2.376947121 · 2,040 |
| PS | 3.063221265 | 7,339 | 44.794% | 3.481200476 · 1,629 | 3.755948456 · 1,645 | 2.662916115 · 2,015 | 2.352820013 · 2,050 |
| B | 3.143221001 | 7,129 | 43.512% | 3.525871102 · 1,601 | 3.869843662 · 1,574 | 2.731868908 · 1,978 | 2.445300331 · 1,976 |
| PF | 3.063414462 | 7,302 | 44.568% | 3.485725165 · 1,613 | 3.750944066 · 1,628 | 2.662454929 · 2,013 | 2.354533689 · 2,048 |
| PR | 3.063767252 | 7,311 | 44.623% | 3.486325098 · 1,615 | 3.753339337 · 1,626 | 2.661189046 · 2,022 | 2.354215528 · 2,048 |
| A | 3.064713158 | 7,297 | 44.537% | 3.486792416 · 1,613 | 3.753045349 · 1,625 | 2.663605007 · 2,012 | 2.355409860 · 2,047 |

## Paired gains by domain

Each cell gives loss gain and corrections / regressions.

| Contrast | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: |
| GL − PS | -0.045901257 · 57 / 90 | -0.090288327 · 59 / 140 | -0.038042314 · 67 / 92 | -0.062393435 · 71 / 115 |
| GS − PS | -0.058592198 · 64 / 97 | -0.14402088 · 53 / 148 | -0.066522428 · 57 / 105 | -0.086738933 · 68 / 150 |
| P1 − PS | +0.012233107 · 29 / 23 | +0.03345273 · 36 / 16 | +0.0095821244 · 29 / 14 | +0.024127109 · 30 / 20 |
| B − PS | +0.044670626 · 74 / 46 | +0.11389521 · 99 / 28 | +0.068952793 · 92 / 55 | +0.092480318 · 113 / 39 |
| PS − PF | -0.0045246886 · 23 / 39 | +0.0050043902 · 24 / 41 | +0.00046118632 · 23 / 25 | -0.0017136762 · 24 / 26 |
| PF − PR | -0.00059993307 · 14 / 12 | -0.0023952711 · 12 / 14 | +0.0012658834 · 18 / 9 | +0.00031816078 · 18 / 18 |
| A − PR | +0.00046731826 · 12 / 10 | -0.00029398872 · 12 / 11 | +0.0024159611 · 17 / 7 | +0.0011943316 · 16 / 15 |
| GL − PR | -0.051025879 · 58 / 105 | -0.087679207 · 59 / 159 | -0.036315244 · 77 / 95 | -0.06378895 · 79 / 125 |
| GR − PR | -0.066300757 · 73 / 97 | -0.14985996 · 49 / 163 | -0.071298572 · 71 / 104 | -0.089436566 · 73 / 147 |

## Groups by previous occurrence

After scoring, the last match in the full prefix determines the group. Inside means within the final 4K crop. Boundary means outside the crop but at most 4,096 positions back. Far means more than 4,096 back. Unseen marks first mentions. Contributions divide by all 16,384 targets and sum to each overall gain before rounding. Within-group means use the counts in the headings. A dash marks an empty group.

Contributions to mean loss reduction

| Contrast | inside (14,174) | boundary (24) | far (946) | unseen (1,240) |
| --- | ---: | ---: | ---: | ---: |
| GL − PS | -0.063402 | +0.000108 | +0.002166 | +0.001971 |
| GS − PS | -0.101268 | +0.000171 | +0.005598 | +0.006531 |
| P1 − PS | +0.021480 | +0.000004 | -0.000600 | -0.001035 |
| B − PS | +0.089312 | -0.000116 | -0.004322 | -0.004874 |
| PS − PF | +0.000991 | +0.000005 | -0.000437 | -0.000753 |
| PF − PR | -0.000226 | +0.000001 | -0.000094 | -0.000034 |
| A − PR | +0.001359 | -0.000003 | -0.000240 | -0.000170 |
| GL − PR | -0.062636 | +0.000114 | +0.001636 | +0.001184 |
| GR − PR | -0.109058 | +0.000210 | +0.006602 | +0.008022 |

Within-group mean loss reduction and corrected / lost predictions

| Contrast | inside (14,174) | boundary (24) | far (946) | unseen (1,240) |
| --- | ---: | ---: | ---: | ---: |
| GL − PS | -0.073287 · 245 / 436 | +0.073634 · 0 / 0 | +0.037520 · 5 / 1 | +0.026043 · 4 / 0 |
| GS − PS | -0.117058 · 236 / 497 | +0.116505 · 0 / 0 | +0.096948 · 5 / 2 | +0.086298 · 1 / 1 |
| P1 − PS | +0.024829 · 124 / 72 | +0.002979 · 0 / 0 | -0.010392 · 0 / 1 | -0.013679 · 0 / 0 |
| B − PS | +0.103237 · 378 / 160 | -0.079213 · 0 / 1 | -0.074856 · 0 / 6 | -0.064398 · 0 / 1 |
| PS − PF | +0.001146 · 90 / 130 | +0.003541 · 0 / 0 | -0.007565 · 2 / 1 | -0.009949 · 2 / 0 |
| PF − PR | -0.000261 · 62 / 53 | +0.000580 · 0 / 0 | -0.001629 · 0 / 0 | -0.000450 · 0 / 0 |
| A − PR | +0.001570 · 57 / 42 | -0.001985 · 0 / 0 | -0.004151 · 0 / 1 | -0.002247 · 0 / 0 |
| GL − PR | -0.072402 · 260 / 482 | +0.077755 · 0 / 0 | +0.028326 · 7 / 2 | +0.015643 · 6 / 0 |
| GR − PR | -0.126062 · 258 / 508 | +0.143327 · 0 / 0 | +0.114348 · 6 / 2 | +0.105991 · 2 / 1 |

These estimates describe a reused development panel. They cannot establish reliance on distant evidence, a speedup or gains on independent text.
