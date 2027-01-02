# Remembering signed prediction errors

All eight readers score the same final 256 tokens of 64 familiar 16K histories with F2 at step 11,778. E is the frozen exact ridge reader on the original single-search candidate list. D adds calibration. L tracks the signed sum, variance and latest error for each word.

For an offered word i with probability p and accepted word y, W writes −p, Y writes 1[y = i] and M writes the aligned error 1[y = i] − p to vector memory. P cyclically shifts errors among earlier offers of the same word. A uses P's shifted errors with M's coefficients. Error memory starts empty at the suffix. All variance updates use p(1 − p). D, L, W, Y, P and M each fit 56 parameters.

## Development decisions

Loss criteria use unrounded simultaneous limits. Constant effects (†) cannot pass an interval check. The separate upper-limit check assesses whether the gain over the scalar reader falls short of the target.

| Check | Rows | Requirement | Met |
| --- | ---: | ---: | ---: |
| Practical | 1–3 | Each mean ≥ 0.010 and lower > 0, M hits ≥ E hits | No |
| Signed writes | 4–5 | Both lower limits > 0 | Yes |
| Error pairing | 6–7 | Both lower limits > 0 and row 6 mean ≥ 0.005 | No |
| Advance M | 1–7 | All three preceding checks | No |
| Below target | 3 | Upper < 0.010 | Yes |

## Paired loss differences

Positive values favor the right reader. Wins, ties and losses compare mean loss per history. Corrections and regressions count changes in top-one correctness. All 11 effects share 20,000 draws of 16 whole histories per domain with replacement (PCG64 seed 177313). Pointwise limits use percentiles. Joint limits use the 95th percentile of the largest absolute standardized deviation, 2.7262702.

| Row | Left − right | Nats per target | Pointwise 95% | Joint 95% | Wins / ties / losses | Corrections / regressions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | E − M | +0.0040760559 | [+0.0023832755, +0.0059416995] | [+0.0015906229, +0.0065614889] | 40 / 0 / 24 | 96 / 84 |
| 2 | D − M | +0.0046163145 | [+0.0027602667, +0.0065607839] | [+0.0019367639, +0.007295865] | 44 / 0 / 20 | 115 / 97 |
| 3 | L − M | -0.00029512306 | [-0.0012036102, +0.00063408924] | [-0.0015740878, +0.00098384167] | 23 / 0 / 41 | 50 / 50 |
| 4 | W − M | +0.0029228074 | [+0.0012727394, +0.0046970249] | [+0.0005400914, +0.0053055234] | 37 / 0 / 27 | 90 / 72 |
| 5 | Y − M | +0.0019814576 | [+0.0007887829, +0.0032714275] | [+0.00025106537, +0.0037118498] | 39 / 0 / 25 | 72 / 62 |
| 6 | P − M | +0.00057143536 | [+0.00013796306, +0.0010160027] | [-4.3310861e-05, +0.0011861816] | 40 / 0 / 24 | 38 / 30 |
| 7 | A − M | +0.00090142751 | [+0.00029445688, +0.0015642482] | [+1.8715657e-05, +0.0017841394] | 41 / 0 / 23 | 39 / 33 |
| 8 | E − L | +0.0043711789 | [+0.0025957081, +0.0063003317] | [+0.0018029981, +0.0069393598] | 45 / 0 / 19 | 105 / 93 |
| 9 | E − W | +0.0011532485 | [+0.00014174319, +0.0022719724] | [-0.000325004, +0.002631501] | 44 / 0 / 20 | 40 / 46 |
| 10 | E − Y | +0.0020945983 | [+0.001083935, +0.0032070847] | [+0.00062205323, +0.0035671434] | 41 / 0 / 23 | 67 / 65 |
| 11 | E − D | -0.00054025859 | [-0.0013769809, +0.00021422369] | [-0.0016427407, +0.00056222356] | 30 / 0 / 34 | 38 / 44 |

## Reader scores

Each domain cell gives mean loss and correct predictions out of 4,096.

| Path | Loss | Correct | Accuracy | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E | 2.879261929 | 7,860 | 47.974% | 3.331183918 · 1,732 | 3.493034017 · 1,834 | 2.518829024 · 2,104 | 2.174000757 · 2,190 |
| D | 2.879802187 | 7,854 | 47.937% | 3.331782605 · 1,733 | 3.495410451 · 1,835 | 2.518353189 · 2,102 | 2.173662504 · 2,184 |
| L | 2.874890750 | 7,872 | 48.047% | 3.325973758 · 1,736 | 3.487149948 · 1,840 | 2.513644054 · 2,106 | 2.172795240 · 2,190 |
| W | 2.878108680 | 7,854 | 47.937% | 3.329295123 · 1,727 | 3.491901782 · 1,834 | 2.517278394 · 2,109 | 2.173959422 · 2,184 |
| Y | 2.877167330 | 7,862 | 47.986% | 3.329400818 · 1,732 | 3.489643056 · 1,839 | 2.515649342 · 2,106 | 2.173976105 · 2,185 |
| P | 2.875757308 | 7,864 | 47.998% | 3.327120252 · 1,736 | 3.487414462 · 1,835 | 2.514307463 · 2,109 | 2.174187056 · 2,184 |
| M | 2.875185873 | 7,872 | 48.047% | 3.326867489 · 1,733 | 3.486434632 · 1,842 | 2.513646096 · 2,111 | 2.173795275 · 2,186 |
| A | 2.876087300 | 7,866 | 48.010% | 3.327482991 · 1,735 | 3.487565227 · 1,836 | 2.515276119 · 2,108 | 2.174024865 · 2,187 |

## Paired gains by domain

Each cell gives loss gain and corrections / regressions.

| Contrast | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: |
| E − M | +0.0043164286 · 19 / 18 | +0.0065993849 · 28 / 20 | +0.0051829281 · 28 / 21 | +0.00020548195 · 21 / 25 |
| D − M | +0.0049151163 · 24 / 24 | +0.0089758192 · 30 / 23 | +0.0047070931 · 39 / 30 | -0.0001327707 · 22 / 20 |
| L − M | -0.00089373144 · 10 / 13 | +0.00071531565 · 13 / 11 | -2.0415415e-06 · 19 / 14 | -0.0010000349 · 8 / 12 |
| W − M | +0.0024276336 · 20 / 14 | +0.00546715 · 26 / 18 | +0.0036322989 · 26 / 24 | +0.00016414715 · 18 / 16 |
| Y − M | +0.0025333295 · 16 / 15 | +0.003208424 · 19 / 16 | +0.0020032466 · 22 / 17 | +0.00018083028 · 15 / 14 |
| P − M | +0.00025276342 · 9 / 12 | +0.00097983017 · 11 / 4 | +0.00066136707 · 11 / 9 | +0.00039178077 · 7 / 5 |
| A − M | +0.00061550205 · 7 / 9 | +0.0011305953 · 10 / 4 | +0.0016300232 · 15 / 12 | +0.00022958951 · 7 / 8 |
| E − L | +0.00521016 · 27 / 23 | +0.0058840693 · 30 / 24 | +0.0051849697 · 21 / 19 | +0.0012055169 · 27 / 27 |
| E − W | +0.001888795 · 7 / 12 | +0.0011322349 · 10 / 10 | +0.0015506293 · 14 / 9 | +4.1334801e-05 · 9 / 15 |
| E − Y | +0.0017830991 · 15 / 15 | +0.0033909609 · 18 / 13 | +0.0031796815 · 18 / 16 | +2.4651674e-05 · 16 / 21 |
| E − D | -0.00059868774 · 10 / 9 | -0.0023764343 · 9 / 8 | +0.000475835 · 14 / 16 | +0.00033825265 · 5 / 11 |

## Groups by previous occurrence

After scoring, the last match in the full prefix determines the group. Inside means within the final 4K crop. Boundary means outside the crop but at most 4,096 positions back. Far means more than 4,096 back. Unseen marks first mentions. Contributions divide by all 16,384 targets and sum to each overall gain before rounding. Within-group means use the counts in the headings. A dash marks an empty group.

Contributions to mean loss reduction

| Contrast | inside (14,174) | boundary (24) | far (946) | unseen (1,240) |
| --- | ---: | ---: | ---: | ---: |
| E − M | +0.003804 | +0.000002 | +0.000142 | +0.000128 |
| D − M | +0.004481 | +0.000006 | +0.000419 | -0.000290 |
| L − M | -0.000373 | -0.000002 | -0.000012 | +0.000092 |
| W − M | +0.002449 | +0.000003 | +0.000130 | +0.000341 |
| Y − M | +0.001697 | -0.000002 | +0.000077 | +0.000210 |
| P − M | +0.000570 | +0.000001 | +0.000011 | -0.000010 |
| A − M | +0.001030 | +0.000001 | -0.000077 | -0.000052 |
| E − L | +0.004177 | +0.000004 | +0.000154 | +0.000036 |
| E − W | +0.001355 | -0.000001 | +0.000012 | -0.000213 |
| E − Y | +0.002107 | +0.000004 | +0.000065 | -0.000082 |
| E − D | -0.000677 | -0.000004 | -0.000276 | +0.000418 |

Within-group mean loss reduction and corrected / lost predictions

| Contrast | inside (14,174) | boundary (24) | far (946) | unseen (1,240) |
| --- | ---: | ---: | ---: | ---: |
| E − M | +0.004397 · 94 / 82 | +0.001486 · 0 / 0 | +0.002460 · 0 / 0 | +0.001691 · 2 / 2 |
| D − M | +0.005180 · 111 / 95 | +0.004176 · 0 / 0 | +0.007248 · 2 / 0 | -0.003826 · 2 / 2 |
| L − M | -0.000431 · 50 / 50 | -0.001570 · 0 / 0 | -0.000205 · 0 / 0 | +0.001219 · 0 / 0 |
| W − M | +0.002831 · 88 / 71 | +0.002356 · 0 / 0 | +0.002247 · 0 / 0 | +0.004501 · 2 / 1 |
| Y − M | +0.001962 · 69 / 62 | -0.001499 · 0 / 0 | +0.001326 · 1 / 0 | +0.002772 · 2 / 0 |
| P − M | +0.000659 · 37 / 30 | +0.000754 · 0 / 0 | +0.000184 · 0 / 0 | -0.000135 · 1 / 0 |
| A − M | +0.001190 · 39 / 33 | +0.000481 · 0 / 0 | -0.001329 · 0 / 0 | -0.000691 · 0 / 0 |
| E − L | +0.004828 · 103 / 91 | +0.003056 · 0 / 0 | +0.002665 · 0 / 0 | +0.000472 · 2 / 2 |
| E − W | +0.001566 · 40 / 45 | -0.000870 · 0 / 0 | +0.000213 · 0 / 0 | -0.002810 · 0 / 1 |
| E − Y | +0.002435 · 66 / 61 | +0.002985 · 0 / 0 | +0.001134 · 0 / 1 | -0.001081 · 1 / 3 |
| E − D | -0.000783 · 38 / 42 | -0.002690 · 0 / 0 | -0.004788 · 0 / 2 | +0.005517 · 0 / 0 |

These intervals describe one reused development panel. Group gains cannot establish reliance on distant evidence or performance on independent text.
