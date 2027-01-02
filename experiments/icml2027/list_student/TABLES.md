# Distilling contextual scores onto a fixed candidate list

All seven readers score the same final 256 tokens in 64 reused 16K development histories with F2 at step 11,778. Loss is in nats per target.

S uses hard labels. N, A and M mix equal parts hard and soft supervision. N uses native probabilities. A transfers the teacher's total mass on listed repeats while preserving their native odds. M transfers candidate-specific teacher scores. Q uses only the soft targets from M. Each uses one S search. O is the earlier one-update reader and X is the full contextual teacher.

## Development decisions

M is the designated student. The candidate-specific check is separate from the decision to advance M. Both use unrounded simultaneous limits. Constant contrasts (†) cannot pass a loss check.

| Check | Rows | Criterion | Met |
| --- | ---: | ---: | ---: |
| M over S | 1 | Mean ≥ 0.010 and lower > 0 | No |
| M over N | 2 | Mean ≥ 0.010 and lower > 0 | Yes |
| Greedy hits | 1 | At least as many correct for M as for S | Yes |
| Advance M | 1 and 2 | All three preceding checks | No |
| Candidate-specific transfer | 3 | Mean ≥ 0.005 and lower > 0 | Yes |

## Paired loss contrasts

Positive differences favor the right reader. Wins, ties and losses compare document means. Fixed / lost counts changes in greedy correctness. Rows 10 and 11 sum gains on 946 far repeats and 1,240 first mentions respectively. Each divides by all 16,384 targets. A history without a matching target contributes zero.

All 11 effects share 20,000 paired draws of whole documents within domains (PCG64 seed 177313). Pointwise intervals use percentiles. Joint intervals use the 95th percentile of the largest absolute standardized deviation, 2.6088332. These intervals describe a reused panel at one training seed. They cannot establish independent gains, a mechanism or performance at longer lengths.

| Row | Left − right | Gain | Pointwise 95% | Joint 95% | Wins / ties / losses | Fixed / lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | S − M | -0.000373 | [-0.000838, +0.000094] | [-0.000994, +0.000247] | 28 / 0 / 36 | 29 / 29 |
| 2 | N − M | +0.081385 | [+0.056825, +0.106795] | [+0.048108, +0.114661] | 49 / 0 / 15 | 589 / 251 |
| 3 | A − M | +0.075752 | [+0.053031, +0.099279] | [+0.044879, +0.106625] | 48 / 0 / 16 | 563 / 237 |
| 4 | S − A | -0.076125 | [-0.099733, -0.053432] | [-0.107026, -0.045225] | 16 / 0 / 48 | 235 / 561 |
| 5 | S − N | -0.081758 | [-0.107138, -0.057200] | [-0.115063, -0.048453] | 15 / 0 / 49 | 250 / 588 |
| 6 | S − Q | -0.001179 | [-0.002101, -0.000252] | [-0.002411, +0.000052] | 22 / 0 / 42 | 60 / 59 |
| 7 | Q − M | +0.000806 | [+0.000346, +0.001265] | [+0.000194, +0.001418] | 45 / 0 / 19 | 30 / 31 |
| 8 | O − M | -0.073085 | [-0.088784, -0.058896] | [-0.093085, -0.053085] | 2 / 0 / 62 | 338 / 591 |
| 9 | M − X | +0.324014 | [+0.282359, +0.370638] | [+0.265033, +0.382994] | 64 / 0 / 0 | 1,183 / 517 |
| 10 | S − M · far repeats | -0.000547 | [-0.000680, -0.000413] | [-0.000723, -0.000370] | 6 / 3 / 55 | 0 / 1 |
| 11 | S − M · first mentions | -0.000140 | [-0.000397, +0.000050] | [-0.000445, +0.000165] | 31 / 3 / 30 | 0 / 0 |

## Reader scores

Each domain cell gives mean loss and correct predictions out of 4,096.

| Path | Loss | Correct | Accuracy | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 2.963880 | 7,586 | 46.301% | 3.419337 · 1,672 | 3.607098 · 1,731 | 2.586022 · 2,058 | 2.243063 · 2,125 |
| N | 3.045638 | 7,248 | 44.238% | 3.459788 · 1,618 | 3.741365 · 1,621 | 2.652477 · 1,989 | 2.328923 · 2,020 |
| A | 3.040005 | 7,260 | 44.312% | 3.460455 · 1,614 | 3.733901 · 1,622 | 2.646206 · 1,993 | 2.319460 · 2,031 |
| M | 2.964253 | 7,586 | 46.301% | 3.419052 · 1,674 | 3.606156 · 1,735 | 2.587092 · 2,057 | 2.244713 · 2,120 |
| Q | 2.965059 | 7,587 | 46.307% | 3.419184 · 1,678 | 3.605718 · 1,734 | 2.588559 · 2,053 | 2.246777 · 2,122 |
| O | 2.891168 | 7,839 | 47.845% | 3.341747 · 1,716 | 3.509966 · 1,839 | 2.528064 · 2,087 | 2.184897 · 2,197 |
| X | 2.640240 | 8,252 | 50.366% | 3.122638 · 1,777 | 3.209916 · 1,963 | 2.322338 · 2,207 | 1.906066 · 2,305 |

## Gains and greedy changes by domain

Each cell gives loss gain and fixed / lost predictions. Rows 10 and 11 use all 4,096 targets in that domain as the denominator.

| Contrast | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: |
| S − M | +0.000285 · 9 / 7 | +0.000942 · 9 / 5 | -0.001070 · 5 / 6 | -0.001650 · 6 / 11 |
| N − M | +0.040736 · 115 / 59 | +0.135209 · 166 / 52 | +0.065385 · 133 / 65 | +0.084209 · 175 / 75 |
| A − M | +0.041403 · 113 / 53 | +0.127745 · 164 / 51 | +0.059114 · 125 / 61 | +0.074747 · 161 / 72 |
| S − A | -0.041117 · 54 / 112 | -0.126803 · 51 / 160 | -0.060184 · 59 / 124 | -0.076397 · 71 / 165 |
| S − N | -0.040450 · 60 / 114 | -0.134268 · 52 / 162 | -0.066456 · 64 / 133 | -0.085859 · 74 / 179 |
| S − Q | +0.000154 · 21 / 15 | +0.001380 · 13 / 10 | -0.002537 · 9 / 14 | -0.003713 · 17 / 20 |
| Q − M | +0.000132 · 8 / 12 | -0.000438 · 5 / 4 | +0.001467 · 8 / 4 | +0.002063 · 9 / 11 |
| O − M | -0.077305 · 81 / 123 | -0.096190 · 78 / 182 | -0.059028 · 94 / 124 | -0.059816 · 85 / 162 |
| M − X | +0.296414 · 237 / 134 | +0.396240 · 342 / 114 | +0.264754 · 285 / 135 | +0.338647 · 319 / 134 |
| S − M · far repeats | -0.000666 · 0 / 0 | -0.000435 · 0 / 0 | -0.000606 · 0 / 0 | -0.000479 · 0 / 1 |
| S − M · first mentions | -0.000260 · 0 / 0 | +0.000063 · 0 / 0 | -0.000548 · 0 / 0 | +0.000185 · 0 / 0 |

## Groups by previous occurrence

After scoring, the last match in the full prefix determines each group. Inside means within the final 4K crop. Boundary means outside that crop but at most 4,096 tokens back. Far means more than 4,096 tokens back. Unseen marks first mentions. Gains in a group cannot establish reliance on older evidence.

The four contributions sum to each overall gain before rounding. Within-group means divide by the indicated counts. A dash marks an empty group.

Contributions to mean loss reduction

| Contrast | inside (14,174) | boundary (24) | far (946) | unseen (1,240) |
| --- | ---: | ---: | ---: | ---: |
| S − M | +0.000334 | -0.000021 | -0.000547 | -0.000140 |
| N − M | +0.101936 | -0.000106 | -0.005565 | -0.014880 |
| A − M | +0.083394 | -0.000056 | -0.002812 | -0.004773 |
| S − A | -0.083059 | +0.000035 | +0.002266 | +0.004633 |
| S − N | -0.101601 | +0.000085 | +0.005019 | +0.014739 |
| S − Q | +0.000298 | -0.000043 | -0.001122 | -0.000312 |
| Q − M | +0.000036 | +0.000022 | +0.000576 | +0.000172 |
| O − M | -0.059661 | -0.000150 | -0.005783 | -0.007491 |
| M − X | +0.324687 | +0.000763 | +0.025798 | -0.027234 |

Within-group mean loss reduction and corrected / lost predictions

| Contrast | inside (14,174) | boundary (24) | far (946) | unseen (1,240) |
| --- | ---: | ---: | ---: | ---: |
| S − M | +0.000387 · 29 / 28 | -0.014327 · 0 / 0 | -0.009466 · 0 / 1 | -0.001853 · 0 / 0 |
| N − M | +0.117830 · 570 / 238 | -0.072439 · 0 / 1 | -0.096386 · 18 / 9 | -0.196603 · 1 / 3 |
| A − M | +0.096397 · 541 / 227 | -0.038521 · 0 / 1 | -0.048707 · 19 / 9 | -0.063067 · 3 / 0 |
| S − A | -0.096010 · 226 / 539 | +0.024194 · 1 / 0 | +0.039241 · 8 / 19 | +0.061214 · 0 / 3 |
| S − N | -0.117443 · 238 / 569 | +0.058112 · 1 / 0 | +0.086920 · 8 / 18 | +0.194751 · 3 / 1 |
| S − Q | +0.000345 · 58 / 54 | -0.029257 · 0 / 1 | -0.019433 · 1 / 3 | -0.004129 · 1 / 1 |
| Q − M | +0.000042 · 26 / 29 | +0.014930 · 1 / 0 | +0.009967 · 2 / 1 | +0.002276 · 1 / 1 |
| O − M | -0.068964 · 325 / 579 | -0.102163 · 1 / 0 | -0.100159 · 9 / 10 | -0.098976 · 3 / 2 |
| M − X | +0.375311 · 1,149 / 491 | +0.520852 · 1 / 0 | +0.446802 · 30 / 13 | -0.359837 · 3 / 13 |
