# Reading older key–word associations

The 11 readers score the same 256 supplied tokens in each of 64 familiar 16K histories. O is the original one-update reader. D calibrates existing features. T and E use separately fitted scores from a two-step and an exact solve, respectively. C1, C2, C4 and C8 use E's coefficients with one, two, four and eight conjugate gradient iterations respectively.

P, L and R use E's coefficients and the exact solve. P starts the additional memory at position 12,288. L and R rotate the first 12,288 keys by 4,096 positions in opposite directions while keeping words fixed. These interventions concern the additional memory. They do not establish inference speed or reliable factual recall.

## Development decisions

All thresholds use unrounded simultaneous intervals. Constant contrasts (†) cannot pass. The older binding and four-step checks are separate.

| Check | Rows | Requirement | Met |
| --- | ---: | ---: | ---: |
| P − E | 9 | Mean ≥ 0.010 and lower > 0 | No |
| L − E | 10 | Mean ≥ 0.010 and lower > 0 | No |
| R − E | 11 | Mean ≥ 0.010 and lower > 0 | No |
| P − E · far | 12 | Lower > 0 | Yes |
| L − E · far | 13 | Lower > 0 | No |
| R − E · far | 14 | Lower > 0 | No |
| Older binding | 9–14 | All six tests above | No |
| C4 gap to E | 6 | Upper < 0.002 | Yes |
| C4 gain over C2 | 8 | Mean ≥ 0.002 and lower > 0 | Yes |
| Four-step approximation | 6 and 8 | Both tests above | Yes |

## Paired loss contrasts

Positive gains favor the right reader. Wins, ties and losses compare document means. Fixed / lost counts changes in greedy correctness. Rows 12–14 include only the 946 targets whose last occurrence was more than 4,096 positions back. Their loss contributions divide by all 16,384 targets. Documents without far repeats contribute zero.

All 14 contrasts share 20,000 paired bootstrap draws of whole histories within domains, PCG64 seed 177313. Pointwise intervals use percentiles. Joint intervals use the 95th percentile of the maximum absolute standardized deviation, 2.7208674. Rows 1–3 replay earlier contrasts descriptively. Their intervals can differ under this joint family. These intervals describe the reused development panel at one training seed.

| Row | Left − right | Nats per target | Pointwise 95% | Joint 95% | Wins / ties / losses | Fixed / lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | O − E | +0.011907 | [+0.008634, +0.015323] | [+0.007268, +0.016545] | 53 / 0 / 11 | 127 / 106 |
| 2 | D − E | +0.009397 | [+0.006506, +0.012494] | [+0.005251, +0.013544] | 52 / 0 / 12 | 107 / 102 |
| 3 | T − E | +0.004407 | [+0.003131, +0.005790] | [+0.002558, +0.006255] | 52 / 0 / 12 | 54 / 37 |
| 4 | C1 − E | +0.016219 | [+0.011130, +0.021497] | [+0.009056, +0.023382] | 53 / 0 / 11 | 133 / 85 |
| 5 | C2 − E | +0.005568 | [+0.003699, +0.007537] | [+0.002913, +0.008222] | 51 / 0 / 13 | 66 / 44 |
| 6 | C4 − E | +0.000478 | [+0.000237, +0.000721] | [+0.000144, +0.000813] | 44 / 0 / 20 | 13 / 10 |
| 7 | C8 − E | -0.000009 | [-0.000019, +0.000001] | [-0.000022, +0.000004] | 30 / 0 / 34 | 0 / 0 |
| 8 | C2 − C4 | +0.005090 | [+0.003379, +0.006892] | [+0.002647, +0.007532] | 50 / 0 / 14 | 62 / 43 |
| 9 | P − E | +0.003338 | [+0.000324, +0.007103] | [-0.001413, +0.008089] | 34 / 0 / 30 | 90 / 76 |
| 10 | L − E | +0.007324 | [+0.003765, +0.011588] | [+0.001908, +0.012740] | 44 / 0 / 20 | 112 / 88 |
| 11 | R − E | +0.007305 | [+0.003715, +0.011582] | [+0.001851, +0.012759] | 45 / 0 / 19 | 109 / 90 |
| 12 | P − E · far | +0.005041 | [+0.002893, +0.007949] | [+0.001461, +0.008622] | 48 / 3 / 13 | 13 / 0 |
| 13 | L − E · far | +0.002964 | [+0.001051, +0.005636] | [-0.000305, +0.006234] | 37 / 3 / 24 | 13 / 0 |
| 14 | R − E · far | +0.002879 | [+0.000983, +0.005459] | [-0.000300, +0.006058] | 39 / 3 / 22 | 12 / 1 |

## Matched scores

Each domain cell gives mean loss in nats per target and hits out of 4,096.

| Path | Loss | Correct | Accuracy | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O | 2.891168 | 7,839 | 47.845% | 3.341747 · 1,716 | 3.509966 · 1,839 | 2.528064 · 2,087 | 2.184897 · 2,197 |
| D | 2.888659 | 7,855 | 47.943% | 3.341142 · 1,724 | 3.507964 · 1,847 | 2.523715 · 2,097 | 2.181815 · 2,187 |
| T | 2.883669 | 7,843 | 47.870% | 3.335124 · 1,725 | 3.498240 · 1,826 | 2.521993 · 2,099 | 2.179317 · 2,193 |
| C1 | 2.895481 | 7,812 | 47.681% | 3.344900 · 1,714 | 3.523631 · 1,820 | 2.530814 · 2,082 | 2.182578 · 2,196 |
| C2 | 2.884830 | 7,838 | 47.839% | 3.337503 · 1,721 | 3.501185 · 1,827 | 2.522743 · 2,094 | 2.177888 · 2,196 |
| C4 | 2.879740 | 7,857 | 47.955% | 3.331536 · 1,735 | 3.493486 · 1,832 | 2.519539 · 2,101 | 2.174399 · 2,189 |
| C8 | 2.879253 | 7,860 | 47.974% | 3.331183 · 1,732 | 3.493025 · 1,834 | 2.518820 · 2,104 | 2.173984 · 2,190 |
| E | 2.879262 | 7,860 | 47.974% | 3.331184 · 1,732 | 3.493034 · 1,834 | 2.518829 · 2,104 | 2.174001 · 2,190 |
| P | 2.882600 | 7,846 | 47.888% | 3.333342 · 1,716 | 3.498575 · 1,833 | 2.521267 · 2,104 | 2.177217 · 2,193 |
| L | 2.886586 | 7,836 | 47.827% | 3.334738 · 1,713 | 3.503678 · 1,830 | 2.525193 · 2,094 | 2.182734 · 2,199 |
| R | 2.886566 | 7,841 | 47.858% | 3.335075 · 1,718 | 3.503668 · 1,833 | 2.525203 · 2,092 | 2.182320 · 2,198 |

## Loss gains and greedy changes by domain

Each cell gives loss gain and fixed / lost predictions.

| Contrast | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: |
| O − E | +0.010563 · 41 / 25 | +0.016932 · 22 / 27 | +0.009235 · 39 / 22 | +0.010897 · 25 / 32 |
| D − E | +0.009958 · 29 / 21 | +0.014930 · 18 / 31 | +0.004886 · 34 / 27 | +0.007814 · 26 / 23 |
| T − E | +0.003940 · 18 / 11 | +0.005206 · 13 / 5 | +0.003164 · 14 / 9 | +0.005317 · 9 / 12 |
| C1 − E | +0.013716 · 35 / 17 | +0.030597 · 35 / 21 | +0.011985 · 38 / 16 | +0.008577 · 25 / 31 |
| C2 − E | +0.006319 · 21 / 10 | +0.008151 · 12 / 5 | +0.003914 · 22 / 12 | +0.003887 · 11 / 17 |
| C4 − E | +0.000353 · 3 / 6 | +0.000452 · 3 / 1 | +0.000710 · 5 / 2 | +0.000398 · 2 / 1 |
| C8 − E | -0.000001 · 0 / 0 | -0.000009 · 0 / 0 | -0.000009 · 0 / 0 | -0.000016 · 0 / 0 |
| C2 − C4 | +0.005966 · 22 / 8 | +0.007699 · 12 / 7 | +0.003204 · 19 / 12 | +0.003489 · 9 / 16 |
| P − E | +0.002158 · 31 / 15 | +0.005541 · 23 / 22 | +0.002438 · 19 / 19 | +0.003216 · 17 / 20 |
| L − E | +0.003554 · 36 / 17 | +0.010644 · 21 / 17 | +0.006364 · 30 / 20 | +0.008733 · 25 / 34 |
| R − E | +0.003891 · 31 / 17 | +0.010634 · 20 / 19 | +0.006374 · 34 / 22 | +0.008319 · 24 / 32 |
| P − E · far | +0.004968 · 4 / 0 | +0.008037 · 4 / 0 | +0.004154 · 4 / 0 | +0.003007 · 1 / 0 |
| L − E · far | +0.001677 · 4 / 0 | +0.006092 · 4 / 0 | +0.002814 · 4 / 0 | +0.001274 · 1 / 0 |
| R − E · far | +0.002003 · 3 / 0 | +0.005721 · 4 / 1 | +0.002614 · 4 / 0 | +0.001178 · 1 / 0 |
