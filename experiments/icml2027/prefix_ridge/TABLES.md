# MAIN-PREFIX-RIDGE development comparison

Each reader scores the same 256 targets in each of 64 histories. Each of four domains contributes 16 histories and 4,096 targets to the 16,384-target total.

O is the frozen one-update scorer. D calibrates the existing features. K and T use one and two conjugate gradient steps for the new linear memory. E uses an exact solve. A uses T's weights with one step. P uses T's weights with only the final 4,096 positions in the new memory. P retains the full neural history and original S search. X is the full contextual reader.

## Reader levels

Each domain cell gives NLL in nats per target, correct top-1 predictions and hit fraction.

| Arm | NLL | Hits | Hit fraction | English | Chinese | math | QA |
| --- | --- | --- | --- | --- | --- | --- | --- |
| O | 2.891168 | 7,839 | 0.478455 | 3.341747 / 1,716 / 0.418945 | 3.509966 / 1,839 / 0.448975 | 2.528064 / 2,087 / 0.509521 | 2.184897 / 2,197 / 0.536377 |
| D | 2.888659 | 7,855 | 0.479431 | 3.341142 / 1,724 / 0.420898 | 3.507964 / 1,847 / 0.450928 | 2.523715 / 2,097 / 0.511963 | 2.181815 / 2,187 / 0.533936 |
| K | 2.889286 | 7,842 | 0.478638 | 3.337797 / 1,718 / 0.419434 | 3.511559 / 1,833 / 0.447510 | 2.525353 / 2,090 / 0.510254 | 2.182434 / 2,201 / 0.537354 |
| T | 2.883669 | 7,843 | 0.478699 | 3.335124 / 1,725 / 0.421143 | 3.498240 / 1,826 / 0.445801 | 2.521993 / 2,099 / 0.512451 | 2.179317 / 2,193 / 0.535400 |
| E | 2.879262 | 7,860 | 0.479736 | 3.331184 / 1,732 / 0.422852 | 3.493034 / 1,834 / 0.447754 | 2.518829 / 2,104 / 0.513672 | 2.174001 / 2,190 / 0.534668 |
| A | 2.892983 | 7,834 | 0.478149 | 3.341852 / 1,722 / 0.420410 | 3.518634 / 1,825 / 0.445557 | 2.528888 / 2,090 / 0.510254 | 2.182560 / 2,197 / 0.536377 |
| P | 2.886190 | 7,845 | 0.478821 | 3.337575 / 1,723 / 0.420654 | 3.502577 / 1,829 / 0.446533 | 2.523644 / 2,101 / 0.512939 | 2.180965 / 2,192 / 0.535156 |
| X | 2.640240 | 8,252 | 0.503662 | 3.122638 / 1,777 / 0.433838 | 3.209916 / 1,963 / 0.479248 | 2.322338 / 2,207 / 0.538818 | 1.906066 / 2,305 / 0.562744 |

## Paired gains

Positive values favor the second arm. Loss gains subtract its NLL from the first arm's NLL. Hit gains subtract the first hit fraction from the second. Wins, ties and losses compare document means. Rescues and regressions count individual targets.

Each metric has its own simultaneous 95% band across all twelve contrasts. The same 20,000 paired draws resample documents within each domain with PCG64 seed 177313. Contrasts with zero bootstrap variation are descriptive.

### Loss in nats

The simultaneous critical value is 2.747812.

| Pair | Mean | Simultaneous 95% | Wins / ties / losses | Material gain | English | Chinese | math | QA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| O->D | +0.002509 | [-0.001601, +0.006620] | 36 / 0 / 28 | no | +0.000605 | +0.002002 | +0.004349 | +0.003082 |
| O->K | +0.001882 | [-0.000528, +0.004293] | 38 / 0 / 26 | no | +0.003950 | -0.001594 | +0.002711 | +0.002463 |
| O->T | +0.007500 | [+0.004119, +0.010881] | 53 / 0 / 11 | no | +0.006623 | +0.011726 | +0.006071 | +0.005580 |
| O->E | +0.011907 | [+0.007223, +0.016591] | 53 / 0 / 11 | yes | +0.010563 | +0.016932 | +0.009235 | +0.010897 |
| D->K | -0.000627 | [-0.004161, +0.002907] | 34 / 0 / 30 | no | +0.003345 | -0.003595 | -0.001638 | -0.000619 |
| D->T | +0.004991 | [+0.001614, +0.008367] | 47 / 0 / 17 | no | +0.006019 | +0.009724 | +0.001722 | +0.002498 |
| D->E | +0.009397 | [+0.005210, +0.013585] | 52 / 0 / 12 | no | +0.009958 | +0.014930 | +0.004886 | +0.007814 |
| K->T | +0.005617 | [+0.003260, +0.007975] | 54 / 0 / 10 | no | +0.002673 | +0.013319 | +0.003360 | +0.003117 |
| A->T | +0.009315 | [+0.004470, +0.014160] | 48 / 0 / 16 | no | +0.006728 | +0.020394 | +0.006895 | +0.003243 |
| P->T | +0.002522 | [-0.001088, +0.006132] | 36 / 0 / 28 | no | +0.002451 | +0.004337 | +0.001650 | +0.001648 |
| T->E | +0.004407 | [+0.002540, +0.006273] | 52 / 0 / 12 | no | +0.003940 | +0.005206 | +0.003164 | +0.005317 |
| X->T | -0.243429 | [-0.287801, -0.199057] | 0 / 0 / 64 | no | -0.212486 | -0.288324 | -0.199655 | -0.273251 |

### Hit fraction

The simultaneous critical value is 2.790604.

| Pair | Mean | Simultaneous 95% | Wins / ties / losses | Rescues / regressions | English | Chinese | math | QA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| O->D | +0.000977 | [-0.001042, +0.002995] | 27 / 17 / 20 | 72 / 56 | +0.001953 | +0.001953 | +0.002441 | -0.002441 |
| O->K | +0.000183 | [-0.001728, +0.002094] | 24 / 16 / 24 | 63 / 60 | +0.000488 | -0.001465 | +0.000732 | +0.000977 |
| O->T | +0.000244 | [-0.001753, +0.002241] | 23 / 21 / 20 | 95 / 91 | +0.002197 | -0.003174 | +0.002930 | -0.000977 |
| O->E | +0.001282 | [-0.000940, +0.003503] | 30 / 14 / 20 | 127 / 106 | +0.003906 | -0.001221 | +0.004150 | -0.001709 |
| D->K | -0.000793 | [-0.003061, +0.001474] | 19 / 21 / 24 | 67 / 80 | -0.001465 | -0.003418 | -0.001709 | +0.003418 |
| D->T | -0.000732 | [-0.002740, +0.001275] | 24 / 16 / 24 | 80 / 92 | +0.000244 | -0.005127 | +0.000488 | +0.001465 |
| D->E | +0.000305 | [-0.001942, +0.002552] | 26 / 13 / 25 | 107 / 102 | +0.001953 | -0.003174 | +0.001709 | +0.000732 |
| K->T | +0.000061 | [-0.001734, +0.001856] | 21 / 25 / 18 | 60 / 59 | +0.001709 | -0.001709 | +0.002197 | -0.001953 |
| A->T | +0.000549 | [-0.001462, +0.002561] | 24 / 19 / 21 | 74 / 65 | +0.000732 | +0.000244 | +0.002197 | -0.000977 |
| P->T | -0.000122 | [-0.002075, +0.001831] | 19 / 24 / 21 | 60 / 62 | +0.000488 | -0.000732 | -0.000488 | +0.000244 |
| T->E | +0.001038 | [-0.000683, +0.002758] | 24 / 26 / 14 | 54 / 37 | +0.001709 | +0.001953 | +0.001221 | -0.000732 |
| X->T | -0.024963 | [-0.033426, -0.016501] | 6 / 2 / 56 | 480 / 889 | -0.012695 | -0.033447 | -0.026367 | -0.027344 |

## Development decisions

A material gain requires a nonconstant loss contrast with a mean decrease of at least 0.01 nats and a simultaneous lower bound above zero. A nonconstant hit contrast with an upper bound below zero blocks a gain. Decisions use unrounded values.

Prioritize T if O->T, D->T, K->T and A->T are all material. Otherwise prioritize K if O->K and D->K are both material. Otherwise retain O. The separate P->T flag uses the same rule. O->D is a calibration check. D->E, O->E, T->E and X->T are exploratory.

Development priority is **O**. Extra memory history **did not meet** the P->T criterion.

These intervals describe variation across these development histories. P->T cannot identify which distant evidence was used. The panel cannot establish performance across training seeds or a serving cost advantage.
