# Neural and lookup history on the shifted development sample

Each view scores 256 targets on each of 64 documents. Losses are nats per target. Positive contrasts favor the reader on the right. Widths include the targets. C uses neural width first and lookup width second. Only loss is available for C(4,16).

Each family uses 20,000 paired document resamples stratified by domain, NumPy PCG64 seed 177313 and linear quantiles. Fixed contrasts cannot pass a directional check. Checks use unrounded values.

## History

The simultaneous family includes 12 comparisons. The standardized critical value is 2.575092.

| View | Reader | NLL | English | Chinese | math | QA |
| --- | --- | --- | --- | --- | --- | --- |
| F1 | N(4) | 3.490894 | 3.788602 | 4.469481 | 2.963748 | 2.741744 |
| F1 | N(16) | 3.493917 | 3.794656 | 4.469611 | 2.972321 | 2.739079 |
| F1 | R(4) | 2.797475 | 3.224968 | 3.522520 | 2.385501 | 2.056910 |
| F1 | R(16) | 2.646721 | 3.133607 | 3.221974 | 2.319910 | 1.911394 |
| F1 | C(4,4) | 3.127665 | 3.472519 | 3.908987 | 2.683252 | 2.445902 |
| F1 | C(4,16) | 3.038564 | 3.448430 | 3.656912 | 2.658244 | 2.390668 |
| F1 | C(16,4) | 3.128780 | 3.479690 | 3.902998 | 2.689090 | 2.443341 |
| F1 | C(16,16) | 3.045854 | 3.455876 | 3.669474 | 2.663975 | 2.394090 |
| F2 | N(4) | 3.480758 | 3.791122 | 4.429157 | 2.966202 | 2.736553 |
| F2 | N(16) | 3.479843 | 3.788378 | 4.429172 | 2.974024 | 2.727801 |
| F2 | R(4) | 2.793136 | 3.216190 | 3.510413 | 2.389597 | 2.056343 |
| F2 | R(16) | 2.640240 | 3.122638 | 3.209916 | 2.322338 | 1.906066 |
| F2 | C(4,4) | 3.120826 | 3.465702 | 3.885758 | 2.687699 | 2.444145 |
| F2 | C(4,16) | 3.034984 | 3.440613 | 3.643123 | 2.665189 | 2.391012 |
| F2 | C(16,4) | 3.120477 | 3.470119 | 3.881649 | 2.694196 | 2.435945 |
| F2 | C(16,16) | 3.040960 | 3.445122 | 3.656069 | 2.672658 | 2.389990 |

| View | Loss contrast | Mean | Bootstrap SD | Pointwise 95% | Joint 95% |
| --- | --- | --- | --- | --- | --- |
| F1 | C(4,4) − C(4,16) | 0.089102 | 0.029062 | [0.039397, 0.152028] | [0.014264, 0.163939] |
| F1 | C(16,4) − C(16,16) | 0.082926 | 0.027777 | [0.035519, 0.143268] | [0.011397, 0.154456] |
| F1 | C(4,16) − C(16,16) | -0.007290 | 0.002546 | [-0.012415, -0.002431] | [-0.013846, -0.000734] |
| F1 | N(16) − C(4,16) | 0.455353 | 0.064945 | [0.332475, 0.588477] | [0.288113, 0.622593] |
| F1 | C(4,16) − R(16) | 0.391842 | 0.024241 | [0.345606, 0.440616] | [0.329420, 0.454264] |
| F1 | R(4) − R(16) | 0.150754 | 0.032224 | [0.095377, 0.220559] | [0.067774, 0.233733] |
| F2 | C(4,4) − C(4,16) | 0.085842 | 0.028315 | [0.037315, 0.147200] | [0.012927, 0.158756] |
| F2 | C(16,4) − C(16,16) | 0.079518 | 0.027177 | [0.033251, 0.138360] | [0.009534, 0.149501] |
| F2 | C(4,16) − C(16,16) | -0.005975 | 0.002447 | [-0.010847, -0.001286] | [-0.012276, 0.000325] |
| F2 | N(16) − C(4,16) | 0.444859 | 0.064240 | [0.323717, 0.576711] | [0.279436, 0.610282] |
| F2 | C(4,16) − R(16) | 0.394745 | 0.024701 | [0.347628, 0.444500] | [0.331138, 0.458351] |
| F2 | R(4) − R(16) | 0.152896 | 0.031758 | [0.098150, 0.221214] | [0.071117, 0.234675] |

| Check | Result |
| --- | --- |
| F1 lookup gain at both neural widths | pass |
| F2 lookup gain at both neural widths | pass |
| F2 short neural path quality criteria | pass |

The lookup checks require both joint lower limits above zero. The short path requires a positive joint lower limit against N(16) and a joint upper limit below 0.01 for C(4,16) − C(16,16). Serving cost requires separate timing.

### Difference in gains over native

Subtract F1's gain from F2's gain at the same width. The checkpoints were trained separately, so these differences cannot isolate the second query.

| Gain | F2 − F1 | Pointwise 95% |
| --- | --- | --- |
| N(4) − R(4) | -0.005796 | [-0.012725, 0.001126] |
| N(16) − R(16) | -0.007591 | [-0.015438, 0.000163] |
| N(4) − C(4,4) | -0.003296 | [-0.008962, 0.002365] |
| N(16) − C(16,16) | -0.009179 | [-0.015632, -0.003005] |

## Offered successors

The simultaneous family includes 8 comparisons. The standardized critical value is 2.530582.

| View | Reader | NLL | English | Chinese | math | QA | Top one % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F1 4K | original | 3.127665 | 3.472519 | 3.908987 | 2.683252 | 2.445902 | 44.8303 |
| F1 4K | counts | 3.127394 | 3.471757 | 3.908383 | 2.683444 | 2.445992 | 44.8547 |
| F1 4K | expected | 3.127428 | 3.472264 | 3.908676 | 2.683400 | 2.445372 | 44.8181 |
| F1 16K | original | 3.045854 | 3.455876 | 3.669474 | 2.663975 | 2.394090 | 46.2097 |
| F1 16K | counts | 3.045277 | 3.454890 | 3.669320 | 2.663447 | 2.393449 | 46.2036 |
| F1 16K | expected | 3.045586 | 3.455749 | 3.669051 | 2.664089 | 2.393456 | 46.1853 |
| F2 4K | original | 3.120826 | 3.465702 | 3.885758 | 2.687699 | 2.444145 | 44.6350 |
| F2 4K | counts | 3.120610 | 3.464984 | 3.885191 | 2.688016 | 2.444249 | 44.6411 |
| F2 4K | expected | 3.120644 | 3.465428 | 3.885589 | 2.687901 | 2.443656 | 44.6533 |
| F2 16K | original | 3.040960 | 3.445122 | 3.656069 | 2.672658 | 2.389990 | 46.0144 |
| F2 16K | counts | 3.040409 | 3.444198 | 3.655787 | 2.672207 | 2.389445 | 46.0022 |
| F2 16K | expected | 3.040697 | 3.444885 | 3.655765 | 2.672740 | 2.389400 | 46.0083 |

| View | Loss contrast | Mean | Bootstrap SD | Pointwise 95% | Joint 95% |
| --- | --- | --- | --- | --- | --- |
| F1 4K | original − expected | 0.000237 | 0.000200 | [-0.000146, 0.000636] | [-0.000268, 0.000742] |
| F1 4K | counts − expected | -0.000034 | 0.000285 | [-0.000563, 0.000547] | [-0.000755, 0.000687] |
| F1 16K | original − expected | 0.000267 | 0.000210 | [-0.000140, 0.000678] | [-0.000264, 0.000799] |
| F1 16K | counts − expected | -0.000310 | 0.000256 | [-0.000818, 0.000185] | [-0.000957, 0.000337] |
| F2 4K | original − expected | 0.000182 | 0.000194 | [-0.000192, 0.000572] | [-0.000309, 0.000674] |
| F2 4K | counts − expected | -0.000034 | 0.000285 | [-0.000567, 0.000541] | [-0.000756, 0.000689] |
| F2 16K | original − expected | 0.000262 | 0.000204 | [-0.000129, 0.000669] | [-0.000254, 0.000779] |
| F2 16K | counts − expected | -0.000288 | 0.000250 | [-0.000785, 0.000191] | [-0.000921, 0.000345] |

| View | Exact | Short | Empty | Offers | Peak | Multi | Multi % | With history | Eligible |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F1 4K | 4101 | 10066 | 2217 | 36690 | 12 | 8585 | 52.3987 | 7569 | 3296 |
| F1 16K | 5126 | 10014 | 1244 | 42056 | 12 | 9372 | 57.2021 | 8282 | 3762 |
| F2 4K | 4101 | 10066 | 2217 | 36690 | 12 | 8585 | 52.3987 | 7569 | 3296 |
| F2 16K | 5126 | 10014 | 1244 | 42056 | 12 | 9372 | 57.2021 | 8282 | 3762 |

Offers count distinct positive additions per prediction, summed over the suffixes. Multi requires at least two. Eligible also requires the accepted ID among them. All positions contribute to the losses. Ambiguity flags possible top-one changes from FP32 candidate rounding. Change counts compare each reader with original.

| View | Reader | Ambiguous | Forecast changed | Loss changed | Top changed |
| --- | --- | --- | --- | --- | --- |
| F1 4K | original | 8 | 0 | 0 | 0 |
| F1 4K | counts | 5 | 5324 | 2383 | 209 |
| F1 4K | expected | 0 | 7569 | 2980 | 242 |
| F1 16K | original | 6 | 0 | 0 | 0 |
| F1 16K | counts | 4 | 6019 | 2737 | 277 |
| F1 16K | expected | 0 | 8282 | 3406 | 286 |
| F2 4K | original | 2 | 0 | 0 | 0 |
| F2 4K | counts | 0 | 5324 | 2383 | 219 |
| F2 4K | expected | 0 | 7569 | 2980 | 245 |
| F2 16K | original | 13 | 0 | 0 | 0 |
| F2 16K | counts | 6 | 6019 | 2737 | 258 |
| F2 16K | expected | 2 | 8282 | 3406 | 272 |

| View | Expected versus | Corrections | Regressions | Hit change (pp) |
| --- | --- | --- | --- | --- |
| F1 4K | original | 27 | 29 | -0.0122 |
| F1 4K | counts | 30 | 36 | -0.0366 |
| F1 16K | original | 33 | 37 | -0.0244 |
| F1 16K | counts | 34 | 37 | -0.0183 |
| F2 4K | original | 32 | 29 | 0.0183 |
| F2 4K | counts | 37 | 35 | 0.0122 |
| F2 16K | original | 34 | 35 | -0.0061 |
| F2 16K | counts | 37 | 36 | 0.0061 |

| F2 16K check | Result |
| --- | --- |
| Both joint lower limits above zero | fail |
| Also both mean gains at least 0.001 | fail |

Hit differences are descriptive. The intervals reflect familiar development documents and one training seed. These results cannot establish quality at 262K or 524K.
