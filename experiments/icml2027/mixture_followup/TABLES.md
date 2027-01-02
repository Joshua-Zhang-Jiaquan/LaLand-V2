# Two development groups on the same frozen F2

[Interpretation and limits](README.md) · [First group](../mixture_transfer/README.md)

The chosen probability mixture uses 75% contextual and 25% Credit final. All blended alternatives below use 25% of the indicated head unless a different weight is explicit. Each document contributes 256 accepted next-token targets.

## Descriptive loss in nats per target

| Reader | First 64 | Remaining 172 | All 236 |
| --- | ---: | ---: | ---: |
| native | 3.479843 | 3.752346 | 3.678447 |
| edit | 2.917741 | 3.098367 | 3.049384 |
| complete | 2.823799 | 3.010372 | 2.959776 |
| cache | 2.934823 | 3.139174 | 3.083757 |
| shared | 2.798497 | 2.983960 | 2.933665 |
| context_alternative | 2.642820 | 2.833224 | 2.781589 |
| contextual | 2.640240 | 2.832652 | 2.780472 |
| credit.final.sparse | 2.722019 | 2.925809 | 2.870544 |
| plain.initial | 2.627991 | 2.825477 | 2.771922 |
| plain.final | 2.624100 | 2.821328 | 2.767842 |
| confidence.initial | 2.628433 | 2.824637 | 2.771429 |
| confidence.final | 2.625184 | 2.820891 | 2.767817 |
| follow.initial | 2.628374 | 2.824808 | 2.771538 |
| follow.final | 2.624419 | 2.820303 | 2.767182 |
| credit.initial | 2.627522 | 2.824314 | 2.770947 |
| credit.final | 2.622000 | 2.819505 | 2.765944 |

The final column is weighted by 64 and 172. Its denominators are 60,416 targets, 236 documents and 59 documents in each of four domains. The final column carries no pooled confidence interval or significance test.

## How much of the improvement remains with a simpler head?

Gain is contextual loss minus Credit final loss. Plain share is the fraction of that gain retained by substituting Plain final. The two increments use different comparators and must not be added.

| Documents | Gain | Relative NLL gain | Plain share | Over Plain final | Over Credit initial |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.018240 | 0.691% | 88.49% | 0.002100 | 0.005523 |
| 172 | 0.013147 | 0.464% | 86.13% | 0.001823 | 0.004809 |
| 236 | 0.014528 | 0.523% | 86.94% | 0.001898 | 0.005002 |

## Paired gains across all 236 histories

Positive loss differences favor the first reader. Each domain mean weights the two groups by 16 and 43. Counts refer to whole documents.

| Comparison | Mean | English | Chinese | Math | QA | Wins | Ties | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| credit.final vs native | 0.912503 | 0.711874 | 1.187998 | 0.859846 | 0.890294 | 235 | 0 | 1 |
| credit.final vs edit | 0.283440 | 0.207220 | 0.320915 | 0.262714 | 0.342909 | 234 | 0 | 2 |
| credit.final vs complete | 0.193832 | 0.142956 | 0.228129 | 0.168268 | 0.235974 | 234 | 0 | 2 |
| credit.final vs cache | 0.317813 | 0.260284 | 0.388769 | 0.309990 | 0.312209 | 235 | 0 | 1 |
| credit.final vs shared | 0.167721 | 0.126590 | 0.189683 | 0.151284 | 0.203327 | 234 | 0 | 2 |
| credit.final vs context_alternative | 0.015645 | 0.014872 | 0.020994 | 0.012554 | 0.014160 | 190 | 0 | 46 |
| credit.final vs contextual | 0.014528 | 0.012261 | 0.019360 | 0.010611 | 0.015880 | 202 | 0 | 34 |
| credit.final vs credit.final.sparse | 0.104599 | 0.098940 | 0.139232 | 0.089760 | 0.090465 | 225 | 0 | 11 |
| credit.final vs plain.initial | 0.005977 | 0.005478 | 0.005619 | 0.006474 | 0.006338 | 195 | 0 | 41 |
| credit.final vs plain.final | 0.001898 | 0.001607 | 0.000937 | 0.003329 | 0.001719 | 151 | 0 | 85 |
| credit.final vs confidence.initial | 0.005485 | 0.004527 | 0.004631 | 0.006181 | 0.006602 | 199 | 0 | 37 |
| credit.final vs confidence.final | 0.001873 | 0.001234 | 0.001521 | 0.002599 | 0.002140 | 163 | 0 | 73 |
| credit.final vs follow.initial | 0.005594 | 0.004766 | 0.005472 | 0.006257 | 0.005880 | 198 | 0 | 38 |
| credit.final vs follow.final | 0.001237 | 0.000580 | 0.001485 | 0.001399 | 0.001486 | 151 | 0 | 85 |
| credit.final vs credit.initial | 0.005002 | 0.004499 | 0.005293 | 0.005351 | 0.004868 | 195 | 0 | 41 |
| plain.final vs plain.initial | 0.004079 | 0.003871 | 0.004682 | 0.003145 | 0.004619 | 197 | 0 | 39 |
| confidence.final vs confidence.initial | 0.003612 | 0.003293 | 0.003110 | 0.003583 | 0.004462 | 190 | 0 | 46 |
| follow.final vs follow.initial | 0.004356 | 0.004187 | 0.003988 | 0.004857 | 0.004394 | 195 | 0 | 41 |

## Mixture weight sensitivity

The training-validation choice stays at 25%. This table reports development outcomes without selecting another weight.

| Credit final fraction | First 64 | Remaining 172 |
| --- | ---: | ---: |
| 0 | 2.640240 | 2.832652 |
| 0.125 | 2.627168 | 2.823075 |
| 0.25 | 2.622000 | 2.819505 |
| 0.375 | 2.621521 | 2.820225 |
| 0.5 | 2.625290 | 2.824969 |
| 0.625 | 2.633583 | 2.834090 |
| 0.75 | 2.647476 | 2.848712 |
| 0.875 | 2.669942 | 2.871875 |
| 1 | 2.722019 | 2.925809 |

## Remaining 172 by domain

Credit final at 25% compared with each control at the same mixture weight where applicable. Each domain contributes 43 documents.

| Control | English | Chinese | Math | QA |
| --- | ---: | ---: | ---: | ---: |
| native | 0.722745 | 1.166259 | 0.931623 | 0.910738 |
| edit | 0.200441 | 0.305405 | 0.261244 | 0.348359 |
| complete | 0.142940 | 0.215530 | 0.160496 | 0.244502 |
| cache | 0.262591 | 0.369743 | 0.333001 | 0.313344 |
| shared | 0.126719 | 0.179164 | 0.141947 | 0.209993 |
| context_alternative | 0.014827 | 0.015628 | 0.011170 | 0.013252 |
| contextual | 0.010527 | 0.016456 | 0.008882 | 0.016723 |
| credit.final.sparse | 0.094593 | 0.144962 | 0.096929 | 0.088731 |
| plain.initial | 0.005142 | 0.005417 | 0.007089 | 0.006241 |
| plain.final | 0.001326 | 0.000422 | 0.003763 | 0.001780 |
| confidence.initial | 0.004020 | 0.004065 | 0.006469 | 0.005976 |
| confidence.final | 0.000912 | 0.000117 | 0.002752 | 0.001762 |
| follow.initial | 0.004422 | 0.004978 | 0.006493 | 0.005320 |
| follow.final | 0.000368 | 0.000204 | 0.001227 | 0.001392 |
| credit.initial | 0.004171 | 0.004715 | 0.005927 | 0.004422 |

## Remaining 172 · 39 selection comparisons

Positive gain favors the first forecast. Intervals are pointwise. Each family uses Holm adjustment with a factor of two for the two groups. Passing requires a gain of at least 0.01, a positive lower bound and adjusted p below 0.05. Omit best excludes the single most favorable history.

| Comparison | Gain | 95% interval | Adjusted p | Wins / ties / losses | Omit best | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| credit.final.constant2 vs native | 0.932841 | [0.818789, 1.057175] | 0.000780 | 171 / 0 / 1 | 0.904784 | Yes |
| credit.final.constant2 vs edit | 0.278862 | [0.256253, 0.301917] | 0.000780 | 170 / 0 / 2 | 0.275541 | Yes |
| credit.final.constant2 vs complete | 0.190867 | [0.176257, 0.206034] | 0.000780 | 170 / 0 / 2 | 0.188542 | Yes |
| credit.final.constant2 vs cache | 0.319670 | [0.286223, 0.355020] | 0.000780 | 171 / 0 / 1 | 0.313789 | Yes |
| credit.final.constant2 vs shared | 0.164456 | [0.152376, 0.177084] | 0.000780 | 171 / 0 / 1 | 0.162713 | Yes |
| credit.final.constant2 vs context_alternative | 0.013719 | [0.010681, 0.016636] | 0.000780 | 136 / 0 / 36 | 0.013241 | Yes |
| credit.final.constant2 vs contextual | 0.013147 | [0.011229, 0.015195] | 0.000780 | 147 / 0 / 25 | 0.012873 | Yes |
| credit.final.constant2 vs plain.initial.sparse | 0.147958 | [0.134737, 0.161917] | 0.000780 | 169 / 0 / 3 | 0.145828 | Yes |
| credit.final.constant2 vs plain.final.sparse | 0.117989 | [0.106132, 0.130429] | 0.000780 | 165 / 0 / 7 | 0.116194 | Yes |
| credit.final.constant2 vs confidence.initial.sparse | 0.139352 | [0.125813, 0.153404] | 0.000780 | 168 / 0 / 4 | 0.137097 | Yes |
| credit.final.constant2 vs confidence.final.sparse | 0.112093 | [0.099772, 0.124891] | 0.000780 | 164 / 0 / 8 | 0.110117 | Yes |
| credit.final.constant2 vs follow.initial.sparse | 0.137069 | [0.123941, 0.150709] | 0.000780 | 168 / 0 / 4 | 0.134754 | Yes |
| credit.final.constant2 vs follow.final.sparse | 0.108967 | [0.096447, 0.122137] | 0.000780 | 164 / 0 / 8 | 0.106422 | Yes |
| credit.final.constant2 vs credit.initial.sparse | 0.136673 | [0.123447, 0.150576] | 0.000780 | 168 / 0 / 4 | 0.134431 | Yes |
| credit.final.constant2 vs credit.final.sparse | 0.106304 | [0.094073, 0.119051] | 0.000780 | 163 / 0 / 9 | 0.104103 | Yes |
| credit.final.constant2 vs credit.final.constant1 | 0.003570 | [0.002717, 0.004465] | 0.000780 | 122 / 0 / 50 | 0.003438 | No |
| credit.final.constant2 vs credit.final.constant3 | 0.000720 | [-0.000175, 0.001599] | 0.950230 | 92 / 0 / 80 | 0.000629 | No |
| credit.final.constant2 vs credit.final.constant4 | 0.005464 | [0.003585, 0.007333] | 0.000780 | 112 / 0 / 60 | 0.005265 | No |
| credit.final.constant2 vs credit.final.constant5 | 0.014585 | [0.011544, 0.017629] | 0.000780 | 134 / 0 / 38 | 0.014253 | Yes |
| credit.final.constant2 vs credit.final.constant6 | 0.029207 | [0.024682, 0.033753] | 0.000780 | 146 / 0 / 26 | 0.028704 | Yes |
| credit.final.constant2 vs credit.final.constant7 | 0.052370 | [0.045723, 0.059039] | 0.000780 | 154 / 0 / 18 | 0.051494 | Yes |
| credit.final.constant2 vs credit.final.all0 | 0.000573 | [-0.000683, 0.001638] | 1.000000 | 129 / 0 / 43 | 0.000532 | No |
| credit.final.constant2 vs plain.final.all0 | 0.003000 | [0.001554, 0.004306] | 0.000780 | 128 / 0 / 44 | 0.002907 | No |
| credit.final.constant2 vs confidence.final.all0 | 0.002014 | [0.000571, 0.003275] | 0.036680 | 129 / 0 / 43 | 0.001903 | No |
| credit.final.constant2 vs follow.final.all0 | 0.001358 | [-0.000013, 0.002554] | 0.436196 | 132 / 0 / 40 | 0.001245 | No |
| credit.final.constant2 vs credit.final.copy0 | 0.000823 | [-0.000663, 0.002148] | 1.000000 | 116 / 0 / 56 | 0.000747 | No |
| credit.final.constant2 vs credit.final.native0 | 0.001279 | [-0.000028, 0.002437] | 0.436196 | 129 / 0 / 43 | 0.001219 | No |
| credit.final.all0 vs credit.final.constant1 | 0.002997 | [0.001309, 0.004920] | 0.011360 | 76 / 0 / 96 | 0.002535 | No |
| credit.final.all0 vs credit.final.constant3 | 0.000147 | [-0.000795, 0.001161] | 1.000000 | 56 / 0 / 116 | -0.000058 | No |
| credit.final.all0 vs credit.final.constant4 | 0.004891 | [0.003360, 0.006485] | 0.000780 | 92 / 0 / 80 | 0.004662 | No |
| credit.final.all0 vs credit.final.constant5 | 0.014012 | [0.011458, 0.016671] | 0.000780 | 130 / 0 / 42 | 0.013650 | Yes |
| credit.final.all0 vs credit.final.constant6 | 0.028634 | [0.024640, 0.032761] | 0.000780 | 150 / 0 / 22 | 0.028102 | Yes |
| credit.final.all0 vs credit.final.constant7 | 0.051797 | [0.045688, 0.058082] | 0.000780 | 163 / 0 / 9 | 0.050962 | Yes |
| credit.final.all0 vs credit.final.sparse | 0.105731 | [0.094094, 0.118017] | 0.000780 | 168 / 0 / 4 | 0.103570 | Yes |
| credit.final.all0 vs contextual | 0.012574 | [0.010003, 0.015423] | 0.000780 | 125 / 0 / 47 | 0.011970 | Yes |
| plain.final.sparse vs plain.initial.sparse | 0.029969 | [0.026447, 0.033727] | 0.000780 | 162 / 0 / 10 | 0.029221 | Yes |
| confidence.final.sparse vs confidence.initial.sparse | 0.027258 | [0.023877, 0.030866] | 0.000780 | 163 / 0 / 9 | 0.026583 | Yes |
| follow.final.sparse vs follow.initial.sparse | 0.028102 | [0.024397, 0.032047] | 0.000780 | 159 / 0 / 13 | 0.027447 | Yes |
| credit.final.sparse vs credit.initial.sparse | 0.030369 | [0.026310, 0.034746] | 0.000780 | 162 / 0 / 10 | 0.029308 | Yes |

## Remaining 172 · 18 common-weight comparisons

Positive gain favors the first forecast. Intervals are pointwise. Each family uses Holm adjustment with a factor of two for the two groups. Passing requires a gain of at least 0.01, a positive lower bound and adjusted p below 0.05. Omit best excludes the single most favorable history.

| Comparison | Gain | 95% interval | Adjusted p | Wins / ties / losses | Omit best | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| credit.final vs native | 0.932841 | [0.818789, 1.057175] | 0.000360 | 171 / 0 / 1 | 0.904784 | Yes |
| credit.final vs edit | 0.278862 | [0.256253, 0.301917] | 0.000360 | 170 / 0 / 2 | 0.275541 | Yes |
| credit.final vs complete | 0.190867 | [0.176257, 0.206034] | 0.000360 | 170 / 0 / 2 | 0.188542 | Yes |
| credit.final vs cache | 0.319670 | [0.286223, 0.355020] | 0.000360 | 171 / 0 / 1 | 0.313789 | Yes |
| credit.final vs shared | 0.164456 | [0.152376, 0.177084] | 0.000360 | 171 / 0 / 1 | 0.162713 | Yes |
| credit.final vs context_alternative | 0.013719 | [0.010681, 0.016636] | 0.000360 | 136 / 0 / 36 | 0.013241 | Yes |
| credit.final vs contextual | 0.013147 | [0.011229, 0.015195] | 0.000360 | 147 / 0 / 25 | 0.012873 | Yes |
| credit.final vs credit.final.sparse | 0.106304 | [0.094073, 0.119051] | 0.000360 | 163 / 0 / 9 | 0.104103 | Yes |
| credit.final vs plain.initial | 0.005972 | [0.004961, 0.006999] | 0.000360 | 142 / 0 / 30 | 0.005847 | No |
| credit.final vs plain.final | 0.001823 | [0.001115, 0.002544] | 0.000360 | 111 / 0 / 61 | 0.001742 | No |
| credit.final vs confidence.initial | 0.005132 | [0.004190, 0.006060] | 0.000360 | 143 / 0 / 29 | 0.005023 | No |
| credit.final vs confidence.final | 0.001386 | [0.000851, 0.001905] | 0.000360 | 117 / 0 / 55 | 0.001303 | No |
| credit.final vs follow.initial | 0.005303 | [0.004369, 0.006266] | 0.000360 | 141 / 0 / 31 | 0.005178 | No |
| credit.final vs follow.final | 0.000798 | [0.000422, 0.001184] | 0.000360 | 108 / 0 / 64 | 0.000716 | No |
| credit.final vs credit.initial | 0.004809 | [0.003921, 0.005692] | 0.000360 | 140 / 0 / 32 | 0.004707 | No |
| plain.final vs plain.initial | 0.004149 | [0.003418, 0.004898] | 0.000360 | 145 / 0 / 27 | 0.004052 | No |
| confidence.final vs confidence.initial | 0.003747 | [0.003044, 0.004471] | 0.000360 | 137 / 0 / 35 | 0.003636 | No |
| follow.final vs follow.initial | 0.004506 | [0.003609, 0.005412] | 0.000360 | 138 / 0 / 34 | 0.004389 | No |

The [selection](../mixture_transfer/mix-choice.json) uses the policy name `credit.final.constant2`. In the first family, `.sparse` denotes a stand-alone head. In the second, an unsuffixed head name denotes its contribution to a fixed 25% mixture. Intervals, raw probabilities and document counts are supplied aggregate statistics.
