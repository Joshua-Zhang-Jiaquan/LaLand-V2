# Which part of the gain depends on Credit?

Each blend keeps 75% of the same contextual prediction. All four heads use the same F2 step 11,778 states. Loss is in nats per accepted token. Each forecast scores the same 16,384 targets.

| Step 4,096 head | First read | Second read | Gain from second | Pointwise 95% | Adjusted p |
|---|---:|---:|---:|---:|---:|
| Plain | 2.627991 | 2.624100 | 0.003892 | [0.002836, 0.004934] | 0.000360 |
| Confidence | 2.628433 | 2.625184 | 0.003250 | [0.001675, 0.004575] | 0.000360 |
| Follow | 2.628374 | 2.624419 | 0.003955 | [0.001862, 0.005663] | 0.000360 |
| Credit | 2.627522 | 2.622000 | 0.005523 | [0.003851, 0.007354] | 0.000360 |

## Two ways to break down the same gain

Each row accounts for the full improvement over contextual. The rows overlap. Shares are ratios of sample means.

| Intermediate blend | Gain already present | Additional gain to Credit final | Share already present |
|---|---:|---:|---:|
| plain.final | 0.016140 | 0.002100 | 88.5% |
| credit.initial | 0.012717 | 0.005523 | 69.7% |

## All 18 paired loss comparisons

Positive gains favor the left side. Intervals use paired, domain-stratified document resampling. Adjusted probabilities use Holm within these 18 tests and a factor of two for the planned groups. Passing requires a gain of at least 0.01 nats, a positive lower limit and an adjusted p below 0.05.

| Left | Right | Gain | Pointwise 95% | Adjusted p | Wins / ties / losses | Omit best | Pass |
|---|---|---:|---:|---:|---:|---:|---|
| credit.final | native | 0.857844 | [0.705142, 1.020029] | 0.000360 | 64 / 0 / 0 | 0.825416 | Yes |
| credit.final | edit | 0.295741 | [0.256800, 0.340582] | 0.000360 | 64 / 0 / 0 | 0.280543 | Yes |
| credit.final | complete | 0.201799 | [0.177737, 0.229464] | 0.000360 | 64 / 0 / 0 | 0.192353 | Yes |
| credit.final | cache | 0.312823 | [0.258585, 0.373967] | 0.000360 | 64 / 0 / 0 | 0.294119 | Yes |
| credit.final | shared | 0.176497 | [0.150890, 0.205423] | 0.000360 | 63 / 0 / 1 | 0.166487 | Yes |
| credit.final | context_alternative | 0.020820 | [0.014023, 0.028097] | 0.000360 | 54 / 0 / 10 | 0.019061 | Yes |
| credit.final | contextual | 0.018240 | [0.012272, 0.025311] | 0.000360 | 55 / 0 / 9 | 0.016246 | Yes |
| credit.final | credit.final.sparse | 0.100019 | [0.084972, 0.116566] | 0.000360 | 62 / 0 / 2 | 0.095303 | Yes |
| credit.final | plain.initial | 0.005992 | [0.004319, 0.007718] | 0.000360 | 53 / 0 / 11 | 0.005541 | No |
| credit.final | plain.final | 0.002100 | [0.000751, 0.003533] | 0.008900 | 40 / 0 / 24 | 0.001840 | No |
| credit.final | confidence.initial | 0.006433 | [0.004840, 0.008151] | 0.000360 | 56 / 0 / 8 | 0.006021 | No |
| credit.final | confidence.final | 0.003184 | [0.001812, 0.004808] | 0.000360 | 46 / 0 / 18 | 0.002627 | No |
| credit.final | follow.initial | 0.006374 | [0.004519, 0.008400] | 0.000360 | 57 / 0 / 7 | 0.005830 | No |
| credit.final | follow.final | 0.002419 | [0.001172, 0.003896] | 0.000360 | 43 / 0 / 21 | 0.001949 | No |
| credit.final | credit.initial | 0.005523 | [0.003851, 0.007354] | 0.000360 | 55 / 0 / 9 | 0.004967 | No |
| plain.final | plain.initial | 0.003892 | [0.002836, 0.004934] | 0.000360 | 52 / 0 / 12 | 0.003701 | No |
| confidence.final | confidence.initial | 0.003250 | [0.001675, 0.004575] | 0.000360 | 53 / 0 / 11 | 0.002996 | No |
| follow.final | follow.initial | 0.003955 | [0.001862, 0.005663] | 0.000360 | 57 / 0 / 7 | 0.003637 | No |

## Domain gains

Each domain mean covers 16 documents. Keep all four, regardless of sign.

| Left | Right | English | Chinese | Math | QA |
|---|---|---:|---:|---:|---:|
| credit.final | native | 0.682659 | 1.246421 | 0.666946 | 0.835349 |
| credit.final | edit | 0.225439 | 0.362596 | 0.266666 | 0.328264 |
| credit.final | complete | 0.143001 | 0.261987 | 0.189155 | 0.213055 |
| credit.final | cache | 0.254086 | 0.439901 | 0.248147 | 0.309159 |
| credit.final | shared | 0.126243 | 0.217954 | 0.176378 | 0.185414 |
| credit.final | context_alternative | 0.014993 | 0.035417 | 0.016272 | 0.016598 |
| credit.final | contextual | 0.016919 | 0.027165 | 0.015260 | 0.013615 |
| credit.final | credit.final.sparse | 0.110623 | 0.123834 | 0.070492 | 0.095127 |
| credit.final | plain.initial | 0.006382 | 0.006164 | 0.004821 | 0.006600 |
| credit.final | plain.final | 0.002360 | 0.002321 | 0.002163 | 0.001555 |
| credit.final | confidence.initial | 0.005889 | 0.006154 | 0.005408 | 0.008283 |
| credit.final | confidence.final | 0.002099 | 0.005295 | 0.002187 | 0.003154 |
| credit.final | follow.initial | 0.005693 | 0.006799 | 0.005621 | 0.007383 |
| credit.final | follow.final | 0.001148 | 0.004927 | 0.001862 | 0.001739 |
| credit.final | credit.initial | 0.005378 | 0.006844 | 0.003801 | 0.006067 |
| plain.final | plain.initial | 0.004022 | 0.003842 | 0.002658 | 0.005045 |
| confidence.final | confidence.initial | 0.003790 | 0.000859 | 0.003221 | 0.005129 |
| follow.final | follow.initial | 0.004545 | 0.001873 | 0.003759 | 0.005644 |
