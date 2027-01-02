# One decoder with two external probability distributions

## Fixed Credit fraction

A 25% weight on Credit won the training-side selection. The lowest observed development loss occurred at 37.5%. The choice remains 25%.

| Credit weight | Selection NLL | Development NLL |
|---:|---:|---:|
| 0% | 3.610513 | 2.640240 |
| 12.5% | 3.603561 | 2.627168 |
| 25% | 3.600582 | 2.622000 |
| 37.5% | 3.600869 | 2.621521 |
| 50% | 3.604373 | 2.625290 |
| 62.5% | 3.611463 | 2.633583 |
| 75% | 3.623116 | 2.647476 |
| 87.5% | 3.641895 | 2.669942 |
| 100% | 3.686961 | 2.722019 |

## All paired losses

Positive values favor the left system. Intervals are pointwise. Adjusted probabilities account for all 39 comparisons and both planned groups.

| Left | Right | Gain | 95% interval | Adjusted p | Wins / ties / losses | Omit best | Pass |
|---|---|---:|---:|---:|---:|---:|---|
| credit.final.constant2 | native | 0.857844 | [0.705142, 1.020029] | 0.000780 | 64 / 0 / 0 | 0.825416 | Yes |
| credit.final.constant2 | edit | 0.295741 | [0.256800, 0.340582] | 0.000780 | 64 / 0 / 0 | 0.280543 | Yes |
| credit.final.constant2 | complete | 0.201799 | [0.177737, 0.229464] | 0.000780 | 64 / 0 / 0 | 0.192353 | Yes |
| credit.final.constant2 | cache | 0.312823 | [0.258585, 0.373967] | 0.000780 | 64 / 0 / 0 | 0.294119 | Yes |
| credit.final.constant2 | shared | 0.176497 | [0.150890, 0.205423] | 0.000780 | 63 / 0 / 1 | 0.166487 | Yes |
| credit.final.constant2 | context_alternative | 0.020820 | [0.014023, 0.028097] | 0.000780 | 54 / 0 / 10 | 0.019061 | Yes |
| credit.final.constant2 | contextual | 0.018240 | [0.012272, 0.025311] | 0.000780 | 55 / 0 / 9 | 0.016246 | Yes |
| credit.final.constant2 | plain.initial.sparse | 0.138844 | [0.121570, 0.157171] | 0.000780 | 64 / 0 / 0 | 0.134628 | Yes |
| credit.final.constant2 | plain.final.sparse | 0.110903 | [0.095685, 0.127365] | 0.000780 | 63 / 0 / 1 | 0.106897 | Yes |
| credit.final.constant2 | confidence.initial.sparse | 0.134196 | [0.116329, 0.154172] | 0.000780 | 63 / 0 / 1 | 0.128295 | Yes |
| credit.final.constant2 | confidence.final.sparse | 0.109456 | [0.093585, 0.127574] | 0.000780 | 62 / 0 / 2 | 0.103921 | Yes |
| credit.final.constant2 | follow.initial.sparse | 0.130898 | [0.113244, 0.150535] | 0.000780 | 62 / 0 / 2 | 0.125347 | Yes |
| credit.final.constant2 | follow.final.sparse | 0.106994 | [0.090905, 0.125084] | 0.000780 | 62 / 0 / 2 | 0.101583 | Yes |
| credit.final.constant2 | credit.initial.sparse | 0.128357 | [0.111447, 0.147101] | 0.000780 | 62 / 0 / 2 | 0.123262 | Yes |
| credit.final.constant2 | credit.final.sparse | 0.100019 | [0.084972, 0.116566] | 0.000780 | 62 / 0 / 2 | 0.095303 | Yes |
| credit.final.constant2 | credit.final.constant1 | 0.005168 | [0.003228, 0.007358] | 0.000780 | 50 / 0 / 14 | 0.004464 | No |
| credit.final.constant2 | credit.final.constant3 | -0.000478 | [-0.002136, 0.001035] | 1.000000 | 30 / 0 / 34 | -0.000719 | No |
| credit.final.constant2 | credit.final.constant4 | 0.003291 | [0.000189, 0.006145] | 0.478235 | 40 / 0 / 24 | 0.002856 | No |
| credit.final.constant2 | credit.final.constant5 | 0.011583 | [0.007078, 0.015805] | 0.000780 | 51 / 0 / 13 | 0.011000 | Yes |
| credit.final.constant2 | credit.final.constant6 | 0.025476 | [0.019390, 0.031318] | 0.000780 | 58 / 0 / 6 | 0.024780 | Yes |
| credit.final.constant2 | credit.final.constant7 | 0.047942 | [0.039684, 0.056100] | 0.000780 | 60 / 0 / 4 | 0.046569 | Yes |
| credit.final.constant2 | credit.final.all0 | 0.000428 | [-0.001994, 0.002260] | 1.000000 | 49 / 0 / 15 | 0.000341 | No |
| credit.final.constant2 | plain.final.all0 | 0.002844 | [-0.000318, 0.005385] | 0.534475 | 46 / 0 / 18 | 0.002514 | No |
| credit.final.constant2 | confidence.final.all0 | 0.004506 | [0.002521, 0.006591] | 0.000780 | 53 / 0 / 11 | 0.003922 | No |
| credit.final.constant2 | follow.final.all0 | 0.003704 | [0.001924, 0.005448] | 0.001200 | 53 / 0 / 11 | 0.003296 | No |
| credit.final.constant2 | credit.final.copy0 | 0.001012 | [-0.002162, 0.003402] | 1.000000 | 41 / 0 / 23 | 0.000825 | No |
| credit.final.constant2 | credit.final.native0 | 0.001363 | [-0.001187, 0.003404] | 1.000000 | 44 / 0 / 20 | 0.001212 | No |
| credit.final.all0 | credit.final.constant1 | 0.004740 | [0.001393, 0.008980] | 0.086399 | 36 / 0 / 28 | 0.003113 | No |
| credit.final.all0 | credit.final.constant3 | -0.000906 | [-0.002328, 0.000805] | 1.000000 | 19 / 0 / 45 | -0.001437 | No |
| credit.final.all0 | credit.final.constant4 | 0.002863 | [0.000843, 0.005173] | 0.140959 | 33 / 0 / 31 | 0.002138 | No |
| credit.final.all0 | credit.final.constant5 | 0.011155 | [0.007899, 0.014590] | 0.000780 | 49 / 0 / 15 | 0.010283 | Yes |
| credit.final.all0 | credit.final.constant6 | 0.025048 | [0.020178, 0.030069] | 0.000780 | 59 / 0 / 5 | 0.024083 | Yes |
| credit.final.all0 | credit.final.constant7 | 0.047514 | [0.040341, 0.054852] | 0.000780 | 62 / 0 / 2 | 0.046179 | Yes |
| credit.final.all0 | credit.final.sparse | 0.099591 | [0.085003, 0.115803] | 0.000780 | 63 / 0 / 1 | 0.094913 | Yes |
| credit.final.all0 | contextual | 0.017812 | [0.010736, 0.026381] | 0.000780 | 47 / 0 / 17 | 0.015058 | Yes |
| plain.final.sparse | plain.initial.sparse | 0.027941 | [0.022794, 0.033000] | 0.000780 | 57 / 0 / 7 | 0.027200 | Yes |
| confidence.final.sparse | confidence.initial.sparse | 0.024739 | [0.019019, 0.030135] | 0.000780 | 58 / 0 / 6 | 0.023874 | Yes |
| follow.final.sparse | follow.initial.sparse | 0.023905 | [0.016788, 0.030274] | 0.000780 | 57 / 0 / 7 | 0.023150 | Yes |
| credit.final.sparse | credit.initial.sparse | 0.028338 | [0.022292, 0.034548] | 0.000780 | 59 / 0 / 5 | 0.026716 | Yes |

## Gain by domain at the frozen weight

Each domain contributes 16 documents. These averages are descriptive.

| Comparator | English | Chinese | Math | QA |
|---|---:|---:|---:|---:|
| native | 0.682659 | 1.246421 | 0.666946 | 0.835349 |
| edit | 0.225439 | 0.362596 | 0.266666 | 0.328264 |
| complete | 0.143001 | 0.261987 | 0.189155 | 0.213055 |
| cache | 0.254086 | 0.439901 | 0.248147 | 0.309159 |
| shared | 0.126243 | 0.217954 | 0.176378 | 0.185414 |
| context_alternative | 0.014993 | 0.035417 | 0.016272 | 0.016598 |
| contextual | 0.016919 | 0.027165 | 0.015260 | 0.013615 |
| plain.initial.sparse | 0.149070 | 0.161398 | 0.108276 | 0.136632 |
| plain.final.sparse | 0.122399 | 0.132361 | 0.083013 | 0.105838 |
| confidence.initial.sparse | 0.143921 | 0.156355 | 0.102643 | 0.133863 |
| confidence.final.sparse | 0.119239 | 0.137303 | 0.077943 | 0.103339 |
| follow.initial.sparse | 0.139415 | 0.158310 | 0.098163 | 0.127705 |
| follow.final.sparse | 0.115744 | 0.136310 | 0.075858 | 0.100063 |
| credit.initial.sparse | 0.137583 | 0.157822 | 0.094151 | 0.123871 |
| credit.final.sparse | 0.110623 | 0.123834 | 0.070492 | 0.095127 |
| credit.final.constant1 | 0.003630 | 0.008288 | 0.005031 | 0.003724 |
| credit.final.constant3 | 0.000643 | -0.001807 | -0.001228 | 0.000479 |
| credit.final.constant4 | 0.005216 | 0.002103 | 0.001045 | 0.004799 |
| credit.final.constant5 | 0.014084 | 0.012018 | 0.007017 | 0.013214 |
| credit.final.constant6 | 0.028419 | 0.029344 | 0.017465 | 0.026677 |
| credit.final.constant7 | 0.051447 | 0.058041 | 0.034492 | 0.047789 |
| credit.final.all0 | 0.002502 | -0.001875 | 0.000614 | 0.000470 |
| plain.final.all0 | 0.004237 | 0.000764 | 0.003972 | 0.002404 |
| confidence.final.all0 | 0.004989 | 0.005386 | 0.003240 | 0.004410 |
| follow.final.all0 | 0.004087 | 0.005316 | 0.002753 | 0.002661 |
| credit.final.copy0 | 0.001935 | -0.001088 | 0.000913 | 0.002290 |
| credit.final.native0 | 0.003349 | -0.000152 | 0.000452 | 0.001804 |
