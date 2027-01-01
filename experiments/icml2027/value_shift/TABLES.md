# Ordering and extrapolation in frozen P2

[Design](DESIGN.md) · [Aggregate](result.json)

On replica unseen, plain scored 339 nats. Within-query concordance was 0.0000 [0.0000, 0.0000], **reversed**. Of 192 rows, 102 fell outside the training feature range and contributed 338.53 nats to the overall mean.

Each head uses training-standardized distance z and fixes orientation from its fitted equal-minus-unequal logit slope. Ties receive half credit. Matched comparisons stay within each query. Pooled AUROC also compares rows across queries. Binary NLL conditions on the two answers. Mass loss is negative log probability assigned to that pair.

| Panel | Head | Greedy | Other IDs | NLL | Binary | Mass | RMS z | P95 abs z | Outside | Outside nats | AUROC | Matched [95%] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fit | plain | 376 | 0 | 1.5651 | 1.5639 | 0.0012319 | 1 | 1.9175 | 0 | 0 | 0.4765 | 0.2643 |
| Fit | full | 768 | 0 | 0.0013002 | 1.6014e-05 | 0.0012842 | 1 | 1.0898 | 0 | 0 | 1.0000 | 1.0000 |
| Fit | shuffled | 374 | 0 | 0.89468 | 0.89161 | 0.0030671 | 1 | 1.8624 | 0 | 0 | 0.4810 | 0.3555 |
| replica fresh | plain | 93 | 0 | 2.4839 | 2.4833 | 0.00061729 | 2.4015 | 4.6138 | 13 | 0.5173 | 0.4738 | 0.1719 [0.0938, 0.2604] |
| replica fresh | full | 192 | 0 | 0.001517 | 2.2655e-05 | 0.0014944 | 0.97733 | 1.0819 | 2 | 3.7843e-06 | 1.0000 | 1.0000 [1.0000, 1.0000] |
| replica fresh | shuffled | 94 | 0 | 1.3025 | 1.3005 | 0.0019657 | 1.8871 | 4.2511 | 11 | 0.17235 | 0.4736 | 0.2500 [0.1979, 0.2969] |
| replica common | plain | 93 | 0 | 2.5201 | 2.5194 | 0.0006222 | 2.43 | 4.7535 | 15 | 0.582 | 0.4733 | 0.1875 [0.1094, 0.2708] |
| replica common | full | 192 | 0 | 0.0015148 | 2.2644e-05 | 0.0014921 | 0.97843 | 1.0872 | 2 | 3.0412e-06 | 1.0000 | 1.0000 [1.0000, 1.0000] |
| replica common | shuffled | 94 | 0 | 1.3162 | 1.3142 | 0.0019463 | 1.9198 | 4.2405 | 11 | 0.17158 | 0.4757 | 0.2292 [0.1771, 0.2812] |
| replica split | plain | 94 | 0 | 2.5242 | 2.5236 | 0.00061647 | 2.4871 | 4.6161 | 15 | 0.60115 | 0.4725 | 0.1667 [0.1040, 0.2344] |
| replica split | full | 192 | 0 | 0.0015278 | 2.3296e-05 | 0.0015045 | 0.97869 | 1.0721 | 2 | 1.7875e-06 | 1.0000 | 1.0000 [1.0000, 1.0000] |
| replica split | shuffled | 94 | 0 | 1.318 | 1.316 | 0.0019627 | 1.9682 | 4.3056 | 11 | 0.18949 | 0.4696 | 0.2135 [0.1667, 0.2552] |
| replica unseen | plain | 67 | 0 | 339 | 339 | 0.00031413 | 168.89 | 247.59 | 102 | 338.53 | 0.0000 | 0.0000 [0.0000, 0.0000] |
| replica unseen | full | 192 | 0 | 0.00072863 | 8.3759e-06 | 0.00072025 | 1.732 | 2.362 | 96 | 6.1725e-07 | 1.0000 | 1.0000 [1.0000, 1.0000] |
| replica unseen | shuffled | 87 | 0 | 89.876 | 89.876 | 0.00099371 | 123.13 | 183.24 | 102 | 89.763 | 0.0000 | 0.0000 [0.0000, 0.0000] |
| replica distractors | plain | 92 | 0 | 2.2848 | 2.2838 | 0.0010189 | 2.5006 | 3.5874 | 8 | 0.5707 | 0.4596 | 0.1771 [0.1146, 0.2396] |
| replica distractors | full | 192 | 0 | 0.0015452 | 2.5125e-05 | 0.0015201 | 0.98164 | 1.0813 | 4 | 5.1853e-06 | 1.0000 | 1.0000 [1.0000, 1.0000] |
| replica distractors | shuffled | 92 | 0 | 1.1635 | 1.1609 | 0.0026022 | 2.0548 | 3.2491 | 8 | 0.19099 | 0.4694 | 0.3021 [0.2448, 0.3594] |
| reused fresh | plain | 90 | 0 | 2.0245 | 2.0238 | 0.00067041 | 1.9091 | 3.8281 | 0 | 0 | 0.4690 | 0.1458 [0.0990, 0.1979] |
| reused fresh | full | 192 | 0 | 0.0015569 | 2.4868e-05 | 0.001532 | 0.97523 | 1.0863 | 1 | 1.9635e-06 | 1.0000 | 1.0000 [1.0000, 1.0000] |
| reused fresh | shuffled | 96 | 0 | 1.2737 | 1.2718 | 0.0019598 | 1.7489 | 3.3081 | 0 | 0 | 0.4730 | 0.2500 [0.1979, 0.2969] |
| reused common | plain | 94 | 0 | 2.06 | 2.0594 | 0.0006417 | 1.9245 | 3.9609 | 2 | 0.056989 | 0.4654 | 0.1667 [0.1198, 0.2083] |
| reused common | full | 192 | 0 | 0.0015371 | 2.4105e-05 | 0.001513 | 0.97752 | 1.0865 | 0 | 0 | 1.0000 | 1.0000 [1.0000, 1.0000] |
| reused common | shuffled | 96 | 0 | 1.2831 | 1.2811 | 0.0019451 | 1.7716 | 3.1731 | 2 | 0.028276 | 0.4742 | 0.2708 [0.2135, 0.3229] |
| reused split | plain | 91 | 0 | 2.0448 | 2.0442 | 0.00066344 | 1.9263 | 3.9356 | 0 | 0 | 0.4673 | 0.1562 [0.1198, 0.1927] |
| reused split | full | 192 | 0 | 0.001549 | 2.4395e-05 | 0.0015246 | 0.97533 | 1.0921 | 1 | 1.9991e-06 | 1.0000 | 1.0000 [1.0000, 1.0000] |
| reused split | shuffled | 96 | 0 | 1.2814 | 1.2794 | 0.0019479 | 1.7674 | 3.3407 | 0 | 0 | 0.4728 | 0.2292 [0.1719, 0.2865] |
| reused unseen | plain | 66 | 0 | 338.53 | 338.53 | 0.00033508 | 168.64 | 248.8 | 96 | 338.06 | 0.0000 | 0.0000 [0.0000, 0.0000] |
| reused unseen | full | 192 | 0 | 0.00071333 | 7.9771e-06 | 0.00070535 | 1.73 | 2.3855 | 96 | 6.2799e-07 | 1.0000 | 1.0000 [1.0000, 1.0000] |
| reused unseen | shuffled | 88 | 0 | 89.877 | 89.876 | 0.00097617 | 123.08 | 182.64 | 96 | 89.758 | 0.0000 | 0.0000 [0.0000, 0.0000] |
| reused distractors | plain | 92 | 0 | 1.9036 | 1.9026 | 0.0010019 | 1.6196 | 3.8072 | 9 | 0.28234 | 0.4661 | 0.1719 [0.1198, 0.2240] |
| reused distractors | full | 192 | 0 | 0.0015965 | 2.8703e-05 | 0.0015678 | 0.97954 | 1.1102 | 7 | 1.3837e-05 | 1.0000 | 1.0000 [1.0000, 1.0000] |
| reused distractors | shuffled | 93 | 0 | 1.034 | 1.0313 | 0.0026396 | 1.2789 | 2.3276 | 2 | 0.0071617 | 0.4714 | 0.2656 [0.2240, 0.3073] |

Fit uses 768 rows, each transfer panel 192. Outside nats divide by all rows. Positive changes below favor true quartet grouping.

| Panel | Shuffled − full NLL [95%] | Full − shuffled matched [95%] |
|---|---:|---:|
| replica fresh | +1.30094 [+1.0997, +1.5173] | +0.75 [+0.703125, +0.802083] |
| replica common | +1.31468 [+1.11601, +1.52929] | +0.770833 [+0.71875, +0.822917] |
| replica split | +1.31646 [+1.104, +1.55607] | +0.786458 [+0.744792, +0.833333] |
| replica unseen | +89.8758 [+89.5431, +90.2893] | +1 [+1, +1] |
| replica distractors | +1.16197 [+0.921193, +1.50535] | +0.697917 [+0.640625, +0.755208] |
| reused fresh | +1.27216 [+1.15545, +1.39377] | +0.75 [+0.703125, +0.802083] |
| reused common | +1.28152 [+1.16621, +1.40111] | +0.729167 [+0.677083, +0.786458] |
| reused split | +1.2798 [+1.16394, +1.39699] | +0.770833 [+0.713542, +0.828125] |
| reused unseen | +89.8759 [+89.4574, +90.3051] | +1 [+1, +1] |
| reused distractors | +1.03238 [+0.938428, +1.12981] | +0.734375 [+0.692708, +0.776042] |

Pointwise intervals resample 12 whole layouts 10,000 times. One fixed shuffle changes both background averaging and edit cancellation. The diagnostics omit refitting, shuffle and reuse uncertainty. Above-chance ordering alone cannot establish calibration.

Aggregate SHA-256 `2c15efd1a36a1262219e4e2db409f161b090340aa639940c24fabd86496ba693`
