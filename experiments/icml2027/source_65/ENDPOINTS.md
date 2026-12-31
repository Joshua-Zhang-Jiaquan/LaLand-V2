# Continuous training histories at the beginning and end of 65K training

[Step 8,954](evidence/step-8954.json) · [Step 10,882](evidence/step-10882.json) · [Paired change](evidence/change-10882.json) · [Independent audit](evidence/independent-10882.json)

Each cell gives nats per target on 110 inputs and a paired 95% interval. The change column reports loss reductions for NLL rows and increases in advantage for all other rows. F2 versus F1 reports F1 minus F2 for loss, then F2 minus F1 for each history effect. Both checkpoints use the same 55 reciprocal pairs.

| Reader | Quantity | 8,954 | 10,882 | Favorable change |
|---|---|---:|---:|---:|
| F2 | 65K NLL | +3.63456 [+3.46244, +3.80341] | +3.48271 [+3.32094, +3.64458] | +0.15185 [+0.12111, +0.18893] |
| F2 | 4K minus 65K | +0.02120 [-0.00168, +0.04999] | +0.02196 [-0.00079, +0.05021] | +0.00077 [-0.00272, +0.00440] |
| F2 | 16K minus 65K | -0.00103 [-0.02181, +0.01953] | -0.00308 [-0.02427, +0.01767] | -0.00205 [-0.00411, -0.00026] |
| F2 | Exchanged minus intact | +0.03819 [+0.01489, +0.06721] | +0.03854 [+0.01573, +0.06702] | +0.00035 [-0.00273, +0.00333] |
| F1 | 65K NLL | +3.64978 [+3.47808, +3.81998] | +3.49799 [+3.33620, +3.66004] | +0.15180 [+0.12324, +0.18575] |
| F1 | 4K minus 65K | +0.01939 [-0.00311, +0.04724] | +0.01974 [-0.00235, +0.04691] | +0.00035 [-0.00316, +0.00353] |
| F1 | 16K minus 65K | -0.00144 [-0.02193, +0.01839] | -0.00436 [-0.02502, +0.01560] | -0.00292 [-0.00491, -0.00103] |
| F1 | Exchanged minus intact | +0.03831 [+0.01577, +0.06677] | +0.03717 [+0.01489, +0.06512] | -0.00113 [-0.00426, +0.00214] |
| F2 vs F1 | 65K NLL | +0.01522 [+0.00552, +0.02527] | +0.01528 [+0.00664, +0.02428] | +0.00005 [-0.00965, +0.00972] |
| F2 vs F1 | 4K minus 65K | +0.00181 [-0.00148, +0.00516] | +0.00222 [-0.00126, +0.00562] | +0.00041 [-0.00311, +0.00392] |
| F2 vs F1 | 16K minus 65K | +0.00041 [-0.00199, +0.00295] | +0.00128 [-0.00070, +0.00324] | +0.00086 [-0.00127, +0.00297] |
| F2 vs F1 | Exchanged minus intact | -0.00012 [-0.00388, +0.00349] | +0.00136 [-0.00197, +0.00470] | +0.00148 [-0.00166, +0.00472] |

## Domain means at step 10,882

There are 16 pairs apiece for English, math and QA. The Chinese mean relies on seven pairs. The pooled results preserve these proportions.

| Reader | Quantity | English | Chinese | Math | QA |
|---|---|---:|---:|---:|---:|
| F2 | 65K NLL | +4.18360 | +5.10801 | +3.44104 | +2.11243 |
| F2 | 4K minus 65K | +0.01228 | +0.13454 | -0.00353 | +0.00788 |
| F2 | 16K minus 65K | -0.00023 | -0.01818 | -0.00060 | -0.00182 |
| F2 | Exchanged minus intact | +0.03124 | +0.14384 | +0.01059 | +0.02770 |
| F1 | 65K NLL | +4.20743 | +5.13834 | +3.44475 | +2.12413 |
| F1 | 4K minus 65K | +0.01016 | +0.12288 | +0.00136 | +0.00258 |
| F1 | 16K minus 65K | -0.00189 | -0.02107 | +0.00220 | -0.00607 |
| F1 | Exchanged minus intact | +0.03252 | +0.13425 | +0.01548 | +0.02106 |
