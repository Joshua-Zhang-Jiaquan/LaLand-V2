# Ordinary language at a common training cost

Only F2 versus F1 at step 11,778 on the retained optimizer clock is primary. H2 versus H1 is secondary. The trainer clock tests sensitivity to overhead and may include work lost at interruptions. Both clocks count cumulative H100 hours across eight cards. Billing and inference costs are outside this analysis.

The common budget is the lower endpoint cost. Each bracket lists the update, training positions and hours. The later observation has weight w. Interpolation is linear in per-document losses. We never extrapolate. First-interval estimates and conflicting bracket signs warrant extra caution.

Positive gains favor two reads. The relative gain divides the 16K NLL reduction by the one-read mean. The zero column checks whether the point and lower bound each exceed zero. The target column checks whether the point reaches 0.5% and the lower bound exceeds 0.5%. Both columns use unrounded values. Other gains are nats per token.

## Interim at step 11,394 after training at width 131,072

Both endpoints cover 7,852,516,352 positions. Overhead compares the two-read endpoint with the one-read endpoint.

| Pair | Clock | One read (h) | Two reads (h) | Overhead | Budget (h) | One-read bracket | Two-read bracket | Caution |
|---|---|---:|---:|---:|---:|---|---|---|
| F2 vs F1 | Optimizer | 132.866231 | 134.675614 | +1.809383 h (+1.362%) | 132.866231 | 11,394 · 7,852,516,352 · 132.866231 h (exact) | 11,264 · 7,579,886,592 · 124.308573 h → 11,392 · 7,848,322,048 · 134.515914 h (w 0.838383) | — |
| F2 vs F1 | Trainer | 142.330704 | 143.431889 | +1.101185 h (+0.774%) | 142.330704 | 11,394 · 7,852,516,352 · 142.330704 h (exact) | 11,264 · 7,579,886,592 · 132.880983 h → 11,392 · 7,848,322,048 · 143.115184 h (w 0.923347) | — |
| H2 vs H1 | Optimizer | 135.887109 | 138.236108 | +2.348999 h (+1.729%) | 135.887109 | 11,394 · 7,852,516,352 · 135.887109 h (exact) | 11,264 · 7,579,886,592 · 127.552408 h → 11,392 · 7,848,322,048 · 138.072067 h (w 0.792298) | — |
| H2 vs H1 | Trainer | 143.958951 | 146.150247 | +2.191296 h (+1.522%) | 143.958951 | 11,394 · 7,852,516,352 · 143.958951 h (exact) | 11,264 · 7,579,886,592 · 135.279063 h → 11,392 · 7,848,322,048 · 145.831580 h (w 0.822542) | — |

| Pair | Comparison | Relative gain | Zero (point / lower) | Target (point / lower) | 16K | 4K | 16K minus 4K |
|---|---|---|---|---|---|---|---|
| F2 vs F1 | Same positions | +0.3845% [+0.1942%, +0.5664%] | yes / yes | no / no | +0.014391 [+0.007228, +0.021230] | +0.013982 [+0.007185, +0.020748] | +0.000410 [-0.001775, +0.002375] |
| F2 vs F1 | Optimizer earlier | +0.2963% [+0.0705%, +0.5127%] | yes / yes | no / no | +0.011091 [+0.002643, +0.019351] | +0.009093 [+0.000494, +0.017438] | +0.001998 [+0.000143, +0.003790] |
| F2 vs F1 | Optimizer later | +0.3715% [+0.1777%, +0.5565%] | yes / yes | no / no | +0.013905 [+0.006630, +0.020848] | +0.013084 [+0.006175, +0.019902] | +0.000820 [-0.001334, +0.002740] |
| F2 vs F1 | Optimizer estimated | +0.3594% [+0.1709%, +0.5397%] | yes / yes | no / no | +0.013450 [+0.006333, +0.020232] | +0.012439 [+0.005588, +0.019237] | +0.001011 [-0.001062, +0.002884] |
| F2 vs F1 | Trainer earlier | +0.2963% [+0.0705%, +0.5127%] | yes / yes | no / no | +0.011091 [+0.002643, +0.019351] | +0.009093 [+0.000494, +0.017438] | +0.001998 [+0.000143, +0.003790] |
| F2 vs F1 | Trainer later | +0.3715% [+0.1777%, +0.5565%] | yes / yes | no / no | +0.013905 [+0.006630, +0.020848] | +0.013084 [+0.006175, +0.019902] | +0.000820 [-0.001334, +0.002740] |
| F2 vs F1 | Trainer estimated | +0.3658% [+0.1741%, +0.5480%] | yes / yes | no / no | +0.013689 [+0.006487, +0.020552] | +0.012778 [+0.005921, +0.019610] | +0.000911 [-0.001201, +0.002808] |
| H2 vs H1 | Same positions | -2.2335% [-2.5917%, -1.8962%] | no / no | no / no | -0.086678 [-0.099447, -0.074409] | -0.087895 [-0.101029, -0.075558] | +0.001216 [-0.001662, +0.004064] |
| H2 vs H1 | Optimizer earlier | -2.4851% [-2.9020%, -2.0950%] | no / no | no / no | -0.096445 [-0.111383, -0.082287] | -0.098271 [-0.113557, -0.083892] | +0.001826 [-0.001071, +0.004702] |
| H2 vs H1 | Optimizer later | -2.2322% [-2.5814%, -1.8996%] | no / no | no / no | -0.086630 [-0.099226, -0.074510] | -0.087502 [-0.100420, -0.075325] | +0.000872 [-0.001988, +0.003712] |
| H2 vs H1 | Optimizer estimated | -2.2848% [-2.6415%, -1.9468%] | no / no | no / no | -0.088669 [-0.101462, -0.076340] | -0.089739 [-0.102836, -0.077429] | +0.001070 [-0.001768, +0.003859] |
| H2 vs H1 | Trainer earlier | -2.4851% [-2.9020%, -2.0950%] | no / no | no / no | -0.096445 [-0.111383, -0.082287] | -0.098271 [-0.113557, -0.083892] | +0.001826 [-0.001071, +0.004702] |
| H2 vs H1 | Trainer later | -2.2322% [-2.5814%, -1.8996%] | no / no | no / no | -0.086630 [-0.099226, -0.074510] | -0.087502 [-0.100420, -0.075325] | +0.000872 [-0.001988, +0.003712] |
| H2 vs H1 | Trainer estimated | -2.2771% [-2.6323%, -1.9401%] | no / no | no / no | -0.088372 [-0.101107, -0.076109] | -0.089413 [-0.102485, -0.077138] | +0.001041 [-0.001800, +0.003838] |

Earlier and later rows are observed comparisons with one reader held at the endpoint. An exact row covers both when their steps coincide. The paired 95% intervals use 10,000 draws of 64 parents each from English, Chinese, mathematics and QA. Each parent contributes 256 scored tokens. Intervals at training seed 42 cover sampling uncertainty only. Timing, interpolation, training variability, model selection and dependence across stages remain unaccounted for. Ordinary 4K and 16K development scores cannot establish longer retrieval, confirmation or eligibility.
