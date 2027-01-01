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

## Interim at step 11,650 after training at width 262,144

Both endpoints cover 8,926,258,176 positions. Overhead compares the two-read endpoint with the one-read endpoint.

| Pair | Clock | One read (h) | Two reads (h) | Overhead | Budget (h) | One-read bracket | Two-read bracket | Caution |
|---|---|---:|---:|---:|---:|---|---|---|
| F2 vs F1 | Optimizer | 172.771987 | 175.226402 | +2.454415 h (+1.421%) | 172.771987 | 11,650 · 8,926,258,176 · 172.771987 h (exact) | 11,520 · 8,380,998,656 · 154.660819 h → 11,648 · 8,917,869,568 · 174.908080 h (w 0.894500) | — |
| F2 vs F1 | Trainer | 183.926019 | 185.677774 | +1.751755 h (+0.952%) | 183.926019 | 11,650 · 8,926,258,176 · 183.926019 h (exact) | 11,520 · 8,380,998,656 · 164.770608 h → 11,648 · 8,917,869,568 · 185.050592 h (w 0.944548) | — |
| H2 vs H1 | Optimizer | 177.035876 | 179.489427 | +2.453550 h (+1.386%) | 177.035876 | 11,650 · 8,926,258,176 · 177.035876 h (exact) | 11,520 · 8,380,998,656 · 158.539282 h → 11,648 · 8,917,869,568 · 179.166563 h (w 0.896705) | — |
| H2 vs H1 | Trainer | 187.050707 | 189.524579 | +2.473871 h (+1.323%) | 187.050707 | 11,650 · 8,926,258,176 · 187.050707 h (exact) | 11,520 · 8,380,998,656 · 167.877230 h → 11,648 · 8,917,869,568 · 188.843712 h (w 0.914482) | — |

| Pair | Comparison | Relative gain | Zero (point / lower) | Target (point / lower) | 16K | 4K | 16K minus 4K |
|---|---|---|---|---|---|---|---|
| F2 vs F1 | Same positions | +0.3879% [+0.2061%, +0.5658%] | yes / yes | no / no | +0.014360 [+0.007589, +0.021029] | +0.014291 [+0.007642, +0.021014] | +0.000068 [-0.001822, +0.001858] |
| F2 vs F1 | Optimizer earlier | +0.0204% [-0.2387%, +0.2640%] | yes / no | no / no | +0.000756 [-0.008821, +0.009823] | +0.000551 [-0.008800, +0.009497] | +0.000206 [-0.001746, +0.002014] |
| F2 vs F1 | Optimizer later | +0.3783% [+0.1969%, +0.5568%] | yes / yes | no / no | +0.014005 [+0.007265, +0.020704] | +0.013929 [+0.007239, +0.020667] | +0.000076 [-0.001805, +0.001872] |
| F2 vs F1 | Optimizer estimated | +0.3406% [+0.1581%, +0.5211%] | yes / yes | no / no | +0.012607 [+0.005834, +0.019331] | +0.012518 [+0.005772, +0.019291] | +0.000089 [-0.001779, +0.001882] |
| F2 vs F1 | Trainer earlier | +0.0204% [-0.2387%, +0.2640%] | yes / no | no / no | +0.000756 [-0.008821, +0.009823] | +0.000551 [-0.008800, +0.009497] | +0.000206 [-0.001746, +0.002014] |
| F2 vs F1 | Trainer later | +0.3783% [+0.1969%, +0.5568%] | yes / yes | no / no | +0.014005 [+0.007265, +0.020704] | +0.013929 [+0.007239, +0.020667] | +0.000076 [-0.001805, +0.001872] |
| F2 vs F1 | Trainer estimated | +0.3585% [+0.1772%, +0.5378%] | yes / yes | no / no | +0.013270 [+0.006525, +0.019974] | +0.013187 [+0.006468, +0.019938] | +0.000083 [-0.001788, +0.001876] |
| H2 vs H1 | Same positions | -2.2324% [-2.6138%, -1.8738%] | no / no | no / no | -0.085640 [-0.099107, -0.072541] | -0.086696 [-0.100124, -0.073580] | +0.001056 [-0.001873, +0.003914] |
| H2 vs H1 | Optimizer earlier | -2.6572% [-3.0774%, -2.2489%] | no / no | no / no | -0.101935 [-0.116964, -0.086975] | -0.102986 [-0.117884, -0.088373] | +0.001051 [-0.001884, +0.003942] |
| H2 vs H1 | Optimizer later | -2.2518% [-2.6290%, -1.8947%] | no / no | no / no | -0.086384 [-0.099748, -0.073361] | -0.087369 [-0.100659, -0.074352] | +0.000985 [-0.001918, +0.003877] |
| H2 vs H1 | Optimizer estimated | -2.2937% [-2.6745%, -1.9319%] | no / no | no / no | -0.087990 [-0.101354, -0.074856] | -0.088982 [-0.102273, -0.075912] | +0.000992 [-0.001904, +0.003862] |
| H2 vs H1 | Trainer earlier | -2.6572% [-3.0774%, -2.2489%] | no / no | no / no | -0.101935 [-0.116964, -0.086975] | -0.102986 [-0.117884, -0.088373] | +0.001051 [-0.001884, +0.003942] |
| H2 vs H1 | Trainer later | -2.2518% [-2.6290%, -1.8947%] | no / no | no / no | -0.086384 [-0.099748, -0.073361] | -0.087369 [-0.100659, -0.074352] | +0.000985 [-0.001918, +0.003877] |
| H2 vs H1 | Trainer estimated | -2.2865% [-2.6676%, -1.9263%] | no / no | no / no | -0.087713 [-0.101066, -0.074577] | -0.088704 [-0.102002, -0.075665] | +0.000991 [-0.001901, +0.003865] |

## Final stage at step 11,778 after training at width 524,288

Both endpoints cover 10,000,000,000 positions. Overhead compares the two-read endpoint with the one-read endpoint.

| Pair | Clock | One read (h) | Two reads (h) | Overhead | Budget (h) | One-read bracket | Two-read bracket | Caution |
|---|---|---:|---:|---:|---:|---|---|---|
| F2 vs F1 | Optimizer | 212.801929 | 215.878557 | +3.076627 h (+1.446%) | 212.801929 | 11,778 · 10,000,000,000 · 212.801929 h (exact) | 11,650 · 8,926,258,176 · 175.226402 h → 11,770 · 9,932,891,136 · 213.354650 h (w 0.985504) | First interval |
| F2 vs F1 | Trainer | 226.725957 | 228.963101 | +2.237144 h (+0.987%) | 226.725957 | 11,778 · 10,000,000,000 · 226.725957 h (exact) | 11,770 · 9,932,891,136 · 225.542312 h → 11,778 · 10,000,000,000 · 228.963101 h (w 0.346015) | — |
| H2 vs H1 | Optimizer | 218.237185 | 222.612109 | +4.374924 h (+2.005%) | 218.237185 | 11,778 · 10,000,000,000 · 218.237185 h (exact) | 11,650 · 8,926,258,176 · 179.489427 h → 11,770 · 9,932,891,136 · 219.998395 h (w 0.956523) | First interval |
| H2 vs H1 | Trainer | 231.217458 | 235.710994 | +4.493537 h (+1.943%) | 231.217458 | 11,778 · 10,000,000,000 · 231.217458 h (exact) | 11,650 · 8,926,258,176 · 189.524579 h → 11,770 · 9,932,891,136 · 231.984999 h (w 0.981923) | First interval |

| Pair | Comparison | Relative gain | Zero (point / lower) | Target (point / lower) | 16K | 4K | 16K minus 4K |
|---|---|---|---|---|---|---|---|
| F2 vs F1 | Same positions | +0.4082% [+0.2313%, +0.5848%] | yes / yes | no / no | +0.015065 [+0.008456, +0.021716] | +0.014913 [+0.008180, +0.021570] | +0.000152 [-0.001565, +0.001873] |
| F2 vs F1 | Optimizer earlier | +0.0885% [-0.1250%, +0.3007%] | yes / no | no / no | +0.003265 [-0.004563, +0.011117] | +0.002713 [-0.005201, +0.010581] | +0.000552 [-0.001234, +0.002320] |
| F2 vs F1 | Optimizer later | +0.4242% [+0.2333%, +0.6076%] | yes / yes | no / no | +0.015655 [+0.008566, +0.022550] | +0.015655 [+0.008523, +0.022553] | +0.000001 [-0.001770, +0.001751] |
| F2 vs F1 | Optimizer estimated | +0.4193% [+0.2289%, +0.6026%] | yes / yes | no / no | +0.015476 [+0.008420, +0.022376] | +0.015467 [+0.008336, +0.022354] | +0.000009 [-0.001760, +0.001761] |
| F2 vs F1 | Trainer earlier | +0.4242% [+0.2333%, +0.6076%] | yes / yes | no / no | +0.015655 [+0.008566, +0.022550] | +0.015655 [+0.008523, +0.022553] | +0.000001 [-0.001770, +0.001751] |
| F2 vs F1 | Trainer later | +0.4082% [+0.2313%, +0.5848%] | yes / yes | no / no | +0.015065 [+0.008456, +0.021716] | +0.014913 [+0.008180, +0.021570] | +0.000152 [-0.001565, +0.001873] |
| F2 vs F1 | Trainer estimated | +0.4186% [+0.2332%, +0.5993%] | yes / yes | no / no | +0.015451 [+0.008576, +0.022218] | +0.015398 [+0.008499, +0.022151] | +0.000053 [-0.001690, +0.001768] |
| H2 vs H1 | Same positions | -2.1694% [-2.5490%, -1.8246%] | no / no | no / no | -0.083017 [-0.096350, -0.070472] | -0.083394 [-0.096600, -0.070981] | +0.000377 [-0.002219, +0.002947] |
| H2 vs H1 | Optimizer earlier | -2.4871% [-2.8808%, -2.1306%] | no / no | no / no | -0.095172 [-0.108794, -0.082281] | -0.096020 [-0.109607, -0.083156] | +0.000848 [-0.001784, +0.003458] |
| H2 vs H1 | Optimizer later | -2.1674% [-2.5390%, -1.8247%] | no / no | no / no | -0.082939 [-0.095888, -0.070584] | -0.083709 [-0.096824, -0.071383] | +0.000769 [-0.001841, +0.003355] |
| H2 vs H1 | Optimizer estimated | -2.1813% [-2.5525%, -1.8390%] | no / no | no / no | -0.083471 [-0.096398, -0.071158] | -0.084244 [-0.097317, -0.071922] | +0.000773 [-0.001833, +0.003357] |
| H2 vs H1 | Trainer earlier | -2.4871% [-2.8808%, -2.1306%] | no / no | no / no | -0.095172 [-0.108794, -0.082281] | -0.096020 [-0.109607, -0.083156] | +0.000848 [-0.001784, +0.003458] |
| H2 vs H1 | Trainer later | -2.1674% [-2.5390%, -1.8247%] | no / no | no / no | -0.082939 [-0.095888, -0.070584] | -0.083709 [-0.096824, -0.071383] | +0.000769 [-0.001841, +0.003355] |
| H2 vs H1 | Trainer estimated | -2.1732% [-2.5445%, -1.8304%] | no / no | no / no | -0.083160 [-0.096082, -0.070818] | -0.083931 [-0.097049, -0.071614] | +0.000771 [-0.001837, +0.003356] |

Earlier and later rows are observed comparisons with one reader held at the endpoint. An exact row covers both when their steps coincide. The paired 95% intervals use 10,000 draws of 64 parents each from English, Chinese, mathematics and QA. Each parent contributes 256 scored tokens. Intervals at training seed 42 cover sampling uncertainty only. Timing, interpolation, training variability, model selection and dependence across stages remain unaccounted for. Ordinary 4K and 16K development scores cannot establish longer retrieval, confirmation or eligibility.
