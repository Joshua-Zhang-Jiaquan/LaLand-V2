# Relay9 matched development screen

Step **19,200** is the latest of 78 shared checkpoints. Each arm scores the same 64 documents with 256 targets each. Initial and final refer to one and two external reads. Native, initial and final columns give loss in nats per target and top-one accuracy in percent.

**Exploratory only.** The four arms share one training seed. The documents have been reused and informed method selection. The intervals describe document variation at this step. They exclude training-seed uncertainty and make no adjustment for repeated looks across checkpoints.

## Latest shared step

| Arm | Native | Initial | Final | Native % | Initial % | Final % | Assigned mass % | Available % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 3.481239 | 2.704189 | 2.680681 | 38.8184 | 50.9521 | 51.1414 | 45.9952 | 73.6694 |
| confidence | 3.481741 | 2.683820 | 2.663030 | 38.6963 | 51.2024 | 51.5442 | 50.8127 | 73.6572 |
| follow | 3.480235 | 2.683036 | 2.659557 | 38.7573 | 51.2146 | 51.6235 | 50.7346 | 73.6450 |
| credit | 3.482377 | 2.687316 | 2.661763 | 38.6780 | 51.2146 | 51.6785 | 50.0225 | 73.6145 |

### Domain means

| Domain | Arm | Native | Initial | Final | Native % | Initial % | Final % | Assigned mass % | Available % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| English | plain | 3.774682 | 3.194975 | 3.167938 | 36.4990 | 44.3115 | 44.5557 | 35.3772 | 66.4551 |
| English | confidence | 3.774709 | 3.178512 | 3.154924 | 36.2061 | 44.4824 | 44.7021 | 39.9729 | 66.4062 |
| English | follow | 3.770931 | 3.172027 | 3.148132 | 36.4014 | 44.4580 | 44.8486 | 39.7821 | 66.2109 |
| English | credit | 3.774700 | 3.179451 | 3.153371 | 36.2305 | 44.6045 | 44.6533 | 38.7189 | 66.2354 |
| Chinese | plain | 4.438923 | 3.287949 | 3.261233 | 30.6152 | 48.1445 | 48.3398 | 46.6701 | 68.2617 |
| Chinese | confidence | 4.439660 | 3.267348 | 3.244666 | 30.3955 | 48.5352 | 48.7549 | 50.2924 | 68.0908 |
| Chinese | follow | 4.437887 | 3.270173 | 3.241980 | 30.4688 | 48.1201 | 48.5840 | 50.2065 | 68.2861 |
| Chinese | credit | 4.441508 | 3.273017 | 3.238886 | 30.4688 | 48.1934 | 48.9746 | 49.9714 | 68.1396 |
| math | plain | 2.973791 | 2.360754 | 2.342663 | 44.2627 | 54.5654 | 54.6631 | 45.8537 | 76.6602 |
| math | confidence | 2.976683 | 2.338262 | 2.320607 | 44.3848 | 54.8828 | 55.0049 | 51.6856 | 76.8311 |
| math | follow | 2.975742 | 2.336645 | 2.317240 | 44.4092 | 54.8340 | 55.1025 | 51.9072 | 76.7578 |
| math | credit | 2.976613 | 2.340504 | 2.320928 | 44.2627 | 54.8340 | 55.1514 | 50.8623 | 76.8066 |
| QA | plain | 2.737558 | 1.973079 | 1.950891 | 43.8965 | 56.7871 | 57.0068 | 56.0796 | 83.3008 |
| QA | confidence | 2.735913 | 1.951157 | 1.931924 | 43.7988 | 56.9092 | 57.7148 | 61.2999 | 83.3008 |
| QA | follow | 2.736383 | 1.953299 | 1.930876 | 43.7500 | 57.4463 | 57.9590 | 61.0427 | 83.3252 |
| QA | credit | 2.736687 | 1.956291 | 1.933868 | 43.7500 | 57.2266 | 57.9346 | 60.5376 | 83.2764 |

## Within-arm changes

Read effects use earlier minus final loss and final minus earlier accuracy in percentage points. Positive values favor the final read. Native drift uses current minus step zero for both metrics. A positive drift in loss means native prediction worsened.

| Arm | Effect | Measure | Mean | Pointwise 95% | Joint 95% | Zero (point / joint) |
| --- | --- | --- | --- | --- | --- | --- |
| plain | Initial to final | NLL | 0.023508 | [0.018651, 0.028449] | [0.017088, 0.029928] | no / no |
| plain | Initial to final | Top one (pp) | 0.189209 | [-0.006104, 0.378418] | [-0.071264, 0.449682] | yes / yes |
| plain | Native to final | NLL | 0.800557 | [0.648198, 0.961519] | [0.597175, 1.003939] | no / no |
| plain | Native to final | Top one (pp) | 12.322998 | [9.960938, 14.831696] | [8.996296, 15.649700] | no / no |
| plain | Native drift | NLL | 0.001221 | [-0.011150, 0.013731] | [-0.014932, 0.017375] | yes / yes |
| plain | Native drift | Top one (pp) | -0.054932 | [-0.402832, 0.280762] | [-0.523373, 0.413510] | yes / yes |
| confidence | Initial to final | NLL | 0.020789 | [0.016082, 0.025691] | [0.014511, 0.027068] | no / no |
| confidence | Initial to final | Top one (pp) | 0.341797 | [0.128174, 0.561523] | [0.044393, 0.639201] | no / no |
| confidence | Native to final | NLL | 0.818711 | [0.667345, 0.978840] | [0.616356, 1.021065] | no / no |
| confidence | Native to final | Top one (pp) | 12.847900 | [10.485840, 15.338135] | [9.508631, 16.187170] | no / no |
| confidence | Native drift | NLL | 0.001724 | [-0.010482, 0.014057] | [-0.014263, 0.017711] | yes / yes |
| confidence | Native drift | Top one (pp) | -0.177002 | [-0.537109, 0.158691] | [-0.649584, 0.295580] | yes / yes |
| follow | Initial to final | NLL | 0.023479 | [0.017275, 0.029778] | [0.015366, 0.031591] | no / no |
| follow | Initial to final | Top one (pp) | 0.408936 | [0.146484, 0.683594] | [0.041886, 0.775985] | no / no |
| follow | Native to final | NLL | 0.820678 | [0.668925, 0.981458] | [0.618157, 1.023200] | no / no |
| follow | Native to final | Top one (pp) | 12.866211 | [10.485840, 15.405426] | [9.495865, 16.236557] | no / no |
| follow | Native drift | NLL | 0.000218 | [-0.012483, 0.013090] | [-0.016379, 0.016816] | yes / yes |
| follow | Native drift | Top one (pp) | -0.115967 | [-0.476074, 0.231934] | [-0.599512, 0.367579] | yes / yes |
| credit | Initial to final | NLL | 0.025552 | [0.019789, 0.031775] | [0.017697, 0.033408] | no / no |
| credit | Initial to final | Top one (pp) | 0.463867 | [0.158691, 0.787354] | [0.038104, 0.889630] | no / no |
| credit | Native to final | NLL | 0.820614 | [0.667092, 0.983186] | [0.616015, 1.025212] | no / no |
| credit | Native to final | Top one (pp) | 13.000488 | [10.626221, 15.533447] | [9.638220, 16.362757] | no / no |
| credit | Native drift | NLL | 0.002360 | [-0.009686, 0.014420] | [-0.013311, 0.018030] | yes / yes |
| credit | Native drift | Top one (pp) | -0.195312 | [-0.561523, 0.158691] | [-0.686959, 0.296334] | yes / yes |

## All final-reader pairs

Loss uses left minus right. Accuracy uses right minus left in percentage points. Positive values favor the right arm.

| Left | Right | Measure | Mean | Pointwise 95% | Joint 95% | Zero (point / joint) |
| --- | --- | --- | --- | --- | --- | --- |
| plain | confidence | NLL | 0.017651 | [0.013598, 0.021683] | [0.012403, 0.022899] | no / no |
| plain | confidence | Top one (pp) | 0.402832 | [0.170898, 0.646973] | [0.089749, 0.715915] | no / no |
| plain | follow | NLL | 0.021124 | [0.015726, 0.026347] | [0.014242, 0.028006] | no / no |
| plain | follow | Top one (pp) | 0.482178 | [0.219727, 0.756836] | [0.134751, 0.829604] | no / no |
| plain | credit | NLL | 0.018918 | [0.013748, 0.024316] | [0.011958, 0.025878] | no / no |
| plain | credit | Top one (pp) | 0.537109 | [0.268555, 0.817871] | [0.177002, 0.897217] | no / no |
| confidence | follow | NLL | 0.003473 | [-0.000526, 0.007356] | [-0.001643, 0.008590] | yes / yes |
| confidence | follow | Top one (pp) | 0.079346 | [-0.134277, 0.292969] | [-0.199746, 0.358437] | yes / yes |
| confidence | credit | NLL | 0.001267 | [-0.002628, 0.005342] | [-0.003887, 0.006421] | yes / yes |
| confidence | credit | Top one (pp) | 0.134277 | [-0.122070, 0.390625] | [-0.201708, 0.470263] | yes / yes |
| follow | credit | NLL | -0.002206 | [-0.005685, 0.001396] | [-0.006760, 0.002348] | yes / yes |
| follow | credit | Top one (pp) | 0.054932 | [-0.183105, 0.286865] | [-0.249076, 0.358940] | yes / yes |

## Uncertainty

20,000 paired resamples use NumPy PCG64 seed 177313. Each draw samples 16 documents with replacement within each domain and reuses their indices throughout. Pointwise limits use linear percentiles. Joint limits use the 95th percentile of the maximum absolute centered effect divided by its bootstrap sample standard deviation within each family. Zero inclusion uses unrounded bounds. Fixed contrasts have no estimated resampling variation and remain descriptive. The aggregate summary also includes domain-specific pointwise intervals for every paired effect.

| Family | Contrasts | Critical value |
| --- | --- | --- |
| corrections loss | 12 | 2.540221 |
| corrections accuracy pp | 12 | 2.673749 |
| pairs loss | 6 | 2.542815 |
| pairs accuracy pp | 6 | 2.556172 |

## Positions and device samples

Each arm saw 7,549,747,200 added positions through this cut. The stream repeats training packets. The count includes all presentations. Rates cover the last 128 updates per arm, from the first update start through the last update end. The update column divides positions by summed update times. The elapsed column includes gaps inside the window. Neither includes the development check immediately after the cut.

| Arm | Positions/s, updates | Positions/s, elapsed | GPU busy | Lowest GPU | Occupied GiB | Occupied % | Lowest % | Samples | Largest gap (s) | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| plain | 307,027 | 306,941 | 99.17% | 98.39% | 72.93 | 91.56% | 91.56% | 264 | 5.04 | Complete |
| confidence | 306,769 | 306,400 | 99.41% | 98.76% | 72.99 | 91.64% | 91.64% | 264 | 5.04 | Complete |
| follow | 307,422 | 307,333 | 99.77% | 99.58% | 72.93 | 91.56% | 91.56% | 264 | 5.47 | Complete |
| credit | 306,718 | 306,643 | 99.74% | 99.55% | 72.93 | 91.56% | 91.56% | 264 | 6.75 | Complete |

Device means weight the eight H100s equally. Lowest gives the smallest per-device mean. The memory figures include allocator reservations. GPU busy time reflects active kernels, which can also include communication. Coverage requires each GPU and no interval above ten seconds, including at the endpoints.
