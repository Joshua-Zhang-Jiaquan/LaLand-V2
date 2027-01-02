# Relay9 matched development screen

Step **4,096** is the latest of 19 shared checkpoints. Each arm scores the same 64 documents with 256 targets each. Initial and final refer to one and two external reads. Native, initial and final columns give loss in nats per target and top-one accuracy in percent.

**Exploratory only.** The four arms share one training seed. The documents have been reused and informed method selection. The intervals describe document variation at this step. They exclude training-seed uncertainty and make no adjustment for repeated looks across checkpoints.

## Latest shared step

| Arm | Native | Initial | Final | Native % | Initial % | Final % | Assigned mass % | Available % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 3.491307 | 2.722176 | 2.697745 | 38.6414 | 50.7202 | 50.9888 | 46.5374 | 73.5413 |
| confidence | 3.492294 | 2.707340 | 2.688884 | 38.5986 | 50.8301 | 51.2024 | 46.8842 | 73.5840 |
| follow | 3.491767 | 2.707898 | 2.686745 | 38.5315 | 50.7751 | 51.2024 | 46.5107 | 73.5352 |
| credit | 3.491977 | 2.705547 | 2.680824 | 38.5681 | 50.9094 | 51.4221 | 47.6846 | 73.5229 |

### Domain means

| Domain | Arm | Native | Initial | Final | Native % | Initial % | Final % | Assigned mass % | Available % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| English | plain | 3.794628 | 3.219640 | 3.191291 | 36.0596 | 43.9453 | 44.1162 | 36.3520 | 66.1865 |
| English | confidence | 3.794850 | 3.205529 | 3.182349 | 35.9131 | 44.0430 | 44.3359 | 35.9502 | 66.1865 |
| English | follow | 3.793873 | 3.201020 | 3.176792 | 35.9863 | 44.2627 | 44.2627 | 36.3340 | 66.2598 |
| English | credit | 3.795202 | 3.203166 | 3.176765 | 35.9863 | 44.1895 | 44.5312 | 36.7148 | 66.0889 |
| Chinese | plain | 4.443017 | 3.303687 | 3.276974 | 30.4199 | 47.9492 | 48.2178 | 47.1520 | 67.8467 |
| Chinese | confidence | 4.446422 | 3.282570 | 3.269581 | 30.3955 | 48.1934 | 48.6084 | 47.1670 | 67.9688 |
| Chinese | follow | 4.445629 | 3.289756 | 3.269319 | 30.2490 | 47.8760 | 48.5596 | 46.6313 | 67.9199 |
| Chinese | credit | 4.445429 | 3.286013 | 3.255033 | 30.3711 | 48.3398 | 48.8525 | 48.0566 | 67.9688 |
| math | plain | 2.987965 | 2.380496 | 2.362846 | 44.2871 | 54.1992 | 54.5654 | 46.2271 | 76.9287 |
| math | confidence | 2.990689 | 2.366739 | 2.349967 | 44.1895 | 54.3457 | 54.6631 | 46.9478 | 76.9531 |
| math | follow | 2.989979 | 2.364105 | 2.346881 | 44.0186 | 54.2969 | 54.7607 | 46.4086 | 76.8311 |
| math | credit | 2.989494 | 2.360139 | 2.341750 | 44.0918 | 54.3457 | 55.0781 | 47.9835 | 76.9775 |
| QA | plain | 2.739617 | 1.984879 | 1.959869 | 43.7988 | 56.7871 | 57.0557 | 56.4182 | 83.2031 |
| QA | confidence | 2.737213 | 1.974523 | 1.953639 | 43.8965 | 56.7383 | 57.2021 | 57.4718 | 83.2275 |
| QA | follow | 2.737586 | 1.976713 | 1.953987 | 43.8721 | 56.6650 | 57.2266 | 56.6689 | 83.1299 |
| QA | credit | 2.737782 | 1.972869 | 1.949749 | 43.8232 | 56.7627 | 57.2266 | 57.9837 | 83.0566 |

## Within-arm changes

Read effects use earlier minus final loss and final minus earlier accuracy in percentage points. Positive values favor the final read. Native drift uses current minus step zero for both metrics. A positive drift in loss means native prediction worsened.

| Arm | Effect | Measure | Mean | Pointwise 95% | Joint 95% | Zero (point / joint) |
| --- | --- | --- | --- | --- | --- | --- |
| plain | Initial to final | NLL | 0.024431 | [0.019473, 0.029499] | [0.017876, 0.030986] | no / no |
| plain | Initial to final | Top one (pp) | 0.268555 | [0.042725, 0.494385] | [-0.037016, 0.574125] | no / yes |
| plain | Native to final | NLL | 0.793562 | [0.642487, 0.952623] | [0.591219, 0.995906] | no / no |
| plain | Native to final | Top one (pp) | 12.347412 | [9.942627, 14.911041] | [8.961678, 15.733147] | no / no |
| plain | Native drift | NLL | 0.011290 | [-0.001764, 0.024107] | [-0.005570, 0.028150] | yes / yes |
| plain | Native drift | Top one (pp) | -0.231934 | [-0.585938, 0.122070] | [-0.713663, 0.249796] | yes / yes |
| confidence | Initial to final | NLL | 0.018456 | [0.013305, 0.023443] | [0.011823, 0.025089] | no / no |
| confidence | Initial to final | Top one (pp) | 0.372314 | [0.177002, 0.567627] | [0.104799, 0.639830] | no / no |
| confidence | Native to final | NLL | 0.803409 | [0.655490, 0.958925] | [0.604576, 1.002243] | no / no |
| confidence | Native to final | Top one (pp) | 12.603760 | [10.247803, 15.106354] | [9.278405, 15.929115] | no / no |
| confidence | Native drift | NLL | 0.012276 | [-0.000820, 0.025055] | [-0.004614, 0.029167] | yes / yes |
| confidence | Native drift | Top one (pp) | -0.274658 | [-0.622559, 0.067139] | [-0.748978, 0.199662] | yes / yes |
| follow | Initial to final | NLL | 0.021154 | [0.015216, 0.026720] | [0.013602, 0.028706] | no / no |
| follow | Initial to final | Top one (pp) | 0.427246 | [0.140381, 0.714264] | [0.030518, 0.823975] | no / no |
| follow | Native to final | NLL | 0.805022 | [0.656486, 0.961731] | [0.605228, 1.004816] | no / no |
| follow | Native to final | Top one (pp) | 12.670898 | [10.253906, 15.209961] | [9.269374, 16.072423] | no / no |
| follow | Native drift | NLL | 0.011750 | [-0.001277, 0.024523] | [-0.005130, 0.028629] | yes / yes |
| follow | Native drift | Top one (pp) | -0.341797 | [-0.695801, 0.012207] | [-0.825160, 0.141566] | yes / yes |
| credit | Initial to final | NLL | 0.024723 | [0.019245, 0.030371] | [0.017442, 0.032003] | no / no |
| credit | Initial to final | Top one (pp) | 0.512695 | [0.170898, 0.860596] | [0.044832, 0.980559] | no / no |
| credit | Native to final | NLL | 0.811153 | [0.660903, 0.969359] | [0.609806, 1.012499] | no / no |
| credit | Native to final | Top one (pp) | 12.854004 | [10.418701, 15.435791] | [9.411916, 16.296092] | no / no |
| credit | Native drift | NLL | 0.011960 | [-0.000925, 0.024709] | [-0.004809, 0.028728] | yes / yes |
| credit | Native drift | Top one (pp) | -0.305176 | [-0.653076, 0.036621] | [-0.777820, 0.167468] | yes / yes |

## All final-reader pairs

Loss uses left minus right. Accuracy uses right minus left in percentage points. Positive values favor the right arm.

| Left | Right | Measure | Mean | Pointwise 95% | Joint 95% | Zero (point / joint) |
| --- | --- | --- | --- | --- | --- | --- |
| plain | confidence | NLL | 0.008861 | [0.003596, 0.013998] | [0.002043, 0.015679] | no / no |
| plain | confidence | Top one (pp) | 0.213623 | [-0.054932, 0.482178] | [-0.134981, 0.562227] | yes / yes |
| plain | follow | NLL | 0.011000 | [0.006117, 0.015976] | [0.004584, 0.017416] | no / no |
| plain | follow | Top one (pp) | 0.213623 | [-0.134277, 0.567780] | [-0.244141, 0.671387] | yes / yes |
| plain | credit | NLL | 0.016920 | [0.012456, 0.021439] | [0.011081, 0.022760] | no / no |
| plain | credit | Top one (pp) | 0.433350 | [0.091553, 0.769043] | [-0.008853, 0.875552] | no / yes |
| confidence | follow | NLL | 0.002139 | [-0.000820, 0.005517] | [-0.001981, 0.006259] | yes / yes |
| confidence | follow | Top one (pp) | 0.000000 | [-0.244141, 0.244141] | [-0.320874, 0.320874] | yes / yes |
| confidence | credit | NLL | 0.008060 | [0.004415, 0.012374] | [0.002875, 0.013244] | no / no |
| confidence | credit | Top one (pp) | 0.219727 | [-0.054932, 0.500488] | [-0.139951, 0.579404] | yes / yes |
| follow | credit | NLL | 0.005921 | [0.002488, 0.009525] | [0.001339, 0.010502] | no / no |
| follow | credit | Top one (pp) | 0.219727 | [-0.042725, 0.494385] | [-0.126682, 0.566135] | yes / yes |

## Uncertainty

20,000 paired resamples use NumPy PCG64 seed 177313. Each draw samples 16 documents with replacement within each domain and reuses their indices throughout. Pointwise limits use linear percentiles. Joint limits use the 95th percentile of the maximum absolute centered effect divided by its bootstrap sample standard deviation within each family. Zero inclusion uses unrounded bounds. Fixed contrasts have no estimated resampling variation and remain descriptive. The aggregate summary also includes domain-specific pointwise intervals for every paired effect.

| Family | Contrasts | Critical value |
| --- | --- | --- |
| corrections loss | 12 | 2.560227 |
| corrections accuracy pp | 12 | 2.676418 |
| pairs loss | 6 | 2.564908 |
| pairs accuracy pp | 6 | 2.553043 |

## Positions and device samples

Each arm saw 1,610,612,736 added positions through this cut. The stream repeats training packets. The count includes all presentations. Rates cover the last 128 updates per arm, from the first update start through the last update end. The update column divides positions by summed update times. The elapsed column includes gaps inside the window. Neither includes the development check immediately after the cut.

| Arm | Positions/s, updates | Positions/s, elapsed | GPU busy | Lowest GPU | Occupied GiB | Occupied % | Lowest % | Samples | Largest gap (s) | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| plain | 307,136 | 307,052 | 99.83% | 99.75% | 72.93 | 91.56% | 91.56% | 256 | 6.36 | Complete |
| confidence | 306,971 | 306,817 | 99.72% | 99.24% | 72.99 | 91.64% | 91.64% | 264 | 5.05 | Complete |
| follow | 307,065 | 306,989 | 99.64% | 98.70% | 72.93 | 91.56% | 91.56% | 264 | 5.18 | Complete |
| credit | 306,750 | 306,677 | 99.73% | 99.64% | 72.93 | 91.56% | 91.56% | 264 | 5.46 | Complete |

Device means weight the eight H100s equally. Lowest gives the smallest per-device mean. The memory figures include allocator reservations. GPU busy time reflects active kernels, which can also include communication. Coverage requires each GPU and no interval above ten seconds, including at the endpoints.
