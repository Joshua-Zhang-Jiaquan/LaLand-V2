# Relay9 matched development screen

Step **1,024** is the latest of 7 shared checkpoints. Each arm scores the same 64 documents with 256 targets each. Initial and final refer to one and two external reads. Native, initial and final columns give loss in nats per target and top-one accuracy in percent.

**Exploratory only.** The four arms share one training seed. The documents have been reused and informed method selection. The intervals describe document variation at this step. They exclude training-seed uncertainty and make no adjustment for repeated looks across checkpoints.

## Latest shared step

| Arm | Native | Initial | Final | Native % | Initial % | Final % | Assigned mass % | Available % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 3.495013 | 2.740741 | 2.717307 | 38.7024 | 50.2808 | 50.2380 | 46.2719 | 73.7305 |
| confidence | 3.496635 | 2.721970 | 2.704529 | 38.6780 | 50.4272 | 50.4761 | 49.1028 | 73.6389 |
| follow | 3.496496 | 2.725904 | 2.706351 | 38.6475 | 50.2808 | 50.5005 | 47.3815 | 73.6755 |
| credit | 3.496324 | 2.724785 | 2.700578 | 38.5742 | 50.3113 | 50.6958 | 48.6266 | 73.6572 |

### Domain means

| Domain | Arm | Native | Initial | Final | Native % | Initial % | Final % | Assigned mass % | Available % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| English | plain | 3.802354 | 3.243446 | 3.214906 | 36.4990 | 43.3594 | 43.4082 | 34.9527 | 66.5039 |
| English | confidence | 3.802279 | 3.222912 | 3.200387 | 36.4014 | 43.6523 | 43.8232 | 37.6323 | 66.4307 |
| English | follow | 3.803162 | 3.227271 | 3.203954 | 36.4746 | 43.3350 | 43.8721 | 36.7630 | 66.5039 |
| English | credit | 3.802498 | 3.229558 | 3.201326 | 36.4502 | 43.4814 | 43.8721 | 37.6100 | 66.3330 |
| Chinese | plain | 4.458479 | 3.320961 | 3.299764 | 30.2979 | 47.5586 | 47.5830 | 45.7503 | 68.3594 |
| Chinese | confidence | 4.462994 | 3.307409 | 3.293265 | 30.1270 | 47.3877 | 47.4854 | 47.9899 | 68.2129 |
| Chinese | follow | 4.462198 | 3.314658 | 3.296462 | 30.1270 | 47.4121 | 47.6807 | 45.9387 | 68.2129 |
| Chinese | credit | 4.462396 | 3.309747 | 3.282358 | 30.0781 | 47.3389 | 47.9492 | 47.8040 | 68.2373 |
| math | plain | 2.972115 | 2.393877 | 2.371853 | 44.2139 | 53.8330 | 53.7598 | 47.1349 | 76.8066 |
| math | confidence | 2.974825 | 2.374540 | 2.356532 | 44.3115 | 53.9062 | 54.0283 | 50.4697 | 76.7822 |
| math | follow | 2.974491 | 2.377462 | 2.357144 | 44.1406 | 53.9062 | 54.0771 | 48.5189 | 76.8066 |
| math | credit | 2.974155 | 2.375292 | 2.352975 | 44.0674 | 53.9551 | 54.3457 | 49.7869 | 76.8555 |
| QA | plain | 2.747102 | 2.004682 | 1.982707 | 43.7988 | 56.3721 | 56.2012 | 57.2496 | 83.2520 |
| QA | confidence | 2.746440 | 1.983020 | 1.967932 | 43.8721 | 56.7627 | 56.5674 | 60.3192 | 83.1299 |
| QA | follow | 2.746135 | 1.984224 | 1.967844 | 43.8477 | 56.4697 | 56.3721 | 58.3052 | 83.1787 |
| QA | credit | 2.746245 | 1.984544 | 1.965653 | 43.7012 | 56.4697 | 56.6162 | 59.3054 | 83.2031 |

## Within-arm changes

Read effects use earlier minus final loss and final minus earlier accuracy in percentage points. Positive values favor the final read. Native drift uses current minus step zero for both metrics. A positive drift in loss means native prediction worsened.

| Arm | Effect | Measure | Mean | Pointwise 95% | Joint 95% | Zero (point / joint) |
| --- | --- | --- | --- | --- | --- | --- |
| plain | Initial to final | NLL | 0.023434 | [0.017721, 0.029222] | [0.015921, 0.030947] | no / no |
| plain | Initial to final | Top one (pp) | -0.042725 | [-0.274658, 0.189209] | [-0.355873, 0.270424] | yes / yes |
| plain | Native to final | NLL | 0.777705 | [0.626650, 0.937457] | [0.574070, 0.981341] | no / no |
| plain | Native to final | Top one (pp) | 11.535645 | [9.161224, 14.038086] | [8.219940, 14.851349] | no / no |
| plain | Native drift | NLL | 0.014995 | [0.005666, 0.024291] | [0.002824, 0.027166] | no / no |
| plain | Native drift | Top one (pp) | -0.170898 | [-0.512695, 0.164795] | [-0.632129, 0.290332] | yes / yes |
| confidence | Initial to final | NLL | 0.017441 | [0.012834, 0.022120] | [0.011348, 0.023535] | no / no |
| confidence | Initial to final | Top one (pp) | 0.048828 | [-0.164795, 0.274658] | [-0.250244, 0.347900] | yes / yes |
| confidence | Native to final | NLL | 0.792106 | [0.642406, 0.950039] | [0.590454, 0.993757] | no / no |
| confidence | Native to final | Top one (pp) | 11.798096 | [9.423828, 14.318848] | [8.468374, 15.127817] | no / no |
| confidence | Native drift | NLL | 0.016617 | [0.007440, 0.025637] | [0.004666, 0.028569] | no / no |
| confidence | Native drift | Top one (pp) | -0.195312 | [-0.537109, 0.140381] | [-0.656437, 0.265812] | yes / yes |
| follow | Initial to final | NLL | 0.019553 | [0.015108, 0.023974] | [0.013746, 0.025359] | no / no |
| follow | Initial to final | Top one (pp) | 0.219727 | [-0.024414, 0.469971] | [-0.121445, 0.560898] | yes / yes |
| follow | Native to final | NLL | 0.790146 | [0.641332, 0.947540] | [0.589286, 0.991006] | no / no |
| follow | Native to final | Top one (pp) | 11.853027 | [9.484863, 14.392090] | [8.507915, 15.198140] | no / no |
| follow | Native drift | NLL | 0.016479 | [0.007240, 0.025566] | [0.004475, 0.028484] | no / no |
| follow | Native drift | Top one (pp) | -0.225830 | [-0.573730, 0.122070] | [-0.701524, 0.249864] | yes / yes |
| credit | Initial to final | NLL | 0.024207 | [0.019684, 0.028723] | [0.018229, 0.030185] | no / no |
| credit | Initial to final | Top one (pp) | 0.384521 | [0.146484, 0.640869] | [0.048120, 0.720923] | no / no |
| credit | Native to final | NLL | 0.795745 | [0.645531, 0.954336] | [0.593267, 0.998224] | no / no |
| credit | Native to final | Top one (pp) | 12.121582 | [9.710541, 14.685059] | [8.739844, 15.503320] | no / no |
| credit | Native drift | NLL | 0.016306 | [0.006998, 0.025501] | [0.004183, 0.028430] | no / no |
| credit | Native drift | Top one (pp) | -0.299072 | [-0.653076, 0.054932] | [-0.784123, 0.185978] | yes / yes |

## All final-reader pairs

Loss uses left minus right. Accuracy uses right minus left in percentage points. Positive values favor the right arm.

| Left | Right | Measure | Mean | Pointwise 95% | Joint 95% | Zero (point / joint) |
| --- | --- | --- | --- | --- | --- | --- |
| plain | confidence | NLL | 0.012778 | [0.008455, 0.017157] | [0.007166, 0.018391] | no / no |
| plain | confidence | Top one (pp) | 0.238037 | [-0.036621, 0.543213] | [-0.140472, 0.616546] | yes / yes |
| plain | follow | NLL | 0.010957 | [0.006006, 0.015929] | [0.004534, 0.017380] | no / no |
| plain | follow | Top one (pp) | 0.262451 | [-0.036621, 0.573730] | [-0.134096, 0.658998] | yes / yes |
| plain | credit | NLL | 0.016729 | [0.011853, 0.021683] | [0.010355, 0.023103] | no / no |
| plain | credit | Top one (pp) | 0.457764 | [0.134277, 0.805664] | [0.018593, 0.896934] | no / no |
| confidence | follow | NLL | -0.001822 | [-0.004853, 0.000936] | [-0.005597, 0.001953] | yes / yes |
| confidence | follow | Top one (pp) | 0.024414 | [-0.152588, 0.201416] | [-0.207520, 0.256348] | yes / yes |
| confidence | credit | NLL | 0.003951 | [0.000529, 0.007385] | [-0.000519, 0.008421] | no / yes |
| confidence | credit | Top one (pp) | 0.219727 | [0.024414, 0.415039] | [-0.035182, 0.474635] | no / yes |
| follow | credit | NLL | 0.005773 | [0.002680, 0.009290] | [0.001494, 0.010051] | no / no |
| follow | credit | Top one (pp) | 0.195312 | [0.024414, 0.372314] | [-0.033510, 0.424135] | no / yes |

## Uncertainty

20,000 paired resamples use NumPy PCG64 seed 177313. Each draw samples 16 documents with replacement within each domain and reuses their indices throughout. Pointwise limits use linear percentiles. Joint limits use the 95th percentile of the maximum absolute centered effect divided by its bootstrap sample standard deviation within each family. Zero inclusion uses unrounded bounds. Fixed contrasts have no estimated resampling variation and remain descriptive. The aggregate summary also includes domain-specific pointwise intervals for every paired effect.

| Family | Contrasts | Critical value |
| --- | --- | --- |
| corrections loss | 12 | 2.566366 |
| corrections accuracy pp | 12 | 2.673785 |
| pairs loss | 6 | 2.546082 |
| pairs accuracy pp | 6 | 2.558911 |

## Positions and device samples

Each arm saw 402,653,184 added positions through this cut. The stream repeats training packets. The count includes all presentations. Rates cover the last 128 updates per arm, from the first update start through the last update end. The update column divides positions by summed update times. The elapsed column includes gaps inside the window. Neither includes the development check immediately after the cut.

| Arm | Positions/s, updates | Positions/s, elapsed | GPU busy | Lowest GPU | Occupied GiB | Occupied % | Lowest % | Samples | Largest gap (s) | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| plain | 306,737 | 306,664 | 99.42% | 99.00% | 72.93 | 91.56% | 91.56% | 256 | 7.53 | Complete |
| confidence | 307,078 | 306,907 | 99.79% | 99.62% | 72.99 | 91.64% | 91.64% | 256 | 5.04 | Complete |
| follow | 306,749 | 306,675 | 99.74% | 99.66% | 72.93 | 91.56% | 91.56% | 256 | 5.64 | Complete |
| credit | 306,542 | 306,475 | 99.80% | 99.67% | 72.93 | 91.56% | 91.56% | 264 | 5.21 | Complete |

Device means weight the eight H100s equally. Lowest gives the smallest per-device mean. The memory figures include allocator reservations. GPU busy time reflects active kernels, which can also include communication. Coverage requires each GPU and no interval above ten seconds, including at the endpoints.
