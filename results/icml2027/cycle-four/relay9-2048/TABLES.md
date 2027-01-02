# Relay9 matched development screen

Step **2,048** is the latest of 11 shared checkpoints. Each arm scores the same 64 documents with 256 targets each. Initial and final refer to one and two external reads. Native, initial and final columns give loss in nats per target and top-one accuracy in percent.

**Exploratory only.** The four arms share one training seed. The documents have been reused and informed method selection. The intervals describe document variation at this step. They exclude training-seed uncertainty and make no adjustment for repeated looks across checkpoints.

## Latest shared step

| Arm | Native | Initial | Final | Native % | Initial % | Final % | Assigned mass % | Available % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 3.491783 | 2.728765 | 2.705447 | 38.7390 | 50.6226 | 50.7080 | 45.4872 | 73.7061 |
| confidence | 3.492719 | 2.712353 | 2.692722 | 38.5803 | 50.7996 | 50.8728 | 48.9236 | 73.5962 |
| follow | 3.492197 | 2.715503 | 2.692240 | 38.6292 | 50.7263 | 50.9705 | 50.0796 | 73.5596 |
| credit | 3.492185 | 2.713259 | 2.688154 | 38.5437 | 50.6348 | 51.0437 | 49.5946 | 73.5596 |

### Domain means

| Domain | Arm | Native | Initial | Final | Native % | Initial % | Final % | Assigned mass % | Available % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| English | plain | 3.799303 | 3.228772 | 3.203624 | 36.1572 | 44.0186 | 43.9453 | 34.3046 | 66.4062 |
| English | confidence | 3.799105 | 3.215314 | 3.191075 | 36.0352 | 43.8965 | 43.9209 | 37.3955 | 66.1133 |
| English | follow | 3.798798 | 3.216453 | 3.188797 | 36.1816 | 44.1162 | 44.3115 | 38.4833 | 66.1377 |
| English | credit | 3.799546 | 3.216014 | 3.188210 | 35.9863 | 44.0430 | 44.2383 | 37.8016 | 66.0400 |
| Chinese | plain | 4.442589 | 3.306536 | 3.280707 | 30.6152 | 47.8027 | 47.8027 | 46.2162 | 68.1885 |
| Chinese | confidence | 4.445197 | 3.292723 | 3.273314 | 30.4199 | 48.0713 | 48.2910 | 48.0112 | 67.9932 |
| Chinese | follow | 4.444659 | 3.296996 | 3.272577 | 30.4199 | 47.8027 | 48.0713 | 49.2937 | 67.9443 |
| Chinese | credit | 4.445086 | 3.293576 | 3.263659 | 30.3955 | 47.6318 | 48.2422 | 49.5722 | 68.1396 |
| math | plain | 2.980383 | 2.383991 | 2.366436 | 44.3848 | 54.1504 | 54.6143 | 44.7536 | 76.8799 |
| math | confidence | 2.983593 | 2.363754 | 2.348187 | 44.1406 | 54.5166 | 54.3701 | 49.6556 | 76.9775 |
| math | follow | 2.982126 | 2.366403 | 2.345528 | 44.1650 | 54.1260 | 54.3457 | 50.6261 | 76.9287 |
| math | credit | 2.982160 | 2.367626 | 2.346457 | 44.1650 | 54.1748 | 54.4189 | 50.0042 | 76.7578 |
| QA | plain | 2.744857 | 1.995759 | 1.971019 | 43.7988 | 56.5186 | 56.4697 | 56.6745 | 83.3496 |
| QA | confidence | 2.742982 | 1.977619 | 1.958313 | 43.7256 | 56.7139 | 56.9092 | 60.6320 | 83.3008 |
| QA | follow | 2.743204 | 1.982158 | 1.962060 | 43.7500 | 56.8604 | 57.1533 | 61.9154 | 83.2275 |
| QA | credit | 2.741947 | 1.975821 | 1.954288 | 43.6279 | 56.6895 | 57.2754 | 61.0001 | 83.3008 |

## Within-arm changes

Read effects use earlier minus final loss and final minus earlier accuracy in percentage points. Positive values favor the final read. Native drift uses current minus step zero for both metrics. A positive drift in loss means native prediction worsened.

| Arm | Effect | Measure | Mean | Pointwise 95% | Joint 95% | Zero (point / joint) |
| --- | --- | --- | --- | --- | --- | --- |
| plain | Initial to final | NLL | 0.023318 | [0.018509, 0.028088] | [0.017044, 0.029592] | no / no |
| plain | Initial to final | Top one (pp) | 0.085449 | [-0.164795, 0.347900] | [-0.260539, 0.431438] | yes / yes |
| plain | Native to final | NLL | 0.786336 | [0.635559, 0.945539] | [0.584136, 0.988536] | no / no |
| plain | Native to final | Top one (pp) | 11.968994 | [9.600830, 14.501953] | [8.644841, 15.293148] | no / no |
| plain | Native drift | NLL | 0.011766 | [-0.001490, 0.024257] | [-0.004938, 0.028470] | yes / yes |
| plain | Native drift | Top one (pp) | -0.134277 | [-0.451660, 0.177002] | [-0.560804, 0.292250] | yes / yes |
| confidence | Initial to final | NLL | 0.019630 | [0.015139, 0.024133] | [0.013748, 0.025513] | no / no |
| confidence | Initial to final | Top one (pp) | 0.073242 | [-0.146484, 0.292969] | [-0.225830, 0.372314] | yes / yes |
| confidence | Native to final | NLL | 0.799997 | [0.650546, 0.958008] | [0.599863, 1.000130] | no / no |
| confidence | Native to final | Top one (pp) | 12.292480 | [9.948578, 14.788971] | [9.002552, 15.582409] | no / no |
| confidence | Native drift | NLL | 0.012702 | [-0.000502, 0.025196] | [-0.004003, 0.029406] | yes / yes |
| confidence | Native drift | Top one (pp) | -0.292969 | [-0.604248, 0.018311] | [-0.717930, 0.131992] | yes / yes |
| follow | Initial to final | NLL | 0.023262 | [0.018566, 0.027998] | [0.017146, 0.029379] | no / no |
| follow | Initial to final | Top one (pp) | 0.244141 | [-0.048828, 0.537109] | [-0.153850, 0.642131] | yes / yes |
| follow | Native to final | NLL | 0.799956 | [0.649835, 0.958566] | [0.598810, 1.001102] | no / no |
| follow | Native to final | Top one (pp) | 12.341309 | [9.967041, 14.868164] | [9.008207, 15.674410] | no / no |
| follow | Native drift | NLL | 0.012180 | [-0.001087, 0.024731] | [-0.004587, 0.028946] | yes / yes |
| follow | Native drift | Top one (pp) | -0.244141 | [-0.567627, 0.073242] | [-0.683315, 0.195034] | yes / yes |
| credit | Initial to final | NLL | 0.025106 | [0.019685, 0.030501] | [0.018037, 0.032174] | no / no |
| credit | Initial to final | Top one (pp) | 0.408936 | [0.146484, 0.677490] | [0.047267, 0.770604] | no / no |
| credit | Native to final | NLL | 0.804031 | [0.652896, 0.964057] | [0.601684, 1.006378] | no / no |
| credit | Native to final | Top one (pp) | 12.500000 | [10.101318, 15.063477] | [9.140715, 15.859285] | no / no |
| credit | Native drift | NLL | 0.012167 | [-0.001141, 0.024733] | [-0.004640, 0.028975] | yes / yes |
| credit | Native drift | Top one (pp) | -0.329590 | [-0.671387, 0.000000] | [-0.787594, 0.128414] | yes / yes |

## All final-reader pairs

Loss uses left minus right. Accuracy uses right minus left in percentage points. Positive values favor the right arm.

| Left | Right | Measure | Mean | Pointwise 95% | Joint 95% | Zero (point / joint) |
| --- | --- | --- | --- | --- | --- | --- |
| plain | confidence | NLL | 0.012724 | [0.008003, 0.017477] | [0.006636, 0.018813] | no / no |
| plain | confidence | Top one (pp) | 0.164795 | [-0.091553, 0.421143] | [-0.170898, 0.500488] | yes / yes |
| plain | follow | NLL | 0.013206 | [0.008090, 0.018355] | [0.006527, 0.019885] | no / no |
| plain | follow | Top one (pp) | 0.262451 | [0.000000, 0.524902] | [-0.078272, 0.603174] | yes / yes |
| plain | credit | NLL | 0.017293 | [0.011572, 0.023023] | [0.009900, 0.024686] | no / no |
| plain | credit | Top one (pp) | 0.335693 | [0.067139, 0.598145] | [-0.008406, 0.679793] | no / yes |
| confidence | follow | NLL | 0.000482 | [-0.002163, 0.003106] | [-0.002904, 0.003868] | yes / yes |
| confidence | follow | Top one (pp) | 0.097656 | [-0.079346, 0.274658] | [-0.135747, 0.331059] | yes / yes |
| confidence | credit | NLL | 0.004569 | [0.000774, 0.008835] | [-0.000610, 0.009747] | no / yes |
| confidence | credit | Top one (pp) | 0.170898 | [-0.024414, 0.372314] | [-0.086768, 0.428565] | yes / yes |
| follow | credit | NLL | 0.004087 | [0.001407, 0.007271] | [0.000314, 0.007860] | no / no |
| follow | credit | Top one (pp) | 0.073242 | [-0.067139, 0.219727] | [-0.113765, 0.260249] | yes / yes |

## Uncertainty

20,000 paired resamples use NumPy PCG64 seed 177313. Each draw samples 16 documents with replacement within each domain and reuses their indices throughout. Pointwise limits use linear percentiles. Joint limits use the 95th percentile of the maximum absolute centered effect divided by its bootstrap sample standard deviation within each family. Zero inclusion uses unrounded bounds. Fixed contrasts have no estimated resampling variation and remain descriptive. The aggregate summary also includes domain-specific pointwise intervals for every paired effect.

| Family | Contrasts | Critical value |
| --- | --- | --- |
| corrections loss | 12 | 2.550679 |
| corrections accuracy pp | 12 | 2.666458 |
| pairs loss | 6 | 2.529159 |
| pairs accuracy pp | 6 | 2.548596 |

## Positions and device samples

Each arm saw 805,306,368 added positions through this cut. The stream repeats training packets. The count includes all presentations. Rates cover the last 128 updates per arm, from the first update start through the last update end. The update column divides positions by summed update times. The elapsed column includes gaps inside the window. Neither includes the development check immediately after the cut.

| Arm | Positions/s, updates | Positions/s, elapsed | GPU busy | Lowest GPU | Occupied GiB | Occupied % | Lowest % | Samples | Largest gap (s) | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| plain | 306,847 | 306,779 | 99.76% | 99.69% | 72.93 | 91.56% | 91.56% | 256 | 5.45 | Complete |
| confidence | 307,141 | 306,989 | 99.73% | 99.62% | 72.99 | 91.64% | 91.64% | 256 | 5.06 | Complete |
| follow | 307,089 | 307,012 | 99.70% | 99.12% | 72.93 | 91.56% | 91.56% | 264 | 5.36 | Complete |
| credit | 306,531 | 306,442 | 99.59% | 98.06% | 72.93 | 91.56% | 91.56% | 256 | 5.70 | Complete |

Device means weight the eight H100s equally. Lowest gives the smallest per-device mean. The memory figures include allocator reservations. GPU busy time reflects active kernels, which can also include communication. Coverage requires each GPU and no interval above ten seconds, including at the endpoints.
