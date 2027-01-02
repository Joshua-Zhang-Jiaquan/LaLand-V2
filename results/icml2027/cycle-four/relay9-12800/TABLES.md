# Relay9 matched development screen

Step **12,800** is the latest of 53 shared checkpoints. Each arm scores the same 64 documents with 256 targets each. Initial and final refer to one and two external reads. Native, initial and final columns give loss in nats per target and top-one accuracy in percent.

**Exploratory only.** The four arms share one training seed. The documents have been reused and informed method selection. The intervals describe document variation at this step. They exclude training-seed uncertainty and make no adjustment for repeated looks across checkpoints.

## Latest shared step

| Arm | Native | Initial | Final | Native % | Initial % | Final % | Assigned mass % | Available % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 3.483932 | 2.707879 | 2.683838 | 38.7939 | 50.7629 | 51.1292 | 46.7575 | 73.6633 |
| confidence | 3.485201 | 2.687856 | 2.667835 | 38.6108 | 51.1292 | 51.4282 | 49.8296 | 73.6267 |
| follow | 3.484005 | 2.686776 | 2.664349 | 38.5864 | 51.0010 | 51.4282 | 50.6584 | 73.7061 |
| credit | 3.484992 | 2.689488 | 2.663397 | 38.6047 | 51.1536 | 51.5747 | 50.4683 | 73.6450 |

### Domain means

| Domain | Arm | Native | Initial | Final | Native % | Initial % | Final % | Assigned mass % | Available % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| English | plain | 3.775011 | 3.200365 | 3.172005 | 36.4014 | 44.2627 | 44.3848 | 36.2268 | 66.3818 |
| English | confidence | 3.775169 | 3.178343 | 3.155281 | 36.3770 | 44.5801 | 44.5557 | 39.1284 | 66.3086 |
| English | follow | 3.771909 | 3.171347 | 3.148338 | 36.2305 | 44.4336 | 44.6777 | 39.8053 | 66.5527 |
| English | credit | 3.775655 | 3.183242 | 3.154840 | 36.3281 | 44.5557 | 44.6777 | 39.0519 | 66.3086 |
| Chinese | plain | 4.445851 | 3.291123 | 3.264748 | 30.4443 | 47.9004 | 48.4863 | 47.1505 | 68.2129 |
| Chinese | confidence | 4.449023 | 3.274146 | 3.253502 | 30.1758 | 48.4131 | 48.6084 | 49.7176 | 68.1396 |
| Chinese | follow | 4.446958 | 3.277464 | 3.252403 | 30.1758 | 47.8271 | 48.3643 | 49.9647 | 68.1396 |
| Chinese | credit | 4.447603 | 3.274301 | 3.240372 | 30.3467 | 48.0225 | 48.9258 | 50.8687 | 68.2617 |
| math | plain | 2.975672 | 2.363053 | 2.344841 | 44.5068 | 54.1992 | 54.6387 | 46.7092 | 76.8555 |
| math | confidence | 2.978217 | 2.338890 | 2.322611 | 44.3848 | 54.7852 | 55.0537 | 50.2840 | 76.8311 |
| math | follow | 2.978234 | 2.338916 | 2.320052 | 44.2871 | 54.7119 | 55.2979 | 51.5781 | 76.9043 |
| math | credit | 2.978350 | 2.344187 | 2.324508 | 44.2383 | 54.8096 | 54.9072 | 51.0348 | 76.7578 |
| QA | plain | 2.739195 | 1.976976 | 1.953758 | 43.8232 | 56.6895 | 57.0068 | 56.9436 | 83.2031 |
| QA | confidence | 2.738396 | 1.960045 | 1.939944 | 43.5059 | 56.7383 | 57.4951 | 60.1883 | 83.2275 |
| QA | follow | 2.738921 | 1.959376 | 1.936605 | 43.6523 | 57.0312 | 57.3730 | 61.2855 | 83.2275 |
| QA | credit | 2.738360 | 1.956223 | 1.933868 | 43.5059 | 57.2266 | 57.7881 | 60.9179 | 83.2520 |

## Within-arm changes

Read effects use earlier minus final loss and final minus earlier accuracy in percentage points. Positive values favor the final read. Native drift uses current minus step zero for both metrics. A positive drift in loss means native prediction worsened.

| Arm | Effect | Measure | Mean | Pointwise 95% | Joint 95% | Zero (point / joint) |
| --- | --- | --- | --- | --- | --- | --- |
| plain | Initial to final | NLL | 0.024041 | [0.019032, 0.029123] | [0.017423, 0.030659] | no / no |
| plain | Initial to final | Top one (pp) | 0.366211 | [0.146484, 0.579834] | [0.073148, 0.659274] | no / no |
| plain | Native to final | NLL | 0.800094 | [0.646793, 0.961361] | [0.594221, 1.005967] | no / no |
| plain | Native to final | Top one (pp) | 12.335205 | [9.991455, 14.837646] | [9.033453, 15.636957] | no / no |
| plain | Native drift | NLL | 0.003915 | [-0.008582, 0.016349] | [-0.012489, 0.020319] | yes / yes |
| plain | Native drift | Top one (pp) | -0.079346 | [-0.421143, 0.256348] | [-0.543213, 0.384521] | yes / yes |
| confidence | Initial to final | NLL | 0.020021 | [0.015382, 0.024822] | [0.013810, 0.026233] | no / no |
| confidence | Initial to final | Top one (pp) | 0.299072 | [0.060883, 0.537109] | [-0.028737, 0.626882] | no / yes |
| confidence | Native to final | NLL | 0.817367 | [0.665824, 0.977814] | [0.613181, 1.021553] | no / no |
| confidence | Native to final | Top one (pp) | 12.817383 | [10.455322, 15.338135] | [9.469688, 16.165077] | no / no |
| confidence | Native drift | NLL | 0.005184 | [-0.007194, 0.017485] | [-0.011045, 0.021413] | yes / yes |
| confidence | Native drift | Top one (pp) | -0.262451 | [-0.610352, 0.079346] | [-0.733238, 0.208335] | yes / yes |
| follow | Initial to final | NLL | 0.022426 | [0.016056, 0.028613] | [0.014211, 0.030642] | no / no |
| follow | Initial to final | Top one (pp) | 0.427246 | [0.134277, 0.720215] | [0.028028, 0.826464] | no / no |
| follow | Native to final | NLL | 0.819656 | [0.667246, 0.981110] | [0.614299, 1.025013] | no / no |
| follow | Native to final | Top one (pp) | 12.841797 | [10.473633, 15.386963] | [9.483981, 16.199613] | no / no |
| follow | Native drift | NLL | 0.003988 | [-0.008873, 0.016776] | [-0.012869, 0.020845] | yes / yes |
| follow | Native drift | Top one (pp) | -0.286865 | [-0.622559, 0.036621] | [-0.737661, 0.163930] | yes / yes |
| credit | Initial to final | NLL | 0.026091 | [0.020321, 0.032375] | [0.018159, 0.034024] | no / no |
| credit | Initial to final | Top one (pp) | 0.421143 | [0.134277, 0.708008] | [0.030315, 0.811970] | no / no |
| credit | Native to final | NLL | 0.821595 | [0.667904, 0.983674] | [0.615255, 1.027934] | no / no |
| credit | Native to final | Top one (pp) | 12.969971 | [10.589600, 15.515137] | [9.595292, 16.344650] | no / no |
| credit | Native drift | NLL | 0.004975 | [-0.007124, 0.017017] | [-0.010915, 0.020865] | yes / yes |
| credit | Native drift | Top one (pp) | -0.268555 | [-0.622559, 0.079346] | [-0.745266, 0.208157] | yes / yes |

## All final-reader pairs

Loss uses left minus right. Accuracy uses right minus left in percentage points. Positive values favor the right arm.

| Left | Right | Measure | Mean | Pointwise 95% | Joint 95% | Zero (point / joint) |
| --- | --- | --- | --- | --- | --- | --- |
| plain | confidence | NLL | 0.016003 | [0.011131, 0.020902] | [0.009678, 0.022329] | no / no |
| plain | confidence | Top one (pp) | 0.299072 | [0.054932, 0.543213] | [-0.024414, 0.622559] | no / yes |
| plain | follow | NLL | 0.019489 | [0.013585, 0.025664] | [0.011676, 0.027301] | no / no |
| plain | follow | Top one (pp) | 0.299072 | [0.000000, 0.604248] | [-0.096912, 0.695057] | yes / yes |
| plain | credit | NLL | 0.020441 | [0.015266, 0.025677] | [0.013665, 0.027216] | no / no |
| plain | credit | Top one (pp) | 0.445557 | [0.146484, 0.750732] | [0.051725, 0.839388] | no / no |
| confidence | follow | NLL | 0.003485 | [0.000060, 0.007135] | [-0.001099, 0.008069] | no / yes |
| confidence | follow | Top one (pp) | 0.000000 | [-0.219727, 0.231934] | [-0.298347, 0.298347] | yes / yes |
| confidence | credit | NLL | 0.004437 | [0.000534, 0.008686] | [-0.000858, 0.009733] | no / yes |
| confidence | credit | Top one (pp) | 0.146484 | [-0.091553, 0.384521] | [-0.167364, 0.460333] | yes / yes |
| follow | credit | NLL | 0.000952 | [-0.003302, 0.005197] | [-0.004587, 0.006492] | yes / yes |
| follow | credit | Top one (pp) | 0.146484 | [-0.067139, 0.360107] | [-0.132640, 0.425608] | yes / yes |

## Uncertainty

20,000 paired resamples use NumPy PCG64 seed 177313. Each draw samples 16 documents with replacement within each domain and reuses their indices throughout. Pointwise limits use linear percentiles. Joint limits use the 95th percentile of the maximum absolute centered effect divided by its bootstrap sample standard deviation within each family. Zero inclusion uses unrounded bounds. Fixed contrasts have no estimated resampling variation and remain descriptive. The aggregate summary also includes domain-specific pointwise intervals for every paired effect.

| Family | Contrasts | Critical value |
| --- | --- | --- |
| corrections loss | 12 | 2.562094 |
| corrections accuracy pp | 12 | 2.668880 |
| pairs loss | 6 | 2.548775 |
| pairs accuracy pp | 6 | 2.572088 |

## Positions and device samples

Each arm saw 5,033,164,800 added positions through this cut. The stream repeats training packets. The count includes all presentations. Rates cover the last 128 updates per arm, from the first update start through the last update end. The update column divides positions by summed update times. The elapsed column includes gaps inside the window. Neither includes the development check immediately after the cut.

| Arm | Positions/s, updates | Positions/s, elapsed | GPU busy | Lowest GPU | Occupied GiB | Occupied % | Lowest % | Samples | Largest gap (s) | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| plain | 306,828 | 306,750 | 99.70% | 99.28% | 72.93 | 91.56% | 91.56% | 256 | 10.05 | Gap over 10s |
| confidence | 306,699 | 306,433 | 99.71% | 99.55% | 72.99 | 91.64% | 91.64% | 264 | 5.00 | Complete |
| follow | 306,733 | 306,632 | 99.51% | 98.30% | 72.93 | 91.56% | 91.56% | 264 | 5.20 | Complete |
| credit | 306,863 | 306,780 | 99.75% | 99.58% | 72.93 | 91.56% | 91.56% | 264 | 5.46 | Complete |

Device means weight the eight H100s equally. Lowest gives the smallest per-device mean. The memory figures include allocator reservations. GPU busy time reflects active kernels, which can also include communication. Coverage requires each GPU and no interval above ten seconds, including at the endpoints.
