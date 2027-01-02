# Relay9 matched development screen

Step **6,400** is the latest of 28 shared checkpoints. Each arm scores the same 64 documents with 256 targets each. Initial and final refer to one and two external reads. Native, initial and final columns give loss in nats per target and top-one accuracy in percent.

**Exploratory only.** The four arms share one training seed. The documents have been reused and informed method selection. The intervals describe document variation at this step. They exclude training-seed uncertainty and make no adjustment for repeated looks across checkpoints.

## Latest shared step

| Arm | Native | Initial | Final | Native % | Initial % | Final % | Assigned mass % | Available % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 3.499153 | 2.718344 | 2.695525 | 38.6047 | 50.7812 | 51.0315 | 47.2032 | 73.5901 |
| confidence | 3.500691 | 2.700028 | 2.680149 | 38.4766 | 50.9521 | 51.1902 | 51.0854 | 73.5596 |
| follow | 3.500345 | 2.699323 | 2.676200 | 38.5681 | 50.8423 | 51.2451 | 50.7006 | 73.5535 |
| credit | 3.500190 | 2.702432 | 2.676673 | 38.4399 | 50.9094 | 51.3245 | 49.7868 | 73.5291 |

### Domain means

| Domain | Arm | Native | Initial | Final | Native % | Initial % | Final % | Assigned mass % | Available % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| English | plain | 3.794543 | 3.216506 | 3.189095 | 36.1084 | 44.0674 | 44.2871 | 36.3807 | 66.2598 |
| English | confidence | 3.794842 | 3.198000 | 3.173566 | 36.0352 | 44.1650 | 44.3359 | 40.5403 | 66.0400 |
| English | follow | 3.793996 | 3.194958 | 3.168869 | 36.0352 | 44.2383 | 44.6533 | 40.1930 | 66.1133 |
| English | credit | 3.793730 | 3.199170 | 3.170928 | 36.0840 | 44.3848 | 44.4580 | 39.3588 | 65.9912 |
| Chinese | plain | 4.472229 | 3.306763 | 3.282901 | 30.1758 | 47.8027 | 48.3154 | 47.8847 | 68.0420 |
| Chinese | confidence | 4.475781 | 3.289122 | 3.271895 | 30.1025 | 48.1201 | 48.3887 | 50.2645 | 68.1152 |
| Chinese | follow | 4.474772 | 3.291799 | 3.268918 | 30.1270 | 47.8271 | 47.9980 | 50.0503 | 68.0420 |
| Chinese | credit | 4.475737 | 3.296775 | 3.263274 | 29.9561 | 47.9248 | 48.3398 | 48.8169 | 68.0908 |
| math | plain | 2.984241 | 2.366205 | 2.349734 | 44.4092 | 54.3701 | 54.4922 | 46.9628 | 76.8799 |
| math | confidence | 2.988047 | 2.347254 | 2.330900 | 44.0918 | 54.6143 | 54.7119 | 51.8857 | 76.7822 |
| math | follow | 2.986813 | 2.347066 | 2.327009 | 44.3848 | 54.5166 | 54.8828 | 51.3777 | 76.8311 |
| math | credit | 2.986739 | 2.349547 | 2.330137 | 44.1650 | 54.5898 | 54.9805 | 50.5037 | 76.7822 |
| QA | plain | 2.745601 | 1.983904 | 1.960371 | 43.7256 | 56.8848 | 57.0312 | 57.5846 | 83.1787 |
| QA | confidence | 2.744096 | 1.965735 | 1.944236 | 43.6768 | 56.9092 | 57.3242 | 61.6511 | 83.3008 |
| QA | follow | 2.745799 | 1.963470 | 1.940003 | 43.7256 | 56.7871 | 57.4463 | 61.1812 | 83.2275 |
| QA | credit | 2.744554 | 1.964236 | 1.942351 | 43.5547 | 56.7383 | 57.5195 | 60.4678 | 83.2520 |

## Within-arm changes

Read effects use earlier minus final loss and final minus earlier accuracy in percentage points. Positive values favor the final read. Native drift uses current minus step zero for both metrics. A positive drift in loss means native prediction worsened.

| Arm | Effect | Measure | Mean | Pointwise 95% | Joint 95% | Zero (point / joint) |
| --- | --- | --- | --- | --- | --- | --- |
| plain | Initial to final | NLL | 0.022819 | [0.017464, 0.028093] | [0.015904, 0.029734] | no / no |
| plain | Initial to final | Top one (pp) | 0.250244 | [0.012207, 0.488281] | [-0.077742, 0.578231] | no / yes |
| plain | Native to final | NLL | 0.803628 | [0.648990, 0.966161] | [0.596384, 1.010872] | no / no |
| plain | Native to final | Top one (pp) | 12.426758 | [10.015869, 14.972076] | [9.020247, 15.833269] | no / no |
| plain | Native drift | NLL | 0.019136 | [0.005676, 0.032155] | [0.001895, 0.036377] | no / no |
| plain | Native drift | Top one (pp) | -0.268555 | [-0.598145, 0.061035] | [-0.723127, 0.186018] | yes / yes |
| confidence | Initial to final | NLL | 0.019878 | [0.015020, 0.024848] | [0.013482, 0.026274] | no / no |
| confidence | Initial to final | Top one (pp) | 0.238037 | [-0.006104, 0.476074] | [-0.092958, 0.569032] | yes / yes |
| confidence | Native to final | NLL | 0.820542 | [0.668020, 0.981433] | [0.615013, 1.026071] | no / no |
| confidence | Native to final | Top one (pp) | 12.713623 | [10.284424, 15.289307] | [9.283495, 16.143751] | no / no |
| confidence | Native drift | NLL | 0.020674 | [0.007454, 0.033545] | [0.003754, 0.037595] | no / no |
| confidence | Native drift | Top one (pp) | -0.396729 | [-0.756836, -0.048828] | [-0.884734, 0.091277] | no / yes |
| follow | Initial to final | NLL | 0.023124 | [0.017261, 0.028675] | [0.015653, 0.030594] | no / no |
| follow | Initial to final | Top one (pp) | 0.402832 | [0.091553, 0.720215] | [-0.031764, 0.837428] | no / yes |
| follow | Native to final | NLL | 0.824145 | [0.670708, 0.986245] | [0.617825, 1.030466] | no / no |
| follow | Native to final | Top one (pp) | 12.677002 | [10.253754, 15.252686] | [9.240723, 16.113281] | no / no |
| follow | Native drift | NLL | 0.020328 | [0.007186, 0.033103] | [0.003459, 0.037197] | no / no |
| follow | Native drift | Top one (pp) | -0.305176 | [-0.640869, 0.024414] | [-0.767095, 0.156743] | yes / yes |
| credit | Initial to final | NLL | 0.025760 | [0.020004, 0.031630] | [0.018108, 0.033412] | no / no |
| credit | Initial to final | Top one (pp) | 0.415039 | [0.164795, 0.671387] | [0.065372, 0.764706] | no / no |
| credit | Native to final | NLL | 0.823517 | [0.669526, 0.986108] | [0.616691, 1.030343] | no / no |
| credit | Native to final | Top one (pp) | 12.884521 | [10.437012, 15.490723] | [9.416007, 16.353036] | no / no |
| credit | Native drift | NLL | 0.020173 | [0.007048, 0.032886] | [0.003413, 0.036933] | no / no |
| credit | Native drift | Top one (pp) | -0.433350 | [-0.775146, -0.103760] | [-0.897763, 0.031064] | no / yes |

## All final-reader pairs

Loss uses left minus right. Accuracy uses right minus left in percentage points. Positive values favor the right arm.

| Left | Right | Measure | Mean | Pointwise 95% | Joint 95% | Zero (point / joint) |
| --- | --- | --- | --- | --- | --- | --- |
| plain | confidence | NLL | 0.015376 | [0.009886, 0.020746] | [0.008351, 0.022401] | no / no |
| plain | confidence | Top one (pp) | 0.158691 | [-0.085449, 0.402832] | [-0.160590, 0.477973] | yes / yes |
| plain | follow | NLL | 0.019326 | [0.013594, 0.025233] | [0.011857, 0.026794] | no / no |
| plain | follow | Top one (pp) | 0.213623 | [-0.122070, 0.555420] | [-0.226216, 0.653462] | yes / yes |
| plain | credit | NLL | 0.018853 | [0.014159, 0.023840] | [0.012561, 0.025144] | no / no |
| plain | credit | Top one (pp) | 0.292969 | [0.000000, 0.585938] | [-0.090068, 0.676006] | yes / yes |
| confidence | follow | NLL | 0.003950 | [0.001329, 0.006643] | [0.000475, 0.007424] | no / no |
| confidence | follow | Top one (pp) | 0.054932 | [-0.170898, 0.286865] | [-0.244202, 0.354065] | yes / yes |
| confidence | credit | NLL | 0.003477 | [0.000090, 0.007112] | [-0.001053, 0.008007] | no / yes |
| confidence | credit | Top one (pp) | 0.134277 | [-0.097656, 0.366211] | [-0.163362, 0.431916] | yes / yes |
| follow | credit | NLL | -0.000473 | [-0.003422, 0.002648] | [-0.004410, 0.003464] | yes / yes |
| follow | credit | Top one (pp) | 0.079346 | [-0.128174, 0.274658] | [-0.181245, 0.339936] | yes / yes |

## Uncertainty

20,000 paired resamples use NumPy PCG64 seed 177313. Each draw samples 16 documents with replacement within each domain and reuses their indices throughout. Pointwise limits use linear percentiles. Joint limits use the 95th percentile of the maximum absolute centered effect divided by its bootstrap sample standard deviation within each family. Zero inclusion uses unrounded bounds. Fixed contrasts have no estimated resampling variation and remain descriptive. The aggregate summary also includes domain-specific pointwise intervals for every paired effect.

| Family | Contrasts | Critical value |
| --- | --- | --- |
| corrections loss | 12 | 2.557612 |
| corrections accuracy pp | 12 | 2.691201 |
| pairs loss | 6 | 2.536410 |
| pairs accuracy pp | 6 | 2.544066 |

## Positions and device samples

Each arm saw 2,516,582,400 added positions through this cut. The stream repeats training packets. The count includes all presentations. Rates cover the last 128 updates per arm, from the first update start through the last update end. The update column divides positions by summed update times. The elapsed column includes gaps inside the window. Neither includes the development check immediately after the cut.

| Arm | Positions/s, updates | Positions/s, elapsed | GPU busy | Lowest GPU | Occupied GiB | Occupied % | Lowest % | Samples | Largest gap (s) | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| plain | 306,620 | 306,500 | 99.79% | 99.67% | 72.93 | 91.56% | 91.56% | 264 | 5.58 | Complete |
| confidence | 307,006 | 306,617 | 99.00% | 98.00% | 72.99 | 91.64% | 91.64% | 264 | 5.01 | Complete |
| follow | 306,952 | 306,879 | 99.70% | 99.56% | 72.93 | 91.56% | 91.56% | 256 | 6.08 | Complete |
| credit | 306,857 | 306,784 | 99.78% | 99.73% | 72.93 | 91.56% | 91.56% | 264 | 5.28 | Complete |

Device means weight the eight H100s equally. Lowest gives the smallest per-device mean. The memory figures include allocator reservations. GPU busy time reflects active kernels, which can also include communication. Coverage requires each GPU and no interval above ten seconds, including at the endpoints.
