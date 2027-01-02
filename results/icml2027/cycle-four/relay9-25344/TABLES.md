# Relay9 matched development screen

Step **25,344** is the latest of 102 shared checkpoints. Each arm scores the same 64 documents with 256 targets each. Initial and final refer to one and two external reads. Native, initial and final columns give loss in nats per target and top-one accuracy in percent.

**Exploratory only.** The four arms share one training seed. The documents have been reused and informed method selection. The intervals describe document variation at this step. They exclude training-seed uncertainty and make no adjustment for repeated looks across checkpoints.

## Latest shared step

| Arm | Native | Initial | Final | Native % | Initial % | Final % | Assigned mass % | Available % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 3.480372 | 2.704012 | 2.680013 | 38.8062 | 50.9155 | 51.1536 | 45.8964 | 73.7061 |
| confidence | 3.481554 | 2.683381 | 2.663039 | 38.7085 | 51.1658 | 51.4954 | 49.8504 | 73.5840 |
| follow | 3.479634 | 2.681723 | 2.657467 | 38.8306 | 51.1230 | 51.5259 | 50.1993 | 73.6633 |
| credit | 3.481581 | 2.683677 | 2.658184 | 38.7695 | 51.1658 | 51.7578 | 49.6898 | 73.6084 |

### Domain means

| Domain | Arm | Native | Initial | Final | Native % | Initial % | Final % | Assigned mass % | Available % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| English | plain | 3.774136 | 3.194178 | 3.167922 | 36.4014 | 44.3359 | 44.4824 | 35.2571 | 66.5283 |
| English | confidence | 3.775837 | 3.177101 | 3.155822 | 36.2061 | 44.4336 | 44.6533 | 38.5015 | 66.1621 |
| English | follow | 3.770651 | 3.172296 | 3.148506 | 36.4502 | 44.5068 | 44.6777 | 38.6987 | 66.3330 |
| English | credit | 3.775229 | 3.174907 | 3.149631 | 36.3037 | 44.6289 | 44.7998 | 38.0005 | 66.2598 |
| Chinese | plain | 4.438051 | 3.287307 | 3.259847 | 30.6152 | 47.9492 | 48.0713 | 46.7399 | 68.2129 |
| Chinese | confidence | 4.439613 | 3.269270 | 3.246622 | 30.5176 | 48.4375 | 48.8037 | 49.4244 | 68.0908 |
| Chinese | follow | 4.438048 | 3.267217 | 3.238529 | 30.5908 | 48.0713 | 48.5840 | 49.9739 | 68.2373 |
| Chinese | credit | 4.439905 | 3.269192 | 3.235082 | 30.5176 | 48.2422 | 49.0967 | 49.8739 | 68.1885 |
| math | plain | 2.972806 | 2.360986 | 2.341550 | 44.4092 | 54.5898 | 54.8828 | 45.6941 | 76.8311 |
| math | confidence | 2.975681 | 2.338860 | 2.320825 | 44.3359 | 54.9072 | 55.0049 | 50.8173 | 76.7090 |
| math | follow | 2.974645 | 2.334716 | 2.314474 | 44.4824 | 54.8096 | 55.0049 | 51.2819 | 76.7334 |
| math | credit | 2.975722 | 2.340736 | 2.319896 | 44.3604 | 54.6631 | 55.2246 | 50.5815 | 76.6846 |
| QA | plain | 2.736494 | 1.973575 | 1.950733 | 43.7988 | 56.7871 | 57.1777 | 55.8943 | 83.2520 |
| QA | confidence | 2.735087 | 1.948292 | 1.928888 | 43.7744 | 56.8848 | 57.5195 | 60.6582 | 83.3740 |
| QA | follow | 2.735191 | 1.952664 | 1.928358 | 43.7988 | 57.1045 | 57.8369 | 60.8427 | 83.3496 |
| QA | credit | 2.735469 | 1.949873 | 1.928126 | 43.8965 | 57.1289 | 57.9102 | 60.3033 | 83.3008 |

## Within-arm changes

Read effects use earlier minus final loss and final minus earlier accuracy in percentage points. Positive values favor the final read. Native drift uses current minus step zero for both metrics. A positive drift in loss means native prediction worsened.

| Arm | Effect | Measure | Mean | Pointwise 95% | Joint 95% | Zero (point / joint) |
| --- | --- | --- | --- | --- | --- | --- |
| plain | Initial to final | NLL | 0.023998 | [0.019105, 0.029102] | [0.017469, 0.030528] | no / no |
| plain | Initial to final | Top one (pp) | 0.238037 | [0.006104, 0.463867] | [-0.078670, 0.554744] | no / yes |
| plain | Native to final | NLL | 0.800359 | [0.648169, 0.960775] | [0.597833, 1.002884] | no / no |
| plain | Native to final | Top one (pp) | 12.347412 | [10.021973, 14.825439] | [9.057389, 15.637435] | no / no |
| plain | Native drift | NLL | 0.000355 | [-0.012030, 0.012898] | [-0.015790, 0.016500] | yes / yes |
| plain | Native drift | Top one (pp) | -0.067139 | [-0.415192, 0.274658] | [-0.542492, 0.408214] | yes / yes |
| confidence | Initial to final | NLL | 0.020342 | [0.015707, 0.025130] | [0.014195, 0.026488] | no / no |
| confidence | Initial to final | Top one (pp) | 0.329590 | [0.128174, 0.549316] | [0.040799, 0.618381] | no / no |
| confidence | Native to final | NLL | 0.818515 | [0.667462, 0.978586] | [0.616854, 1.020176] | no / no |
| confidence | Native to final | Top one (pp) | 12.786865 | [10.430908, 15.277252] | [9.440632, 16.133098] | no / no |
| confidence | Native drift | NLL | 0.001537 | [-0.010711, 0.014036] | [-0.014484, 0.017558] | yes / yes |
| confidence | Native drift | Top one (pp) | -0.164795 | [-0.524902, 0.177002] | [-0.644188, 0.314598] | yes / yes |
| follow | Initial to final | NLL | 0.024257 | [0.018452, 0.030211] | [0.016626, 0.031887] | no / no |
| follow | Initial to final | Top one (pp) | 0.402832 | [0.134277, 0.683594] | [0.023841, 0.781823] | no / no |
| follow | Native to final | NLL | 0.822167 | [0.669675, 0.983293] | [0.619447, 1.024887] | no / no |
| follow | Native to final | Top one (pp) | 12.695312 | [10.302734, 15.246582] | [9.291485, 16.099140] | no / no |
| follow | Native drift | NLL | -0.000383 | [-0.013135, 0.012563] | [-0.017057, 0.016290] | yes / yes |
| follow | Native drift | Top one (pp) | -0.042725 | [-0.421143, 0.329590] | [-0.555839, 0.470390] | yes / yes |
| credit | Initial to final | NLL | 0.025493 | [0.019884, 0.031510] | [0.017934, 0.033052] | no / no |
| credit | Initial to final | Top one (pp) | 0.592041 | [0.311279, 0.897217] | [0.190126, 0.993956] | no / no |
| credit | Native to final | NLL | 0.823398 | [0.669704, 0.986799] | [0.618608, 1.028187] | no / no |
| credit | Native to final | Top one (pp) | 12.988281 | [10.577393, 15.551758] | [9.556523, 16.420039] | no / no |
| credit | Native drift | NLL | 0.001564 | [-0.010391, 0.013699] | [-0.014076, 0.017205] | yes / yes |
| credit | Native drift | Top one (pp) | -0.103760 | [-0.457764, 0.231934] | [-0.578473, 0.370953] | yes / yes |

## All final-reader pairs

Loss uses left minus right. Accuracy uses right minus left in percentage points. Positive values favor the right arm.

| Left | Right | Measure | Mean | Pointwise 95% | Joint 95% | Zero (point / joint) |
| --- | --- | --- | --- | --- | --- | --- |
| plain | confidence | NLL | 0.016974 | [0.012926, 0.021137] | [0.011687, 0.022261] | no / no |
| plain | confidence | Top one (pp) | 0.341797 | [0.109863, 0.592041] | [0.024414, 0.659180] | no / no |
| plain | follow | NLL | 0.022546 | [0.018041, 0.027161] | [0.016633, 0.028459] | no / no |
| plain | follow | Top one (pp) | 0.372314 | [0.122070, 0.628662] | [0.037922, 0.706707] | no / no |
| plain | credit | NLL | 0.021829 | [0.016344, 0.027740] | [0.014459, 0.029200] | no / no |
| plain | credit | Top one (pp) | 0.604248 | [0.299072, 0.927734] | [0.191314, 1.017182] | no / no |
| confidence | follow | NLL | 0.005572 | [0.002360, 0.008758] | [0.001442, 0.009703] | no / no |
| confidence | follow | Top one (pp) | 0.030518 | [-0.158691, 0.219727] | [-0.214799, 0.275834] | yes / yes |
| confidence | credit | NLL | 0.004855 | [0.000910, 0.009114] | [-0.000430, 0.010141] | no / yes |
| confidence | credit | Top one (pp) | 0.262451 | [0.036621, 0.494537] | [-0.040641, 0.565544] | no / yes |
| follow | credit | NLL | -0.000717 | [-0.003837, 0.002566] | [-0.004824, 0.003390] | yes / yes |
| follow | credit | Top one (pp) | 0.231934 | [0.006104, 0.457764] | [-0.066451, 0.530318] | no / yes |

## Uncertainty

20,000 paired resamples use NumPy PCG64 seed 177313. Each draw samples 16 documents with replacement within each domain and reuses their indices throughout. Pointwise limits use linear percentiles. Joint limits use the 95th percentile of the maximum absolute centered effect divided by its bootstrap sample standard deviation within each family. Zero inclusion uses unrounded bounds. Fixed contrasts have no estimated resampling variation and remain descriptive. The aggregate summary also includes domain-specific pointwise intervals for every paired effect.

| Family | Contrasts | Critical value |
| --- | --- | --- |
| corrections loss | 12 | 2.534133 |
| corrections accuracy pp | 12 | 2.689020 |
| pairs loss | 6 | 2.532048 |
| pairs accuracy pp | 6 | 2.561411 |

## Positions and device samples

Each arm saw 9,965,666,304 added positions through this cut. The stream repeats training packets. The count includes all presentations. Rates cover the last 128 updates per arm, from the first update start through the last update end. The update column divides positions by summed update times. The elapsed column includes gaps inside the window. Neither includes the development check immediately after the cut.

| Arm | Positions/s, updates | Positions/s, elapsed | GPU busy | Lowest GPU | Occupied GiB | Occupied % | Lowest % | Samples | Largest gap (s) | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| plain | 306,819 | 302,371 | 99.38% | 96.58% | 72.93 | 91.56% | 91.56% | 264 | 5.54 | Complete |
| confidence | 307,092 | 306,772 | 99.47% | 97.64% | 72.99 | 91.64% | 91.64% | 264 | 5.04 | Complete |
| follow | 307,363 | 307,282 | 99.77% | 99.61% | 72.93 | 91.56% | 91.56% | 264 | 5.15 | Complete |
| credit | 306,994 | 306,910 | 99.81% | 99.64% | 72.93 | 91.56% | 91.56% | 264 | 5.43 | Complete |

Device means weight the eight H100s equally. Lowest gives the smallest per-device mean. The memory figures include allocator reservations. GPU busy time reflects active kernels, which can also include communication. Coverage requires each GPU and no interval above ten seconds, including at the endpoints.
