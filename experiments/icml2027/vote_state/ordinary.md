# Online trust on ordinary histories

The adaptive trust criterion **passed**. The additional-history criterion **passed**.

F2 step 11,778, 4K neural window, 16,384 positions per sequence. All 61,440 development predictions contribute. Distant occurrences precede the first scored word by at least 3,841 positions.

## Paired loss differences

Positive means less loss for the right-hand policy. Each panel uses the maximum standardized error across ten effects at the 97.5th percentile to allow for two panels. Pointwise intervals and the mean after removing up to three positive pairs are descriptive.

Left minus right | Nats | Joint band | Pairs + / − / tie | Trimmed | Pointwise 95%
---|---:|---:|---:|---:|---:
| keep − safe | +0.0058328 | [+0.0036972, +0.0079685] | 90 / 30 / 0 | +0.0052596 | [+0.0044207, +0.0072567] |
| return − safe | +0.0850370 | [+0.0381557, +0.1319183] | 104 / 16 / 0 | +0.0643062 | [+0.0578739, +0.1193451] |
| half − safe | +0.0070436 | [+0.0013655, +0.0127217] | 80 / 40 / 0 | +0.0042271 | [+0.0037028, +0.0111782] |
| pooled − safe | +0.0032774 | [+0.0018352, +0.0047197] | 82 / 38 / 0 | +0.0028587 | [+0.0023468, +0.0042520] |
| split − safe | +0.0031020 | [+0.0017910, +0.0044129] | 81 / 39 / 0 | +0.0026886 | [+0.0022462, +0.0039769] |
| switch − safe | +0.0006033 | [-0.0000812, +0.0012877] | 65 / 55 / 0 | +0.0002938 | [+0.0001823, +0.0010754] |
| recent − safe | +0.0636759 | [+0.0221236, +0.1052282] | 102 / 18 / 0 | +0.0439076 | [+0.0402901, +0.0943256] |
| exchange_safe − safe | +0.0633652 | [+0.0218555, +0.1048748] | 100 / 20 / 0 | +0.0436186 | [+0.0399456, +0.0939488] |
| native − safe | +0.4213550 | [+0.3088075, +0.5339024] | 120 / 0 / 0 | +0.3830041 | [+0.3508279, +0.4985888] |
| exchange_keep − exchange_safe | +0.0059191 | [+0.0042315, +0.0076067] | 119 / 1 / 0 | +0.0052830 | [+0.0048492, +0.0070740] |

PCG64 seed 42, 10,000 paired draws within domain, 120 reciprocal pairs. Common critical value 2.957196. Zero-scale effects remain unresolved.

## Negative log likelihood

Policy | Overall | English | Chinese | Math | Qa
---|---:|---:|---:|---:|---:
| keep | 3.2663496 | 3.5447482 | 4.4565872 | 2.7095447 | 2.3545183 |
| return | 3.3455538 | 3.6459453 | 4.5420002 | 2.7586881 | 2.4355815 |
| half | 3.2675604 | 3.5508126 | 4.4606048 | 2.7058900 | 2.3529343 |
| pooled | 3.2637942 | 3.5411158 | 4.4560599 | 2.7043772 | 2.3536241 |
| split | 3.2636187 | 3.5417446 | 4.4555771 | 2.7033063 | 2.3538470 |
| switch | 3.2611201 | 3.5411528 | 4.4536003 | 2.7004885 | 2.3492385 |
| safe | 3.2605168 | 3.5407970 | 4.4525304 | 2.7003662 | 2.3483736 |
| recent | 3.3241927 | 3.6271573 | 4.5114228 | 2.7472135 | 2.4109771 |
| native | 3.6818718 | 3.9216440 | 4.9315978 | 3.0937054 | 2.7805399 |
| exchange_keep | 3.3298011 | 3.6332834 | 4.5170581 | 2.7539526 | 2.4149102 |
| exchange_return | 3.3218529 | 3.6257799 | 4.5106752 | 2.7442961 | 2.4066605 |
| exchange_half | 3.3251118 | 3.6287341 | 4.5134214 | 2.7484392 | 2.4098526 |
| exchange_pooled | 3.3233528 | 3.6271635 | 4.5121034 | 2.7459676 | 2.4081765 |
| exchange_split | 3.3234396 | 3.6271455 | 4.5121250 | 2.7461619 | 2.4083260 |
| exchange_switch | 3.3238357 | 3.6275806 | 4.5124540 | 2.7467163 | 2.4085920 |
| exchange_safe | 3.3238820 | 3.6276080 | 4.5125062 | 2.7467597 | 2.4086538 |

## Largest cost of using safe

These values use the mean loss per document across 256 predictions. The average positive excess assigns zero when safe is better.

Reference | Worse documents | Worst excess | Mean positive excess
---|---:|---:|---:
| exchange_keep | 5 | 0.0011500 | 0.0000087 |
| exchange_return | 222 | 0.0071229 | 0.0021105 |
| keep | 88 | 0.0095675 | 0.0015910 |
| return | 55 | 0.0080450 | 0.0008053 |

## Average share of distant probability retained on eligible steps

View | Gate | Active | Eligible | Distant votes | Pooled | Split | Switch | Safe
---|---|---:|---:|---:|---:|---:|---:|---:
| intact | exact | 17955 | 5933 | 9136 | 0.77746 | 0.73506 | 0.63877 | 0.65421 |
| intact | short | 38418 | 19085 | 47385 | 0.61088 | 0.60949 | 0.52883 | 0.52986 |
| exchange | exact | 14731 | 213 | 343 | 0.27852 | 0.44728 | 0.45685 | 0.46568 |
| exchange | short | 39665 | 8230 | 18308 | 0.30972 | 0.32612 | 0.41379 | 0.40058 |

## Maximum errors and cumulative prefix excesses in nats

Audit | Intact | Exchange
---|---:|---:
| loss_error | 4.4046862e-15 | 2.65905e-15 |
| mass_error | 2.220446e-16 | 2.220446e-16 |
| meta_excess | 1.0980022 | 0.84264496 |
| pair_excess | 2.4521201 | 1.9052956 |
| pooled_excess | 0.69314718 | 0.69314712 |
| rate_error | 2.0708792e-15 | 1.6737884e-15 |
| split_excess | 1.3862944 | 1.2978291 |

The probability and rate errors are absolute differences. Prefix excesses start at reset. The study reuses one seed and familiar development sources. A positive score cannot establish a gain on independent text, native long-range attention or deployment speed.

[Protocol and prefix guarantees](DESIGN.md) · [Implementation](README.md)

Aggregate SHA-256 `7a206aaa626f2cdd9c4cb1029419e19ef1efb86a788faf7c7c6a508223c29633`
