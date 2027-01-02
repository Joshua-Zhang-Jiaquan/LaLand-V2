# Online trust on packed histories

The adaptive trust criterion **did not pass**. The additional-history criterion **did not pass**.

F2 step 11,778, 4K neural window, 524,288 positions per sequence. All 10,240 development predictions contribute. Distant occurrences precede the first scored word by at least 265,985 positions.

## Paired loss differences

Positive means less loss for the right-hand policy. Each panel uses the maximum standardized error across ten effects at the 97.5th percentile to allow for two panels. Pointwise intervals and the mean after removing up to three positive pairs are descriptive.

Left minus right | Nats | Joint band | Pairs + / − / tie | Trimmed | Pointwise 95%
---|---:|---:|---:|---:|---:
| keep − safe | +0.0026180 | [+0.0003308, +0.0049051] | 16 / 4 / 0 | +0.0016158 | [+0.0011378, +0.0041431] |
| return − safe | +0.1092205 | [-0.1899954, +0.4084364] | 12 / 8 / 0 | +0.0010943 | [+0.0010190, +0.3205164] |
| half − safe | +0.0126753 | [-0.0231106, +0.0484613] | 12 / 8 / 0 | -0.0000885 | [-0.0001531, +0.0378901] |
| pooled − safe | -0.0001453 | [-0.0010837, +0.0007931] | 8 / 12 / 0 | -0.0005482 | [-0.0007626, +0.0004815] |
| split − safe | +0.0000525 | [-0.0005888, +0.0006938] | 10 / 10 / 0 | -0.0001998 | [-0.0003856, +0.0004544] |
| switch − safe | +0.0005597 | [-0.0010802, +0.0021996] | 9 / 11 / 0 | -0.0000836 | [-0.0000978, +0.0017410] |
| recent − safe | +0.1048870 | [-0.1884388, +0.3982127] | 13 / 7 / 0 | -0.0003828 | [-0.0013818, +0.3119903] |
| exchange_safe − safe | +0.0902243 | [-0.2064394, +0.3868879] | 10 / 10 / 0 | -0.0164915 | [-0.0297538, +0.3076904] |
| native − safe | +0.3842341 | [-0.0126259, +0.7810941] | 20 / 0 / 0 | +0.1842300 | [+0.1775273, +0.6773189] |
| exchange_keep − exchange_safe | +0.0034931 | [+0.0001490, +0.0068371] | 17 / 3 / 0 | +0.0018566 | [+0.0017341, +0.0059640] |

PCG64 seed 42, 10,000 paired draws within domain, 20 reciprocal pairs. Common critical value 3.001342. Zero-scale effects remain unresolved.

## Negative log likelihood

Policy | Overall | English | Chinese
---|---:|---:|---:
| keep | 4.0672601 | 3.5059226 | 4.6285976 |
| return | 4.1738626 | 3.7191451 | 4.6285801 |
| half | 4.0773174 | 3.5285694 | 4.6260655 |
| pooled | 4.0644968 | 3.5036992 | 4.6252943 |
| split | 4.0646946 | 3.5037798 | 4.6256093 |
| switch | 4.0652018 | 3.5048724 | 4.6255312 |
| safe | 4.0646421 | 3.5036824 | 4.6256018 |
| recent | 4.1695291 | 3.7095005 | 4.6295576 |
| native | 4.4488762 | 3.9786344 | 4.9191180 |
| exchange_keep | 4.1583594 | 3.7077925 | 4.6089263 |
| exchange_return | 4.1709890 | 3.7107550 | 4.6312229 |
| exchange_half | 4.1568152 | 3.7047096 | 4.6089208 |
| exchange_pooled | 4.1549590 | 3.7051943 | 4.6047238 |
| exchange_split | 4.1551448 | 3.7054152 | 4.6048744 |
| exchange_switch | 4.1548260 | 3.7051193 | 4.6045326 |
| exchange_safe | 4.1548664 | 3.7049702 | 4.6047625 |

## Largest cost of using safe

These values use the mean loss per document across 256 predictions. The average positive excess assigns zero when safe is better.

Reference | Worse documents | Worst excess | Mean positive excess
---|---:|---:|---:
| exchange_keep | 7 | 0.0033351 | 0.0002973 |
| exchange_return | 28 | 0.0056419 | 0.0014856 |
| keep | 12 | 0.0068755 | 0.0008746 |
| return | 23 | 0.0052608 | 0.0012895 |

## Average share of distant probability retained on eligible steps

View | Gate | Active | Eligible | Distant votes | Pooled | Split | Switch | Safe
---|---|---:|---:|---:|---:|---:|---:|---:
| intact | exact | 1850 | 531 | 658 | 0.76786 | 0.70866 | 0.69442 | 0.70962 |
| intact | short | 8208 | 2155 | 3921 | 0.48747 | 0.52820 | 0.50789 | 0.51077 |
| exchange | exact | 1631 | 280 | 378 | 0.52647 | 0.50035 | 0.51664 | 0.52098 |
| exchange | short | 8420 | 2031 | 3645 | 0.44343 | 0.49834 | 0.49411 | 0.49297 |

## Maximum errors and cumulative prefix excesses in nats

Audit | Intact | Exchange
---|---:|---:
| loss_error | 2.161162e-15 | 3.0051378e-15 |
| mass_error | 2.220446e-16 | 2.220446e-16 |
| meta_excess | 1.098057 | 1.0783021 |
| pair_excess | 1.8206582 | 2.179964 |
| pooled_excess | 0.69314718 | 0.69314718 |
| rate_error | 2.2915384e-15 | 1.9638297e-15 |
| split_excess | 1.3837602 | 1.386278 |

The probability and rate errors are absolute differences. Prefix excesses start at reset. The study reuses one seed and familiar development sources. A positive score cannot establish a gain on independent text, native long-range attention or deployment speed.

[Protocol and prefix guarantees](DESIGN.md) · [Implementation](README.md)

Aggregate SHA-256 `3c6b1b9d030cc0e1c3e0161619d75f12c7a41a9cdad5934b0a3189fbcbea4e60`
