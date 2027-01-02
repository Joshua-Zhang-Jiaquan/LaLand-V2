# Region trust on packed histories

The 40 histories form 20 reciprocal pairs, 10 per domain. Each contrast averages the two directions of a pair. Positive differences in nats per target favor the reader on the right. Only the last row compares two readers that both received exchanged openings.

## Development decisions

Both decisions use unrounded means and simultaneous lower limits. A dagger marks a zero-scale contrast, which cannot support either decision.

| Criterion | Requirements | Result |
| --- | ---: | ---: |
| Location | Positive lower limits against pooled and stripe, mean gain over pooled ≥ 0.002 | Did not pass |
| Distance | Positive lower limits and positive trimmed gains against recent and exchange_region | Did not pass |

## Paired loss differences

All ten contrasts share 10,000 draws of pairs within each domain (PCG64 seed 42). The simultaneous bands use the 97.5th percentile of the maximum absolute standardized deviation, 2.8807120. The two panels are assessed separately. Pointwise limits use the 2.5th and 97.5th percentiles.

Wins and losses refer to the right reader. Absolute gains at most 10⁻¹² count as ties. The sensitivity calculation drops the three largest positive pair gains or all positive pairs if fewer than three.

| Left − right | Gain | Joint 97.5% | Pointwise 95% | Wins / losses / ties | Removed | Trimmed gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pooled − region | +0.0001047 | [-0.0013510, +0.0015604] | [-0.0009058, +0.0010958] | 10 / 10 / 0 | 3 | -0.0005497 |
| stripe − region | +0.0045784 | [-0.0079256, +0.0170825] | [-0.0002133, +0.0138046] | 6 / 14 / 0 | 3 | -0.0001726 |
| safe − region | +0.0002500 | [-0.0012689, +0.0017689] | [-0.0006568, +0.0013711] | 9 / 11 / 0 | 3 | -0.0005088 |
| half − region | +0.0129254 | [-0.0226831, +0.0485339] | [-0.0003091, +0.0390228] | 7 / 13 / 0 | 3 | -0.0002298 |
| return − region | +0.1094705 | [-0.1789932, +0.3979342] | [+0.0005922, +0.3216969] | 12 / 8 / 0 | 3 | +0.0006434 |
| keep − region | +0.0028680 | [+0.0008793, +0.0048567] | [+0.0015819, +0.0042572] | 18 / 2 / 0 | 3 | +0.0018817 |
| recent − region | +0.1051370 | [-0.1776702, +0.3879443] | [-0.0017194, +0.3132853] | 13 / 7 / 0 | 3 | -0.0008337 |
| exchange_region − region | +0.0909276 | [-0.1951153, +0.3769705] | [-0.0295643, +0.3094128] | 10 / 10 / 0 | 3 | -0.0162471 |
| native − region | +0.3844841 | [+0.0026919, +0.7662763] | [+0.1775545, +0.6788485] | 20 / 0 / 0 | 3 | +0.1843543 |
| exchange_pooled − exchange_region | -0.0003606 | [-0.0019546, +0.0012335] | [-0.0015359, +0.0006261] | 6 / 14 / 0 | 3 | -0.0009738 |

## Paired gains by domain

| Left − right | English | Chinese |
| --- | ---: | ---: |
| pooled − region | +0.0011453 | -0.0009359 |
| stripe − region | +0.0093479 | -0.0001910 |
| safe − region | +0.0011285 | -0.0006284 |
| half − region | +0.0260155 | -0.0001647 |
| return − region | +0.2165912 | +0.0023499 |
| keep − region | +0.0033686 | +0.0023674 |
| recent − region | +0.2069466 | +0.0033274 |
| exchange_region − region | +0.2024142 | -0.0205591 |
| native − region | +0.4760804 | +0.2928878 |
| exchange_pooled − exchange_region | +0.0002262 | -0.0009473 |

## Negative log likelihood in nats per target

| Reader | Overall | English | Chinese |
| --- | ---: | ---: | ---: |
| region | 4.0643921 | 3.5025539 | 4.6262302 |
| stripe | 4.0689705 | 3.5119018 | 4.6260393 |
| pooled | 4.0644968 | 3.5036992 | 4.6252943 |
| keep | 4.0672601 | 3.5059226 | 4.6285976 |
| return | 4.1738626 | 3.7191451 | 4.6285801 |
| half | 4.0773174 | 3.5285694 | 4.6260655 |
| safe | 4.0646421 | 3.5036824 | 4.6256018 |
| recent | 4.1695291 | 3.7095005 | 4.6295576 |
| native | 4.4488762 | 3.9786344 | 4.9191180 |
| exchange_region | 4.1553196 | 3.7049681 | 4.6056711 |
| exchange_pooled | 4.1549590 | 3.7051943 | 4.6047238 |

These comparisons reuse development histories. They cannot establish an independent gain or show which earlier words a reader relied on.

## Reading and update counts

Multiple counts positions with two or more active groups. Revisit counts positions
with at least one previously active group. Mean trust averages over group updates.
All measurements include the same 256 predictions per recipient.

| View | Rule | Positions | Multiple | Revisit | Votes | Updates | Mean trust |
|---|---|---:|---:|---:|---:|---:|---:|
| intact | pool | 2,686 | 0 | 2,646 | 4,579 | 2,686 | 0.542898 |
| intact | region | 2,686 | 841 | 1,861 | 4,579 | 3,786 | 0.538615 |
| intact | stripe | 2,686 | 1,037 | 1,731 | 4,579 | 4,236 | 0.521056 |
| exchange | pool | 2,311 | 0 | 2,271 | 4,023 | 2,311 | 0.453488 |
| exchange | region | 2,311 | 747 | 1,465 | 4,023 | 3,293 | 0.507067 |
| exchange | stripe | 2,311 | 936 | 1,360 | 4,023 | 3,733 | 0.505793 |

These counts describe selected evidence. They do not measure elapsed time.
