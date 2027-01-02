# Region trust on ordinary histories

The 240 histories form 120 reciprocal pairs, 30 per domain. Each contrast averages the two directions of a pair. Positive differences in nats per target favor the reader on the right. Only the last row compares two readers that both received exchanged openings.

## Development decisions

Both decisions use unrounded means and simultaneous lower limits. A dagger marks a zero-scale contrast, which cannot support either decision.

| Criterion | Requirements | Result |
| --- | ---: | ---: |
| Location | Positive lower limits against pooled and stripe, mean gain over pooled ≥ 0.002 | Did not pass |
| Distance | Positive lower limits and positive trimmed gains against recent and exchange_region | Passed |

## Paired loss differences

All ten contrasts share 10,000 draws of pairs within each domain (PCG64 seed 42). The simultaneous bands use the 97.5th percentile of the maximum absolute standardized deviation, 2.9817038. The two panels are assessed separately. Pointwise limits use the 2.5th and 97.5th percentiles.

Wins and losses refer to the right reader. Absolute gains at most 10⁻¹² count as ties. The sensitivity calculation drops the three largest positive pair gains or all positive pairs if fewer than three.

| Left − right | Gain | Joint 97.5% | Pointwise 95% | Wins / losses / ties | Removed | Trimmed gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pooled − region | +0.0017586 | [+0.0005852, +0.0029321] | [+0.0010280, +0.0025648] | 72 / 48 / 0 | 3 | +0.0013749 |
| stripe − region | +0.0015750 | [+0.0003944, +0.0027556] | [+0.0008125, +0.0023685] | 76 / 44 / 0 | 3 | +0.0011848 |
| safe − region | -0.0015188 | [-0.0026537, -0.0003839] | [-0.0022607, -0.0007703] | 39 / 81 / 0 | 3 | -0.0018331 |
| half − region | +0.0055248 | [-0.0006253, +0.0116749] | [+0.0019192, +0.0099272] | 62 / 58 / 0 | 3 | +0.0025619 |
| return − region | +0.0835182 | [+0.0358665, +0.1311699] | [+0.0561273, +0.1180967] | 104 / 16 / 0 | 3 | +0.0625527 |
| keep − region | +0.0043140 | [+0.0022190, +0.0064091] | [+0.0029529, +0.0057167] | 76 / 44 / 0 | 3 | +0.0036835 |
| recent − region | +0.0621571 | [+0.0198570, +0.1044572] | [+0.0384442, +0.0932434] | 103 / 17 / 0 | 3 | +0.0421540 |
| exchange_region − region | +0.0620329 | [+0.0197717, +0.1042942] | [+0.0383122, +0.0929867] | 100 / 20 / 0 | 3 | +0.0420578 |
| native − region | +0.4198362 | [+0.3063426, +0.5333298] | [+0.3492999, +0.4969502] | 120 / 0 / 0 | 3 | +0.3815312 |
| exchange_pooled − exchange_region | -0.0007157 | [-0.0009624, -0.0004691] | [-0.0008815, -0.0005599] | 8 / 107 / 5 | 3 | -0.0007627 |

## Paired gains by domain

| Left − right | English | Chinese | Math | QA |
| --- | ---: | ---: | ---: | ---: |
| pooled − region | +0.0010539 | +0.0014598 | +0.0021886 | +0.0023322 |
| stripe − region | +0.0016007 | +0.0011754 | +0.0013265 | +0.0021974 |
| safe − region | +0.0007351 | -0.0020697 | -0.0018224 | -0.0029183 |
| half − region | +0.0107507 | +0.0060047 | +0.0037015 | +0.0016424 |
| return − region | +0.1058834 | +0.0874001 | +0.0564996 | +0.0842896 |
| keep − region | +0.0046863 | +0.0019871 | +0.0073562 | +0.0032265 |
| recent − region | +0.0870955 | +0.0568227 | +0.0450249 | +0.0596853 |
| exchange_region − region | +0.0877847 | +0.0581019 | +0.0448028 | +0.0574424 |
| native − region | +0.3815821 | +0.4769977 | +0.3915169 | +0.4292480 |
| exchange_pooled − exchange_region | -0.0006830 | -0.0005986 | -0.0010237 | -0.0005577 |

## Negative log likelihood in nats per target

| Reader | Overall | English | Chinese | Math | QA |
| --- | ---: | ---: | ---: | ---: | ---: |
| region | 3.2620356 | 3.5400619 | 4.4546001 | 2.7021886 | 2.3512919 |
| stripe | 3.2636106 | 3.5416626 | 4.4557755 | 2.7035151 | 2.3534893 |
| pooled | 3.2637942 | 3.5411158 | 4.4560599 | 2.7043772 | 2.3536241 |
| keep | 3.2663496 | 3.5447482 | 4.4565872 | 2.7095447 | 2.3545183 |
| return | 3.3455538 | 3.6459453 | 4.5420002 | 2.7586881 | 2.4355815 |
| half | 3.2675604 | 3.5508126 | 4.4606048 | 2.7058900 | 2.3529343 |
| safe | 3.2605168 | 3.5407970 | 4.4525304 | 2.7003662 | 2.3483736 |
| recent | 3.3241927 | 3.6271573 | 4.5114228 | 2.7472135 | 2.4109771 |
| native | 3.6818718 | 3.9216440 | 4.9315978 | 3.0937054 | 2.7805399 |
| exchange_region | 3.3240685 | 3.6278466 | 4.5127020 | 2.7469913 | 2.4087342 |
| exchange_pooled | 3.3233528 | 3.6271635 | 4.5121034 | 2.7459676 | 2.4081765 |

These comparisons reuse development histories. They cannot establish an independent gain or show which earlier words a reader relied on.

## Reading and update counts

Multiple counts positions with two or more active groups. Revisit counts positions
with at least one previously active group. Mean trust averages over group updates.
All measurements include the same 256 predictions per recipient.

| View | Rule | Positions | Multiple | Revisit | Votes | Updates | Mean trust |
|---|---|---:|---:|---:|---:|---:|---:|
| intact | pool | 25,018 | 0 | 24,780 | 56,521 | 25,018 | 0.650384 |
| intact | region | 25,018 | 7,297 | 24,612 | 56,521 | 33,221 | 0.589563 |
| intact | stripe | 25,018 | 10,916 | 24,616 | 56,521 | 38,275 | 0.592552 |
| exchange | pool | 8,443 | 0 | 8,211 | 18,651 | 8,443 | 0.308933 |
| exchange | region | 8,443 | 2,357 | 8,002 | 18,651 | 11,108 | 0.407769 |
| exchange | stripe | 8,443 | 3,804 | 8,078 | 18,651 | 13,136 | 0.410691 |

These counts describe selected evidence. They do not measure elapsed time.
