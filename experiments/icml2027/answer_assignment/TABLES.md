# Assigning four known leading digits to four edited prompts

The scorer knows the four correct digits and that each occurs exactly once. Credit splits ties. The loss is nats per four-way assignment among 24 permutations. The other losses are nats per prompt in two-choice comparisons. An uninformative assignment receives 4.17% credit and loss 3.1781. The [unassisted generations](../sums_262/TABLES.md) answer a different question.

| Reader | Intervention | Joint credit | Joint loss | X pair | Y pair | X binary | X centered | X gap | Y binary | Y centered | Y gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F1 | Intact | 100.00% | 0.08137 | 100.00% | 100.00% | 0.15941 | 0.08063 | 0.07878 | 0.08284 | 0.04625 | 0.03659 |
| F1 | No pointer | 100.00% | 0.08137 | 100.00% | 100.00% | 0.15941 | 0.08063 | 0.07878 | 0.08284 | 0.04625 | 0.03659 |
| F1 | No feedback | 100.00% | 0.08137 | 100.00% | 100.00% | 0.15941 | 0.08063 | 0.07878 | 0.08284 | 0.04625 | 0.03659 |
| F1 | No linear | 97.50% | 0.29710 | 98.75% | 100.00% | 0.22341 | 0.16053 | 0.06288 | 0.14853 | 0.10928 | 0.03925 |
| F1 | No sparse or pointer | 0.00% | 3.17836 | 56.88% | 46.25% | 0.82534 | 0.69243 | 0.13291 | 0.81418 | 0.69304 | 0.12114 |
| F1 | No memory | 4.17% | 3.17805 | 50.00% | 50.00% | 0.85548 | 0.69315 | 0.16234 | 0.88091 | 0.69315 | 0.18777 |
| F2 | Intact | 97.50% | 0.23324 | 98.75% | 100.00% | 0.26461 | 0.13780 | 0.12681 | 0.15559 | 0.08729 | 0.06830 |
| F2 | No pointer | 97.50% | 0.23324 | 98.75% | 100.00% | 0.26461 | 0.13780 | 0.12681 | 0.15559 | 0.08729 | 0.06830 |
| F2 | No feedback | 97.50% | 0.23232 | 98.75% | 100.00% | 0.26466 | 0.13766 | 0.12700 | 0.15627 | 0.08742 | 0.06885 |
| F2 | No linear | 92.50% | 0.43297 | 98.75% | 97.50% | 0.32980 | 0.15932 | 0.17048 | 0.25829 | 0.12272 | 0.13556 |
| F2 | No sparse or pointer | 4.03% | 3.17994 | 50.62% | 49.38% | 0.79859 | 0.69364 | 0.10495 | 0.79019 | 0.69336 | 0.09683 |
| F2 | No memory | 4.17% | 3.17805 | 50.00% | 50.00% | 0.88003 | 0.69315 | 0.18688 | 0.88808 | 0.69315 | 0.19493 |

## Paired changes

Positive values indicate more credit in percentage points or lower loss in nats in the first condition. Brackets show pointwise 95% intervals from 10,000 paired draws of whole families, stratified by language. The [aggregate](results.json) also gives gap changes as first minus second. A gap measures asymmetry of the two margins. Its reduction alone cannot indicate better predictions.

| Comparison | Joint credit (pp) | Joint loss | X centered loss | Y centered loss |
|---|---:|---:|---:|---:|
| F2 vs F1 | -2.5000 [-7.5000, +0.0000] | -0.1519 [-0.2188, -0.0915] | -0.0572 [-0.0806, -0.0348] | -0.0410 [-0.0654, -0.0203] |
| F1 vs no pointer | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| F1 vs no feedback | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| F1 vs no linear | +2.5000 [+0.0000, +7.5000] | +0.2157 [+0.1528, +0.2923] | +0.0799 [+0.0579, +0.1037] | +0.0630 [+0.0415, +0.0866] |
| F1 vs no sparse or pointer | +100.0000 [+100.0000, +100.0000] | +3.0970 [+3.0650, +3.1256] | +0.6118 [+0.5852, +0.6363] | +0.6468 [+0.6257, +0.6653] |
| F1 vs no memory | +95.8333 [+95.8333, +95.8333] | +3.0967 [+3.0657, +3.1245] | +0.6125 [+0.5861, +0.6370] | +0.6469 [+0.6258, +0.6653] |
| F2 vs no pointer | +0.0000 [+0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |
| F2 vs no feedback | +0.0000 [+0.0000, +0.0000] | -0.0009 [-0.0042, +0.0020] | -0.0001 [-0.0011, +0.0008] | +0.0001 [-0.0009, +0.0011] |
| F2 vs no linear | +5.0000 [-5.0000, +15.0000] | +0.1997 [+0.0846, +0.3829] | +0.0215 [+0.0010, +0.0446] | +0.0354 [+0.0152, +0.0607] |
| F2 vs no sparse or pointer | +93.4673 [+85.8929, +99.0625] | +2.9467 [+2.8703, +3.0148] | +0.5558 [+0.5158, +0.5949] | +0.6061 [+0.5697, +0.6398] |
| F2 vs no memory | +93.3333 [+88.3333, +95.8333] | +2.9448 [+2.8728, +3.0094] | +0.5553 [+0.5154, +0.5940] | +0.6059 [+0.5694, +0.6398] |

[Design](DESIGN.md) · Seed 42. Exploratory regrade on 40 reused families. Uniform credit is a reference for random assignment. There is no significance test against that reference. The intervals exclude variation between training seeds. No multiple-comparison adjustment.
