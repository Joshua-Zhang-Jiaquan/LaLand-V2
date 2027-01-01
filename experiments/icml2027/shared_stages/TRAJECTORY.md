# F2 and Qwen3.5-4B on the same text

Every model uses a 3,840-token prefix and 256 target tokens per document. Lower bits per UTF-8 target byte is better. The 16 shared texts contain 15,312 target bytes. Four texts per domain contribute equal total weight per domain. The training width changes while the scoring window stays at 4K.

## Native predictions

| Step | F2 | F2 pointer off | Qwen | F2 minus Qwen [95%] | Gap reduction since 9,728 [95%] | Improved / worse / tied texts |
|---:|---:|---:|---:|---|---|---|
| [9,728](../shared_overlay/paired-9728.json) | 1.35583 | 1.46462 | 0.56448 | +0.79135 [+0.67485, +0.95970] | Reference | — |
| [10,882](evidence/f2-10882.json) | 1.34122 | 1.44942 | 0.56448 | +0.77674 [+0.65842, +0.94866] | +0.01461 [-0.00002, +0.02866] | 11 / 5 / 0 |
| [11,394](evidence/f2-11394.json) | 1.30816 | 1.41378 | 0.56448 | +0.74368 [+0.63020, +0.90524] | +0.04767 [+0.03044, +0.08072] | 14 / 2 / 0 |
| [11,650](evidence/f2-11650.json) | 1.30189 | 1.40623 | 0.56448 | +0.73741 [+0.62670, +0.89680] | +0.05394 [+0.03572, +0.08316] | 16 / 0 / 0 |
| [11,778](evidence/f2-11778.json) | 1.29786 | 1.40347 | 0.56448 | +0.73338 [+0.62283, +0.88956] | +0.05797 [+0.04378, +0.08566] | 16 / 0 / 0 |

## Online cache on both models

| Step | F2 | F2 pointer off | Qwen | F2 minus Qwen [95%] | Gap reduction since 9,728 [95%] | Improved / worse / tied texts |
|---:|---:|---:|---:|---|---|---|
| [9,728](../shared_overlay/paired-9728.json) | 1.20760 | 1.24661 | 0.56319 | +0.64441 [+0.54075, +0.77542] | Reference | — |
| [10,882](evidence/f2-10882.json) | 1.19877 | 1.23825 | 0.56319 | +0.63558 [+0.52924, +0.77315] | +0.00883 [-0.00349, +0.01932] | 11 / 5 / 0 |
| [11,394](evidence/f2-11394.json) | 1.17416 | 1.21202 | 0.56319 | +0.61097 [+0.50877, +0.73995] | +0.03344 [+0.02172, +0.04841] | 14 / 2 / 0 |
| [11,650](evidence/f2-11650.json) | 1.16632 | 1.20244 | 0.56319 | +0.60312 [+0.50388, +0.72846] | +0.04129 [+0.02650, +0.05780] | 15 / 1 / 0 |
| [11,778](evidence/f2-11778.json) | 1.16315 | 1.20016 | 0.56319 | +0.59995 [+0.50114, +0.72369] | +0.04446 [+0.03421, +0.05790] | 16 / 0 / 0 |

## Fixed blend on both models

| Step | F2 | F2 pointer off | Qwen | F2 minus Qwen [95%] | Gap reduction since 9,728 [95%] | Improved / worse / tied texts |
|---:|---:|---:|---:|---|---|---|
| [9,728](../shared_overlay/paired-9728.json) | 1.20661 | 1.24562 | 0.57450 | +0.63211 [+0.53056, +0.75811] | Reference | — |
| [10,882](evidence/f2-10882.json) | 1.19784 | 1.23728 | 0.57450 | +0.62334 [+0.51904, +0.75570] | +0.00877 [-0.00353, +0.01924] | 11 / 5 / 0 |
| [11,394](evidence/f2-11394.json) | 1.17327 | 1.21109 | 0.57450 | +0.59877 [+0.49875, +0.72318] | +0.03335 [+0.02165, +0.04828] | 14 / 2 / 0 |
| [11,650](evidence/f2-11650.json) | 1.16564 | 1.20169 | 0.57450 | +0.59114 [+0.49396, +0.71218] | +0.04097 [+0.02635, +0.05739] | 15 / 1 / 0 |
| [11,778](evidence/f2-11778.json) | 1.16250 | 1.19939 | 0.57450 | +0.58800 [+0.49048, +0.70668] | +0.04411 [+0.03414, +0.05737] | 16 / 0 / 0 |

## Static control on both models

| Step | F2 | F2 pointer off | Qwen | F2 minus Qwen [95%] | Gap reduction since 9,728 [95%] | Improved / worse / tied texts |
|---:|---:|---:|---:|---|---|---|
| [9,728](../shared_overlay/paired-9728.json) | 1.22490 | 1.27695 | 0.56430 | +0.66060 [+0.56164, +0.78981] | Reference | — |
| [10,882](evidence/f2-10882.json) | 1.21555 | 1.26911 | 0.56430 | +0.65125 [+0.54954, +0.78714] | +0.00935 [-0.00313, +0.01998] | 11 / 5 / 0 |
| [11,394](evidence/f2-11394.json) | 1.18970 | 1.24113 | 0.56430 | +0.62539 [+0.52764, +0.75304] | +0.03520 [+0.02280, +0.05202] | 14 / 2 / 0 |
| [11,650](evidence/f2-11650.json) | 1.18257 | 1.23168 | 0.56430 | +0.61827 [+0.52306, +0.74258] | +0.04232 [+0.02733, +0.05964] | 15 / 1 / 0 |
| [11,778](evidence/f2-11778.json) | 1.17932 | 1.23055 | 0.56430 | +0.61502 [+0.52017, +0.73736] | +0.04558 [+0.03536, +0.06012] | 16 / 0 / 0 |

The paired 95% intervals use 10,000 resamples within domains. Signs count individual texts. The comparison reuses development data at seed 42. It cannot isolate training width from additional training or establish a long-context advantage. See the [protocol](DESIGN.md) and [replay](README.md).
