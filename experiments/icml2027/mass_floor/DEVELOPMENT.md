# Does a 4K neural reader benefit from the 262K continuation history?

The joint criterion **failed**. Evidence from beyond 131,072 positions is **unresolved** under the two distance tests. The five registered contrasts use a common simultaneous radius of 0.0154440 nats per target.

All contrasts subtract the proposed prediction loss from the named alternative. Positive values favor the proposal. Signs count entire pairs. A span is a contiguous part of one recipient’s 256 targets. Worst span is cumulative excess over the near posterior, in nats. The final column counts recipients whose maximum span exceeded a quarter bit.

## 4K neural input

The sparse coefficient deficit exceeded the reporting tolerance on 956 of 10,240 intact targets. On 226 of those targets the reader could use the full posterior directly.

| Alternative | Difference [95% CI] | Simultaneous 95% | English | Chinese | + / − / tied |
|---|---:|---:|---:|---:|---:|
| Near posterior | +0.0130745 [-0.0003960, +0.0306827] | [-0.0023696, +0.0285185] | +0.0222213 | +0.0039276 | 4 / 16 / 0 |
| Half allowance | +0.0020741 [-0.0002119, +0.0059636] | [-0.0133699, +0.0175182] | +0.0041599 | -0.0000117 | 6 / 14 / 0 |
| Cap alone | +0.0000483 [-0.0002239, +0.0004083] | [-0.0153958, +0.0154923] | -0.0000334 | +0.0001300 | 7 / 13 / 0 |
| Remove distant history | +0.0082186 [-0.0001006, +0.0242011] | [-0.0072254, +0.0236626] | +0.0164800 | -0.0000428 | 4 / 11 / 5 |
| Exchange distant history | +0.0078163 [-0.0000269, +0.0232233] | [-0.0076277, +0.0232603] | +0.0155910 | +0.0000416 | 9 / 9 / 2 |
| Uncapped | -0.0084375 [-0.0193830, -0.0000841] | — | -0.0143136 | -0.0025614 | 7 / 13 / 0 |
| Full posterior | -0.0008872 [-0.0150984, +0.0103879] | — | -0.0035443 | +0.0017700 | 15 / 5 / 0 |

| Policy | Intact NLL | Truncated NLL | Exchanged NLL | Mean worst span | Largest span | Over limit |
|---|---:|---:|---:|---:|---:|---:|
| Component floor | 4.3236272 | 4.3318458 | 4.3314435 | 0.1407728 | 0.1732858 | 0 |
| Cap alone | 4.3236755 | 4.3318219 | 4.3313768 | 0.1143880 | 0.1732854 | 0 |
| Half allowance | 4.3257013 | 4.3321100 | 4.3316583 | 0.0845996 | 0.1709364 | 0 |
| Uncapped | 4.3151897 | 4.3288666 | 4.3282048 | 0.6147757 | 8.3290070 | 11 |
| Full posterior | 4.3227400 | 4.3336631 | 4.3351629 | 3.1896384 | 11.7875462 | 35 |
| Near posterior | 4.3367016 | 4.3367016 | 4.3367016 | 0.0000000 | 0.0000000 | 0 |

## 262K neural input

The sparse coefficient deficit exceeded the reporting tolerance on 948 of 10,240 intact targets. On 231 of those targets the reader could use the full posterior directly.

| Alternative | Difference [95% CI] | Simultaneous 95% | English | Chinese | + / − / tied |
|---|---:|---:|---:|---:|---:|
| Near posterior | +0.0140884 [-0.0003945, +0.0340630] | [-0.0031704, +0.0313473] | +0.0241882 | +0.0039887 | 4 / 16 / 0 |
| Half allowance | +0.0021558 [-0.0002067, +0.0062656] | [-0.0151030, +0.0194147] | +0.0043305 | -0.0000188 | 6 / 14 / 0 |
| Cap alone | -0.0000025 [-0.0002596, +0.0003130] | [-0.0172614, +0.0172563] | -0.0000687 | +0.0000636 | 7 / 13 / 0 |
| Remove distant history | +0.0092366 [-0.0000977, +0.0271497] | [-0.0080223, +0.0264954] | +0.0185160 | -0.0000428 | 4 / 11 / 5 |
| Exchange distant history | +0.0087440 [-0.0000234, +0.0259995] | [-0.0085149, +0.0260028] | +0.0174542 | +0.0000337 | 9 / 9 / 2 |
| Uncapped | -0.0085359 [-0.0196532, -0.0000753] | — | -0.0143847 | -0.0026870 | 7 / 13 / 0 |
| Full posterior | -0.0009819 [-0.0154724, +0.0104118] | — | -0.0034596 | +0.0014958 | 15 / 5 / 0 |

| Policy | Intact NLL | Truncated NLL | Exchanged NLL | Mean worst span | Largest span | Over limit |
|---|---:|---:|---:|---:|---:|---:|
| Component floor | 4.3431424 | 4.3523790 | 4.3518863 | 0.1406286 | 0.1732857 | 0 |
| Cap alone | 4.3431399 | 4.3523115 | 4.3517796 | 0.1142918 | 0.1732854 | 0 |
| Half allowance | 4.3452982 | 4.3525331 | 4.3519732 | 0.0845919 | 0.1709691 | 0 |
| Uncapped | 4.3346065 | 4.3494965 | 4.3487311 | 0.6153808 | 8.3177662 | 11 |
| Full posterior | 4.3421605 | 4.3545339 | 4.3559656 | 3.1846916 | 11.7882164 | 35 |
| Near posterior | 4.3572308 | 4.3572308 | 4.3572308 | 0.0000000 | 0.0000000 | 0 |

The development panel includes 10 English and 10 Chinese reciprocal pairs with packed backgrounds. All estimates condition on training seed 42 and use 10,000 paired draws within domain. The interval limit protects against cumulative increases relative to B, the near posterior, within a single continuous history. It does not guarantee lower mean NLL or correct generation.

Aggregate SHA-256 [`b86c55aed2877fd1bccff3653a3f726b62f621d3c8503ade544fe5b08a5fca2b`](development.json).
