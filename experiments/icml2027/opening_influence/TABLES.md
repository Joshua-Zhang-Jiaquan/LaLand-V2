# How sensitive are the 524K effects to single pairs?

Post hoc analysis of the [final F2 development comparison](../remote_endpoint/TABLES.md) at 10 billion training positions, seed 42. [Method and checks](README.md)

**8 of 20 pairs** favored the intact full view over both the 262K crop and the exchanged full view with the pointer active. Both directions and all 256 targets per direction contribute to each pair. In **1 of 20** single-pair deletions both native means became negative together.

| Contrast | Mean | Original 95% interval | Positive / 20 | Ties | Median | Range after one deletion |
|---|---:|---:|---:|---:|---:|---:|
| 262K minus intact 524K | +0.012647 | [-0.005322, +0.045233] | 10 | 0 | -0.000282 | [-0.003087, +0.014730] |
| Exchanged minus intact 524K | +0.014262 | [-0.004618, +0.047477] | 10 | 0 | +0.000223 | [-0.001614, +0.016405] |
| Exchange minus length | +0.001615 | — | 12 | 0 | +0.000711 | [+0.000570, +0.002291] |
| 262K minus intact, pointer off | -0.000082 | [-0.001858, +0.001828] | 10 | 0 | -0.000016 | [-0.000589, +0.000377] |
| Exchanged minus intact, pointer off | +0.000342 | [-0.002637, +0.002875] | 12 | 0 | +0.001267 | [-0.000105, +0.001468] |
| Extra length gain from query two | +0.000005 | [-0.000560, +0.000590] | 11 | 0 | +0.000089 | [-0.000144, +0.000121] |
| Extra exchange contrast from query two | +0.000611 | [+0.000150, +0.001059] | 16 | 0 | +0.000387 | [+0.000497, +0.000762] |
| Difference due to enabling linear paths | -0.000656 | [-0.003078, +0.000916] | 11 | 0 | +0.000353 | [-0.000872, +0.000425] |

Units are nats per target. Signs use unrounded pair averages. Each deletion removes one reciprocal pair, keeping equal English and Chinese weight. A range spanning both signs means that dropping one pair can reverse the mean. The original pointwise intervals resample whole pairs within language. Deletion ranges describe sensitivity only.

Exchange minus length compares the exchanged full view with the crop. The original study reported no interval for that difference. Query effects measure how adding the second read changes each contrast at fixed weights. The linear comparison fixes ordered addresses and disables direct copying.

The original native and controlled linear criteria remain unmet. These 40 packed development histories cannot establish long-document comprehension or generalization.
