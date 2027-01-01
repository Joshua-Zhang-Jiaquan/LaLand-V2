# Can distant sparse matches improve an unchanged F2 prediction?

[Protocol](DESIGN.md) · [Reproduction](README.md) · [Original neural comparison](../remote_endpoint/TABLES.md)

The 262K base **did not pass** the distant-history test. It **did not pass** the additional adaptation test.

The first five rows of each panel give reference NLL minus the dynamic predictor’s NLL. The last two compare the full index against other histories without length adaptation. Positive differences favor the subtracted predictor. Units are nats per target.

The buffer retains the final 266,240 positions. The full index can also match the first 258,048 positions. An exchange replaces only those earliest positions. First and later refer to slots within each 32-token block.

## 262K neural base

| Reference or contrast | Mean [95% interval] | English | Chinese | First | Later |
|---|---:|---:|---:|---:|---:|
| Neural base | +0.247919 [+0.082542, +0.486679] | +0.356672 | +0.139167 | +0.155839 | +0.250890 |
| Buffer only | +0.095332 [+0.000029, +0.283853] | +0.188893 | +0.001771 | +0.124413 | +0.094394 |
| Exchanged dynamic | +0.082219 [-0.026659, +0.280808] | +0.184891 | -0.020453 | +0.100098 | +0.081643 |
| Full index | +0.001403 [+0.000335, +0.002545] | +0.001887 | +0.000919 | -0.003349 | +0.001556 |
| Equal blend | +0.011475 [-0.001969, +0.036835] | +0.022991 | -0.000040 | +0.011419 | +0.011477 |
| Buffer minus full index | +0.093929 [-0.001869, +0.282766] | +0.187007 | +0.000852 | +0.127762 | +0.092838 |
| Exchanged full minus full index | +0.082374 [-0.027687, +0.280961] | +0.185700 | -0.020952 | +0.096790 | +0.081909 |

### Increased mean loss relative to the buffer on the full 256-token suffix

| Index | Histories worse / 40 | Mean positive increase over 40 | Maximum increase |
|---|---:|---:|---:|
| Full | 20 | 0.0026130 | 0.0182436 |
| Dynamic | 20 | 0.0007102 | 0.0026712 |

## 524K neural base

| Reference or contrast | Mean [95% interval] | English | Chinese | First | Later |
|---|---:|---:|---:|---:|---:|
| Neural base | +0.234877 [+0.083463, +0.445927] | +0.329133 | +0.140620 | +0.043165 | +0.241061 |
| Buffer only | +0.081394 [+0.000053, +0.241924] | +0.160955 | +0.001833 | +0.011918 | +0.083635 |
| Exchanged dynamic | +0.068197 [-0.026775, +0.238848] | +0.156898 | -0.020504 | -0.014842 | +0.070876 |
| Full index | +0.001401 [+0.000333, +0.002547] | +0.001892 | +0.000911 | -0.001213 | +0.001486 |
| Equal blend | +0.009784 [-0.001988, +0.031800] | +0.019622 | -0.000054 | +0.001520 | +0.010051 |
| Buffer minus full index | +0.079992 [-0.001832, +0.240858] | +0.159063 | +0.000922 | +0.013131 | +0.082149 |
| Exchanged full minus full index | +0.068361 [-0.027816, +0.238992] | +0.157708 | -0.020987 | -0.020439 | +0.071225 |

### Increased mean loss relative to the buffer on the full 256-token suffix

| Index | Histories worse / 40 | Mean positive increase over 40 | Maximum increase |
|---|---:|---:|---:|
| Full | 20 | 0.0026210 | 0.0181936 |
| Dynamic | 20 | 0.0007138 | 0.0026707 |

## Match counts

| Slots | Targets | Active | Remote | Remote correct | Exchanged remote | Exchanged remote correct | Changed from buffer | Changed on exchange |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 10,240 | 1,850 | 531 | 321 | 280 | 108 | 497 | 650 |
| First | 320 | 48 | 18 | 12 | 11 | 5 | 16 | 23 |
| Later | 9,920 | 1,802 | 513 | 309 | 269 | 103 | 481 | 627 |

A remote posting has a successor in the opening. Different match lengths can produce the same distribution. These are nested counts on the same suffixes.

The dynamic prior starts balanced at the beginning of each scored suffix. Its excess loss over either child on the complete suffix is bounded by log(2)/256, or 0.0027077 nats rounded upward. That guarantee does not extend to a subset of slots or to the neural base.

Intervals use 10,000 paired resamples at seed 42 with ten reciprocal pairs per language. Only the 262K base over all slots decides the two criteria. Development backgrounds are packed. The index is external to the neural model. This cannot establish generalization to natural long documents, speed or a benefit of an extra neural update.
