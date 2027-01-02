# The second F2 query at fixed weights

[Study design](DESIGN.md) · [Replay](README.md) · [Aggregate](result.json)

One F2 at step 11,778, 64 reused development documents and 16,384 accepted targets per view. Both the stored history and the final suffix use the selected query count. The external reader stays fixed. Accuracy is greedy top one under the true prefix, and loss is in nats per target.

| Neural width | Queries | Prediction | NLL | Top one | English | Chinese | Math | QA |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 4K | 1 | native | 3.4810023 | 38.806% | 3.791158 | 4.429888 | 2.966003 | 2.736960 |
| 4K | 1 | calibrated | 3.1210960 | 44.635% | 3.465895 | 3.886395 | 2.687662 | 2.444433 |
| 4K | 1 | contextual | 2.7934740 | 48.621% | 3.215987 | 3.511564 | 2.389823 | 2.056523 |
| 4K | 1 | context_alternative | 2.7928876 | 48.138% | 3.215954 | 3.506188 | 2.392346 | 2.057063 |
| 4K | 2 | native | 3.4807584 | 38.843% | 3.791122 | 4.429157 | 2.966202 | 2.736553 |
| 4K | 2 | calibrated | 3.1208260 | 44.635% | 3.465702 | 3.885758 | 2.687699 | 2.444145 |
| 4K | 2 | contextual | 2.7931356 | 48.596% | 3.216190 | 3.510413 | 2.389597 | 2.056343 |
| 4K | 2 | context_alternative | 2.7928529 | 48.157% | 3.216647 | 3.505702 | 2.392051 | 2.057011 |
| 16K | 1 | native | 3.4798720 | 38.831% | 3.788640 | 4.428483 | 2.974450 | 2.727915 |
| 16K | 1 | calibrated | 3.0409551 | 46.021% | 3.445458 | 3.655369 | 2.672974 | 2.390020 |
| 16K | 1 | contextual | 2.6402099 | 50.403% | 3.122808 | 3.208714 | 2.323320 | 1.905998 |
| 16K | 1 | context_alternative | 2.6427553 | 50.287% | 3.121091 | 3.216825 | 2.324144 | 1.908961 |
| 16K | 1 | lookup4 | 3.1204605 | 44.781% | 3.470401 | 3.880898 | 2.694566 | 2.435977 |
| 16K | 2 | native | 3.4798435 | 38.824% | 3.788378 | 4.429172 | 2.974024 | 2.727801 |
| 16K | 2 | calibrated | 3.0409598 | 46.014% | 3.445122 | 3.656069 | 2.672658 | 2.389990 |
| 16K | 2 | contextual | 2.6402395 | 50.366% | 3.122638 | 3.209916 | 2.322338 | 1.906066 |
| 16K | 2 | context_alternative | 2.6428200 | 50.317% | 3.120712 | 3.218168 | 2.323350 | 1.909049 |
| 16K | 2 | lookup4 | 3.1204774 | 44.794% | 3.470119 | 3.881649 | 2.694196 | 2.435945 |

The 4K lookup on 16K neural inputs changes only the copy index. The separately fitted contextual alternative uses different address features and capacity.

## Paired loss differences

Positive main effects favor the second F2 query. Positive interactions mean the external reader improves more over native with two neural queries. A single family covers all twelve contrasts.

| Neural width | Effect | Nats | Simultaneous 95% | Pointwise 95% |
|---:|---|---:|---:|---:|
| 4K | native | +0.0002439 | [-0.0002088, +0.0006966] | [-0.0000755, +0.0005611] |
| 4K | calibrated | +0.0002700 | [-0.0001107, +0.0006508] | [-0.0000003, +0.0005368] |
| 4K | contextual | +0.0003384 | [-0.0003652, +0.0010421] | [-0.0001475, +0.0008399] |
| 4K | context_alternative | +0.0000347 | [-0.0004643, +0.0005337] | [-0.0003277, +0.0003725] |
| 4K | calibrated_interaction | +0.0000261 | [-0.0001940, +0.0002462] | [-0.0001281, +0.0001816] |
| 4K | contextual_interaction | +0.0000945 | [-0.0006045, +0.0007935] | [-0.0003801, +0.0005947] |
| 16K | native | +0.0000286 | [-0.0004328, +0.0004900] | [-0.0002924, +0.0003511] |
| 16K | calibrated | -0.0000047 | [-0.0003872, +0.0003778] | [-0.0002733, +0.0002597] |
| 16K | contextual | -0.0000296 | [-0.0006379, +0.0005787] | [-0.0004682, +0.0003821] |
| 16K | context_alternative | -0.0000646 | [-0.0006779, +0.0005486] | [-0.0005023, +0.0003566] |
| 16K | calibrated_interaction | -0.0000333 | [-0.0002199, +0.0001533] | [-0.0001713, +0.0000909] |
| 16K | contextual_interaction | -0.0000582 | [-0.0006535, +0.0005372] | [-0.0004934, +0.0003472] |

At 16K the contextual path missed the registered threshold for an additional neural query and missed the separate synergy criterion. Both checks are conditional on this seed and sample. The loss and time tradeoff for a newly trained single-query model remains open.
