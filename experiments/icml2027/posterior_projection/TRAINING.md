# Projecting sparse weights at F2 step 11,394

The [registered comparison](DESIGN.md) uses a 65K neural input on 131K training histories. This rehearsal is descriptive. The shortened index is identical to the near index.

Positive values favor the projection over the comparison in nats per target. Each pair contains two recipients. The last column removes up to three largest positive pair effects. The uncapped posterior is a descriptive reference outside the simultaneous family.

| Comparison | Mean | 95% interval | Simultaneous 95% band | Positive / negative / ties | After removal |
|---|---:|---:|---:|---:|---:|
| Near | +0.0055134 | +0.0015837 to +0.0105013 | +0.0011197 to +0.0099071 | 11 / 24 / 1 | +0.0018835 |
| Cap alone | -0.0001416 | -0.0003167 to -0.0000115 | -0.0045353 to +0.0042521 | 12 / 23 / 1 | -0.0001639 |
| Component floor | -0.0002770 | -0.0005419 to -0.0000402 | -0.0046707 to +0.0041167 | 19 / 16 / 1 | -0.0003609 |
| Matched line | -0.0001636 | -0.0003515 to -0.0000057 | -0.0045573 to +0.0042301 | 7 / 26 / 3 | -0.0002063 |
| Shortened index | +0.0055134 | +0.0015837 to +0.0105013 | +0.0011197 to +0.0099071 | 11 / 24 / 1 | +0.0018835 |
| Exchanged prefix | +0.0056301 | +0.0016965 to +0.0105917 | +0.0012364 to +0.0100238 | 17 / 19 / 0 | +0.0019929 |
| Uncapped posterior | -0.0022377 | -0.0049083 to -0.0003251 | — | 17 / 18 / 1 | -0.0025129 |

Worst span is the maximum cumulative excess over the near predictor. The allowance is a quarter bit, about 0.173287 nats. Counts refer to recipients over the limit or to target positions where the constraint or numerical stop applied. Active constraints count components for the projection and line clips for the scalar control.

| Policy | View | NLL | Worst span | Over limit | Clipped positions | Active constraints | Stops |
|---|---|---:|---:|---:|---:|---:|---:|
| Projection | intact | 3.1351328 | 0.1732405 | 0 | 706 | 958 | 0 |
| Projection | truncated | 3.1406462 | 0.0000000 | 0 | 0 | 0 | 0 |
| Projection | exchanged | 3.1407629 | 0.1732868 | 0 | 171 | 258 | 0 |
| Matched line | intact | 3.1349692 | 0.1731403 | 0 | 691 | 691 | 0 |
| Matched line | truncated | 3.1406462 | 0.0000000 | 0 | 0 | 0 | 0 |
| Matched line | exchanged | 3.1407693 | 0.1732868 | 0 | 164 | 164 | 0 |
| Component floor | intact | 3.1348558 | 0.1732264 | 0 | — | — | — |
| Component floor | truncated | 3.1406462 | 0.0000000 | 0 | — | — | — |
| Component floor | exchanged | 3.1407872 | 0.1732868 | 0 | — | — | — |
| Cap alone | intact | 3.1349912 | 0.1731830 | 0 | — | — | — |
| Cap alone | truncated | 3.1406462 | 0.0000000 | 0 | — | — | — |
| Cap alone | exchanged | 3.1407653 | 0.1725446 | 0 | — | — | — |
| Near | intact | 3.1406462 | 0.0000000 | 0 | — | — | — |
| Near | truncated | 3.1406462 | 0.0000000 | 0 | — | — | — |
| Near | exchanged | 3.1406462 | 0.0000000 | 0 | — | — | — |
| Uncapped posterior | intact | 3.1328952 | 3.7406655 | 16 | — | — | — |
| Uncapped posterior | truncated | 3.1406462 | 0.0000000 | 0 | — | — | — |
| Uncapped posterior | exchanged | 3.1407961 | 0.9615751 | 1 | — | — | — |

[Aggregate report by domain and view](training.json)
