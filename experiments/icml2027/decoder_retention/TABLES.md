# D2 decoder retention at 4,096 positions per segment

[Assumptions and proposed checks](README.md) · [Earlier graph control](../graph_device/TABLES.md)

## Repeated work at 131K

Repeating all projections accounts for 15.59% of 3.624087 counted PFLOPs per eight-card update. Including attention raises the fraction to 16.19%. Only the replay forward is removed in these scenarios. Derivatives remain.

| Retained BF16 outputs | MiB per cut | GiB per row | GEMMs removed per rank | TFLOPs removed per rank | Share of update | FLOPs per retained byte |
|---|---:|---:|---:|---:|---:|---:|
| Down | 140 | 4.375 | 1,792 | 18.726 | 4.13% | 1993.1 |
| Down + output | 280 | 8.750 | 3,584 | 24.739 | 5.46% | 1316.6 |
| Down + output + QKV | 476 | 14.875 | 5,376 | 33.157 | 7.32% | 1038.0 |
| Down + gate/up | 1012 | 31.625 | 3,584 | 56.178 | 12.40% | 827.2 |
| All four | 1348 | 42.125 | 7,168 | 70.609 | 15.59% | 780.5 |

## Extra copies at 131K

Each serial row reuses the same storage. Read plus write bytes below cover both rows on one rank. One copy either saves or restores. Two copies save and restore. Direct fixed addresses would require no such copies. The times are transfer hurdles at hypothetical effective read-plus-write bandwidths, with no overlap.

| Retained | Direct GiB | One copy GiB | Two copies GiB | Two copies ms at 1 / 2 / 3 TiB/s | Two copies FLOPs per traffic byte |
|---|---:|---:|---:|---:|---:|
| Down | 0 | 17.5 | 35 | 34.18 / 17.09 / 11.39 | 498.3 |
| Down + output | 0 | 35.0 | 70 | 68.36 / 34.18 / 22.79 | 329.1 |
| Down + output + QKV | 0 | 59.5 | 119 | 116.21 / 58.11 / 38.74 | 259.5 |
| Down + gate/up | 0 | 126.5 | 253 | 247.07 / 123.54 / 82.36 | 206.8 |
| All four | 0 | 168.5 | 337 | 329.10 / 164.55 / 109.70 | 195.1 |

## Space available under explicit assumptions

Earlier graph-only reports imply 79.181 GiB per card. Peak reserved was 19.990 GiB and estimated peak board use was 21.546 GiB. The tighter of the two caps leaves 54.994 GiB before growth and reserves. These are the earlier generated 131K reports. The following rows are scenarios.

| Positions | Added weights GiB | Width growth GiB | Room GiB with 0 / 8 / 16 / 24 GiB reserve | Full-tape slots at 16 GiB reserve, at most | Full-tape fraction of decoder replays removed |
|---:|---:|---:|---:|---:|---:|
| 131,072 | 0.434 | 0.000 | 54.56 / 46.56 / 38.56 / 30.56 | 8/32 | 25.00% |
| 262,144 | 0.434 | 1.345 | 53.21 / 45.21 / 37.21 / 29.21 | 8/64 | 12.50% |
| 524,288 | 0.434 | 4.099 | 50.46 / 42.46 / 34.46 / 26.46 | 7/128 | 5.47% |

Named activations alone cost 4.4375 GiB per full unfused tape. The slot counts omit scratch, graph pools, gradients and any duplication. Actual capacity at longer lengths remains unknown.

## Full row plus one staging slot

Each cell shows required GiB, followed by the maximum slots inside the scenario with 16 GiB held for unpriced costs. A partial row would require an uncached fallback.

| Retained | 131,072 | 262,144 | 524,288 |
|---|---:|---:|---:|
| Down | 4.512 (32/32) | 8.887 (64/64) | 17.637 (128/128) |
| Down + output | 9.023 (32/32) | 17.773 (64/64) | 35.273 (125/128) |
| Down + output + QKV | 15.340 (32/32) | 30.215 (64/64) | 59.965 (73/128) |
| Down + gate/up | 32.613 (32/32) | 64.238 (36/64) | 127.488 (33/128) |
| All four | 43.441 (28/32) | 85.566 (27/64) | 169.816 (25/128) |

No rate, allocator or numerical measurement of activation retention is included.

Graph arithmetic SHA-256 `c56ca750775ef5ae5c8126a42e1da1ab3687c8fb242978efd131ef74edc32e7b`

Graph timing SHA-256 `559de73465ecfb3fdd054fa63b9e326336a169eeb79c82fea4323c4a5449ebe1`
