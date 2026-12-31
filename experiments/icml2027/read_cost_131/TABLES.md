# Neural context, number of queries and cost at a fixed 131K index

The language results use 72 scheduled training histories in 36 reciprocal pairs. The cost comparison uses synthetic input on one CPU thread at the later checkpoint. All four paths share a continuation index over the same visible IDs.

| Path | Neural length | Queries | NLL at 10,882 | NLL at 11,394 | CPU prefill (s) | CPU through 64 predictions (s) |
|---|---:|---:|---:|---:|---:|---:|
| A | 65,536 | 1 | 3.169909 | 3.136235 | 2.325 | 20.107 |
| B | 65,536 | 2 | 3.169792 | 3.136144 | 2.283 | 19.753 |
| C | 131,072 | 1 | 3.174133 | 3.140101 | 4.543 | 21.026 |
| D | 131,072 | 2 | 3.174273 | 3.140048 | 4.588 | 21.411 |

## Changes in nats per target

Negative differences mean the new path scored better. Each cell gives the mean and pointwise 95% interval. The final column subtracts the earlier paired effect from the later paired effect on the same documents. The timing comparison is separate.

| Path change | Step 10,882 | Step 11,394 | Later minus earlier |
|---|---:|---:|---:|
| D → A · Shorten and use one query | -0.004364 [-0.007918, -0.001282] | -0.003813 [-0.007729, -0.000417] | +0.000551 [-0.000618, +0.001707] |
| C → A · Shorten at one query | -0.004224 [-0.007780, -0.001103] | -0.003866 [-0.007825, -0.000443] | +0.000358 [-0.000813, +0.001543] |
| D → B · Shorten at two queries | -0.004481 [-0.008054, -0.001396] | -0.003904 [-0.007803, -0.000530] | +0.000577 [-0.000544, +0.001703] |
| B → A · Drop query two at 65K | +0.000117 [-0.000106, +0.000348] | +0.000092 [-0.000198, +0.000373] | -0.000025 [-0.000405, +0.000357] |
| D → C · Drop query two at 131K | -0.000140 [-0.000365, +0.000074] | +0.000054 [-0.000219, +0.000340] | +0.000193 [-0.000160, +0.000565] |
| Query by length interaction | +0.000257 [-0.000057, +0.000584] | +0.000038 [-0.000437, +0.000506] | -0.000219 [-0.000830, +0.000387] |

## What did the distant part of the index add?

Positive differences favor the intact full index with the neural inputs held fixed. Both intervals must be above zero on A for a positive far-history result. The nominal width includes 256 targets. The buffered comparison retains 65,792 positions. The exchange replaces 65,280 older positions.

| Step | Path | Buffered minus full | Exchanged minus intact |
|---:|---|---:|---:|
| 10,882 | A | +0.004977 [-0.002072, +0.013646] | +0.006924 [-0.000210, +0.015667] |
| 10,882 | B | +0.004982 [-0.002080, +0.013674] | +0.006929 [-0.000220, +0.015683] |
| 10,882 | C | +0.004644 [-0.002131, +0.013020] | +0.006598 [-0.000301, +0.014927] |
| 10,882 | D | +0.004642 [-0.002138, +0.013033] | +0.006598 [-0.000307, +0.014933] |
| 11,394 | A | +0.004516 [-0.002242, +0.012729] | +0.006466 [-0.000418, +0.014841] |
| 11,394 | B | +0.004503 [-0.002249, +0.012710] | +0.006452 [-0.000424, +0.014823] |
| 11,394 | C | +0.004191 [-0.002312, +0.012153] | +0.006145 [-0.000516, +0.014187] |
| 11,394 | D | +0.004181 [-0.002316, +0.012143] | +0.006142 [-0.000521, +0.014172] |

[Design](DESIGN.md) · [Paired scores](evidence/step-11394.json) · [CPU timings](../read_time_131/TABLES.md)
