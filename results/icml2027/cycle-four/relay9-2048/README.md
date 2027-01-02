# Does the lead persist at step 2,048?

[Step 1,024](../relay9-1024/README.md) · [Paired results](TABLES.md) · [Aggregate](summary.json) · [All 11 checkpoints](trajectory.csv) · [Replay](../../../../experiments/icml2027/screen_ingest/README.md)

**Credit still has the lowest loss, with a clear improvement over Plain and a smaller improvement over Follow at this checkpoint.** Against Confidence the interval still includes zero. The single checkpoint comparison uses all 64 familiar development documents. Each model has processed 805,306,368 new positions in repeated ordinary training packets.

| Trained reader | Final NLL | Top one | Loss above Credit | Simultaneous 95% |
|---|---:|---:|---:|---:|
| Plain | 2.705447 | 50.708% | 0.017293 | [0.009900, 0.024686] |
| Confidence | 2.692722 | 50.873% | 0.004569 | [−0.000610, 0.009747] |
| Follow | 2.692240 | 50.970% | 0.004087 | [0.000314, 0.007860] |
| Credit | 2.688154 | 51.044% | Reference | |

![Paired gain over native and over the first correction](trajectory.svg)

## What changed since 1,024

Credit improved from 2.700578 to 2.688154 nats. The second external read helped by 0.025106 [0.018037, 0.032174] nats and 0.409 [0.047, 0.771] percentage points at step 2,048. The underlying native loss remains 0.012167 nats above the starting point, but the simultaneous interval now spans zero [−0.004640, 0.028975].

The six pairwise loss comparisons share one family of intervals. Within-model comparisons and accuracy use their own families as specified in [the analysis](../../../../experiments/icml2027/matched_screen/README.md). The intervals exclude variation across seeds and do not adjust for repeated looks or the use of these texts to set the learning rate.

These results support keeping both Credit and Confidence in the comparison. The offline contextual reader previously reported 2.64024 nats and 50.37% accuracy. A lower training-screen loss than Plain alone cannot establish an improvement over that quality reference. In particular, next-token accuracy and log loss can favor different readers.

The final 128-update intervals had complete coverage on all four jobs. Elapsed rates were 306,442 to 307,012 positions/s per job. The minimum individual device means across those windows were 98.06% busy time and 91.56% occupied memory. The task, sampling, budget and training conditions are given in [the earlier record](../relay9-1024/README.md#what-trained).

## Checksums

Two independent reductions gave identical bytes for the first three files. The SVG is regenerated from the aggregate CSV.

| File | SHA-256 |
|---|---|
| TABLES.md | `f4972598c47dfc133adac84a5d1f55f94ce8b952735f16cb7478073f712d21f2` |
| summary.json | `b734d1e35dd1bd9549e994d565fa8dddbf9ef52ab0c9c30c54693839ebc47e3c` |
| trajectory.csv | `e910c419c128cc363b1561ce2b15256dd55f2ad914c47a3819f73ae2a954c05f` |
| trajectory.svg | `3ca1fba4bb8be2a836c3321e28bb3ce2a6a9ad3bbe33a4764b78af14d6a8b8cf` |
