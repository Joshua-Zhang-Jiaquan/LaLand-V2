# Credit gets more top choices right while the offline reader wins on loss

[All comparisons](TABLES.md) · [Aggregate](summary.json) · [Design](../DESIGN.md) · [Trained screen](../../../../results/icml2027/cycle-four/relay9-2048/README.md)

At step 2,048 Credit got 8,363 next tokens right. The frozen contextual reader got 8,252 right. Across the same 16,384 predictions, Credit scored **111 more hits** and incurred **0.047914 nats more loss per prediction**. A predictor can place more words first while assigning less probability to some of the observed words. The two metrics capture different aspects of prediction.

| Credit versus frozen contextual | Difference favoring Credit | Simultaneous 95% | Documents better / tied / worse |
|---|---:|---:|---:|
| NLL reduction, nats | −0.047914 | [−0.067275, −0.028554] | 15 / 0 / 49 |
| Top-one increase, percentage points | +0.677490 | [+0.177302, +1.177678] | 38 / 2 / 24 |

All four domain means have the same tradeoff. Credit improves over calibrated copy by 0.352806 [0.295163, 0.410449] nats. Neither comparison isolates the value of a specific address update. The frozen system uses earlier weights and fitted external heads. Credit additionally trains F2 and its pointer. The 64 documents influence learning-rate choices and model selection.

## Alignment

We verified the original F2 weight identity, ordered full inputs, 256-token suffixes, every document score file, prior 25-method aggregate, development labels and release manifest. The GPU worker splits the ordered rows into consecutive sets of eight per rank. It evaluates adjacent pairs, gathers in rank order and reports 64 document means over the last 256 tokens. It reconstructs a normalized vocabulary probability independently of the compositional loss. Through this step the largest recorded discrepancy was below 0.000002 nats. The maximum normalization gap was below 0.000004.

The initial GPU native output differed from CPU F2 by +0.000174 nats on average. Across 64 documents the mean absolute difference was 0.001435 and the maximum 0.004365. The mean top-one shift was +0.04883 percentage points and the largest absolute document change 1.171875 points. Precision, tie rules and implementations differ. We retained each path as executed and applied no numerical correction.

Only the frozen reader has archived per-token outcomes for this analysis. The trained reader retained document averages, so the net hit change cannot be decomposed into corrections and regressions. The [history split](../../history_strata/README.md) uses full document averages for Credit. Neither score demonstrates generation quality or precise distant retrieval.

## Reproduction

The [ingest module](../ingest.py) verifies the published 2,048-step screen and the frozen score signatures. Its evidence uses a different capture and reduction from the training side's comparison. Both analyses agree on the raw loss and accuracy means, document signs and parent discrepancy for Credit against the contextual reader. This analysis uses simultaneous intervals within twelve paired contrasts for each metric.

With authorized copies of the training and evaluation directories, use a new output directory from the experiments folder.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m relay_pair.ingest "$SCREEN" "$FROZEN" 2048 "$OUT"
cmp "$OUT/summary.json" relay_pair/step-2048/summary.json
cmp "$OUT/TABLES.md" relay_pair/step-2048/TABLES.md
```

Two reductions yielded the same bytes. SHA-256 of the aggregate is `eb26b570e71f3429e277a178d07c898118f1733fdd5f23dac3658cc3ce748e90`.
