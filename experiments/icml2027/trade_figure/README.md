# Two ways to decompose the change in frozen F2 loss

![Two paired decompositions on continuous training histories and packed development text](trade-8954.svg)

[Full-precision CSV](trade-8954.csv) · [Training report](../read_tradeoff/train-8954.json) · [Packed report](../read_tradeoff/packed-8954.json)

**The shorter configuration reduced loss on the reused packed panel by 0.01867 nats per target.** Shortening neural history accounted for −0.01840 with both queries and −0.01832 with one. All four intervals for removing the second query include zero. On the continuous training histories, the total change was −0.00087 [−0.00456, +0.00287]. The interval allows a gain or a loss. No equivalence margin was set.

The comparison fixes F2 at step 8,954, seed 42, with the trained copy head and 65,536-token lexical index active. Starting with two queries at 65,536 neural positions, order A shortens the neural input to 16,384 and then removes the second query. Order B reverses those changes. Both decompose **the same paired estimate**. A row shows loss after its change minus loss before it. Each interval comes from the corresponding direct paired contrast. The query rows use a finer scale.

The [training study](../read_tradeoff/DESIGN.md) preserves 16 English, seven Chinese, 16 math and 16 QA reciprocal pairs scheduled for later training. The [development study](../read_tradeoff/DEVELOPMENT.md) reuses ten English and ten Chinese pairs. Each record contributes 256 teacher-forced targets. Intervals resample whole pairs within domain 10,000 times using the observed domain weights. The panels differ in both sampling and language coverage. Their difference cannot isolate the effect of packing or establish generalization.

One query means that the second update is absent. The training archive masks that update and checks agreement with a single round. The packed study calls the one-round path directly. The configurations describe inference on the same trained weights. They retain the full lexical history and vocabulary output. Query counts alone cannot predict latency, throughput or memory savings.

## Reproduce the public checks

Run from `experiments/icml2027` with the standard library in Python 3.10 or newer.

```sh
python -BS -m trade_figure.proof
python -BS -m trade_figure.render
python -BS -m unittest trade_figure.test_figure -v
python -BS -m trade_figure.render --render
```

The verifier checks report hashes, source and protocol links, shared checkpoint identity, denominators and numerical audit fields. For all 72 loss and 66 contrast summaries it checks domain weighting, interval ordering and the one-to-31 block-position mixture. It reconstructs the signed effects and both sums for every overall and domain mean in each slot group. It also matches four training loss means and 12 native intervals to earlier public aggregates. The posterior intervals are pinned to the published files. Recomputing them would require private pair records.

In the CSV each cell name encodes neural width, active query count and index width. For example, `16_one_65` means 16,384 neural positions, one query and 65,536 lexical positions. The two overall rows and eight component rows store loss changes and direct paired intervals in unscaled nats per target.
