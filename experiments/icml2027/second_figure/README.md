# A second read at 65K

![Trained loss gap and fixed F2 ablation with paired length changes](second-8954.svg)

[Full precision CSV in nats per target](second-8954.csv) · [Trained runs](../source_65/evidence/step-8954.json) · [Fixed F2 ablation](../read_paths/evidence/step-8954.json)

**A. Separately trained readers.** At 65,536 tokens F2 scored 0.01522 nats per target lower than F1. The gap changed by +0.00041 from 16,384 tokens with a paired 95% interval of [−0.00199, +0.00295]. Training can also change the first read and the shared representations. This gap cannot identify the effect of the second query.

**B. Fixed F2 weights.** Within F2, enabling the second read reduced loss at 65K by an estimated 0.000134 nats per target [−0.000094, +0.000359]. The display uses **millionths of a nat** for this panel. Each share averages the marginal reduction over all six orders of enabling the three corrections. The pointer row varies only the second pointer correction. The [primary linear criterion](../read_paths/DESIGN.md) required positive lower bounds for both the 65K contribution and its change. Both intervals span zero.

The second column subtracts each paired 16K estimate from its 65K counterpart. Both studies score the same final 256 tokens per record at step 8,954, seed 42. Intervals use 10,000 draws of 55 intact pairs within domain. The 110 records were scheduled for training from step 10,883 onward. This diagnostic provides no held-out benchmark or model selection evidence.

## Reproduce

From `experiments/icml2027` with Python 3.10 or newer, verify the files, run the tests or regenerate the SVG and CSV with the standard library.

```sh
python -BS -m second_figure.render
python -BS -m unittest second_figure.test_figure
python -BS -m second_figure.render --render
```

The renderer checks both report hashes, their common F2 checkpoint and input commitments, and the domain-weighted means. It reconstructs the shares from the eight published subset losses by dividing each interaction equally among its participating paths. Intervals come directly from the paired reports. The two studies use their own scoring precision, including FP64 normalization for the ablation.
