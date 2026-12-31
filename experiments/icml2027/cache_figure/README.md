# How much does copying reduce loss?

![Paired effects of copying and cache length with the neural reader fixed at 16K](cache.svg)

[Full precision CSV](cache.csv) · [Four-domain report](../suffix_transfer/paired-8834.json) · [Packed rows](../suffix_cache/f2-8954.json)

**A. Four domains at step 8,834.** Each reader scores 59 documents per domain and 256 final targets per document. A 16K cache offered the correct continuation on 12,921 of 60,416 targets. With F2, those positions contributed +0.45163 nats per target to the overall gain, and the other positions contributed −0.04880. The direct comparisons of the posterior with fixed Q include zero for both readers. These results support lexical copying. A neural loop advantage remains unproven.

**B. Packed histories at step 8,954.** The neural prediction stays at 16K while the cache can reach 65K. The posterior's paired 16K to 65K improvement is +0.00287 [−0.00289, +0.01157]. The two columns report separate gains against the neural base and each method's shorter cache. The report provides no direct paired interval comparing the posterior with Q at 65K.

The [cache](../suffix_cache/DESIGN.md) finds exact suffix matches and counts their observed successors. Fixed Q mixes those counts equally with base P on a match and returns P otherwise. The posterior updates the weights of P and Q after each observed target. The [transfer study](../suffix_transfer/DESIGN.md) also tests a static equal blend of P and Q, a separate comparator from fixed Q.

Each interval uses 10,000 paired draws at seed 42. Panel A resamples documents within domain. Panel B resamples 20 reciprocal pairs within language. The two studies reuse development text and differ in checkpoint and population. Their effect sizes cannot establish how a single reader scales across all three cache lengths.

## Reproduce

Run from `experiments/icml2027` with Python 3.10 or newer. The first command checks both source digests, per-domain arithmetic and byte equality of the rendered outputs. The renderer uses the standard library.

```sh
python -BS -m cache_figure.render
python -BS -m unittest cache_figure.test_figure
python -BS -m cache_figure.render --render
```
