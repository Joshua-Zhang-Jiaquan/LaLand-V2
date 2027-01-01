# Removing key–value associations in the opening

[Design](DESIGN.md) · [Aggregate](result.json) · [Matched endpoint](../remote_endpoint/README.md)

F2 at 10B positions, seed 42. The intervention keeps the opening’s feature counts and per-head mean values. In each head it replaces the original key–value products with an outer product of those two summaries. The exact addresses stay fixed and the direct copy head stays off. Exchange swaps the first 258,048 positions within each of 20 reciprocal pairs. The short reader sees 262,144 positions.

Both lower simultaneous bounds must be positive. **Did not pass.**

## Loss per target

All scores are nats. Each of 40 constructed histories contributes 256 targets. The first slot covers 320 predictions and the remaining slots cover 9,920.

| Comparison | Mean | Pointwise 95% | Simultaneous 95% | English | Chinese | First slot | Later |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native, intact | +4.5476186 | [+4.4046922, +4.6849519] | — | +4.0664265 | +5.0288108 | +4.9284180 | +4.5353348 |
| Native, exchanged | +4.5469625 | [+4.4037826, +4.6843888] | — | +4.0668962 | +5.0270287 | +4.9306709 | +4.5345848 |
| Factorized, intact | +4.5476780 | [+4.4046058, +4.6846926] | — | +4.0671961 | +5.0281599 | +4.9277524 | +4.5354175 |
| Factorized, exchanged | +4.5468252 | [+4.4038598, +4.6840540] | — | +4.0673948 | +5.0262557 | +4.9277442 | +4.5345375 |
| 262K input | +4.5469102 | [+4.4038822, +4.6841920] | — | +4.0669119 | +5.0269085 | +4.9288486 | +4.5345896 |

## Paired differences

A positive first row favors removing the association on intact histories. The second row subtracts the native exchange penalty from the factorized exchange penalty. Larger penalties indicate greater sensitivity to the opening.

| Comparison | Mean | Pointwise 95% | Simultaneous 95% | English | Chinese | First slot | Later |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native − factorized on intact openings | -0.0000594 | [-0.0007620, +0.0007178] | [-0.0010217, +0.0009029] | -0.0007697 | +0.0006509 | +0.0006656 | -0.0000828 |
| Exchange penalty change | -0.0001966 | [-0.0010931, +0.0007751] | [-0.0011589, +0.0007657] | -0.0002711 | -0.0001221 | -0.0022612 | -0.0001300 |
| Exchange penalty, native | -0.0006562 | [-0.0030780, +0.0009158] | — | +0.0004697 | -0.0017821 | +0.0022529 | -0.0007500 |
| Exchange penalty, factorized | -0.0008528 | [-0.0029000, +0.0005553] | — | +0.0001987 | -0.0019042 | -0.0000083 | -0.0008800 |
| 262K − factorized on intact openings | -0.0007678 | [-0.0020751, +0.0005772] | — | -0.0002843 | -0.0012514 | +0.0010961 | -0.0008279 |

Intervals use 10,000 paired draws with ten pairs per language. Only the two primary differences receive simultaneous intervals. Domain and slot breakdowns are descriptive. This panel cannot establish generalization beyond these streams.
