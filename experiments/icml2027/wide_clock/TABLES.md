# Equal training time during the 131K stage

Positive values favor the two-read model. All effects use nats per target. The 95% intervals resample documents within four domains at one seed.

## Interim · [step 11,136](evidence/step-11136.json) · 7,311,451,136 positions

| Pair | Clock | Extra time | Control steps | Later weight | Estimated gain at 16K | Extra gain from 4K to 16K |
|---|---|---:|---|---:|---|---|
| F2 vs F1 | Optimizer | +1.13% | 11,136–11,264 | 0.128 | +0.01215 [+0.00508, +0.01920] | +0.00101 [-0.00084, +0.00285] |
| F2 vs F1 | Trainer | +0.46% | 11,136–11,264 | 0.056 | +0.01331 [+0.00630, +0.02032] | +0.00111 [-0.00074, +0.00296] |
| H2 vs H1 | Optimizer | +1.78% | 11,136–11,264 | 0.197 | -0.09077 [-0.10359, -0.07803] | +0.00315 [+0.00023, +0.00616] |
| H2 vs H1 | Trainer | +1.54% | 11,136–11,264 | 0.182 | -0.09047 [-0.10328, -0.07773] | +0.00315 [+0.00023, +0.00617] |

| Pair | Clock | Earlier observed gain at 16K | Later observed gain at 16K | Both lower bounds positive |
|---|---|---|---|---|
| F2 vs F1 | Optimizer | +0.01423 [+0.00724, +0.02123] | -0.00202 [-0.01164, +0.00746] | No |
| F2 vs F1 | Trainer | +0.01423 [+0.00724, +0.02123] | -0.00202 [-0.01164, +0.00746] | No |
| H2 vs H1 | Optimizer | -0.08694 [-0.09972, -0.07417] | -0.10633 [-0.12041, -0.09227] | No |
| H2 vs H1 | Trainer | -0.08694 [-0.09972, -0.07417] | -0.10633 [-0.12041, -0.09227] | No |

## Primary · [step 11,264](evidence/step-11264.json) · 7,579,886,592 positions

| Pair | Clock | Extra time | Control steps | Later weight | Estimated gain at 16K | Extra gain from 4K to 16K |
|---|---|---:|---|---:|---|---|
| F2 vs F1 | Optimizer | +1.27% | 11,264–11,392 | 0.157 | +0.01646 [+0.00961, +0.02322] | +0.00079 [-0.00110, +0.00259] |
| F2 vs F1 | Trainer | +0.64% | 11,264–11,392 | 0.085 | +0.01687 [+0.01003, +0.02367] | +0.00072 [-0.00119, +0.00254] |
| H2 vs H1 | Optimizer | +1.75% | 11,264–11,392 | 0.211 | -0.08950 [-0.10261, -0.07669] | +0.00160 [-0.00139, +0.00455] |
| H2 vs H1 | Trainer | +1.53% | 11,264–11,392 | 0.196 | -0.08940 [-0.10248, -0.07658] | +0.00159 [-0.00142, +0.00455] |

| Pair | Clock | Earlier observed gain at 16K | Later observed gain at 16K | Both lower bounds positive |
|---|---|---|---|---|
| F2 vs F1 | Optimizer | +0.01736 [+0.01041, +0.02423] | +0.01160 [+0.00315, +0.01980] | Yes |
| F2 vs F1 | Trainer | +0.01736 [+0.01041, +0.02423] | +0.01160 [+0.00315, +0.01980] | Yes |
| H2 vs H1 | Optimizer | -0.08816 [-0.10110, -0.07547] | -0.09451 [-0.10932, -0.08037] | No |
| H2 vs H1 | Trainer | -0.08816 [-0.10110, -0.07547] | -0.09451 [-0.10932, -0.08037] | No |

Extra time compares cumulative costs at equal positions. Estimated effects interpolate the single-read control per document. Only the bracket endpoints are observed. See [method and limitations](README.md).
