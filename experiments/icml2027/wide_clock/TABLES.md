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

Extra time compares cumulative costs at equal positions. Estimated effects interpolate the single-read control per document. Only the bracket endpoints are observed. See [method and limitations](README.md).
