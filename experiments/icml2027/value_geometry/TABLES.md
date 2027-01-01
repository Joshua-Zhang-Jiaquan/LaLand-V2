# Full page geometry on frozen P2

[Design](DESIGN.md) · [Aggregate](result.json)

On replica unseen, full distance reached 192/192 at 0.000729 nats and **met** the registered criterion. Novelty is a shortcut control only.

Scores give 96-way NLL, greedy answers out of 192 and complete layouts out of 12. Positive loss differences favor the second method. Brackets give paired pointwise 95% intervals from 10,000 draws of 12 layouts. They omit fit and panel reuse uncertainty.

## Replica

| View | Axis | Full | Null | Novelty | Axis − full | Null − full | Axis − novelty |
|---|---:|---:|---:|---:|---:|---:|---:|
| fresh | 0.001528 · 192 · 12 | 0.001517 · 192 · 12 | 0.695717 · 96 · 0 | 224.695467 · 96 · 0 | +1.04878e-05 [-9.62996e-06, +2.73049e-05] | +0.6942 [+0.694163, +0.694233] | -224.694 [-246.897, -204.104] |
| common | 0.001527 · 192 · 12 | 0.001515 · 192 · 12 | 0.695717 · 96 · 0 | 225.043250 · 96 · 0 | +1.20086e-05 [-1.25616e-05, +3.45915e-05] | +0.694202 [+0.694149, +0.69425] | -225.042 [-247.136, -204.498] |
| split | 0.001535 · 192 · 12 | 0.001528 · 192 · 12 | 0.695717 · 96 · 0 | 225.060270 · 96 · 0 | +7.57228e-06 [-2.52125e-05, +3.19716e-05] | +0.694189 [+0.694138, +0.694232] | -225.059 [-247.202, -204.43] |
| unseen | 5.599987 · 96 · 0 | 0.000729 · 192 · 12 | 0.695717 · 96 · 0 | 224.692564 · 96 · 0 | +5.59926 [+5.59712, +5.60115] | +0.694988 [+0.694951, +0.695021] | -219.093 [-241.311, -198.504] |
| distractors | 0.001533 · 192 · 12 | 0.001545 · 192 · 12 | 0.695717 · 96 · 0 | 199.948914 · 96 · 0 | -1.22244e-05 [-5.47471e-05, +1.32806e-05] | +0.694172 [+0.694114, +0.694224] | -199.947 [-218.73, -182.657] |

| View | Pooled variation | Along axis | Surviving slots /6144 | One survivor per page /192 |
|---|---:|---:|---:|---:|
| fresh | 2594.22 | 2592.05 | 6112 | 0 |
| common | 2597.99 | 2594.44 | 6112 | 0 |
| split | 2597.06 | 2594.17 | 6112 | 0 |
| unseen | 4282.49 | 0.151328 | 6112 | 0 |
| distractors | 2602.81 | 2600.36 | 6112 | 0 |

## Reused

| View | Axis | Full | Null | Novelty | Axis − full | Null − full | Axis − novelty |
|---|---:|---:|---:|---:|---:|---:|---:|
| fresh | 0.001577 · 192 · 12 | 0.001557 · 192 · 12 | 0.695717 · 96 · 0 | 221.187762 · 96 · 0 | +1.96821e-05 [+6.70526e-06, +3.36256e-05] | +0.69416 [+0.694098, +0.694219] | -221.186 [-243.299, -200.526] |
| common | 0.001556 · 192 · 12 | 0.001537 · 192 · 12 | 0.695717 · 96 · 0 | 221.204395 · 96 · 0 | +1.84078e-05 [+3.80364e-06, +3.41299e-05] | +0.69418 [+0.694115, +0.694243] | -221.203 [-243.39, -200.467] |
| split | 0.001569 · 192 · 12 | 0.001549 · 192 · 12 | 0.695717 · 96 · 0 | 221.176449 · 96 · 0 | +1.98144e-05 [+5.83334e-06, +3.39778e-05] | +0.694168 [+0.694104, +0.694228] | -221.175 [-243.359, -200.498] |
| unseen | 5.598739 · 96 · 0 | 0.000713 · 192 · 12 | 0.695717 · 96 · 0 | 221.180207 · 96 · 0 | +5.59803 [+5.59535, +5.60045] | +0.695003 [+0.694983, +0.695022] | -215.581 [-237.693, -194.921] |
| distractors | 0.001594 · 192 · 12 | 0.001597 · 192 · 12 | 0.695717 · 96 · 0 | 199.318718 · 96 · 0 | -2.89735e-06 [-1.82668e-05, +1.17491e-05] | +0.69412 [+0.694031, +0.69419] | -199.317 [-217.288, -181.486] |

| View | Pooled variation | Along axis | Surviving slots /6144 | One survivor per page /192 |
|---|---:|---:|---:|---:|
| fresh | 2587.91 | 2585.5 | 6120 | 0 |
| common | 2594.65 | 2591.57 | 6120 | 0 |
| split | 2588.66 | 2586.1 | 6120 | 0 |
| unseen | 4281.7 | 0.124335 | 6120 | 0 |
| distractors | 2595.9 | 2593.25 | 6120 | 0 |

The training dictionary contains 5583 stable neural vectors. Stable-token filtering can exploit disjoint filler and answer vocabularies. Fresh filler or stable answer symbols can break that shortcut. Pooled variation measures sensitivity to edits. It cannot establish decodability or language-model gains.

Aggregate SHA-256 `548a14f56ad2eca26dff62a380fb79d941d4f924ae4b1413dc7e686b5e988fe9`
