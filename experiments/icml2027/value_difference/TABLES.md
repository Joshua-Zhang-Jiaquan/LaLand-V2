# Distance on frozen P2 values

[Design](DESIGN.md) · [Aggregate](result.json)

Replica distractors had product minus squared loss of **+1.46428 [+1.41556, +1.51307] nats**. The registered comparison was positive. Product solved 0/12 whole layouts and squared distance solved 12/12.

Loss uses all 96 tokens. Strict compares the two answer logits. Complete requires all 16 greedy answers in one layout. Positive loss gain (product minus distance) and positive complete-rate gain (distance minus product) favor distance. Signs count layouts.

## Replica

From fresh to distractors the midpoint moved 0.241478 RMS and the absolute half-gap moved 0.00294805 RMS.

| View | Head | NLL | Greedy /192 | Strict /192 | Complete /12 | Loss gain [95%] | + / − | Complete-rate gain [95%] | + / − |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fresh | product | 0.001485 | 192 | 192 | 12 | — | — | — | — |
| fresh | squared | 0.001528 | 192 | 192 | 12 | -4.204e-05 [-6.53052e-05, -2.11387e-05] | 1 / 11 | +0 [+0, +0] | 0 / 0 |
| fresh | absolute | 0.001366 | 192 | 192 | 12 | +0.000119249 [+9.02568e-05, +0.000147097] | 12 / 0 | +0 [+0, +0] | 0 / 0 |
| common | product | 0.001482 | 192 | 192 | 12 | — | — | — | — |
| common | squared | 0.001527 | 192 | 192 | 12 | -4.4672e-05 [-7.17251e-05, -2.15927e-05] | 1 / 11 | +0 [+0, +0] | 0 / 0 |
| common | absolute | 0.001369 | 192 | 192 | 12 | +0.000113107 [+7.58668e-05, +0.000148055] | 11 / 1 | +0 [+0, +0] | 0 / 0 |
| split | product | 0.001485 | 192 | 192 | 12 | — | — | — | — |
| split | squared | 0.001535 | 192 | 192 | 12 | -5.05616e-05 [-8.17271e-05, -2.38831e-05] | 1 / 11 | +0 [+0, +0] | 0 / 0 |
| split | absolute | 0.001377 | 192 | 192 | 12 | +0.000108197 [+6.13974e-05, +0.000148597] | 11 / 1 | +0 [+0, +0] | 0 / 0 |
| unseen | product | 2.868550 | 96 | 96 | 0 | — | — | — | — |
| unseen | squared | 5.599987 | 96 | 96 | 0 | -2.73144 [-2.77419, -2.68716] | 0 / 12 | +0 [+0, +0] | 0 / 0 |
| unseen | absolute | 5.653624 | 96 | 96 | 0 | -2.78507 [-2.85204, -2.71519] | 0 / 12 | +0 [+0, +0] | 0 / 0 |
| distractors | product | 1.465813 | 96 | 96 | 0 | — | — | — | — |
| distractors | squared | 0.001533 | 192 | 192 | 12 | +1.46428 [+1.41556, +1.51307] | 12 / 0 | +1 [+1, +1] | 12 / 0 |
| distractors | absolute | 0.001390 | 192 | 192 | 12 | +1.46442 [+1.4157, +1.51321] | 12 / 0 | +1 [+1, +1] | 12 / 0 |

## Reused

From fresh to distractors the midpoint moved 0.242034 RMS and the absolute half-gap moved 0.00365019 RMS.

| View | Head | NLL | Greedy /192 | Strict /192 | Complete /12 | Loss gain [95%] | + / − | Complete-rate gain [95%] | + / − |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fresh | product | 0.001518 | 192 | 192 | 12 | — | — | — | — |
| fresh | squared | 0.001577 | 192 | 192 | 12 | -5.8946e-05 [-9.77905e-05, -2.73112e-05] | 0 / 12 | +0 [+0, +0] | 0 / 0 |
| fresh | absolute | 0.001391 | 192 | 192 | 12 | +0.000126703 [+9.85725e-05, +0.000154713] | 12 / 0 | +0 [+0, +0] | 0 / 0 |
| common | product | 0.001499 | 192 | 192 | 12 | — | — | — | — |
| common | squared | 0.001556 | 192 | 192 | 12 | -5.63303e-05 [-9.08953e-05, -2.72402e-05] | 0 / 12 | +0 [+0, +0] | 0 / 0 |
| common | absolute | 0.001386 | 192 | 192 | 12 | +0.000113448 [+8.55559e-05, +0.000142001] | 12 / 0 | +0 [+0, +0] | 0 / 0 |
| split | product | 0.001513 | 192 | 192 | 12 | — | — | — | — |
| split | squared | 0.001569 | 192 | 192 | 12 | -5.55763e-05 [-8.91147e-05, -2.67034e-05] | 1 / 11 | +0 [+0, +0] | 0 / 0 |
| split | absolute | 0.001387 | 192 | 192 | 12 | +0.000126049 [+0.000100337, +0.000151944] | 12 / 0 | +0 [+0, +0] | 0 / 0 |
| unseen | product | 2.835136 | 96 | 96 | 0 | — | — | — | — |
| unseen | squared | 5.598739 | 96 | 96 | 0 | -2.7636 [-2.83137, -2.70161] | 0 / 12 | +0 [+0, +0] | 0 / 0 |
| unseen | absolute | 5.640875 | 96 | 96 | 0 | -2.80574 [-2.87828, -2.72965] | 0 / 12 | +0 [+0, +0] | 0 / 0 |
| distractors | product | 1.540741 | 96 | 96 | 0 | — | — | — | — |
| distractors | squared | 0.001594 | 192 | 192 | 12 | +1.53915 [+1.44206, +1.63028] | 12 / 0 | +1 [+1, +1] | 12 / 0 |
| distractors | absolute | 0.001421 | 192 | 192 | 12 | +1.53932 [+1.44228, +1.63045] | 12 / 0 | +1 [+1, +1] | 12 / 0 |

Intervals resample 12 paired layouts 10,000 times. They are pointwise and omit refitting and development reuse. Absolute gaps ignore reversals of page order. Equal scalar shifts cancel mathematically. The actual distractors overwrite background symbols and may induce different shifts. Counting familiar symbols could solve these generated layouts. Language modeling and transfer to arbitrary values remain unproven.

Aggregate SHA-256 `97579341a0f2814df9a675b7318a12ce7c97cc95467196e0bb4a8ce5d393db2e`
