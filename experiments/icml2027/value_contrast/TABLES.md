# Training contrasts on frozen P2 values

[Design](DESIGN.md) · [Aggregate](result.json)

On the replica split panel, contrast scored **0.001485 nats** per answer and 192/192 greedy answers. Both control-minus-contrast intervals above zero? **yes**. Above half correct? **yes**. Below log(2)? **yes**.

With unseen IDs it scored 96/192 at 2.868550 nats. With distractors it scored 96/192 at 1.465813 nats.

All heads use full 96-way loss. Strict compares just the two answer logits. Near counts differences up to 1e-12. Complete requires all 16 answers in a layout. Positive control minus contrast favors contrast. Layout signs use exact zero, so near counts can overlap either sign.

## Replica

| View | Head | NLL | Greedy /192 | Strict /192 | Near | Complete /12 | Strict complete /12 | Control − contrast [95%] | Layouts + / − / near |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fresh | contrast | 0.001485 | 192 | 192 | 0 | 12 | 12 | reference | — |
| fresh | within | 0.109327 | 182 | 182 | 0 | 9 | 9 | +0.107842 [+0.0500113, +0.188287] | 12 / 0 / 0 |
| fresh | linear | 0.981506 | 123 | 123 | 0 | 0 | 0 | +0.98002 [+0.661444, +1.34653] | 12 / 0 / 0 |
| fresh | additive | 0.695717 | 96 | 96 | 192 | 0 | 0 | +0.694231 [+0.694197, +0.694263] | 12 / 0 / 0 |
| fresh | aligned | 0.194661 | 178 | 178 | 0 | 3 | 3 | +0.193175 [+0.144611, +0.246812] | 12 / 0 / 0 |
| fresh | cross | 1.020813 | 109 | 109 | 0 | 0 | 0 | +1.01933 [+0.902111, +1.12837] | 12 / 0 / 0 |
| common | contrast | 0.001482 | 192 | 192 | 0 | 12 | 12 | reference | — |
| common | within | 0.122732 | 182 | 182 | 0 | 9 | 9 | +0.12125 [+0.0513862, +0.226] | 12 / 0 / 0 |
| common | linear | 0.980913 | 122 | 122 | 0 | 0 | 0 | +0.979431 [+0.658803, +1.34939] | 12 / 0 / 0 |
| common | additive | 0.695717 | 96 | 96 | 192 | 0 | 0 | +0.694235 [+0.69418, +0.694284] | 12 / 0 / 0 |
| common | aligned | 0.191481 | 178 | 178 | 0 | 3 | 3 | +0.189999 [+0.142456, +0.242401] | 12 / 0 / 0 |
| common | cross | 1.020533 | 109 | 109 | 0 | 0 | 0 | +1.01905 [+0.902064, +1.12822] | 12 / 0 / 0 |
| split | contrast | 0.001485 | 192 | 192 | 0 | 12 | 12 | reference | — |
| split | within | 0.108746 | 183 | 183 | 0 | 10 | 10 | +0.107262 [+0.0519229, +0.182296] | 12 / 0 / 0 |
| split | linear | 0.980744 | 123 | 123 | 0 | 0 | 0 | +0.97926 [+0.660787, +1.34632] | 12 / 0 / 0 |
| split | additive | 0.695717 | 96 | 96 | 192 | 0 | 0 | +0.694232 [+0.694185, +0.694281] | 12 / 0 / 0 |
| split | aligned | 1.262645 | 96 | 96 | 0 | 0 | 0 | +1.26116 [+1.15093, +1.36933] | 12 / 0 / 0 |
| split | cross | 1.020727 | 109 | 109 | 0 | 0 | 0 | +1.01924 [+0.902376, +1.12816] | 12 / 0 / 0 |
| unseen | contrast | 2.868550 | 96 | 96 | 0 | 0 | 0 | reference | — |
| unseen | within | 2.046679 | 101 | 101 | 0 | 0 | 0 | -0.821871 [-1.36081, -0.226649] | 3 / 9 / 0 |
| unseen | linear | 1.081498 | 105 | 105 | 0 | 0 | 0 | -1.78705 [-2.10333, -1.39509] | 0 / 12 / 0 |
| unseen | additive | 0.695717 | 96 | 96 | 192 | 0 | 0 | -2.17283 [-2.21651, -2.13055] | 0 / 12 / 0 |
| unseen | aligned | 0.330647 | 171 | 171 | 0 | 0 | 0 | -2.5379 [-2.60235, -2.46754] | 0 / 12 / 0 |
| unseen | cross | 1.061035 | 108 | 108 | 0 | 0 | 0 | -1.80751 [-1.91177, -1.70057] | 0 / 12 / 0 |
| distractors | contrast | 1.465813 | 96 | 96 | 0 | 0 | 0 | reference | — |
| distractors | within | 1.143939 | 125 | 125 | 0 | 1 | 1 | -0.321875 [-0.664242, +0.00197786] | 3 / 9 / 0 |
| distractors | linear | 1.428891 | 114 | 114 | 0 | 0 | 0 | -0.036922 [-0.518583, +0.466285] | 6 / 6 / 0 |
| distractors | additive | 0.695717 | 96 | 96 | 192 | 0 | 0 | -0.770096 [-0.818908, -0.721378] | 0 / 12 / 0 |
| distractors | aligned | 0.541498 | 146 | 146 | 0 | 1 | 1 | -0.924316 [-1.07156, -0.754986] | 0 / 12 / 0 |
| distractors | cross | 1.035049 | 106 | 106 | 0 | 0 | 0 | -0.430765 [-0.61779, -0.242014] | 1 / 11 / 0 |

| Change in contrast loss | Nats [95%] | Layouts + / − / near |
|---|---:|---:|
| split − common | +2.63896e-06 [-2.75907e-05, +3.01198e-05] | 8 / 4 / 0 |
| unseen − fresh | +2.86706 [+2.82478, +2.91075] | 12 / 0 / 0 |
| distractors − fresh | +1.46433 [+1.4156, +1.51315] | 12 / 0 / 0 |

## Reused

| View | Head | NLL | Greedy /192 | Strict /192 | Near | Complete /12 | Strict complete /12 | Control − contrast [95%] | Layouts + / − / near |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fresh | contrast | 0.001518 | 192 | 192 | 0 | 12 | 12 | reference | — |
| fresh | within | 0.068251 | 189 | 189 | 0 | 11 | 11 | +0.066733 [+0.0207608, +0.137612] | 12 / 0 / 0 |
| fresh | linear | 0.741420 | 116 | 116 | 0 | 0 | 0 | +0.739902 [+0.599689, +0.896592] | 12 / 0 / 0 |
| fresh | additive | 0.695717 | 96 | 96 | 192 | 0 | 0 | +0.694199 [+0.694156, +0.694244] | 12 / 0 / 0 |
| fresh | aligned | 0.216107 | 172 | 172 | 0 | 2 | 2 | +0.214589 [+0.145055, +0.293409] | 12 / 0 / 0 |
| fresh | cross | 0.935006 | 109 | 109 | 0 | 0 | 0 | +0.933488 [+0.804288, +1.08144] | 12 / 0 / 0 |
| common | contrast | 0.001499 | 192 | 192 | 0 | 12 | 12 | reference | — |
| common | within | 0.076643 | 189 | 189 | 0 | 11 | 11 | +0.075144 [+0.0226356, +0.156563] | 12 / 0 / 0 |
| common | linear | 0.741447 | 116 | 116 | 0 | 0 | 0 | +0.739948 [+0.599255, +0.89787] | 12 / 0 / 0 |
| common | additive | 0.695717 | 96 | 96 | 192 | 0 | 0 | +0.694218 [+0.694166, +0.69427] | 12 / 0 / 0 |
| common | aligned | 0.214555 | 172 | 172 | 0 | 2 | 2 | +0.213056 [+0.144438, +0.290905] | 12 / 0 / 0 |
| common | cross | 0.934349 | 108 | 108 | 0 | 0 | 0 | +0.93285 [+0.803005, +1.0817] | 12 / 0 / 0 |
| split | contrast | 0.001513 | 192 | 192 | 0 | 12 | 12 | reference | — |
| split | within | 0.070847 | 189 | 189 | 0 | 11 | 11 | +0.0693341 [+0.0211801, +0.144854] | 12 / 0 / 0 |
| split | linear | 0.742915 | 116 | 116 | 0 | 0 | 0 | +0.741401 [+0.599913, +0.899976] | 12 / 0 / 0 |
| split | additive | 0.695717 | 96 | 96 | 192 | 0 | 0 | +0.694203 [+0.694155, +0.694252] | 12 / 0 / 0 |
| split | aligned | 1.293644 | 96 | 96 | 0 | 0 | 0 | +1.29213 [+1.20076, +1.38204] | 12 / 0 / 0 |
| split | cross | 0.935934 | 108 | 108 | 0 | 0 | 0 | +0.934421 [+0.804157, +1.08394] | 12 / 0 / 0 |
| unseen | contrast | 2.835136 | 96 | 96 | 0 | 0 | 0 | reference | — |
| unseen | within | 2.264637 | 100 | 100 | 0 | 0 | 0 | -0.570499 [-1.0264, -0.0979512] | 3 / 9 / 0 |
| unseen | linear | 0.872283 | 111 | 111 | 0 | 0 | 0 | -1.96285 [-2.16235, -1.72138] | 0 / 12 / 0 |
| unseen | additive | 0.695717 | 96 | 96 | 192 | 0 | 0 | -2.13942 [-2.20132, -2.07092] | 0 / 12 / 0 |
| unseen | aligned | 0.360601 | 156 | 156 | 0 | 2 | 2 | -2.47454 [-2.59662, -2.33887] | 0 / 12 / 0 |
| unseen | cross | 0.978400 | 106 | 106 | 0 | 0 | 0 | -1.85674 [-1.99133, -1.71173] | 0 / 12 / 0 |
| distractors | contrast | 1.540741 | 96 | 96 | 0 | 0 | 0 | reference | — |
| distractors | within | 0.856211 | 146 | 146 | 0 | 3 | 3 | -0.68453 [-1.10416, -0.189132] | 2 / 10 / 0 |
| distractors | linear | 1.289323 | 107 | 107 | 0 | 0 | 0 | -0.251418 [-0.521799, +0.0390989] | 4 / 8 / 0 |
| distractors | additive | 0.695717 | 96 | 96 | 192 | 0 | 0 | -0.845024 [-0.936167, -0.747982] | 0 / 12 / 0 |
| distractors | aligned | 0.432234 | 149 | 149 | 0 | 1 | 1 | -1.10851 [-1.23458, -0.975982] | 0 / 12 / 0 |
| distractors | cross | 1.037689 | 106 | 106 | 0 | 0 | 0 | -0.503052 [-0.67166, -0.32816] | 1 / 11 / 0 |

| Change in contrast loss | Nats [95%] | Layouts + / − / near |
|---|---:|---:|
| split − common | +1.40414e-05 [-1.52769e-06, +2.64381e-05] | 10 / 2 / 0 |
| unseen − fresh | +2.83362 [+2.76511, +2.89551] | 12 / 0 / 0 |
| distractors − fresh | +1.53922 [+1.44212, +1.63035] | 12 / 0 / 0 |

Intervals resample 12 whole layouts 10,000 times per namespace. These are pointwise estimates for synthetic development cases already examined. The new maps exploit training quartet membership. Their 192 classifier scalars exclude the fitted encoder. The original controls use 24,672 classifier scalars. This single fit cannot establish an equal-cost or language-model advantage.

Aggregate SHA-256 `b2af709b89ac8cb801e8457e532d9cec023629ba1b3cecd484069c2ffd2ea712`
