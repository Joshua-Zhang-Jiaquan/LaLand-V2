# Does tracking individual sources help?

Control loss minus offset loss in nats per target. Positive values favor tracking. Brackets give 95% paired intervals. The document sign counts use a tolerance of 1e−12. The domain range uses four estimates, each omitting one domain. First means the first token of each 32-token block.

The F2 16K decision is **hold**. [Design](DESIGN.md) · [Machine-readable results](paired-8834.json)

## F2 · 16,384 index positions

Offset NLL is 3.600035. Both index widths use the same 16K neural inputs.

| Control | All slots | First | Later | + / − / tied documents | Omit one domain |
|---|---:|---:|---:|---:|---:|
| fixed | +0.000559 [-0.006755, +0.008543] | -0.018499 [-0.028456, -0.009039] | +0.001174 [-0.006306, +0.009409] | 61 / 166 / 9 | -0.007017 to +0.008701 |
| posterior | -0.000409 [-0.008349, +0.008205] | -0.023987 [-0.036421, -0.012012] | +0.000351 [-0.007706, +0.009128] | 66 / 167 / 3 | -0.008476 to +0.008191 |
| strength | +0.021657 [+0.019059, +0.024382] | +0.030033 [+0.020098, +0.040025] | +0.021387 [+0.018797, +0.024080] | 207 / 20 / 9 | +0.015961 to +0.025838 |
| uniform | -0.000493 [-0.000822, -0.000181] | +0.000753 [-0.000438, +0.002325] | -0.000533 [-0.000870, -0.000214] | 38 / 43 / 155 | -0.000668 to -0.000156 |
| newest | +0.002024 [+0.001224, +0.002870] | -0.000019 [-0.003561, +0.003824] | +0.002090 [+0.001292, +0.002949] | 89 / 59 / 88 | +0.001810 to +0.002397 |

Of 60,416 predictions, 11,801 carried positive mass, 3,137 had distinct tied successors and 1,232 had both.
Against uniform, 397 pooled distributions changed across 124 documents. The observed loss changed on 192 targets by more than 1e−12.
Against newest, 1,068 pooled distributions changed across 177 documents. The observed loss changed on 541 targets by more than 1e−12.

## F2 · 4,096 index positions

Offset NLL is 3.673362. Both index widths use the same 16K neural inputs.

| Control | All slots | First | Later | + / − / tied documents | Omit one domain |
|---|---:|---:|---:|---:|---:|
| fixed | +0.002057 [-0.004834, +0.009740] | -0.016214 [-0.025301, -0.007480] | +0.002646 [-0.004439, +0.010561] | 53 / 169 / 14 | -0.004125 to +0.008398 |
| posterior | +0.000990 [-0.006249, +0.009071] | -0.021126 [-0.032676, -0.010014] | +0.001704 [-0.005680, +0.009910] | 63 / 169 / 4 | -0.005837 to +0.008373 |
| strength | +0.015231 [+0.013108, +0.017495] | +0.020319 [+0.012143, +0.028832] | +0.015067 [+0.012993, +0.017263] | 203 / 19 / 14 | +0.011774 to +0.018108 |
| uniform | -0.000255 [-0.000506, -0.000021] | +0.000554 [-0.000438, +0.001827] | -0.000281 [-0.000540, -0.000040] | 27 / 28 / 181 | -0.000327 to -0.000087 |
| newest | +0.001334 [+0.000654, +0.002052] | -0.000728 [-0.003684, +0.002489] | +0.001400 [+0.000702, +0.002142] | 75 / 50 / 111 | +0.001077 to +0.001611 |

Of 60,416 predictions, 9,860 carried positive mass, 2,024 had distinct tied successors and 865 had both.
Against uniform, 229 pooled distributions changed across 85 documents. The observed loss changed on 112 targets by more than 1e−12.
Against newest, 780 pooled distributions changed across 160 documents. The observed loss changed on 389 targets by more than 1e−12.

### F2 · Increasing index length

Offset NLL at 4K minus 16K was +0.073327 [+0.046580, +0.104007].

| Control | Additional 16K advantage over 4K for offset vs control |
|---|---:|
| fixed | -0.001498 [-0.003750, +0.000850] |
| posterior | -0.001400 [-0.004045, +0.001310] |
| strength | +0.006426 [+0.005365, +0.007531] |
| uniform | -0.000238 [-0.000473, -0.000024] |
| newest | +0.000691 [+0.000283, +0.001134] |

## F1 · 16,384 index positions

Offset NLL is 3.606332. Both index widths use the same 16K neural inputs.

| Control | All slots | First | Later | + / − / tied documents | Omit one domain |
|---|---:|---:|---:|---:|---:|
| fixed | +0.000595 [-0.006583, +0.008467] | -0.019304 [-0.029187, -0.009876] | +0.001237 [-0.006144, +0.009327] | 62 / 165 / 9 | -0.006794 to +0.008624 |
| posterior | -0.000350 [-0.008331, +0.008179] | -0.025628 [-0.038261, -0.013556] | +0.000465 [-0.007690, +0.009157] | 68 / 165 / 3 | -0.008360 to +0.008362 |
| strength | +0.021810 [+0.019198, +0.024551] | +0.030051 [+0.020228, +0.039955] | +0.021544 [+0.018945, +0.024234] | 209 / 18 / 9 | +0.016049 to +0.026039 |
| uniform | -0.000482 [-0.000813, -0.000165] | +0.000666 [-0.000476, +0.002130] | -0.000519 [-0.000858, -0.000193] | 37 / 44 / 155 | -0.000655 to -0.000167 |
| newest | +0.001992 [+0.001200, +0.002834] | -0.000095 [-0.003593, +0.003702] | +0.002060 [+0.001265, +0.002910] | 88 / 60 / 88 | +0.001809 to +0.002357 |

Of 60,416 predictions, 11,801 carried positive mass, 3,137 had distinct tied successors and 1,232 had both.
Against uniform, 397 pooled distributions changed across 124 documents. The observed loss changed on 192 targets by more than 1e−12.
Against newest, 1,068 pooled distributions changed across 177 documents. The observed loss changed on 541 targets by more than 1e−12.

## F1 · 4,096 index positions

Offset NLL is 3.680604. Both index widths use the same 16K neural inputs.

| Control | All slots | First | Later | + / − / tied documents | Omit one domain |
|---|---:|---:|---:|---:|---:|
| fixed | +0.002107 [-0.004706, +0.009653] | -0.016421 [-0.025506, -0.007795] | +0.002705 [-0.004242, +0.010420] | 55 / 167 / 14 | -0.003899 to +0.008308 |
| posterior | +0.001109 [-0.006018, +0.009052] | -0.023352 [-0.034798, -0.012485] | +0.001898 [-0.005363, +0.009982] | 64 / 168 / 4 | -0.005591 to +0.008414 |
| strength | +0.015426 [+0.013275, +0.017721] | +0.020736 [+0.012574, +0.029196] | +0.015255 [+0.013160, +0.017495] | 203 / 19 / 14 | +0.011873 to +0.018352 |
| uniform | -0.000263 [-0.000520, -0.000025] | +0.000468 [-0.000476, +0.001650] | -0.000286 [-0.000551, -0.000043] | 26 / 29 / 181 | -0.000330 to -0.000101 |
| newest | +0.001304 [+0.000628, +0.002016] | -0.000785 [-0.003737, +0.002423] | +0.001371 [+0.000679, +0.002111] | 74 / 51 / 111 | +0.001057 to +0.001577 |

Of 60,416 predictions, 9,860 carried positive mass, 2,024 had distinct tied successors and 865 had both.
Against uniform, 229 pooled distributions changed across 85 documents. The observed loss changed on 112 targets by more than 1e−12.
Against newest, 780 pooled distributions changed across 160 documents. The observed loss changed on 389 targets by more than 1e−12.

### F1 · Increasing index length

Offset NLL at 4K minus 16K was +0.074272 [+0.047294, +0.105381].

| Control | Additional 16K advantage over 4K for offset vs control |
|---|---:|
| fixed | -0.001512 [-0.003746, +0.000830] |
| posterior | -0.001458 [-0.004289, +0.001368] |
| strength | +0.006384 [+0.005321, +0.007499] |
| uniform | -0.000220 [-0.000453, -0.000008] |
| newest | +0.000688 [+0.000279, +0.001133] |
