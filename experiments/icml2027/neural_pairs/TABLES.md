# Reading pairs of frozen neural values

[Design](DESIGN.md) · [Reproduction](README.md) · [Aggregate](result.json)

The primary contrast, pooled pair minus aligned, was **+0.911075 [+0.751179, +1.098110]** nats per answer. Aligned had lower loss on 12/12 four-record layouts. All heads used one frozen P2 writer and one pass over 768 generated examples, with a separate 96-way softmax fit per head.

## Four records at 1,280 visible positions

Greedy scores the entire vocabulary. Strict requires the correct token to beat the other answer. Near counts absolute two-answer margins up to 1e-12. Complete means that all 16 greedy answers in a layout were correct. The relative loss is the row's NLL minus aligned NLL. Positive favors aligned.

| Readout | NLL | Greedy /192 | Strict /192 | Near | Complete /12 | Relative loss [95%] | Layouts + / − |
|---|---:|---:|---:|---:|---:|---:|---:|
| Add | 1.878696 | 96 | 96 | 0 | 0 | +1.695080 [+1.436853, +1.974403] | 12 / 0 |
| Squares | 0.695767 | 96 | 96 | 0 | 0 | +0.512151 [+0.464548, +0.558742] | 12 / 0 |
| Aligned | 0.183616 | 177 | 177 | 0 | 3 | reference | — |
| Shifted | 0.695695 | 96 | 96 | 0 | 0 | +0.512079 [+0.464561, +0.558711] | 12 / 0 |
| Cross | 0.895571 | 117 | 117 | 0 | 0 | +0.711955 [+0.541489, +0.960532] | 12 / 0 |
| Pooled add | 0.950527 | 96 | 96 | 0 | 0 | +0.766911 [+0.658176, +0.897989] | 12 / 0 |
| Pooled squares | 1.102942 | 97 | 97 | 0 | 0 | +0.919326 [+0.804279, +1.047249] | 12 / 0 |
| Pooled pair | 1.094692 | 104 | 104 | 0 | 0 | +0.911075 [+0.751179, +1.098110] | 12 / 0 |

## Changing names while keeping the archive fixed

One changed name flips the correct token. Two changed names preserve it. A changed greedy answer can still be wrong. Both correct requires the two endpoints of an edge to be predicted correctly.

| Readout | Fixed question /48 | Fixed archive /48 | One changed /192 | Both correct /192 | Two changed /96 | Both correct /96 | Median absolute margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| Add | 0 | 0 | 0 | 0 | 0 | 48 | 3.48747 |
| Squares | 0 | 0 | 64 | 32 | 56 | 20 | 0.0241588 |
| Aligned | 36 | 34 | 164 | 163 | 15 | 81 | 3.25243 |
| Shifted | 0 | 0 | 0 | 0 | 0 | 48 | 9.06069e-09 |
| Cross | 0 | 11 | 116 | 79 | 37 | 40 | 1.20413 |
| Pooled add | 0 | 0 | 72 | 36 | 56 | 20 | 1.08718 |
| Pooled squares | 0 | 0 | 34 | 18 | 19 | 39 | 1.66505 |
| Pooled pair | 0 | 3 | 58 | 37 | 24 | 40 | 1.86408 |

## Fitting and two-record comparisons

Scalars count all fitted classifier coefficients including intercepts. They exclude the fixed reader and preprocessing. Each length reuses the same 24 question families. Counts give greedy correctness over 96 questions and complete quartets over 24.

| Readout | Scalars | Fit NLL | 640 NLL | Correct | Complete | 1,280 NLL | Correct | Complete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Add | 1,632 | 1.855734 | 1.964474 | 48 | 0 | 1.964474 | 48 | 0 |
| Squares | 24,672 | 0.695752 | 0.695843 | 48 | 0 | 0.695843 | 48 | 0 |
| Aligned | 24,672 | 0.136606 | 0.223564 | 88 | 18 | 0.223564 | 88 | 18 |
| Shifted | 24,672 | 0.695637 | 0.695646 | 48 | 0 | 0.695646 | 48 | 0 |
| Cross | 24,672 | 0.940141 | 0.872734 | 57 | 1 | 0.872734 | 57 | 1 |
| Pooled add | 1,632 | 1.046887 | 1.272745 | 49 | 0 | 1.272723 | 49 | 0 |
| Pooled squares | 24,672 | 1.191622 | 1.289788 | 49 | 0 | 1.289750 | 49 | 0 |
| Pooled pair | 24,672 | 1.244176 | 1.083371 | 54 | 0 | 1.083180 | 54 | 0 |

The intervals use 10,000 paired draws of whole layouts with one training seed. The [full record](result.json) includes two-record contrasts and margins. The pinned private features and scores reproduce the original template. The table checks aggregate arithmetic only. A fixed-slot advantage can come from a shortcut. New layouts, different slots and unfamiliar IDs all require separate checks. Neither the trained decoder nor the 10B-position models were improved here.

Aggregate SHA-256 `12d0e39e799c339aa1256ed103c56eae3d3c3713eb076cd5c4d1136246fcd369`
