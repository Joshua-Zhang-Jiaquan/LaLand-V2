# One query at inference after training with one or two

[Protocol and definitions](DESIGN.md) · [Intervention](../endpoint_correction/README.md)

## F1 and F2 · primary

Positive loss differences favor using the reader on the right. Extra gain compares the long and short differences. All losses are nats per target.

| Copy | Input | One | Live | Off | One − Live | One − Off | Off − Live |
|---|---|---:|---:|---:|---:|---:|---:|
| On | 4K | 3.691630 | 3.676740 | 3.676676 | +0.014890 [+0.008182, +0.021560] | +0.014953 [+0.008226, +0.021662] | -0.000064 [-0.000234, +0.000109] |
| On | 16K | 3.690513 | 3.675814 | 3.675709 | +0.014699 [+0.008040, +0.021375] | +0.014804 [+0.008191, +0.021479] | -0.000105 [-0.000282, +0.000071] |
| On | Extra gain | — | — | — | -0.000190 [-0.001937, +0.001501] | -0.000149 [-0.001864, +0.001529] | -0.000041 [-0.000280, +0.000191] |
| Off | 4K | 3.825319 | 3.799997 | 3.799899 | +0.025322 [+0.015704, +0.036894] | +0.025420 [+0.015798, +0.037012] | -0.000098 [-0.000285, +0.000090] |
| Off | 16K | 3.827290 | 3.803585 | 3.803488 | +0.023705 [+0.015211, +0.032772] | +0.023802 [+0.015345, +0.032867] | -0.000097 [-0.000281, +0.000089] |
| Off | Extra gain | — | — | — | -0.001617 [-0.005147, +0.000940] | -0.001618 [-0.005144, +0.000934] | +0.000001 [-0.000260, +0.000253] |

With a single read in each model, the 16K reduction was +0.4011% (lower bound +0.2236%). Removing the correction changed loss by -0.0029% (upper bound +0.0019%).
Both exploratory conditions passed.

Native F1 CPU minus training GPU loss in nats per target. 4K mean -0.0000726, largest absolute difference 0.0046620. 16K mean -0.0001709, largest absolute difference 0.0108299.
