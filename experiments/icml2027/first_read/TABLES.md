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

## H1 and H2 · descriptive

Positive loss differences favor using the reader on the right. Extra gain compares the long and short differences. All losses are nats per target.

| Copy | Input | One | Live | Off | One − Live | One − Off | Off − Live |
|---|---|---:|---:|---:|---:|---:|---:|
| On | 4K | 3.820167 | 3.903516 | 3.903623 | -0.083349 [-0.096559, -0.070932] | -0.083456 [-0.096647, -0.071043] | +0.000107 [-0.000036, +0.000257] |
| On | 16K | 3.826634 | 3.909654 | 3.909515 | -0.083021 [-0.096424, -0.070474] | -0.082881 [-0.096309, -0.070336] | -0.000140 [-0.000304, +0.000023] |
| On | Extra gain | — | — | — | +0.000328 [-0.002288, +0.002886] | +0.000575 [-0.002069, +0.003141] | -0.000247 [-0.000471, -0.000022] |
| Off | 4K | 3.959761 | 4.054615 | 4.054751 | -0.094854 [-0.109998, -0.080262] | -0.094990 [-0.110160, -0.080439] | +0.000136 [-0.000020, +0.000299] |
| Off | 16K | 3.971036 | 4.064753 | 4.064617 | -0.093717 [-0.108397, -0.079482] | -0.093581 [-0.108253, -0.079329] | -0.000135 [-0.000309, +0.000035] |
| Off | Extra gain | — | — | — | +0.001137 [-0.001367, +0.003695] | +0.001408 [-0.001092, +0.003966] | -0.000272 [-0.000517, -0.000029] |

With a single read in each model, the 16K reduction was -2.1659% (lower bound -2.5451%). Removing the correction changed loss by -0.0036% (upper bound +0.0006%).

Native H1 CPU minus training GPU loss in nats per target. 4K mean -0.0001434, largest absolute difference 0.0049734. 16K mean -0.0000169, largest absolute difference 0.0068765.
