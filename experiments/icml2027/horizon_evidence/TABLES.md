# Three horizons from one continuation lookup

[Registration](DESIGN.md) · [Aggregate](result.json) · [Methods](README.md)

The final mixture scored **4.201022 nats per target**. The distant-content test failed. The adaptation test failed. The combined test failed.

Positive gains favor the final mixture on the intact 4K neural base. Each control uses the same 256 targets on each of 40 constructed development histories. The two neural controls have no additional continuation index.

| Reference | NLL | Gain | Paired 95% | Family 95% | Joint 95% |
|---|---:|---:|---:|---:|---:|
| truncated | 4.296045 | +0.095024 | [-0.000161, +0.283424] | [-0.093555, +0.283603] | [-0.094754, +0.284802] |
| exchanged | 4.283539 | +0.082517 | [-0.024479, +0.280562] | [-0.106062, +0.271096] | [-0.107261, +0.272295] |
| local | 4.316198 | +0.115176 | [+0.004608, +0.307745] | [-0.072370, +0.302723] | [-0.074601, +0.304954] |
| buffer | 4.302706 | +0.101684 | [+0.004683, +0.290568] | [-0.085862, +0.289230] | [-0.088094, +0.291462] |
| full | 4.208736 | +0.007714 | [+0.003750, +0.012517] | [-0.179832, +0.195260] | [-0.182063, +0.197492] |
| equal | 4.221393 | +0.020371 | [-0.000596, +0.059140] | [-0.167175, +0.207917] | [-0.169406, +0.210149] |
| global | 4.200811 | -0.000210 | [-0.000381, -0.000069] | [-0.187756, +0.187336] | [-0.189988, +0.189568] |
| conditional | 4.201332 | +0.000310 | [+0.000098, +0.000572] | — | — |
| neural_short | 4.448876 | +0.247855 | [+0.081998, +0.488818] | — | — |
| neural_long | 4.460985 | +0.259963 | [+0.112195, +0.464286] | — | — |

## Sensitivity by reciprocal pair

Each pair contributes both directions. The final column omits up to three of the largest positive pair effects. Language means receive equal weight.

| Reference | English | Chinese | + / − / tie | Median | Removed | Remaining mean |
|---|---:|---:|---:|---:|---:|---:|
| truncated | +0.188479 | +0.001569 | 6 / 13 / 1 | -0.000008 | 3 | -0.000200 |
| exchanged | +0.185259 | -0.020225 | 7 / 13 / 0 | -0.000050 | 3 | -0.013452 |
| local | +0.223175 | +0.007177 | 5 / 15 / 0 | -0.001587 | 3 | +0.003013 |
| buffer | +0.198335 | +0.005033 | 18 / 2 / 0 | +0.003050 | 3 | +0.004953 |
| full | +0.011021 | +0.004407 | 18 / 2 / 0 | +0.003221 | 3 | +0.004215 |
| equal | +0.040828 | -0.000085 | 12 / 8 / 0 | +0.000250 | 3 | -0.000340 |
| global | -0.000289 | -0.000131 | 6 / 10 / 4 | -0.000000 | 3 | -0.000256 |
| conditional | +0.000423 | +0.000198 | 10 / 6 / 4 | +0.000000 | 3 | +0.000099 |
| neural_short | +0.356992 | +0.138718 | 18 / 2 / 0 | +0.045748 | 3 | +0.078586 |
| neural_long | +0.348298 | +0.171629 | 20 / 0 / 0 | +0.089653 | 3 | +0.112003 |

## Worst cumulative loss increase

For each history view, compare its own final mixture against each of its three children and the 4K neural reader. Values are cumulative nats. A positive increase favors the reference. Regressions count 256-target suffixes with an increase above 2e-9 nats.

| History | Reference | Worst prefix | Worst complete suffix | Regressions /40 |
|---|---|---:|---:|---:|
| intact | local | +1.494125 | +1.494125 | 31 |
| intact | buffer | +1.303680 | +1.281195 | 7 |
| intact | full | +1.504029 | +1.503967 | 7 |
| intact | neural | +0.693141 | +0.693141 | 10 |
| truncated | local | +1.486488 | +1.486488 | 32 |
| truncated | buffer | +0.730869 | +0.730869 | 5 |
| truncated | full | +0.730869 | +0.730869 | 5 |
| truncated | neural | +0.693142 | +0.693142 | 11 |
| exchanged | local | +1.490613 | +1.490613 | 31 |
| exchanged | buffer | +1.240215 | +1.018549 | 6 |
| exchanged | full | +1.686377 | +1.686067 | 7 |
| exchanged | neural | +0.693142 | +0.693142 | 10 |

## Longest match by lookup

| History | Empty | 4–7 | 8–15 | 16 |
|---|---:|---:|---:|---:|
| intact | 8390 | 1289 | 215 | 346 |
| truncated | 8773 | 1144 | 213 | 110 |
| exchanged | 8609 | 1271 | 230 | 130 |

The original neural and sparse results reproduced. The maximum absolute loss difference from an independent cumulative calculation was 3.55e-15 nats. The same 20 pairs informed the design. The 10,000 stratified paired resamples describe a single training seed on these histories.
