# Bounded address search on the F2 development panel

All readers use the same 64 documents and 16,384 accepted targets. Loss is in nats per target. L uses lexical postings. S adds one semantic search. F adds a second search using the original address. R updates that address with feedback. The neural second query remains enabled in every arm.

## Registered loss comparisons

Positive differences favor the reader on the right. F − R is the primary comparison. R − contextual measures the loss gap to the full external reference.

| Contrast | Mean | Bootstrap SD | Pointwise 95% | Joint 95% |
| --- | --- | --- | --- | --- |
| native − R | 0.522260 | 0.063401 | [0.402082, 0.650336] | [0.354895, 0.689625] |
| calibrated − R | 0.083377 | 0.013478 | [0.056427, 0.109714] | [0.047797, 0.118956] |
| L − S | 0.041781 | 0.006012 | [0.030437, 0.054021] | [0.025911, 0.057652] |
| S − F | 0.005979 | 0.002067 | [0.001939, 0.010075] | [0.000523, 0.011434] |
| S − R | 0.006297 | 0.002059 | [0.002359, 0.010373] | [0.000863, 0.011731] |
| F − R | 0.000318 | 0.001551 | [-0.002748, 0.003334] | [-0.003776, 0.004412] |
| R − contextual | 0.317344 | 0.022654 | [0.275640, 0.363977] | [0.257542, 0.377146] |

| Contrast | English | Chinese | math | QA |
| --- | --- | --- | --- | --- |
| native − R | 0.376169 | 0.833085 | 0.392790 | 0.486997 |
| calibrated − R | 0.032913 | 0.059983 | 0.091424 | 0.149186 |
| L − S | 0.014439 | 0.065680 | 0.042687 | 0.044319 |
| S − F | 0.001100 | 0.011542 | 0.005805 | 0.005469 |
| S − R | 0.007128 | 0.011011 | 0.004788 | 0.002260 |
| F − R | 0.006029 | -0.000530 | -0.001017 | -0.003209 |
| R − contextual | 0.289571 | 0.386170 | 0.258896 | 0.334737 |

One family covers all seven contrasts. The 20,000 paired bootstrap draws use NumPy PCG64 seed 177313, resampling 16 documents within each domain. The joint critical value is 2.639777. Fixed effects cannot pass directional checks. The checks use unrounded results.

| Contrast | Criterion | Result |
| --- | --- | --- |
| F − R | Mean ≥ 0.002 and joint lower bound > 0 | fail |
| calibrated − R | Mean ≥ 0.01 and joint lower bound > 0 | pass |
| R − contextual | Joint upper bound < 0.05 | fail |

## Reader losses and greedy next-token results

A win corrects a native miss. A regression loses a native hit. Both counts use the same targets as the reader in that row. Changes are percentage points relative to native. Subsets are descriptive and can overlap. Unsupported means the target received no listed correction, including reserved targets. An em dash marks an empty subset.

| Reader | Targets | NLL | Hits | Top one % | Wins | Regressions | Change (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| native | 16384 | 3.479843 | 6361 | 38.8245 | 0 | 0 | 0.0000 |
| calibrated | 16384 | 3.040960 | 7539 | 46.0144 | 1654 | 476 | 7.1899 |
| contextual | 16384 | 2.640240 | 8252 | 50.3662 | 2450 | 559 | 11.5417 |
| L | 16384 | 3.005661 | 7510 | 45.8374 | 1586 | 437 | 7.0129 |
| S | 16384 | 2.963880 | 7586 | 46.3013 | 1692 | 467 | 7.4768 |
| F | 16384 | 2.957901 | 7579 | 46.2585 | 1669 | 451 | 7.4341 |
| R | 16384 | 2.957583 | 7568 | 46.1914 | 1659 | 452 | 7.3669 |

| Reader | Subset | Targets | NLL | Hits | Top one % | Wins | Regressions | Change (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L | repeated | 15144 | 2.614957 | 7438 | 49.1152 | 1585 | 425 | 7.6598 |
| L | reserved | 89 | 5.141478 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| L | unsupported | 3510 | 8.085513 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| S | repeated | 15144 | 2.564581 | 7510 | 49.5906 | 1691 | 459 | 8.1352 |
| S | reserved | 89 | 5.262308 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| S | unsupported | 3207 | 8.243704 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| F | repeated | 15144 | 2.555591 | 7503 | 49.5444 | 1668 | 443 | 8.0890 |
| F | reserved | 89 | 5.301248 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| F | unsupported | 3044 | 8.316562 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| R | repeated | 15144 | 2.555360 | 7492 | 49.4717 | 1658 | 444 | 8.0164 |
| R | reserved | 89 | 5.297218 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| R | unsupported | 3033 | 8.327487 | 0 | 0.0000 | 0 | 0 | 0.0000 |

<details>
<summary>English results</summary>

| Reader | Targets | NLL | Hits | Top one % | Wins | Regressions | Change (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| native | 4096 | 3.788378 | 1489 | 36.3525 | 0 | 0 | 0.0000 |
| calibrated | 4096 | 3.445122 | 1664 | 40.6250 | 242 | 67 | 4.2725 |
| contextual | 4096 | 3.122638 | 1777 | 43.3838 | 413 | 125 | 7.0312 |
| L | 4096 | 3.433776 | 1667 | 40.6982 | 276 | 98 | 4.3457 |
| S | 4096 | 3.419337 | 1672 | 40.8203 | 296 | 113 | 4.4678 |
| F | 4096 | 3.418237 | 1661 | 40.5518 | 283 | 111 | 4.1992 |
| R | 4096 | 3.412209 | 1665 | 40.6494 | 288 | 112 | 4.2969 |

| Reader | Subset | Targets | NLL | Hits | Top one % | Wins | Regressions | Change (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L | repeated | 3696 | 2.931039 | 1650 | 44.6429 | 276 | 97 | 4.8431 |
| L | reserved | 23 | 5.142265 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| L | unsupported | 1081 | 8.045835 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| S | repeated | 3696 | 2.909021 | 1654 | 44.7511 | 296 | 113 | 4.9513 |
| S | reserved | 23 | 5.244510 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| S | unsupported | 1024 | 8.153283 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| F | repeated | 3696 | 2.904722 | 1643 | 44.4535 | 283 | 111 | 4.6537 |
| F | reserved | 23 | 5.294031 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| F | unsupported | 987 | 8.224304 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| R | repeated | 3696 | 2.897996 | 1647 | 44.5617 | 288 | 112 | 4.7619 |
| R | reserved | 23 | 5.280204 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| R | unsupported | 977 | 8.226069 | 0 | 0.0000 | 0 | 0 | 0.0000 |

</details>

<details>
<summary>Chinese results</summary>

| Reader | Targets | NLL | Hits | Top one % | Wins | Regressions | Change (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| native | 4096 | 4.429172 | 1267 | 30.9326 | 0 | 0 | 0.0000 |
| calibrated | 4096 | 3.656069 | 1789 | 43.6768 | 598 | 76 | 12.7441 |
| contextual | 4096 | 3.209916 | 1963 | 47.9248 | 803 | 107 | 16.9922 |
| L | 4096 | 3.672778 | 1721 | 42.0166 | 516 | 62 | 11.0840 |
| S | 4096 | 3.607098 | 1731 | 42.2607 | 545 | 81 | 11.3281 |
| F | 4096 | 3.595556 | 1728 | 42.1875 | 539 | 78 | 11.2549 |
| R | 4096 | 3.596086 | 1725 | 42.1143 | 535 | 77 | 11.1816 |

| Reader | Subset | Targets | NLL | Hits | Top one % | Wins | Regressions | Change (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L | repeated | 3707 | 3.125512 | 1714 | 46.2368 | 515 | 59 | 12.3011 |
| L | reserved | 21 | 5.224516 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| L | unsupported | 1192 | 8.459479 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| S | repeated | 3707 | 3.045534 | 1724 | 46.5066 | 544 | 78 | 12.5708 |
| S | reserved | 21 | 5.366754 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| S | unsupported | 1093 | 8.627347 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| F | repeated | 3707 | 3.029330 | 1721 | 46.4257 | 538 | 75 | 12.4899 |
| F | reserved | 21 | 5.414526 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| F | unsupported | 1033 | 8.716529 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| R | repeated | 3707 | 3.030080 | 1718 | 46.3448 | 534 | 74 | 12.4090 |
| R | reserved | 21 | 5.414104 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| R | unsupported | 1031 | 8.721027 | 0 | 0.0000 | 0 | 0 | 0.0000 |

</details>

<details>
<summary>math results</summary>

| Reader | Targets | NLL | Hits | Top one % | Wins | Regressions | Change (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| native | 4096 | 2.974024 | 1802 | 43.9941 | 0 | 0 | 0.0000 |
| calibrated | 4096 | 2.672658 | 2023 | 49.3896 | 394 | 173 | 5.3955 |
| contextual | 4096 | 2.322338 | 2207 | 53.8818 | 571 | 166 | 9.8877 |
| L | 4096 | 2.628709 | 2021 | 49.3408 | 353 | 134 | 5.3467 |
| S | 4096 | 2.586022 | 2058 | 50.2441 | 388 | 132 | 6.2500 |
| F | 4096 | 2.580217 | 2059 | 50.2686 | 387 | 130 | 6.2744 |
| R | 4096 | 2.581234 | 2052 | 50.0977 | 380 | 130 | 6.1035 |

| Reader | Subset | Targets | NLL | Hits | Top one % | Wins | Regressions | Change (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L | repeated | 3777 | 2.292756 | 1983 | 52.5020 | 353 | 130 | 5.9042 |
| L | reserved | 17 | 4.944797 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| L | unsupported | 699 | 7.899070 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| S | repeated | 3777 | 2.242050 | 2018 | 53.4286 | 388 | 130 | 6.8308 |
| S | reserved | 17 | 5.076201 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| S | unsupported | 632 | 8.060340 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| F | repeated | 3777 | 2.233019 | 2019 | 53.4551 | 387 | 128 | 6.8573 |
| F | reserved | 17 | 5.101624 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| F | unsupported | 599 | 8.120311 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| R | repeated | 3777 | 2.234346 | 2012 | 53.2698 | 380 | 128 | 6.6720 |
| R | reserved | 17 | 5.110014 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| R | unsupported | 600 | 8.122987 | 0 | 0.0000 | 0 | 0 | 0.0000 |

</details>

<details>
<summary>QA results</summary>

| Reader | Targets | NLL | Hits | Top one % | Wins | Regressions | Change (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| native | 4096 | 2.727801 | 1803 | 44.0186 | 0 | 0 | 0.0000 |
| calibrated | 4096 | 2.389990 | 2063 | 50.3662 | 420 | 160 | 6.3477 |
| contextual | 4096 | 1.906066 | 2305 | 56.2744 | 663 | 161 | 12.2559 |
| L | 4096 | 2.287383 | 2101 | 51.2939 | 441 | 143 | 7.2754 |
| S | 4096 | 2.243063 | 2125 | 51.8799 | 463 | 141 | 7.8613 |
| F | 4096 | 2.237595 | 2131 | 52.0264 | 460 | 132 | 8.0078 |
| R | 4096 | 2.240804 | 2126 | 51.9043 | 456 | 133 | 7.8857 |

| Reader | Subset | Targets | NLL | Hits | Top one % | Wins | Regressions | Change (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L | repeated | 3964 | 2.149791 | 2091 | 52.7497 | 441 | 139 | 7.6186 |
| L | reserved | 28 | 5.197966 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| L | unsupported | 538 | 7.578912 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| S | repeated | 3964 | 2.100973 | 2114 | 53.3300 | 463 | 138 | 8.1988 |
| S | reserved | 28 | 5.311587 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| S | unsupported | 458 | 7.783342 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| F | repeated | 3964 | 2.094393 | 2120 | 53.4813 | 460 | 129 | 8.3502 |
| F | reserved | 28 | 5.343416 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| F | unsupported | 425 | 7.835261 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| R | repeated | 3964 | 2.097819 | 2115 | 53.3552 | 456 | 130 | 8.2240 |
| R | reserved | 28 | 5.337188 | 0 | 0.0000 | 0 | 0 | 0.0000 |
| R | unsupported | 425 | 7.894657 | 0 | 0.0000 | 0 | 0 | 0.0000 |

</details>

These results concern one training seed on familiar 16K development documents. Loss differences alone cannot establish serving cost, precise retrieval at distance, training gains or a benefit from changing the neural architecture.
