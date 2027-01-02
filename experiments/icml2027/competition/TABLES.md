# MAIN-COMPETITION recurrent reranker

Every arm scores 256 targets on each of 64 development documents. Each of the four domains contributes 16 documents and 4,096 targets to the 16,384-target total.

S uses the earlier bounded search with 64 postings. R uses the earlier corrected search with 96 postings. X is the full contextual reader. O reranks once. F reranks twice in a fixed pool. U refreshes the pool for its second update. A uses U's weights for one step. B uses U's weights and keeps the first pool at the second update.

## Reader levels

Loss is in nats per target. Hit rates and hit changes use fractions. Each domain cell gives the loss, hit count and hit rate.

| Arm | NLL | Hits | Hit rate | English | Chinese | math | QA |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S | 2.963880 | 7,586 | 0.463013 | 3.419337 / 1,672 / 0.408203 | 3.607098 / 1,731 / 0.422607 | 2.586022 / 2,058 / 0.502441 | 2.243063 / 2,125 / 0.518799 |
| R | 2.957583 | 7,568 | 0.461914 | 3.412209 / 1,665 / 0.406494 | 3.596086 / 1,725 / 0.421143 | 2.581234 / 2,052 / 0.500977 | 2.240804 / 2,126 / 0.519043 |
| X | 2.640240 | 8,252 | 0.503662 | 3.122638 / 1,777 / 0.433838 | 3.209916 / 1,963 / 0.479248 | 2.322338 / 2,207 / 0.538818 | 1.906066 / 2,305 / 0.562744 |
| O | 2.891168 | 7,839 | 0.478455 | 3.341747 / 1,716 / 0.418945 | 3.509966 / 1,839 / 0.448975 | 2.528064 / 2,087 / 0.509521 | 2.184897 / 2,197 / 0.536377 |
| F | 2.892202 | 7,853 | 0.479309 | 3.344334 / 1,721 / 0.420166 | 3.513557 / 1,836 / 0.448242 | 2.530373 / 2,086 / 0.509277 | 2.180543 / 2,210 / 0.539551 |
| U | 2.886564 | 7,851 | 0.479187 | 3.338317 / 1,723 / 0.420654 | 3.503170 / 1,825 / 0.445557 | 2.526415 / 2,095 / 0.511475 | 2.178352 / 2,208 / 0.539062 |
| A | 3.225066 | 7,072 | 0.431641 | 3.726267 / 1,496 / 0.365234 | 3.907934 / 1,645 / 0.401611 | 2.821272 / 1,913 / 0.467041 | 2.444793 / 2,018 / 0.492676 |
| B | 2.906249 | 7,845 | 0.478821 | 3.373061 / 1,702 / 0.415527 | 3.530462 / 1,829 / 0.446533 | 2.531088 / 2,104 / 0.513672 | 2.190386 / 2,210 / 0.539551 |

## Paired gains

Positive values favor the second arm. Loss gain subtracts the second loss from the first. Hit gain subtracts the first hit fraction from the second. Wins, ties and losses compare document means. Hit gains and losses count individual target changes.

Each family of ten contrasts uses the same 20,000 paired document draws within domains with PCG64 seed 177313. Each metric has its own simultaneous 95% band. Contrasts fixed within every domain are descriptive.

### Loss in nats

The simultaneous critical value is 2.648637.

| Pair | Mean | Simultaneous 95% | Wins / ties / losses | Material gain | English | Chinese | math | QA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S->O | +0.072711 | [+0.052427, +0.092996] | 62 / 0 / 2 | yes | +0.077590 | +0.097132 | +0.057957 | +0.058166 |
| S->F | +0.071678 | [+0.052586, +0.090770] | 61 / 0 / 3 | yes | +0.075003 | +0.093540 | +0.055648 | +0.062521 |
| S->U | +0.077316 | [+0.056516, +0.098117] | 62 / 0 / 2 | yes | +0.081021 | +0.103927 | +0.059606 | +0.064711 |
| O->F | -0.001033 | [-0.004248, +0.002182] | 31 / 0 / 33 | no | -0.002587 | -0.003592 | -0.002309 | +0.004355 |
| O->U | +0.004605 | [+0.001460, +0.007750] | 46 / 0 / 18 | no | +0.003430 | +0.006795 | +0.001649 | +0.006545 |
| F->U | +0.005638 | [+0.002071, +0.009206] | 48 / 0 / 16 | no | +0.006017 | +0.010387 | +0.003958 | +0.002191 |
| A->U | +0.338503 | [+0.296163, +0.380843] | 63 / 0 / 1 | yes | +0.387951 | +0.404764 | +0.294856 | +0.266441 |
| B->U | +0.019686 | [+0.011175, +0.028196] | 48 / 0 / 16 | yes | +0.034744 | +0.027291 | +0.004673 | +0.012034 |
| R->U | +0.071020 | [+0.048979, +0.093061] | 60 / 0 / 4 | yes | +0.073892 | +0.092916 | +0.054818 | +0.062452 |
| X->U | -0.246324 | [-0.289617, -0.203031] | 0 / 0 / 64 | no | -0.215679 | -0.293254 | -0.204078 | -0.272286 |

### Hit fraction

The simultaneous critical value is 2.704718.

| Pair | Mean | Simultaneous 95% | Wins / ties / losses | Hit gains / losses | English | Chinese | math | QA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S->O | +0.015442 | [+0.007646, +0.023238] | 42 / 8 / 14 | 593 / 340 | +0.010742 | +0.026367 | +0.007080 | +0.017578 |
| S->F | +0.016296 | [+0.008789, +0.023804] | 45 / 4 / 15 | 593 / 326 | +0.011963 | +0.025635 | +0.006836 | +0.020752 |
| S->U | +0.016174 | [+0.008265, +0.024084] | 45 / 4 / 15 | 583 / 318 | +0.012451 | +0.022949 | +0.009033 | +0.020264 |
| O->F | +0.000854 | [-0.001565, +0.003274] | 27 / 16 / 21 | 123 / 109 | +0.001221 | -0.000732 | -0.000244 | +0.003174 |
| O->U | +0.000732 | [-0.002297, +0.003762] | 31 / 9 / 24 | 146 / 134 | +0.001709 | -0.003418 | +0.001953 | +0.002686 |
| F->U | -0.000122 | [-0.002668, +0.002424] | 25 / 11 / 28 | 122 / 124 | +0.000488 | -0.002686 | +0.002197 | -0.000488 |
| A->U | +0.047546 | [+0.038700, +0.056393] | 61 / 1 / 2 | 1,307 / 528 | +0.055420 | +0.043945 | +0.044434 | +0.046387 |
| B->U | +0.000366 | [-0.002478, +0.003211] | 30 / 9 / 25 | 156 / 150 | +0.005127 | -0.000977 | -0.002197 | -0.000488 |
| R->U | +0.017273 | [+0.009644, +0.024902] | 48 / 2 / 14 | 612 / 329 | +0.014160 | +0.024414 | +0.010498 | +0.020020 |
| X->U | -0.024475 | [-0.032635, -0.016315] | 7 / 2 / 55 | 475 / 876 | -0.013184 | -0.033691 | -0.027344 | -0.023682 |

## Development decisions

A material gain requires a mean loss reduction of at least 0.01 nat, an informative loss contrast with a simultaneous lower limit above zero, and no resolved hit harm. A hit upper limit below zero blocks the gain unless the hit contrast is descriptive. Descriptive results alone cannot establish a benefit. Decisions use unrounded values.

| Decision | Required material gains | Met |
| --- | --- | --- |
| Prioritize refresh | S->U, O->U, F->U, B->U, A->U | no |
| One-step fallback eligible | S->O | yes |
| Fixed pool over S | S->F | yes |
| Refresh over R | R->U | yes |

The intervals describe document variation on this development panel. This screen cannot establish equivalence, generalization across training seeds or a serving cost advantage.
