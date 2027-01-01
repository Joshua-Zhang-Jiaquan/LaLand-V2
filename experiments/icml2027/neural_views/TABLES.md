# How frozen P2 readouts respond to changes in the retrieved pages

[Design](DESIGN.md) · [Reproduction](README.md) · [Aggregate](result.json)

On the primary replica layouts, aligned loss under different shifts minus loss under a common shift was **+1.07116 [+0.98917, +1.14976] nats per answer**. The lower limit is positive, meeting the registered criterion for sensitivity to offsets.

## Within the aligned readout

Positive means the first view had higher loss. Each comparison pairs the same 12 layouts. Signs count positive and negative layout differences. Near counts absolute differences up to 1e-12 and can overlap either sign.

| Namespace | First − second | Mean difference [95%] | Layouts + / − / near |
|---|---|---:|---:|
| replica | split − common | +1.07116 [+0.98917, +1.14976] | 12 / 0 / 0 |
| replica | unseen − fresh | +0.135987 [+0.118576, +0.152555] | 12 / 0 / 0 |
| replica | distractors − fresh | +0.346837 [+0.181231, +0.524] | 9 / 3 / 0 |
| reused | split − common | +1.07909 [+1.01582, +1.16083] | 12 / 0 / 0 |
| reused | unseen − fresh | +0.144494 [+0.113737, +0.175457] | 12 / 0 / 0 |
| reused | distractors − fresh | +0.216127 [+0.105028, +0.328077] | 10 / 2 / 0 |

Fresh uses the original last slot. Common moves both values together. Split moves them to different slots. Unseen changes the value IDs. Distractors adds familiar IDs elsewhere on each page.

## Aligned performance and pooled comparison

Greedy chooses among all 96 tokens. Majority requires more than 96 correct. The NLL check requires loss strictly below ln(2), the loss of splitting mass equally between two answers. Positive pooled pair minus aligned favors aligned. Beating pooled alone cannot establish transfer if either check fails.

| Namespace | View | NLL | Greedy /192 | Complete /12 | Majority | Below ln(2) | Pooled pair − aligned [95%] | Layouts + / − / near |
|---|---|---:|---:|---:|---|---|---:|---:|
| replica | fresh | 0.194661 | 178 | 3 | yes | yes | +0.87202 [+0.707796, +1.049] | 12 / 0 / 0 |
| replica | common | 0.191481 | 178 | 3 | yes | yes | +0.876835 [+0.716074, +1.05155] | 12 / 0 / 0 |
| replica | split | 1.262645 | 96 | 0 | no | no | -0.194741 [-0.35795, -0.0351617] | 4 / 8 / 0 |
| replica | unseen | 0.330647 | 171 | 0 | yes | yes | +0.829074 [+0.655555, +1.01066] | 12 / 0 / 0 |
| replica | distractors | 0.541498 | 146 | 1 | yes | yes | +0.429553 [+0.237717, +0.627884] | 10 / 2 / 0 |
| reused | fresh | 0.216107 | 172 | 2 | yes | yes | +0.8598 [+0.680359, +1.04957] | 12 / 0 / 0 |
| reused | common | 0.214555 | 172 | 2 | yes | yes | +0.861698 [+0.683313, +1.05128] | 12 / 0 / 0 |
| reused | split | 1.293644 | 96 | 0 | no | no | -0.217264 [-0.420792, -0.00524376] | 4 / 8 / 0 |
| reused | unseen | 0.360601 | 156 | 2 | yes | yes | +0.767751 [+0.587611, +0.956043] | 12 / 0 / 0 |
| reused | distractors | 0.432234 | 149 | 1 | yes | yes | +0.629734 [+0.492289, +0.762908] | 12 / 0 / 0 |

<details>
<summary>Replica · All eight heads and name changes</summary>

Strict counts rows where the target logit beats the other answer token. Near counts absolute two-answer margins up to 1e-12. Complete requires every one of 16 answers in a layout to be correct. The strict and greedy tests use different criteria.

| View | Head | NLL | Greedy /192 | Strict /192 | Near | Complete /12 | Strict 4×4 /12 | Head − aligned [95%] | Layouts + / − / near |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fresh | aligned | 0.194661 | 178 | 178 | 0 | 3 | 3 | reference | — |
| fresh | add | 1.939279 | 96 | 96 | 0 | 0 | 0 | +1.74462 [+1.54679, +1.94738] | 12 / 0 / 0 |
| fresh | squares | 0.695787 | 96 | 96 | 0 | 0 | 0 | +0.501126 [+0.447395, +0.549735] | 12 / 0 / 0 |
| fresh | shifted | 0.695877 | 96 | 96 | 0 | 0 | 0 | +0.501216 [+0.447658, +0.549776] | 12 / 0 / 0 |
| fresh | cross | 1.020813 | 109 | 109 | 0 | 0 | 0 | +0.826152 [+0.708385, +0.942444] | 12 / 0 / 0 |
| fresh | pooled add | 1.331365 | 96 | 96 | 0 | 0 | 0 | +1.1367 [+0.934897, +1.35461] | 12 / 0 / 0 |
| fresh | pooled squares | 1.299090 | 97 | 97 | 0 | 0 | 0 | +1.10443 [+0.86162, +1.38679] | 12 / 0 / 0 |
| fresh | pooled pair | 1.066680 | 117 | 117 | 0 | 0 | 0 | +0.87202 [+0.707796, +1.049] | 12 / 0 / 0 |
| common | aligned | 0.191481 | 178 | 178 | 0 | 3 | 3 | reference | — |
| common | add | 1.940432 | 96 | 96 | 0 | 0 | 0 | +1.74895 [+1.55035, +1.95147] | 12 / 0 / 0 |
| common | squares | 0.695786 | 96 | 96 | 0 | 0 | 0 | +0.504305 [+0.451777, +0.551917] | 12 / 0 / 0 |
| common | shifted | 0.695762 | 96 | 96 | 0 | 0 | 0 | +0.504281 [+0.451951, +0.551701] | 12 / 0 / 0 |
| common | cross | 1.020533 | 109 | 109 | 0 | 0 | 0 | +0.829052 [+0.71198, +0.944006] | 12 / 0 / 0 |
| common | pooled add | 1.329658 | 96 | 96 | 0 | 0 | 0 | +1.13818 [+0.937075, +1.35474] | 12 / 0 / 0 |
| common | pooled squares | 1.298880 | 97 | 97 | 0 | 0 | 0 | +1.1074 [+0.86478, +1.38891] | 12 / 0 / 0 |
| common | pooled pair | 1.068316 | 117 | 117 | 0 | 0 | 0 | +0.876835 [+0.716074, +1.05155] | 12 / 0 / 0 |
| split | aligned | 1.262645 | 96 | 96 | 0 | 0 | 0 | reference | — |
| split | add | 1.939590 | 96 | 96 | 0 | 0 | 0 | +0.676944 [+0.500845, +0.875282] | 12 / 0 / 0 |
| split | squares | 0.695786 | 96 | 96 | 0 | 0 | 0 | -0.566859 [-0.675131, -0.456513] | 0 / 12 / 0 |
| split | shifted | 0.695811 | 96 | 96 | 0 | 0 | 0 | -0.566834 [-0.67492, -0.456706] | 0 / 12 / 0 |
| split | cross | 1.020727 | 109 | 109 | 0 | 0 | 0 | -0.241919 [-0.37638, -0.115111] | 3 / 9 / 0 |
| split | pooled add | 1.332651 | 96 | 96 | 0 | 0 | 0 | +0.0700055 [-0.105416, +0.265941] | 6 / 6 / 0 |
| split | pooled squares | 1.298353 | 97 | 97 | 0 | 0 | 0 | +0.0357074 [-0.226797, +0.34421] | 6 / 6 / 0 |
| split | pooled pair | 1.067905 | 117 | 117 | 0 | 0 | 0 | -0.194741 [-0.35795, -0.0351617] | 4 / 8 / 0 |
| unseen | aligned | 0.330647 | 171 | 171 | 0 | 0 | 0 | reference | — |
| unseen | add | 1.803393 | 94 | 94 | 0 | 0 | 0 | +1.47275 [+1.28704, +1.67068] | 12 / 0 / 0 |
| unseen | squares | 0.695932 | 95 | 95 | 0 | 0 | 0 | +0.365285 [+0.300569, +0.425988] | 12 / 0 / 0 |
| unseen | shifted | 0.695894 | 96 | 96 | 0 | 0 | 0 | +0.365246 [+0.300583, +0.425931] | 12 / 0 / 0 |
| unseen | cross | 1.061035 | 108 | 108 | 0 | 0 | 0 | +0.730388 [+0.607982, +0.856107] | 12 / 0 / 0 |
| unseen | pooled add | 1.450840 | 98 | 98 | 0 | 0 | 0 | +1.12019 [+0.899239, +1.34432] | 12 / 0 / 0 |
| unseen | pooled squares | 1.254895 | 96 | 96 | 0 | 0 | 0 | +0.924248 [+0.688323, +1.20251] | 12 / 0 / 0 |
| unseen | pooled pair | 1.159721 | 102 | 102 | 0 | 0 | 0 | +0.829074 [+0.655555, +1.01066] | 12 / 0 / 0 |
| distractors | aligned | 0.541498 | 146 | 146 | 0 | 1 | 1 | reference | — |
| distractors | add | 1.594818 | 97 | 97 | 0 | 0 | 0 | +1.05332 [+0.866946, +1.20337] | 12 / 0 / 0 |
| distractors | squares | 0.695483 | 96 | 96 | 0 | 0 | 0 | +0.153985 [-0.00679474, +0.303568] | 9 / 3 / 0 |
| distractors | shifted | 0.695717 | 96 | 96 | 0 | 0 | 0 | +0.154219 [-0.00669072, +0.303719] | 9 / 3 / 0 |
| distractors | cross | 1.035049 | 106 | 106 | 0 | 0 | 0 | +0.493551 [+0.2727, +0.728741] | 11 / 1 / 0 |
| distractors | pooled add | 1.820572 | 96 | 96 | 0 | 0 | 0 | +1.27907 [+1.04468, +1.50269] | 12 / 0 / 0 |
| distractors | pooled squares | 1.211081 | 93 | 93 | 0 | 0 | 0 | +0.669583 [+0.406123, +0.928507] | 11 / 1 / 0 |
| distractors | pooled pair | 0.971051 | 112 | 112 | 0 | 0 | 0 | +0.429553 [+0.237717, +0.627884] | 10 / 2 / 0 |

At a fixed question or archive, success requires all four answers. On a fixed archive, changing one queried name flips the target and changing two preserves it. A flip counts a changed greedy answer. Both requires both endpoints correct. Edges overlap.

| View | Head | Question /48 | Archive /48 | One name flips /192 | Both /192 | Two names flips /96 | Both /96 | Median absolute margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fresh | aligned | 38 | 34 | 164 | 164 | 14 | 82 | 3.29829 |
| fresh | add | 0 | 0 | 8 | 4 | 4 | 46 | 3.81104 |
| fresh | squares | 0 | 0 | 64 | 32 | 52 | 22 | 0.0212304 |
| fresh | shifted | 0 | 0 | 0 | 0 | 0 | 48 | 9.81378e-09 |
| fresh | cross | 3 | 8 | 108 | 67 | 45 | 32 | 1.73109 |
| fresh | pooled add | 0 | 0 | 62 | 31 | 50 | 23 | 2.02802 |
| fresh | pooled squares | 0 | 0 | 44 | 23 | 29 | 34 | 1.80928 |
| fresh | pooled pair | 2 | 5 | 66 | 54 | 29 | 44 | 1.79677 |
| common | aligned | 38 | 34 | 164 | 164 | 14 | 82 | 3.27507 |
| common | add | 0 | 0 | 8 | 4 | 4 | 46 | 3.81833 |
| common | squares | 0 | 0 | 64 | 32 | 52 | 22 | 0.0211993 |
| common | shifted | 0 | 0 | 0 | 0 | 0 | 48 | 1.10493e-08 |
| common | cross | 3 | 8 | 108 | 67 | 45 | 32 | 1.69656 |
| common | pooled add | 0 | 0 | 62 | 31 | 50 | 23 | 2.03615 |
| common | pooled squares | 0 | 0 | 44 | 23 | 29 | 34 | 1.7868 |
| common | pooled pair | 2 | 5 | 64 | 53 | 27 | 45 | 1.77185 |
| split | aligned | 0 | 4 | 98 | 49 | 44 | 26 | 1.5986 |
| split | add | 0 | 0 | 8 | 4 | 4 | 46 | 3.81269 |
| split | squares | 0 | 0 | 64 | 32 | 52 | 22 | 0.0213 |
| split | shifted | 0 | 0 | 0 | 0 | 0 | 48 | 9.91327e-09 |
| split | cross | 3 | 8 | 108 | 67 | 45 | 32 | 1.73553 |
| split | pooled add | 0 | 0 | 62 | 31 | 50 | 23 | 2.07658 |
| split | pooled squares | 0 | 0 | 44 | 23 | 29 | 34 | 1.79804 |
| split | pooled pair | 2 | 5 | 66 | 54 | 29 | 44 | 1.79508 |
| unseen | aligned | 34 | 27 | 150 | 150 | 21 | 75 | 2.35499 |
| unseen | add | 0 | 0 | 20 | 8 | 10 | 42 | 3.53157 |
| unseen | squares | 0 | 0 | 74 | 36 | 61 | 17 | 0.021139 |
| unseen | shifted | 0 | 0 | 0 | 0 | 0 | 48 | 9.57084e-09 |
| unseen | cross | 1 | 6 | 102 | 63 | 46 | 31 | 1.49045 |
| unseen | pooled add | 0 | 0 | 58 | 31 | 42 | 28 | 2.0491 |
| unseen | pooled squares | 0 | 0 | 50 | 25 | 36 | 30 | 1.79841 |
| unseen | pooled pair | 0 | 4 | 70 | 41 | 28 | 37 | 1.82692 |
| distractors | aligned | 19 | 18 | 118 | 109 | 28 | 59 | 3.5275 |
| distractors | add | 0 | 0 | 10 | 6 | 5 | 46 | 2.78929 |
| distractors | squares | 0 | 0 | 32 | 16 | 28 | 34 | 0.018347 |
| distractors | shifted | 0 | 0 | 0 | 0 | 0 | 48 | 1.00333e-08 |
| distractors | cross | 1 | 6 | 96 | 58 | 34 | 36 | 1.67487 |
| distractors | pooled add | 0 | 0 | 48 | 24 | 28 | 34 | 3.28472 |
| distractors | pooled squares | 0 | 0 | 40 | 17 | 33 | 30 | 1.83842 |
| distractors | pooled pair | 3 | 8 | 98 | 65 | 48 | 32 | 1.29589 |

</details>

<details>
<summary>Reused · All eight heads and name changes</summary>

Strict counts rows where the target logit beats the other answer token. Near counts absolute two-answer margins up to 1e-12. Complete requires every one of 16 answers in a layout to be correct. The strict and greedy tests use different criteria.

| View | Head | NLL | Greedy /192 | Strict /192 | Near | Complete /12 | Strict 4×4 /12 | Head − aligned [95%] | Layouts + / − / near |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fresh | aligned | 0.216107 | 172 | 172 | 0 | 2 | 2 | reference | — |
| fresh | add | 1.890807 | 96 | 96 | 0 | 0 | 0 | +1.6747 [+1.47846, +1.8794] | 12 / 0 / 0 |
| fresh | squares | 0.695792 | 96 | 96 | 0 | 0 | 0 | +0.479685 [+0.40089, +0.549209] | 12 / 0 / 0 |
| fresh | shifted | 0.695646 | 96 | 96 | 0 | 0 | 0 | +0.479539 [+0.400842, +0.548999] | 12 / 0 / 0 |
| fresh | cross | 0.935006 | 109 | 109 | 0 | 0 | 0 | +0.718899 [+0.54323, +0.905828] | 12 / 0 / 0 |
| fresh | pooled add | 1.292056 | 97 | 97 | 0 | 0 | 0 | +1.07595 [+0.889245, +1.2635] | 12 / 0 / 0 |
| fresh | pooled squares | 1.012276 | 99 | 99 | 0 | 0 | 0 | +0.796169 [+0.672166, +0.924005] | 12 / 0 / 0 |
| fresh | pooled pair | 1.075906 | 105 | 105 | 0 | 0 | 0 | +0.8598 [+0.680359, +1.04957] | 12 / 0 / 0 |
| common | aligned | 0.214555 | 172 | 172 | 0 | 2 | 2 | reference | — |
| common | add | 1.891715 | 96 | 96 | 0 | 0 | 0 | +1.67716 [+1.48078, +1.88231] | 12 / 0 / 0 |
| common | squares | 0.695791 | 96 | 96 | 0 | 0 | 0 | +0.481236 [+0.403372, +0.54978] | 12 / 0 / 0 |
| common | shifted | 0.695593 | 96 | 96 | 0 | 0 | 0 | +0.481037 [+0.403267, +0.549548] | 12 / 0 / 0 |
| common | cross | 0.934349 | 108 | 108 | 0 | 0 | 0 | +0.719793 [+0.54461, +0.906419] | 12 / 0 / 0 |
| common | pooled add | 1.291746 | 97 | 97 | 0 | 0 | 0 | +1.07719 [+0.890584, +1.26492] | 12 / 0 / 0 |
| common | pooled squares | 1.012252 | 99 | 99 | 0 | 0 | 0 | +0.797696 [+0.674554, +0.924953] | 12 / 0 / 0 |
| common | pooled pair | 1.076254 | 105 | 105 | 0 | 0 | 0 | +0.861698 [+0.683313, +1.05128] | 12 / 0 / 0 |
| split | aligned | 1.293644 | 96 | 96 | 0 | 0 | 0 | reference | — |
| split | add | 1.892411 | 96 | 96 | 0 | 0 | 0 | +0.598767 [+0.375008, +0.820844] | 11 / 1 / 0 |
| split | squares | 0.695792 | 96 | 96 | 0 | 0 | 0 | -0.597852 [-0.687865, -0.506505] | 0 / 12 / 0 |
| split | shifted | 0.695684 | 96 | 96 | 0 | 0 | 0 | -0.59796 [-0.687828, -0.506628] | 0 / 12 / 0 |
| split | cross | 0.935934 | 108 | 108 | 0 | 0 | 0 | -0.35771 [-0.552803, -0.146533] | 4 / 8 / 0 |
| split | pooled add | 1.292353 | 97 | 97 | 0 | 0 | 0 | -0.00129152 [-0.205501, +0.203915] | 7 / 5 / 0 |
| split | pooled squares | 1.012395 | 99 | 99 | 0 | 0 | 0 | -0.281249 [-0.383717, -0.18706] | 0 / 12 / 0 |
| split | pooled pair | 1.076380 | 105 | 105 | 0 | 0 | 0 | -0.217264 [-0.420792, -0.00524376] | 4 / 8 / 0 |
| unseen | aligned | 0.360601 | 156 | 156 | 0 | 2 | 2 | reference | — |
| unseen | add | 1.743363 | 96 | 96 | 0 | 0 | 0 | +1.38276 [+1.18637, +1.58484] | 12 / 0 / 0 |
| unseen | squares | 0.695936 | 95 | 95 | 0 | 0 | 0 | +0.335335 [+0.2339, +0.430761] | 11 / 1 / 0 |
| unseen | shifted | 0.695688 | 96 | 96 | 0 | 0 | 0 | +0.335087 [+0.233793, +0.430521] | 11 / 1 / 0 |
| unseen | cross | 0.978400 | 106 | 106 | 0 | 0 | 0 | +0.6178 [+0.423252, +0.818906] | 12 / 0 / 0 |
| unseen | pooled add | 1.448751 | 97 | 97 | 0 | 0 | 0 | +1.08815 [+0.87313, +1.28705] | 12 / 0 / 0 |
| unseen | pooled squares | 0.991002 | 99 | 99 | 0 | 0 | 0 | +0.630401 [+0.500848, +0.751292] | 12 / 0 / 0 |
| unseen | pooled pair | 1.128352 | 104 | 104 | 0 | 0 | 0 | +0.767751 [+0.587611, +0.956043] | 12 / 0 / 0 |
| distractors | aligned | 0.432234 | 149 | 149 | 0 | 1 | 1 | reference | — |
| distractors | add | 1.565939 | 96 | 96 | 0 | 0 | 0 | +1.13371 [+0.911746, +1.37011] | 12 / 0 / 0 |
| distractors | squares | 0.695542 | 96 | 96 | 0 | 0 | 0 | +0.263307 [+0.150023, +0.376439] | 11 / 1 / 0 |
| distractors | shifted | 0.695588 | 96 | 96 | 0 | 0 | 0 | +0.263353 [+0.149954, +0.376476] | 11 / 1 / 0 |
| distractors | cross | 1.037689 | 106 | 106 | 0 | 0 | 0 | +0.605454 [+0.459081, +0.729342] | 12 / 0 / 0 |
| distractors | pooled add | 1.702409 | 97 | 97 | 0 | 0 | 0 | +1.27017 [+1.01152, +1.55755] | 12 / 0 / 0 |
| distractors | pooled squares | 1.121373 | 96 | 96 | 0 | 0 | 0 | +0.689138 [+0.483296, +0.909837] | 12 / 0 / 0 |
| distractors | pooled pair | 1.061969 | 108 | 108 | 0 | 0 | 0 | +0.629734 [+0.492289, +0.762908] | 12 / 0 / 0 |

At a fixed question or archive, success requires all four answers. On a fixed archive, changing one queried name flips the target and changing two preserves it. A flip counts a changed greedy answer. Both requires both endpoints correct. Edges overlap.

| View | Head | Question /48 | Archive /48 | One name flips /192 | Both /192 | Two names flips /96 | Both /96 | Median absolute margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fresh | aligned | 33 | 29 | 154 | 153 | 20 | 76 | 3.46477 |
| fresh | add | 0 | 0 | 0 | 0 | 0 | 48 | 3.6582 |
| fresh | squares | 0 | 0 | 72 | 36 | 52 | 22 | 0.0195416 |
| fresh | shifted | 0 | 0 | 0 | 0 | 0 | 48 | 9.11695e-09 |
| fresh | cross | 0 | 14 | 122 | 74 | 31 | 39 | 1.50368 |
| fresh | pooled add | 0 | 0 | 40 | 21 | 33 | 32 | 1.80406 |
| fresh | pooled squares | 0 | 0 | 44 | 25 | 27 | 36 | 1.0937 |
| fresh | pooled pair | 0 | 3 | 80 | 49 | 35 | 35 | 1.94634 |
| common | aligned | 33 | 29 | 154 | 153 | 20 | 76 | 3.45435 |
| common | add | 0 | 0 | 0 | 0 | 0 | 48 | 3.65953 |
| common | squares | 0 | 0 | 72 | 36 | 52 | 22 | 0.0194818 |
| common | shifted | 0 | 0 | 0 | 0 | 0 | 48 | 9.99256e-09 |
| common | cross | 0 | 13 | 120 | 72 | 32 | 38 | 1.50076 |
| common | pooled add | 0 | 0 | 40 | 21 | 33 | 32 | 1.80487 |
| common | pooled squares | 0 | 0 | 44 | 25 | 27 | 36 | 1.08271 |
| common | pooled pair | 0 | 3 | 80 | 49 | 35 | 35 | 1.93442 |
| split | aligned | 0 | 4 | 102 | 51 | 48 | 24 | 1.97391 |
| split | add | 0 | 0 | 0 | 0 | 0 | 48 | 3.65632 |
| split | squares | 0 | 0 | 72 | 36 | 52 | 22 | 0.0196233 |
| split | shifted | 0 | 0 | 0 | 0 | 0 | 48 | 9.97111e-09 |
| split | cross | 0 | 13 | 120 | 72 | 32 | 38 | 1.50056 |
| split | pooled add | 0 | 0 | 40 | 21 | 33 | 32 | 1.80368 |
| split | pooled squares | 0 | 0 | 44 | 25 | 27 | 36 | 1.09801 |
| split | pooled pair | 0 | 3 | 80 | 49 | 35 | 35 | 1.94821 |
| unseen | aligned | 24 | 17 | 128 | 124 | 34 | 61 | 2.47217 |
| unseen | add | 0 | 0 | 0 | 0 | 0 | 48 | 3.39422 |
| unseen | squares | 0 | 0 | 68 | 33 | 53 | 21 | 0.0175515 |
| unseen | shifted | 0 | 0 | 0 | 0 | 0 | 48 | 8.90374e-09 |
| unseen | cross | 0 | 11 | 128 | 74 | 32 | 37 | 1.57702 |
| unseen | pooled add | 0 | 0 | 38 | 20 | 29 | 34 | 2.12993 |
| unseen | pooled squares | 0 | 0 | 50 | 28 | 33 | 33 | 1.10718 |
| unseen | pooled pair | 0 | 2 | 64 | 40 | 30 | 37 | 1.89652 |
| distractors | aligned | 22 | 18 | 126 | 116 | 31 | 59 | 3.37247 |
| distractors | add | 0 | 0 | 8 | 4 | 4 | 46 | 2.89344 |
| distractors | squares | 0 | 0 | 56 | 28 | 36 | 30 | 0.0254541 |
| distractors | shifted | 0 | 0 | 0 | 0 | 0 | 48 | 9.66799e-09 |
| distractors | cross | 0 | 6 | 82 | 51 | 26 | 40 | 1.65781 |
| distractors | pooled add | 0 | 0 | 30 | 16 | 19 | 39 | 2.72532 |
| distractors | pooled squares | 0 | 0 | 60 | 30 | 42 | 27 | 1.17357 |
| distractors | pooled pair | 1 | 5 | 100 | 62 | 52 | 28 | 1.81447 |

</details>

## Scope and uncertainty

The [eight readouts](../neural_pairs/DESIGN.md) use frozen neural values and preprocessing fitted only on the original 768 training examples. Each head scored 1,920 rows. The capture used two previously studied development namespaces. The five views within each namespace share the same 12 layouts.

Intervals use 10,000 shared paired draws of whole layouts with PCG64 seed 42 and percentile limits. They are pointwise and omit training variation. The aggregate verifies means, counts, decisions and published fit fingerprints. Reconstructing intervals and individual predictions requires the private features. These results cannot establish multi-step inference, improvement to the trained decoder or language benchmark performance.

Transfer manifest SHA-256 `dea0ae7c7956d625683b95c34f19929f13154c7c941c3bc7b937a730fca85d87`

Aggregate SHA-256 `c8dde502007f9a7550ccebaf0f1dad3edf7de78340b6ec8152a2cbd682ad0da4`
