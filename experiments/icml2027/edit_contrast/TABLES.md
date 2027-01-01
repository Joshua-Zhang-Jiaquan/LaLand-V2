# Does scaling the training contrast improve page comparison?

**P2 Product missed the primary criterion.** Scaled solved 0/12 complete layouts by greedy decoding, Unit solved 0/12 and CE solved 0/12.

The primary comparison uses full-vocabulary greedy decoding. A complete layout requires 16 correct answers. The secondary strict rule requires all 16 binary margins to favor the correct answer, with ties counted as failures.

P1 uses one state transition and P2 uses two. Product adds a comparison between pages. CE uses vocabulary loss alone. Unit and Scaled add a centered contrast during training. Unit fixes temperature at one. Scaled uses the detached spread with a floor of 0.001.

Scaled must solve strictly more layouts than CE and Unit separately. Scaled alone counts layouts it solved while both alternatives failed. Paired counts give both successful, left only, right only and neither, in that order.

| Reader | Rule | CE | Unit | Scaled | More than both? | Scaled alone | Scaled vs CE | Scaled vs Unit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P2 Product | greedy | 0 | 0 | 0 | no | 0 | 0/0/0/12 | 0/0/0/12 |
| P2 Product | strict | 0 | 0 | 0 | no | 0 | 0/0/0/12 | 0/0/0/12 |
| P1 Product | greedy | 0 | 0 | 0 | no | 0 | 0/0/0/12 | 0/0/0/12 |
| P1 Product | strict | 0 | 0 | 0 | no | 0 | 0/0/0/12 | 0/0/0/12 |
| P2 plain | greedy | 0 | 0 | 0 | no | 0 | 0/0/0/12 | 0/0/0/12 |
| P2 plain | strict | 0 | 0 | 0 | no | 0 | 0/0/0/12 | 0/0/0/12 |
| P1 plain | greedy | 0 | 0 | 0 | no | 0 | 0/0/0/12 | 0/0/0/12 |
| P1 plain | strict | 0 | 0 | 0 | no | 0 | 0/0/0/12 | 0/0/0/12 |

No intact fit solved a complete layout by greedy decoding. A two-record gain alone leaves the hypothesis unresolved.

## Answers at the final update

The four-record task crosses 12 layouts with four queries and four assignments at 1,280 tokens. Each fixed query or archive requires four correct answers. The two-record table reports correct answers out of 96 and complete greedy and strict quartets out of 24 at each length. Hits require both requested pages. Misses stay in the scores.

| Fit | Correct /192 | NLL | Hits /192 | Fixed query /48 | Fixed archive /48 | Greedy /12 | Strict /12 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P2 Product CE | 96 | 0.6932571 | 192 | 0 | 0 | 0 | 0 |
| P2 Product Unit | 96 | 0.6931758 | 192 | 0 | 0 | 0 | 0 |
| P2 Product Scaled | 96 | 0.6932047 | 192 | 0 | 0 | 0 | 0 |
| P1 Product CE | 96 | 0.6931882 | 192 | 0 | 0 | 0 | 0 |
| P1 Product Unit | 96 | 0.6931880 | 192 | 0 | 0 | 0 | 0 |
| P1 Product Scaled | 96 | 0.6931938 | 192 | 0 | 0 | 0 | 0 |
| P2 plain CE | 96 | 0.6932120 | 192 | 0 | 0 | 0 | 0 |
| P2 plain Unit | 96 | 0.6932121 | 192 | 0 | 0 | 0 | 0 |
| P2 plain Scaled | 96 | 0.6931941 | 192 | 0 | 0 | 0 | 0 |
| P1 plain CE | 96 | 0.6932060 | 192 | 0 | 0 | 0 | 0 |
| P1 plain Unit | 96 | 0.6932061 | 192 | 0 | 0 | 0 | 0 |
| P1 plain Scaled | 96 | 0.6931927 | 192 | 0 | 0 | 0 | 0 |

| Fit | 640 counts | NLL | Signed margin | 1,280 counts | NLL | Signed margin | Hits /96 at each length |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P2 Product CE | 48, 0, 0 | 0.6932585 | 6.9539e-08 | 48, 0, 0 | 0.6932586 | -4.9671e-08 | 96, 96 |
| P2 Product Unit | 48, 0, 0 | 0.6931755 | -7.9473e-08 | 48, 0, 0 | 0.6931755 | -5.4638e-08 | 96, 96 |
| P2 Product Scaled | 48, 0, 0 | 0.6932041 | 4.9671e-09 | 48, 0, 0 | 0.6932041 | 1.4404e-07 | 96, 96 |
| P1 Product CE | 48, 0, 0 | 0.6931877 | -3.9736e-08 | 48, 0, 0 | 0.6931877 | 9.9341e-09 | 96, 96 |
| P1 Product Unit | 48, 0, 0 | 0.6931875 | -9.9341e-09 | 48, 0, 0 | 0.6931875 | 8.9407e-08 | 96, 96 |
| P1 Product Scaled | 48, 0, 0 | 0.6931933 | -5.9605e-08 | 48, 0, 0 | 0.6931933 | 6.9539e-08 | 96, 96 |
| P2 plain CE | 48, 0, 0 | 0.6932112 | -9.9341e-09 | 48, 0, 0 | 0.6932111 | 1.9868e-08 | 96, 96 |
| P2 plain Unit | 48, 0, 0 | 0.6932113 | -3.4769e-08 | 48, 0, 0 | 0.6932111 | -2.9802e-08 | 96, 96 |
| P2 plain Scaled | 48, 0, 0 | 0.6931935 | -9.9341e-09 | 48, 0, 0 | 0.6931934 | 4.4703e-08 | 96, 96 |
| P1 plain CE | 48, 0, 0 | 0.6932053 | 9.9341e-09 | 48, 0, 0 | 0.6932052 | -3.9736e-08 | 96, 96 |
| P1 plain Unit | 48, 0, 0 | 0.6932055 | -3.4769e-08 | 48, 0, 0 | 0.6932053 | -1.4901e-08 | 96, 96 |
| P1 plain Scaled | 48, 0, 0 | 0.6931922 | -4.9671e-09 | 48, 0, 0 | 0.6931922 | 4.9671e-09 | 96, 96 |

The four-record feedback check was unavailable for plain P2 trained with CE. The two-record check is available.

<details><summary>Controls at the same fitted weights</summary>

Residual off removes only the Product term. The Product feedback check restores that term. Hits are shown for intact readers only.

| Fit | Correct /192 | NLL | Hits /192 | Fixed query /48 | Fixed archive /48 | Greedy /12 | Strict /12 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P2 Product CE · no memory | 96 | 0.6932584 | — | 0 | 0 | 0 | 0 |
| P2 Product CE · no feedback | 96 | 0.6932572 | — | 0 | 0 | 0 | 0 |
| P2 Product CE · residual off | 96 | 0.6932570 | — | 0 | 0 | 0 | 0 |
| P2 Product Unit · no memory | 96 | 0.6931758 | — | 0 | 0 | 0 | 0 |
| P2 Product Unit · no feedback | 96 | 0.6931758 | — | 0 | 0 | 0 | 0 |
| P2 Product Unit · residual off | 96 | 0.6931758 | — | 0 | 0 | 0 | 0 |
| P2 Product Scaled · no memory | 96 | 0.6932052 | — | 0 | 0 | 0 | 0 |
| P2 Product Scaled · no feedback | 96 | 0.6932047 | — | 0 | 0 | 0 | 0 |
| P2 Product Scaled · residual off | 96 | 0.6932048 | — | 0 | 0 | 0 | 0 |
| P1 Product CE · no memory | 96 | 0.6931890 | — | 0 | 0 | 0 | 0 |
| P1 Product CE · residual off | 96 | 0.6931882 | — | 0 | 0 | 0 | 0 |
| P1 Product Unit · no memory | 96 | 0.6931890 | — | 0 | 0 | 0 | 0 |
| P1 Product Unit · residual off | 96 | 0.6931880 | — | 0 | 0 | 0 | 0 |
| P1 Product Scaled · no memory | 96 | 0.6931921 | — | 0 | 0 | 0 | 0 |
| P1 Product Scaled · residual off | 96 | 0.6931939 | — | 0 | 0 | 0 | 0 |
| P2 plain CE · no memory | 96 | 0.6932143 | — | 0 | 0 | 0 | 0 |
| P2 plain Unit · no memory | 96 | 0.6932143 | — | 0 | 0 | 0 | 0 |
| P2 plain Unit · no feedback | 96 | 0.6932121 | — | 0 | 0 | 0 | 0 |
| P2 plain Scaled · no memory | 96 | 0.6931936 | — | 0 | 0 | 0 | 0 |
| P2 plain Scaled · no feedback | 96 | 0.6931941 | — | 0 | 0 | 0 | 0 |
| P1 plain CE · no memory | 96 | 0.6932093 | — | 0 | 0 | 0 | 0 |
| P1 plain Unit · no memory | 96 | 0.6932094 | — | 0 | 0 | 0 | 0 |
| P1 plain Scaled · no memory | 96 | 0.6931926 | — | 0 | 0 | 0 | 0 |

| Fit | 640 counts | NLL | Signed margin | 1,280 counts | NLL | Signed margin | Hits /96 at each length |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P2 Product CE · no linear | 48, 0, 0 | 0.6932619 | 3.9736e-08 | 48, 0, 0 | 0.6932621 | 2.4835e-08 | — |
| P2 Product CE · no sparse | 48, 0, 0 | 0.6932557 | -1.1424e-07 | 48, 0, 0 | 0.6932557 | -6.9539e-08 | — |
| P2 Product CE · no memory | 48, 0, 0 | 0.6932600 | 0 | 48, 0, 0 | 0.6932600 | 0 | — |
| P2 Product CE · no feedback | 48, 0, 0 | 0.6932586 | -1.9868e-08 | 48, 0, 0 | 0.6932586 | 4.4703e-08 | — |
| P2 Product CE · residual off | 48, 0, 0 | 0.6932584 | -4.9671e-09 | 48, 0, 0 | 0.6932585 | -4.9671e-08 | — |
| P2 Product Unit · no linear | 48, 0, 0 | 0.6931750 | -1.4901e-08 | 48, 0, 0 | 0.6931750 | -9.4374e-08 | — |
| P2 Product Unit · no sparse | 48, 0, 0 | 0.6931761 | 4.4703e-08 | 48, 0, 0 | 0.6931761 | -4.9671e-09 | — |
| P2 Product Unit · no memory | 48, 0, 0 | 0.6931754 | 0 | 48, 0, 0 | 0.6931754 | 0 | — |
| P2 Product Unit · no feedback | 48, 0, 0 | 0.6931755 | 1.4901e-08 | 48, 0, 0 | 0.6931755 | 3.9736e-08 | — |
| P2 Product Unit · residual off | 48, 0, 0 | 0.6931755 | 1.9868e-08 | 48, 0, 0 | 0.6931755 | -7.4506e-08 | — |
| P2 Product Scaled · no linear | 48, 0, 0 | 0.6932029 | -4.4703e-08 | 48, 0, 0 | 0.6932029 | -1.4404e-07 | — |
| P2 Product Scaled · no sparse | 48, 0, 0 | 0.6932052 | 5.4638e-08 | 48, 0, 0 | 0.6932052 | -1.4901e-08 | — |
| P2 Product Scaled · no memory | 48, 0, 0 | 0.6932044 | 0 | 48, 0, 0 | 0.6932044 | 0 | — |
| P2 Product Scaled · no feedback | 48, 0, 0 | 0.6932042 | -3.4769e-08 | 48, 0, 0 | 0.6932041 | 2.9802e-08 | — |
| P2 Product Scaled · residual off | 48, 0, 0 | 0.6932041 | 5.9605e-08 | 48, 0, 0 | 0.6932042 | -5.4638e-08 | — |
| P1 Product CE · no linear | 48, 0, 0 | 0.6931869 | -3.9736e-08 | 48, 0, 0 | 0.6931868 | 1.3411e-07 | — |
| P1 Product CE · no sparse | 48, 0, 0 | 0.6931890 | -5.4638e-08 | 48, 0, 0 | 0.6931890 | -3.9736e-08 | — |
| P1 Product CE · no memory | 48, 0, 0 | 0.6931885 | 0 | 48, 0, 0 | 0.6931885 | 0 | — |
| P1 Product CE · residual off | 48, 0, 0 | 0.6931877 | -5.4638e-08 | 48, 0, 0 | 0.6931877 | 8.444e-08 | — |
| P1 Product Unit · no linear | 48, 0, 0 | 0.6931867 | 4.9671e-09 | 48, 0, 0 | 0.6931867 | 0 | — |
| P1 Product Unit · no sparse | 48, 0, 0 | 0.6931889 | 4.9671e-09 | 48, 0, 0 | 0.6931889 | -1.0431e-07 | — |
| P1 Product Unit · no memory | 48, 0, 0 | 0.6931885 | 0 | 48, 0, 0 | 0.6931884 | 0 | — |
| P1 Product Unit · residual off | 48, 0, 0 | 0.6931875 | 4.4703e-08 | 48, 0, 0 | 0.6931876 | -3.9736e-08 | — |
| P1 Product Scaled · no linear | 48, 0, 0 | 0.6931920 | 3.9736e-08 | 48, 0, 0 | 0.6931920 | 1.4901e-08 | — |
| P1 Product Scaled · no sparse | 48, 0, 0 | 0.6931937 | 2.4835e-08 | 48, 0, 0 | 0.6931937 | -2.9802e-08 | — |
| P1 Product Scaled · no memory | 48, 0, 0 | 0.6931914 | 0 | 48, 0, 0 | 0.6931914 | 0 | — |
| P1 Product Scaled · residual off | 48, 0, 0 | 0.6931934 | 4.9671e-09 | 48, 0, 0 | 0.6931934 | -4.9671e-08 | — |
| P2 plain CE · no linear | 48, 0, 0 | 0.6932113 | -1.4901e-08 | 48, 0, 0 | 0.6932109 | 2.4835e-08 | — |
| P2 plain CE · no sparse | 48, 0, 0 | 0.6932141 | 2.9802e-08 | 48, 0, 0 | 0.6932141 | -9.9341e-08 | — |
| P2 plain CE · no memory | 48, 0, 0 | 0.6932133 | 0 | 48, 0, 0 | 0.6932133 | 0 | — |
| P2 plain CE · no feedback | 48, 0, 0 | 0.6932112 | 1.9868e-08 | 48, 0, 0 | 0.6932111 | 7.9473e-08 | — |
| P2 plain Unit · no linear | 48, 0, 0 | 0.6932113 | 9.9341e-09 | 48, 0, 0 | 0.6932110 | -1.4404e-07 | — |
| P2 plain Unit · no sparse | 48, 0, 0 | 0.6932141 | 0 | 48, 0, 0 | 0.6932141 | 4.9671e-09 | — |
| P2 plain Unit · no memory | 48, 0, 0 | 0.6932133 | 0 | 48, 0, 0 | 0.6932133 | 0 | — |
| P2 plain Unit · no feedback | 48, 0, 0 | 0.6932113 | -9.9341e-09 | 48, 0, 0 | 0.6932111 | 4.4703e-08 | — |
| P2 plain Scaled · no linear | 48, 0, 0 | 0.6931922 | 2.4835e-08 | 48, 0, 0 | 0.6931922 | -4.9671e-08 | — |
| P2 plain Scaled · no sparse | 48, 0, 0 | 0.6931940 | 7.4506e-08 | 48, 0, 0 | 0.6931940 | -3.9736e-08 | — |
| P2 plain Scaled · no memory | 48, 0, 0 | 0.6931930 | 0 | 48, 0, 0 | 0.6931930 | 0 | — |
| P2 plain Scaled · no feedback | 48, 0, 0 | 0.6931935 | -3.9736e-08 | 48, 0, 0 | 0.6931934 | 1.0928e-07 | — |
| P1 plain CE · no linear | 48, 0, 0 | 0.6932057 | 6.4572e-08 | 48, 0, 0 | 0.6932052 | 2.9802e-08 | — |
| P1 plain CE · no sparse | 48, 0, 0 | 0.6932088 | 4.9671e-09 | 48, 0, 0 | 0.6932087 | 9.9341e-09 | — |
| P1 plain CE · no memory | 48, 0, 0 | 0.6932084 | 0 | 48, 0, 0 | 0.6932084 | 0 | — |
| P1 plain Unit · no linear | 48, 0, 0 | 0.6932058 | -4.9671e-08 | 48, 0, 0 | 0.6932053 | -4.4703e-08 | — |
| P1 plain Unit · no sparse | 48, 0, 0 | 0.6932089 | -8.444e-08 | 48, 0, 0 | 0.6932088 | 1.4901e-08 | — |
| P1 plain Unit · no memory | 48, 0, 0 | 0.6932085 | 0 | 48, 0, 0 | 0.6932085 | 0 | — |
| P1 plain Scaled · no linear | 48, 0, 0 | 0.6931910 | 7.9473e-08 | 48, 0, 0 | 0.6931911 | 3.4769e-08 | — |
| P1 plain Scaled · no sparse | 48, 0, 0 | 0.6931927 | -6.4572e-08 | 48, 0, 0 | 0.6931927 | 9.9341e-09 | — |
| P1 plain Scaled · no memory | 48, 0, 0 | 0.6931920 | 0 | 48, 0, 0 | 0.6931920 | 0 | — |

</details>

<details><summary>Matched differences by loss, reader and control</summary>

Each cell gives paired greedy and strict counts, separated by a dot. The joint unit is a layout for four records and a background for two records. A dash marks an unavailable comparison. The aggregate includes differences in correct counts and NLL, plus matched changes from 640 to 1,280 on the same backgrounds.

| Left vs right | Four records | Two records at 640 | Two records at 1,280 |
| --- | --- | --- | --- |
| P2 Product Scaled - P2 Product CE | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product Scaled - P2 Product Unit | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product Unit - P2 Product CE | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product Scaled - P1 Product CE | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product Scaled - P1 Product Unit | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product Unit - P1 Product CE | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain Scaled - P2 plain CE | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain Scaled - P2 plain Unit | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain Unit - P2 plain CE | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 plain Scaled - P1 plain CE | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 plain Scaled - P1 plain Unit | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 plain Unit - P1 plain CE | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain CE - P1 plain CE | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product CE - P1 Product CE | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product CE - P1 plain CE | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product CE - P2 plain CE | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain Unit - P1 plain Unit | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product Unit - P1 Product Unit | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product Unit - P1 plain Unit | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product Unit - P2 plain Unit | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain Scaled - P1 plain Scaled | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product Scaled - P1 Product Scaled | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product Scaled - P1 plain Scaled | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product Scaled - P2 plain Scaled | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product CE - no linear | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product CE - no sparse | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product CE - no memory | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product CE - no feedback | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product CE - residual off | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product Unit - no linear | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product Unit - no sparse | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product Unit - no memory | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product Unit - no feedback | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product Unit - residual off | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product Scaled - no linear | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product Scaled - no sparse | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product Scaled - no memory | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product Scaled - no feedback | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 Product Scaled - residual off | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product CE - no linear | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product CE - no sparse | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product CE - no memory | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product CE - residual off | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product Unit - no linear | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product Unit - no sparse | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product Unit - no memory | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product Unit - residual off | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product Scaled - no linear | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product Scaled - no sparse | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product Scaled - no memory | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 Product Scaled - residual off | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain CE - no linear | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain CE - no sparse | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain CE - no memory | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain CE - no feedback | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain Unit - no linear | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain Unit - no sparse | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain Unit - no memory | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain Unit - no feedback | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain Scaled - no linear | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain Scaled - no sparse | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain Scaled - no memory | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P2 plain Scaled - no feedback | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 plain CE - no linear | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 plain CE - no sparse | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 plain CE - no memory | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 plain Unit - no linear | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 plain Unit - no sparse | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 plain Unit - no memory | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 plain Scaled - no linear | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 plain Scaled - no sparse | — | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |
| P1 plain Scaled - no memory | 0/0/0/12 · 0/0/0/12 | 0/0/0/24 · 0/0/0/24 | 0/0/0/24 · 0/0/0/24 |

</details>

## Training diagnostics

All 12 CPU fits used the same 58,851 starting parameters and seed 42. CE, auxiliary loss before weighting, temperature and signed margin average updates 161–192. Clip counts use gradient norms above one. Below floor counts Scaled updates with spread below 0.001. Counts cover all 192 updates. The aggregate records each 32-update block. CE fits have no auxiliary log.

| Fit | CE | Auxiliary | Temperature | Signed margin | Clips | Below floor | Misses /768 | Max control error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P2 Product CE | 0.693192 | — | — | — | 41 | — | 0 | 0 |
| P2 Product Unit | 0.693193 | 0.693147 | 1 | 1.86265e-08 | 41 | — | 0 | 0 |
| P2 Product Scaled | 0.693196 | 0.693164 | 0.001 | -3.35276e-08 | 43 | 192 | 0 | 0 |
| P1 Product CE | 0.693194 | — | — | — | 41 | — | 0 | 0 |
| P1 Product Unit | 0.693194 | 0.693147 | 1 | 2.6077e-08 | 41 | — | 0 | 0 |
| P1 Product Scaled | 0.693195 | 0.693175 | 0.001 | -5.58794e-08 | 43 | 192 | 0 | 0 |
| P2 plain CE | 0.693197 | — | — | — | 42 | — | 0 | 0 |
| P2 plain Unit | 0.693197 | 0.693147 | 1 | 3.72529e-08 | 42 | — | 0 | 0 |
| P2 plain Scaled | 0.693194 | 0.693125 | 0.001 | 4.47035e-08 | 42 | 192 | 0 | 0 |
| P1 plain CE | 0.693196 | — | — | — | 42 | — | 0 | 0 |
| P1 plain Unit | 0.693196 | 0.693147 | 1 | 3.72529e-08 | 42 | — | 0 | 0 |
| P1 plain Scaled | 0.693194 | 0.693145 | 0.001 | 3.72529e-09 | 42 | 192 | 0 | 0 |

These reused generated layouts support descriptive comparisons only. Counting can solve the two-record task. Ordinary text does not automatically provide matched training quartets. These results cannot establish language gains, 524K recall or a speedup, and do not select a model for scaling.
