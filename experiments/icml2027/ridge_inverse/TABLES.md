# Updating the ridge inverse

All five readers use E's original scoring head on the same 16,384 targets. C2 and C4 take two and four conjugate gradient steps. E solves directly. I0 updates the inverse online by rank one with regularization fixed at the prompt value. I1 adds one correction for the change in regularization.

## Development decisions

Only I1 enters the numerical assessment. The correction has its own check. Loss checks use unrounded simultaneous limits and exclude constant contrasts (†).

| Check | Requirement | Met |
| --- | ---: | ---: |
| C2 − I1 | Mean ≥ 0.003 and lower > 0 | Yes |
| I1 − E | Upper < 0.0001 | Yes |
| I1 and E top-one totals | Absolute difference ≤ 2 | Yes |
| I1 numerical assessment | All three preceding checks | Yes |
| I0 − I1 | Lower > 0 | No |

## Paired loss differences

Positive gains favor the right reader. Wins, ties and losses compare mean loss per history. Fixed / lost counts changes in greedy correctness.

All five effects share 20,000 draws of whole histories within domains (PCG64 seed 177313). Pointwise limits use percentiles. Joint limits use the 95th percentile of the largest absolute standardized deviation, 2.2827210. Intervals describe this reused 64-history development panel.

| Left − right | Nats per target | Pointwise 95% | Joint 95% | Wins / ties / losses | Fixed / lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2 − I1 | +0.0055676159 | [+0.0036986228, +0.0075368649] | [+0.003340762, +0.0077944698] | 51 / 0 / 13 | 66 / 44 |
| C4 − I1 | +0.00047811252 | [+0.00023736755, +0.00072091018] | [+0.00019739894, +0.00075882611] | 44 / 0 / 20 | 13 / 10 |
| I1 − E | +1.2876572e-07 | [+4.1765086e-08, +2.1861705e-07] | [+2.5778764e-08, +2.3175268e-07] | 36 / 0 / 28 | 0 / 0 |
| I0 − I1 | -2.6845161e-05 | [-4.5208891e-05, -8.7955995e-06] | [-4.8060785e-05, -5.6295373e-06] | 26 / 0 / 38 | 0 / 0 |
| I0 − E | -2.6716396e-05 | [-4.5003649e-05, -8.7469645e-06] | [-4.7831154e-05, -5.6016369e-06] | 26 / 0 / 38 | 0 / 0 |

## Reader scores

Each domain cell gives mean loss and correct predictions out of 4,096.

| Path | Loss | Correct | Accuracy | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C2 | 2.884829673 | 7,838 | 47.839% | 3.337502557 · 1,721 | 3.501185163 · 1,827 | 2.522743039 · 2,094 | 2.177887934 · 2,196 |
| C4 | 2.879740170 | 7,857 | 47.955% | 3.331536423 · 1,735 | 3.493486261 · 1,832 | 2.519539242 · 2,101 | 2.174398754 · 2,189 |
| E | 2.879261929 | 7,860 | 47.974% | 3.331183918 · 1,732 | 3.493034017 · 1,834 | 2.518829024 · 2,104 | 2.174000757 · 2,190 |
| I0 | 2.879235212 | 7,860 | 47.974% | 3.331161672 · 1,732 | 3.492981153 · 1,834 | 2.518805640 · 2,104 | 2.173992385 · 2,190 |
| I1 | 2.879262058 | 7,860 | 47.974% | 3.331184016 · 1,732 | 3.493034268 · 1,834 | 2.518829134 · 2,104 | 2.174000811 · 2,190 |

## Loss gains and greedy changes by domain

Each cell gives loss gain and fixed / lost predictions.

| Contrast | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: |
| C2 − I1 | +0.0063185416 · 21 / 10 | +0.0081508946 · 12 / 5 | +0.0039139048 · 22 / 12 | +0.0038871225 · 11 / 17 |
| C4 − I1 | +0.000352407 · 3 / 6 | +0.00045199292 · 3 / 1 | +0.00071010743 · 5 / 2 | +0.00039794275 · 2 / 1 |
| I1 − E | +9.8267609e-08 · 0 / 0 | +2.5157768e-07 · 0 / 0 | +1.1085027e-07 · 0 / 0 | +5.4367336e-08 · 0 / 0 |
| I0 − I1 | -2.2343558e-05 · 0 / 0 | -5.311555e-05 · 0 / 0 | -2.3494914e-05 · 0 / 0 | -8.4266227e-06 · 0 / 0 |
| I0 − E | -2.2245291e-05 · 0 / 0 | -5.2863973e-05 · 0 / 0 | -2.3384064e-05 · 0 / 0 | -8.3722553e-06 · 0 / 0 |
