# Projecting sparse weights at F2 step 11,650

The [registered comparison](DESIGN.md) uses a 4K neural input on 262K development histories.

Positive values favor the projection over the comparison in nats per target. Each pair contains two recipients. The last column removes up to three largest positive pair effects. The uncapped posterior is a descriptive reference outside the simultaneous family.

| Comparison | Mean | 95% interval | Simultaneous 95% band | Positive / negative / ties | After removal |
|---|---:|---:|---:|---:|---:|
| Near | +0.0130443 | -0.0002335 to +0.0303810 | -0.0022640 to +0.0283526 | 4 / 16 / 0 | -0.0002485 |
| Cap alone | +0.0000181 | -0.0001298 to +0.0001741 | -0.0152902 to +0.0153264 | 11 / 9 / 0 | -0.0000670 |
| Component floor | -0.0000302 | -0.0003464 to +0.0001878 | -0.0153384 to +0.0152781 | 16 / 4 / 0 | -0.0001018 |
| Matched line | -0.0000286 | -0.0002975 to +0.0002400 | -0.0153368 to +0.0152797 | 3 / 12 / 5 | -0.0001378 |
| Shortened index | +0.0081838 | -0.0000679 to +0.0240193 | -0.0071245 to +0.0234921 | 5 / 10 / 5 | -0.0000601 |
| Exchanged prefix | +0.0077400 | -0.0000771 to +0.0230740 | -0.0075682 to +0.0230483 | 7 / 11 / 2 | -0.0000580 |
| Uncapped posterior | -0.0084677 | -0.0195959 to +0.0000912 | — | 13 / 7 / 0 | -0.0100197 |

Worst span is the maximum cumulative excess over the near predictor. The allowance is a quarter bit, about 0.173287 nats. Counts refer to recipients over the limit or to target positions where the constraint or numerical stop applied. Active constraints count components for the projection and line clips for the scalar control.

| Policy | View | NLL | Worst span | Over limit | Clipped positions | Active constraints | Stops |
|---|---|---:|---:|---:|---:|---:|---:|
| Projection | intact | 4.3236573 | 0.1732855 | 0 | 398 | 492 | 0 |
| Projection | truncated | 4.3318411 | 0.1729729 | 0 | 301 | 387 | 0 |
| Projection | exchanged | 4.3313974 | 0.1732463 | 0 | 377 | 471 | 0 |
| Matched line | intact | 4.3236288 | 0.1732856 | 0 | 394 | 394 | 0 |
| Matched line | truncated | 4.3317301 | 0.1730164 | 0 | 293 | 293 | 0 |
| Matched line | exchanged | 4.3312838 | 0.1732192 | 0 | 366 | 366 | 0 |
| Component floor | intact | 4.3236272 | 0.1732858 | 0 | — | — | — |
| Component floor | truncated | 4.3318458 | 0.1731888 | 0 | — | — | — |
| Component floor | exchanged | 4.3314435 | 0.1732866 | 0 | — | — | — |
| Cap alone | intact | 4.3236755 | 0.1732854 | 0 | — | — | — |
| Cap alone | truncated | 4.3318219 | 0.1732726 | 0 | — | — | — |
| Cap alone | exchanged | 4.3313768 | 0.1732840 | 0 | — | — | — |
| Near | intact | 4.3367016 | 0.0000000 | 0 | — | — | — |
| Near | truncated | 4.3367016 | 0.0000000 | 0 | — | — | — |
| Near | exchanged | 4.3367016 | 0.0000000 | 0 | — | — | — |
| Uncapped posterior | intact | 4.3151897 | 8.3290070 | 11 | — | — | — |
| Uncapped posterior | truncated | 4.3288666 | 4.8520303 | 10 | — | — | — |
| Uncapped posterior | exchanged | 4.3282048 | 4.8520303 | 12 | — | — | — |

The joint criterion did not pass. Both distance contrasts were required to clear zero and at least one did not.

[Aggregate report by domain and view](development.json)
