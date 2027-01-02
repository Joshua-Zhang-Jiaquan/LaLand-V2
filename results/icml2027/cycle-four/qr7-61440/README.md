# QR7 development through step 61,440

[Aggregate CSV](qr7-development.csv) · [Earlier report](../../DAY-2027-01-02.md#0154-utc--the-method-candidate-and-four-training-jobs) · [Plot and checks](../qr7_plot.py)

**F1 leads recently, but the average still favors abstaining.** The score at step 61,440 reached +0.06836. F1 exceeded zero at six of the last 32 development checks. Its mean over those checks was −0.03497. All other arms remained below zero throughout that interval.

![Rolling 16-check weighted score for each controller](qr7.svg)

| Controller | Previous 32 checks | Latest 32 | Latest step | Checks above zero in latest 32 |
|---|---:|---:|---:|---:|
| F1 | −0.05247 | −0.03497 | +0.06836 | 6 |
| F2 | −0.19191 | −0.20438 | −0.23418 | 0 |
| H1 | −0.76746 | −0.80071 | −0.81230 | 0 |
| H2 | −0.26306 | −0.28825 | −0.26113 | 0 |

The latest interval runs from 53,504 through 61,440 in steps of 256. Each check uses the same 1,024 development questions. The score subtracts three points for a wrong response and six for an incorrect ordinary-position copy before dividing by 1,024. Combine cold and adaptive scores with weights 0.6 and 0.4. A system that declines every request scores zero. A high score at one checkpoint can occur during a mostly negative trajectory. These repeated checks are correlated.

QR7 trains a controller on command tasks. Its 32,212,254,720 positions per arm count presentations on this stream. Keep them separate from the four original language runs and the [ordinary Relay9 screen](../relay9-2048/README.md).

Two reads produced identical aggregates. All 896 earlier rows through step 56,576 match. The complete file includes 972 rows. To rebuild from this directory, run `python -BS ../qr7_plot.py --step 61440 | cmp - qr7.svg`. Omitting the option preserves the original chart.

CSV SHA-256 `ed77026b63198792be3e75b2b47a7f1137b641dd4c7f986d569674c67bc80b3c`.
