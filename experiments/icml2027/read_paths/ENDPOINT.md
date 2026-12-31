# Contribution of the second query at the end of 65K training

[Interpretation](RESULTS.md) · [Earlier measurement](evidence/step-8954.json) · [Later measurement](evidence/step-10882.json) · [Paired change](evidence/change-10882.json)

## Step 10,882 on continuous training histories

Each cell is a reduction in NLL in **millionths of a nat per target** with a paired 95% interval. Positive values favor enabling the component. The final column uses paired changes on the same targets. The first row is primary.

| F2 intervention | 16K | 65K | 65K minus 16K |
|---|---:|---:|---:|
| Linear share | +161.4 [+18.5, +300.9] | −11.7 [−149.7, +120.3] | −173.1 [−388.9, +27.5] |
| Sparse share | −192.7 [−391.7, +13.8] | −42.2 [−236.4, +149.7] | +150.5 [−116.6, +414.4] |
| Pointer share | −0.5 [−5.9, +4.7] | +1.4 [−4.1, +6.8] | +1.9 [+0.1, +4.0] |
| All three corrections | −31.8 [−292.6, +235.8] | −52.5 [−316.7, +206.9] | −20.6 [−404.4, +338.1] |
| Add linear last | +187.5 [−32.5, +415.5] | −13.2 [−243.4, +194.9] | −200.7 [−576.2, +131.7] |
| Add sparse last | −166.6 [−460.7, +133.8] | −43.8 [−330.3, +228.5] | +122.9 [−315.5, +560.0] |
| Add pointer last | −0.5 [−5.9, +4.7] | +1.4 [−4.1, +6.8] | +1.9 [+0.1, +3.9] |
| All three at block starts | −70.6 [−1182.8, +1026.9] | −249.9 [−1339.5, +848.7] | −179.3 [−1917.1, +1615.8] |
| All three after block starts | −30.6 [−301.1, +252.2] | −46.1 [−322.5, +226.4] | −15.5 [−432.9, +362.8] |
| All three with copying off | +14.9 [−260.0, +296.0] | −48.6 [−317.0, +207.9] | −63.5 [−444.2, +303.4] |

## Step 10,882 minus step 8,954

Each cell is a reduction in NLL in **millionths of a nat per target** with a paired 95% interval. Positive values favor enabling the component. The final column uses paired changes on the same targets. The first row is primary.

| F2 intervention | 16K | 65K | 65K minus 16K |
|---|---:|---:|---:|
| Linear share | +219.6 [+46.5, +384.5] | −56.3 [−243.4, +120.2] | −275.9 [−519.1, −37.0] |
| Sparse share | −178.9 [−458.0, +97.9] | −131.6 [−385.4, +132.5] | +47.3 [−336.6, +435.8] |
| Pointer share | +1.2 [−2.0, +4.5] | +1.8 [−1.4, +5.1] | +0.6 [−0.6, +1.8] |
| All three corrections | +41.9 [−277.0, +361.0] | −186.1 [−519.9, +136.4] | −227.9 [−697.7, +239.3] |
| Add linear last | +134.2 [−165.3, +427.0] | −197.2 [−498.9, +83.5] | −331.4 [−790.4, +93.4] |
| Add sparse last | −264.3 [−654.4, +127.8] | −272.4 [−642.8, +88.1] | −8.1 [−586.7, +582.3] |
| Add pointer last | +1.2 [−2.0, +4.5] | +1.8 [−1.4, +5.1] | +0.6 [−0.6, +1.8] |
| All three at block starts | +503.1 [−894.3, +1910.3] | −1045.8 [−2424.9, +330.6] | −1548.9 [−3826.7, +686.8] |
| All three after block starts | +27.0 [−289.3, +349.4] | −158.3 [−498.6, +169.1] | −185.3 [−671.1, +282.9] |
| All three with copying off | +76.6 [−268.0, +411.9] | −86.7 [−438.7, +246.1] | −163.3 [−647.8, +321.5] |

The second table subtracts the earlier intervention effect from the later effect before drawing paired intervals. Increasing the context from 16K to 65K is a separate comparison, shown in the right column.
