# Does a second query help at 65K?

**The linear correction misses its prespecified criterion.** Its mean contribution at 65K is +0.000045 nats per target. The 95% interval includes zero, as does the paired change from 16K. Enabling the full second read reduces NLL by 0.000134 at 65K on average. Its interval includes zero too. The data are consistent with small benefits or costs.

[Study design](DESIGN.md) · [Full estimates](evidence/step-8954.json) · [Independent verification](evidence/check-8954.json)

The F2 checkpoint was frozen at the end of the initial 120 updates at 65K. All weights and the first read were fixed. The eight combinations of linear, sparse and pointer corrections score the same 28,160 terminal tokens at both widths. The reader sees 110 distinct uninterrupted segments scheduled for **later training**. This is a mechanism diagnostic. The estimates cannot be used to tune the recipe or evaluate generalization.

## Step 8,954 on continuous training histories

Each cell is a reduction in NLL in **millionths of a nat per target** with a paired 95% interval. Positive values favor enabling the component. The final column uses paired changes on the same targets. The first row is primary.

| F2 intervention | 16K | 65K | 65K minus 16K |
|---|---:|---:|---:|
| Linear share | −58.2 [−194.9, +83.1] | +44.6 [−103.5, +190.3] | +102.8 [−92.9, +295.0] |
| Sparse share | −13.8 [−208.4, +180.8] | +89.4 [−80.6, +251.4] | +103.2 [−157.4, +354.8] |
| Pointer share | −1.7 [−5.4, +1.9] | −0.4 [−4.5, +3.5] | +1.3 [−0.0, +2.7] |
| All three corrections | −73.7 [−293.7, +154.0] | +133.6 [−94.4, +359.3] | +207.3 [−121.8, +530.1] |
| Add linear last | +53.2 [−162.1, +276.7] | +184.0 [−3.5, +371.3] | +130.7 [−145.1, +399.5] |
| Add sparse last | +97.7 [−153.5, +347.1] | +228.7 [+15.2, +451.9] | +131.0 [−197.7, +461.9] |
| Add pointer last | −1.7 [−5.4, +1.9] | −0.4 [−4.5, +3.5] | +1.3 [−0.0, +2.7] |
| All three at block starts | −573.7 [−1508.8, +345.4] | +795.9 [−315.6, +1962.6] | +1369.6 [−258.5, +3074.2] |
| All three after block starts | −57.6 [−282.1, +175.8] | +112.2 [−116.3, +339.4] | +169.8 [−163.9, +495.8] |
| All three with copying off | −61.7 [−301.6, +183.8] | +38.1 [−185.8, +266.8] | +99.8 [−231.5, +422.7] |

The shares average marginal gains over all six orders. The “add last” rows keep both other paths on. Adding sparse last gives a small positive effect at 65K. The paired length change is uncertain and this is one of many secondary comparisons. The exact read always includes the most recent 16 positions. This contrast cannot establish a gain from retrieving distant evidence.

The [separately trained F1 and F2](../source_65/README.md) differ by 0.01522 nats per target in favor of F2 at 65K. Removing the second query inside frozen F2 is a different intervention. Training may change the first read, shared representations and optimization. A fresh matched training control is needed to attribute that gap. The [buffered swap](../source_far/README.md) separately shows sensitivity to distant content in the linear path.

## Verification

All 55 reciprocal pairs were retained. Intervals use 10,000 paired draws within domain at seed 42. FP64 normalization and duplicate pooling were checked against 32,768 complete-distribution scores on eight parents. Maximum error was 0.00000180 nats. The older FP32 calculation differed by up to 0.000220, with five of 112,640 terms above 0.0002. All effects here use the more precise calculation.

The private archive reproduced the report byte for byte. The [independent checker](../read_paths_check/README.md) reconstructed 126 effects and 32 subset losses to within 1.1 × 10⁻¹⁸ nats by splitting interactions instead of iterating the six orders. It also matched 18 earlier summaries to within 3.6 × 10⁻¹⁵. This validates the arithmetic on archived predictions. It does not rerun the model.

Recreate the table with `python -BS read_paths/table.py` from the experiment root. The next eligible measurement is step 10,882 on the same fixed panel, subject to the original development checks.
