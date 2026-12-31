# Two address ranges on a shared F2 prediction

Values are nats per token on scheduled training inputs. Positive comparator differences favor the mixture. Positive exchange differences favor the original history. Intervals use the same 10,000 draws of 36 reciprocal pairs, three English and 33 math. The first four rows determine the criteria.

## [Step 10,882](evidence/step-10882.json)

| Contrast | All targets [95%] | First slots [95%] | Later slots [95%] | English | Math |
|---|---:|---:|---:|---:|---:|
| Global pointer minus mix | +0.003111 [+0.000860, +0.006130] | +0.005479 [-0.001105, +0.013786] | +0.003034 [+0.000808, +0.005958] | +0.000083 | +0.003386 |
| Restricted pointer minus mix | +0.003806 [-0.000619, +0.010993] | +0.007556 [-0.002896, +0.024243] | +0.003685 [-0.000679, +0.010681] | +0.015006 | +0.002787 |
| 65K crop minus mix | +0.000721 [-0.004573, +0.007885] | +0.004711 [-0.013534, +0.025685] | +0.000592 [-0.004709, +0.007571] | +0.014253 | -0.000510 |
| Exchanged minus original mix | +0.005134 [-0.000468, +0.013233] | -0.004586 [-0.021644, +0.014964] | +0.005448 [-0.000252, +0.013429] | +0.018851 | +0.003887 |
| Archived FP32 global minus mix | +0.003069 [+0.000819, +0.006090] | +0.005435 [-0.001147, +0.013741] | +0.002993 [+0.000766, +0.005917] | +0.000035 | +0.003345 |
| Both full predictions minus mix | -0.003198 [-0.004382, -0.002064] | -0.004149 [-0.010893, +0.002195] | -0.003167 [-0.004441, -0.001976] | -0.002081 | -0.003299 |
| Both archived FP32 predictions minus mix | -0.003218 [-0.004403, -0.002084] | -0.004171 [-0.010914, +0.002174] | -0.003188 [-0.004461, -0.001998] | -0.002105 | -0.003320 |
| FP32 minus FP64 global | -0.000042 [-0.000044, -0.000039] | -0.000044 [-0.000047, -0.000042] | -0.000042 [-0.000044, -0.000039] | -0.000047 | -0.000041 |

Of 576 original blocks, 60 changed address pairs in 38 histories. Against the global pointer, the mix improved 38 changed blocks, tied 0 and worsened 22. The remaining blocks contributed exactly zero.

Mixing criterion unmet · Extension criterion unmet · Joint criterion unmet

## [Step 11,394](evidence/step-11394.json)

| Contrast | All targets [95%] | First slots [95%] | Later slots [95%] | English | Math |
|---|---:|---:|---:|---:|---:|
| Global pointer minus mix | +0.002994 [+0.000810, +0.005912] | +0.003948 [-0.001058, +0.009871] | +0.002963 [+0.000787, +0.005844] | +0.000383 | +0.003231 |
| Restricted pointer minus mix | +0.003982 [-0.000555, +0.011392] | +0.008616 [-0.002884, +0.027597] | +0.003832 [-0.000598, +0.010962] | +0.015152 | +0.002966 |
| 65K crop minus mix | +0.001288 [-0.004284, +0.008728] | +0.003012 [-0.013361, +0.025452] | +0.001232 [-0.004329, +0.008390] | +0.016673 | -0.000111 |
| Exchanged minus original mix | +0.005615 [-0.000375, +0.013805] | +0.005744 [-0.012085, +0.028916] | +0.005610 [-0.000377, +0.013553] | +0.020951 | +0.004220 |
| Archived FP32 global minus mix | +0.002953 [+0.000770, +0.005871] | +0.003904 [-0.001101, +0.009827] | +0.002922 [+0.000747, +0.005802] | +0.000334 | +0.003191 |
| Both full predictions minus mix | -0.002887 [-0.004316, -0.001603] | -0.004647 [-0.008840, -0.000676] | -0.002831 [-0.004309, -0.001468] | -0.000921 | -0.003066 |
| Both archived FP32 predictions minus mix | -0.002908 [-0.004336, -0.001623] | -0.004668 [-0.008861, -0.000697] | -0.002851 [-0.004329, -0.001488] | -0.000945 | -0.003086 |
| FP32 minus FP64 global | -0.000041 [-0.000044, -0.000038] | -0.000044 [-0.000046, -0.000042] | -0.000041 [-0.000044, -0.000038] | -0.000049 | -0.000040 |

Of 576 original blocks, 60 changed address pairs in 38 histories. Against the global pointer, the mix improved 38 changed blocks, tied 0 and worsened 22. The remaining blocks contributed exactly zero.

Mixing criterion unmet · Extension criterion unmet · Joint criterion unmet

## Paired change after 131K training

| Contrast | All targets [95%] | First slots [95%] | Later slots [95%] | English | Math |
|---|---:|---:|---:|---:|---:|
| Global pointer minus mix | -0.000117 [-0.000345, +0.000102] | -0.001531 [-0.004210, +0.000376] | -0.000071 [-0.000294, +0.000142] | +0.000300 | -0.000155 |
| Restricted pointer minus mix | +0.000176 [+0.000018, +0.000415] | +0.001060 [-0.001008, +0.004061] | +0.000148 [+0.000030, +0.000304] | +0.000146 | +0.000179 |
| 65K crop minus mix | +0.000567 [-0.000528, +0.001665] | -0.001699 [-0.012251, +0.008245] | +0.000640 [-0.000387, +0.001662] | +0.002420 | +0.000399 |
| Exchanged minus original mix | +0.000480 [-0.000976, +0.001932] | +0.010330 [+0.004505, +0.016916] | +0.000163 [-0.001313, +0.001625] | +0.002100 | +0.000333 |
| Archived FP32 global minus mix | -0.000116 [-0.000345, +0.000103] | -0.001531 [-0.004209, +0.000376] | -0.000071 [-0.000293, +0.000143] | +0.000299 | -0.000154 |
| Both full predictions minus mix | +0.000310 [-0.000240, +0.000847] | -0.000498 [-0.005185, +0.004097] | +0.000336 [-0.000172, +0.000842] | +0.001160 | +0.000233 |
| Both archived FP32 predictions minus mix | +0.000310 [-0.000239, +0.000847] | -0.000497 [-0.005185, +0.004097] | +0.000337 [-0.000172, +0.000842] | +0.001160 | +0.000233 |
| FP32 minus FP64 global | +0.000000 [-0.000000, +0.000001] | +0.000000 [-0.000001, +0.000001] | +0.000000 [-0.000000, +0.000001] | -0.000001 | +0.000001 |
