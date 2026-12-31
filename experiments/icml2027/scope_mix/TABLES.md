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

Step 10,882 precedes the 131K training stage. The primary endpoint at 11,394 is pending.
