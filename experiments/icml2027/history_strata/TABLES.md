# Where the loss difference comes from

[Interpretation](README.md) · [Protocol](DESIGN.md) · [Aggregate](result.json)

Positive changes favor the second predictor. Within-group loss differences use targets in that row. Contributions divide by all 16,384 targets and add up to the overall change. Intervals are simultaneous across the 16 contributions for each metric. Accuracy changes are percentage points.

## Native versus Contextual

| Last occurrence | Targets | Within-group NLL gain | NLL contribution [95%] | Corrected / regressed | Accuracy contribution [95%] |
|---|---:|---:|---:|---:|---:|
| Early prompt only | 970 | +0.554103 | +0.032805 [-0.006715, +0.072326] | 61 / 22 | +0.238037 [-0.171714, +0.647788] |
| Kept prompt | 5,323 | +1.316376 | +0.427677 [+0.288848, +0.566507] | 945 / 158 | +4.803467 [+2.685547, +6.921387] |
| Earlier in suffix | 8,851 | +0.801607 | +0.433046 [+0.320124, +0.545968] | 1442 / 360 | +6.604004 [+4.383249, +8.824759] |
| Unseen | 1,240 | -0.712498 | -0.053924 [-0.066660, -0.041189] | 2 / 19 | -0.103760 [-0.195683, -0.011837] |

Overall change of +0.839604 nats and +11.5417 percentage points.

## Calibrated copy versus Contextual

| Last occurrence | Targets | Within-group NLL gain | NLL contribution [95%] | Corrected / regressed | Accuracy contribution [95%] |
|---|---:|---:|---:|---:|---:|
| Early prompt only | 970 | +0.247517 | +0.014654 [+0.001064, +0.028244] | 22 / 25 | -0.018311 [-0.154926, +0.118304] |
| Kept prompt | 5,323 | +0.648809 | +0.210792 [+0.165848, +0.255736] | 414 / 170 | +1.489258 [+1.057267, +1.921249] |
| Earlier in suffix | 8,851 | +0.404279 | +0.218401 [+0.184178, +0.252623] | 814 / 333 | +2.935791 [+2.170433, +3.701149] |
| Unseen | 1,240 | -0.569822 | -0.043126 [-0.054704, -0.031549] | 4 / 13 | -0.054932 [-0.126488, +0.016625] |

Overall change of +0.400720 nats and +4.3518 percentage points.

## Separate address versus Contextual

| Last occurrence | Targets | Within-group NLL gain | NLL contribution [95%] | Corrected / regressed | Accuracy contribution [95%] |
|---|---:|---:|---:|---:|---:|
| Early prompt only | 970 | +0.019445 | +0.001151 [-0.000952, +0.003254] | 9 / 8 | +0.006104 [-0.053834, +0.066041] |
| Kept prompt | 5,323 | +0.001735 | +0.000564 [-0.004795, +0.005922] | 75 / 70 | +0.030518 [-0.145505, +0.206540] |
| Earlier in suffix | 8,851 | -0.000359 | -0.000194 [-0.004802, +0.004414] | 147 / 148 | -0.006104 [-0.330177, +0.317970] |
| Unseen | 1,240 | +0.014001 | +0.001060 [-0.000962, +0.003081] | 5 / 2 | +0.018311 [-0.027806, +0.064427] |

Overall change of +0.002580 nats and +0.0488 percentage points.

## Cropped lookup versus Calibrated copy

| Last occurrence | Targets | Within-group NLL gain | NLL contribution [95%] | Corrected / regressed | Accuracy contribution [95%] |
|---|---:|---:|---:|---:|---:|
| Early prompt only | 970 | +0.456493 | +0.027026 [-0.003187, +0.057239] | 54 / 3 | +0.311279 [-0.076462, +0.699021] |
| Kept prompt | 5,323 | +0.113456 | +0.036861 [+0.000168, +0.073553] | 178 / 68 | +0.671387 [+0.054355, +1.288418] |
| Earlier in suffix | 8,851 | +0.032183 | +0.017386 [-0.005362, +0.040134] | 238 / 195 | +0.262451 [-0.379222, +0.904125] |
| Unseen | 1,240 | -0.023196 | -0.001756 [-0.003603, +0.000092] | 1 / 5 | -0.024414 [-0.072105, +0.023277] |

Overall change of +0.079518 nats and +1.2207 percentage points.

## Frozen contextual reader versus trained Credit

The step 2,048 training screen contains whole-document means. The two halves each contain eight documents from each of four domains. The table shows changes on **all** targets in those documents. It cannot show changes on the early-only tokens themselves.

| Early-only count rank | Documents | Targets | Early-only targets | NLL gain | Accuracy gain |
|---|---:|---:|---:|---:|---:|
| lower | 32 | 8,192 | 269 | -0.039507 | +0.5615 |
| higher | 32 | 8,192 | 701 | -0.056321 | +0.7935 |

Source order broke ties at the boundary in 2 domains. The split uses observed outcomes and is descriptive.
