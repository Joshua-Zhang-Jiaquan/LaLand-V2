# Matched training costs and observed endpoints

Positive loss differences favor the second read. Costs are cumulative H100 hours for the corrected reader. Overhead compares equal-position clocks. Interactions measure the extra gain at 16K versus 4K. Intervals use 10,000 paired document resamples.

## [Step 9,600](evidence/step-9600.json)

5,434,500,096 training positions per reader.

| Pair | Clock | Hours | Overhead | 16K estimated gain | Interaction | Both endpoints positive¹ |
|---|---|---:|---:|---:|---:|---|
| F1 − F2 | Optimizer | 53.838 | +1.20% | +0.011553 [+0.003670, +0.019144] | +0.000391 [-0.001373, +0.002159] | No |
| F1 − F2 | Trainer | 57.431 | +0.86% | +0.011866 [+0.004048, +0.019367] | +0.000430 [-0.001329, +0.002202] | No |
| H1 − H2 | Optimizer | 53.939 | +0.82% | -0.068616 [-0.078059, -0.059225] | +0.001282 [-0.001430, +0.004016] | No |
| H1 − H2 | Trainer | 57.340 | +0.87% | -0.068777 [-0.078211, -0.059404] | +0.001286 [-0.001427, +0.004018] | No |

| Pair | Clock | Earlier | 16K observed gain | Later | 16K observed gain | Later weight |
|---|---|---:|---:|---:|---:|---:|
| F1 − F2 | Optimizer | 9,600 | +0.012848 [+0.005118, +0.020299] | 9,728 | +0.004774 [-0.005498, +0.015115] | 0.160 |
| F1 − F2 | Trainer | 9,600 | +0.012848 [+0.005118, +0.020299] | 9,728 | +0.004774 [-0.005498, +0.015115] | 0.122 |
| H1 − H2 | Optimizer | 9,600 | -0.067242 [-0.076655, -0.057774] | 9,728 | -0.080126 [-0.092044, -0.068607] | 0.107 |
| H1 − H2 | Trainer | 9,600 | -0.067242 [-0.076655, -0.057774] | 9,728 | -0.080126 [-0.092044, -0.068607] | 0.119 |

## [Step 10,240](evidence/step-10240.json)

6,105,588,736 training positions per reader.

| Pair | Clock | Hours | Overhead | 16K estimated gain | Interaction | Both endpoints positive¹ |
|---|---|---:|---:|---:|---:|---|
| F1 − F2 | Optimizer | 73.878 | +1.10% | +0.011987 [+0.004530, +0.019453] | +0.000439 [-0.001306, +0.002235] | No |
| F1 − F2 | Trainer | 81.104 | +0.16% | +0.012916 [+0.005684, +0.020190] | +0.000432 [-0.001334, +0.002262] | No |
| H1 − H2 | Optimizer | 75.054 | +1.43% | -0.086774 [-0.098714, -0.075246] | +0.002618 [-0.000266, +0.005374] | No |
| H1 − H2 | Trainer | 81.342 | +1.03% | -0.086050 [-0.098022, -0.074598] | +0.002676 [-0.000214, +0.005434] | No |

| Pair | Clock | Earlier | 16K observed gain | Later | 16K observed gain | Later weight |
|---|---|---:|---:|---:|---:|---:|
| F1 − F2 | Optimizer | 10,240 | +0.013089 [+0.005842, +0.020360] | 10,368 | +0.007640 [-0.003570, +0.018697] | 0.202 |
| F1 − F2 | Trainer | 10,240 | +0.013089 [+0.005842, +0.020360] | 10,368 | +0.007640 [-0.003570, +0.018697] | 0.032 |
| H1 − H2 | Optimizer | 10,240 | -0.083544 [-0.095380, -0.071987] | 10,368 | -0.096058 [-0.111088, -0.081763] | 0.258 |
| H1 − H2 | Trainer | 10,240 | -0.083544 [-0.095380, -0.071987] | 10,368 | -0.096058 [-0.111088, -0.081763] | 0.200 |

## [Step 10,752](evidence/step-10752.json)

6,642,459,648 training positions per reader.

| Pair | Clock | Hours | Overhead | 16K estimated gain | Interaction | Both endpoints positive¹ |
|---|---|---:|---:|---:|---:|---|
| F1 − F2 | Optimizer | 89.873 | +1.01% | +0.014917 [+0.007650, +0.022054] | +0.001397 [-0.000305, +0.003086] | No |
| F1 − F2 | Trainer | 97.197 | +0.22% | +0.017366 [+0.010076, +0.024536] | +0.001345 [-0.000385, +0.003044] | No |
| H1 − H2 | Optimizer | 92.015 | +1.77% | -0.094026 [-0.108138, -0.080243] | +0.002659 [-0.000199, +0.005459] | No |
| H1 − H2 | Trainer | 98.506 | +1.47% | -0.093207 [-0.107243, -0.079477] | +0.002683 [-0.000177, +0.005489] | No |

| Pair | Clock | Earlier | 16K observed gain | Later | 16K observed gain | Later weight |
|---|---|---:|---:|---:|---:|---:|
| F1 − F2 | Optimizer | 10,752 | +0.018113 [+0.010698, +0.025333] | 10,880 | +0.003964 [-0.006719, +0.014344] | 0.226 |
| F1 − F2 | Trainer | 10,752 | +0.018113 [+0.010698, +0.025333] | 10,880 | +0.003964 [-0.006719, +0.014344] | 0.053 |
| H1 − H2 | Optimizer | 10,752 | -0.086762 [-0.100666, -0.073450] | 10,880 | -0.105451 [-0.121494, -0.089539] | 0.389 |
| H1 − H2 | Trainer | 10,752 | -0.086762 [-0.100666, -0.073450] | 10,880 | -0.105451 [-0.121494, -0.089539] | 0.345 |

¹ Both observed 95% lower bounds must exceed zero. Interpolation assumes that the unobserved control loss changes linearly over that time interval.
