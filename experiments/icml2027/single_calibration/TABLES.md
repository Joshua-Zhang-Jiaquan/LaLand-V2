# Single-read prediction with calibrated sparse history

[Protocol](DESIGN.md) · [Reproduction](README.md)

These 61,440 targets come from 240 familiar development documents at step 11,778 and seed 42. O is F1, B uses the first F2 query and L uses both F2 queries. All use the trained pointer, 4K neural input and the same intact 16K sparse index.

## Loss in nats per target

| Policy | Reader | Overall | English | Chinese | Math | QA |
|---|---|---:|---:|---:|---:|---:|
| Adaptive | O | 3.3145972 | 3.5871284 | 4.5436478 | 2.7362172 | 2.3913952 |
| Adaptive | B | 3.3018537 | 3.5713529 | 4.5185133 | 2.7289622 | 2.3885863 |
| Adaptive | L | 3.3019450 | 3.5717171 | 4.5185753 | 2.7288906 | 2.3885971 |
| Calibrated | O | 3.2787090 | 3.5586607 | 4.4805713 | 2.7155340 | 2.3600700 |
| Calibrated | B | 3.2662637 | 3.5444006 | 4.4565654 | 2.7095742 | 2.3545145 |
| Calibrated | L | 3.2663496 | 3.5447482 | 4.4565872 | 2.7095447 | 2.3545183 |

## Matched changes

The adaptive O − B gap was +0.0127435 nats per target (pointwise 95% [+0.0066149, +0.0189127]). Positive O − B favors F2 at equal reads. Positive B − L is the cost of removing the second query. A positive gap change means calibration widened O − B relative to the adaptive predictor.

| Calibrated contrast | Targets | Difference | Joint 95% | Pointwise 95% | Pairs + / − / = |
|---|---:|---:|---:|---:|---:|
| O − B, All | 61,440 | +0.0124453 | [+0.0044144, +0.0204762] | [+0.0066065, +0.0183556] | 72 / 48 / 0 |
| O − B, Vote | 27,130 | +0.0017104 | [-0.0005026, +0.0039235] | [+0.0000835, +0.0033082] | 71 / 49 / 0 |
| O − B, No vote | 34,310 | +0.0107349 | [+0.0030397, +0.0184300] | [+0.0051495, +0.0163886] | 72 / 48 / 0 |
| B − L, All | 61,440 | -0.0000859 | [-0.0002819, +0.0001100] | [-0.0002270, +0.0000543] | 54 / 66 / 0 |
| B − L, Vote | 27,130 | -0.0000222 | [-0.0001059, +0.0000614] | [-0.0000839, +0.0000395] | 62 / 58 / 0 |
| B − L, No vote | 34,310 | -0.0000637 | [-0.0002579, +0.0001305] | [-0.0002066, +0.0000755] | 53 / 67 / 0 |
| Gap change, All | 61,440 | -0.0002982 | [-0.0019015, +0.0013051] | [-0.0014629, +0.0008718] | 54 / 66 / 0 |
| Gap change, Vote | 27,130 | -0.0000040 | [-0.0028204, +0.0028125] | [-0.0020564, +0.0020615] | 51 / 69 / 0 |
| Gap change, No vote | 34,310 | -0.0002942 | [-0.0023107, +0.0017222] | [-0.0017898, +0.0011552] | 62 / 58 / 0 |

Vote and no-vote rows divide by all targets, so their contributions add to each effect. Vote status uses the observed ID. Each domain gets equal weight.

| Difference | Overall | English | Chinese | Math | QA |
|---|---:|---:|---:|---:|---:|
| Adaptive O − B | 0.0127435 | 0.0157755 | 0.0251345 | 0.0072550 | 0.0028089 |
| O − B, All | 0.0124453 | 0.0142601 | 0.0240058 | 0.0059597 | 0.0055554 |
| O − B, Vote | 0.0017104 | 0.0034172 | 0.0004814 | -0.0008629 | 0.0038059 |
| O − B, No vote | 0.0107349 | 0.0108429 | 0.0235245 | 0.0068226 | 0.0017495 |
| B − L, All | -0.0000859 | -0.0003476 | -0.0000218 | 0.0000295 | -0.0000038 |
| B − L, Vote | -0.0000222 | -0.0000736 | -0.0000837 | -0.0000164 | 0.0000847 |
| B − L, No vote | -0.0000637 | -0.0002740 | 0.0000619 | 0.0000459 | -0.0000885 |
| Gap change, All | -0.0002982 | -0.0015154 | -0.0011287 | -0.0012953 | 0.0027466 |
| Gap change, Vote | -0.0000040 | -0.0005103 | -0.0028503 | -0.0017000 | 0.0050447 |
| Gap change, No vote | -0.0002942 | -0.0010051 | 0.0017217 | 0.0004047 | -0.0022982 |

| Relative loss change | Percent | Pointwise 95% |
|---|---:|---:|
| (O − B) / O | +0.379578 | [+0.202435, +0.554694] |
| (B − L) / L | -0.002630 | [-0.006964, +0.001660] |

The joint critical value was 2.698812 across nine absolute quantities. All intervals use 10,000 common bootstrap draws of 30 whole pairs per domain. Zero-width bands carry no directional interpretation.

The archived adaptive comparison and intact calibrated F2 aggregates were replayed. The original calibration aggregate cannot authenticate individual token values. These descriptive estimates cannot establish training causality, generalization or speed.

Adaptive SHA-256 `502243e7a4d5f35674ffafe32192936ed8724a2671d4b87036254b9e2c336640`

Calibration SHA-256 `f2f49014a4770d95ebe93e77769615b147dc41bf91c1f8d18573968eb5add947`
