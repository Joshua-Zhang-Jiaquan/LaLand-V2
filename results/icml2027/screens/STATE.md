# Two tied state updates over one lexical read

The first local loop improved 16K text prediction at 268,435,456 training positions. The exact-answer ranking changed with the training budget. **These measurements do not yet show that the loop uses a longer prefix more effectively.**

![Causal loss through 512 updates and exact answers at two checkpoints](../../../paper/icml2027/results/state.svg)

## What changed

Both runs use the same example order, seed 42, H/L hierarchy, lexical index, copy head design, mask schedule and token decoder. S21 adds a 160-wide local state initialized from the block plan and the mean of the valid retrieved values. Two tied updates mix the 32 hidden slots, then adjust the plan before denoising. The reader selects the pages once. The loop adds 507,520 trainable parameters. It changes random draws for some later weights, including the pointer. This comparison measures complete systems. See the [numerical checks](../../../experiments/icml2027/mechanism_audit/README.md) for the scope of the initialization and gradient audits.

## Matched training exposure

| Updates | Positions | S17 NLL | S21 NLL | S21 − S17, paired 95% interval |
|---:|---:|---:|---:|---:|
| 128 | 67,108,864 | 7.4902 | 7.1900 | −0.3002 [−0.3268, −0.2708] |
| 256 | 134,217,728 | 7.2471 | 7.1673 | −0.0799 [−0.0911, −0.0687] |
| 384 | 201,326,592 | 7.1592 | 7.1024 | −0.0568 [−0.0665, −0.0472] |
| 512 | 268,435,456 | 7.0744 | 7.0249 | −0.0495 [−0.0587, −0.0400] |

At step 512 S21 reduced 16K causal NLL by 0.70%. It reduced 4K NLL from 7.0627 to 7.0155. The improvement in the short-minus-long contrast was 0.0023 [−0.0013, 0.0061] nats per token. The two systems still incurred small losses from a longer prefix. All four 16K domain losses favored S21 at this step. The largest reduction was in QA.

| Endpoint | S17 single pass | S21 local state |
|---|---:|---:|
| Questions with all required pages | 359/512 | 359/512 |
| Causal NLL on linked answers | 3.0222 | 2.9575 |
| Span | 122/128 | 123/128 |
| Latest value | 113/128 | 119/128 |
| Arithmetic | 0/128 | 0/128 |
| Related keys | 0/128 | 0/128 |
| Complete answers | 235/512 | 242/512 |
| Regions hit, English / Chinese | 20 / 20 | 20 / 20 |
| Net single-key recoveries, English / Chinese | 1 / 3 | 2 / 4 |
| Training throughput, positions/s | 421,739 | 410,460 |
| Measured board memory, GiB/card | 72.35 | 72.14 |
| Sampled GPU activity | 99.36% | 98.37% |

The exact-answer difference was +1.37 percentage points [0.59, 2.15]. The separate single-key net difference was +5 points [0.0, 12.5]. S21 clears the early counts with 2/20 in English and 4/20 in Chinese. It does not clear the stronger long-range confirmation requirements. This comparison pools no tasks from the sealed panels.

## First clock crossing

The training clock triggers a checkpoint before the scheduled evaluation when accrued time first crosses one H100-hour. The recorded time below includes that evaluation. Each run used eight H100s.

| Metric | S17 | S21 |
|---|---:|---:|
| Updates | 273 | 264 |
| Recorded trainer H100-hours | 1.0711 | 1.0741 |
| Causal text NLL | 7.2427 | 7.1943 |
| Complete page sets | 359/512 | 359/512 |
| Span answers | 114/128 | 67/128 |
| Update answers | 85/128 | 72/128 |
| Complete answers | 199/512 | 139/512 |

The −11.72 point difference [−15.43, −7.81] reverses the endpoint ranking. A single threshold and one seed cannot establish cost efficiency. We retain the prospective finalist clock, matched length requirements and independent confirmation.

## Verification

The [trajectory](trajectory-21-17.json) pins the [S17](s17-lexical-s42.json) and [S21](s21-local-s42.json) reports. The [replay](../../../experiments/icml2027/analysis_dev/README.md) checks the clock payload hashes and reconstructs language and answer panels. Intervals use 10,000 paired document draws, stratified separately for each panel. They measure document uncertainty conditional on a single seed. Telemetry covers 100 synchronized updates after 20 warmups. Activity is a time fraction. It does not measure floating-point efficiency.
