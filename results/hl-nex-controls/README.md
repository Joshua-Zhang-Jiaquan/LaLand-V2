# Does H improve the Nex-N3 pilot?

2026-12-25 13:38 UTC · [Methods and scripts](../../experiments/hl-nex-pilot/controls/README.md) · [Training audit](../hl-nex-pilot/REVIEW.md)

The H/L checkpoint at step 1,250 reached **4.068223** macro development CE. The two comparisons below address different questions. Disabling H feedback tests whether the trained model uses it at inference. Training the L-only control tests whether the extra H path helped at the same number of training positions.

## Run status

The separate control job is **succeeded** on eight H100s at priority 4. Its latest stage is **complete**. The ongoing H/L trajectory reached step 2,031 of 3,815 at this snapshot. The latest saved checkpoint is step 2,000 with development CE 3.702543.

| Measurement | Progress |
|---|---:|
| H/L step 1,250, full vs zero gate, H100 BF16 | 8 / 8 worker outputs |
| H/L step 1,250, full vs zero gate, CPU FP32 | 32 / 32 windows |
| L-only qualification profile | 120 / 120 updates |
| L-only continuation from step 954 | 296 / 296 updates |
| L-only step 1,250, H100 BF16 | 8 / 8 worker outputs |

Both original checkpoint manifests, weights and optimizer shards passed checksum checks. The 296 matched updates add 155,189,248 positions to a common foundation of 500,170,752. Both arms then cover 655,360,000 positions. The qualification profile is separate from this count.

## Estimates

Positive differences favor full H/L. Each estimate uses the same 32 development windows. The 95% intervals use 10,000 paired document bootstrap draws within domains. Each domain has equal weight in the macro mean. Single-seed results have limited scope.

The two step-1,250 evaluations used identical weights, 165 documents, masks and 130,876 active targets. Disabling feedback changed macro CE by less than 0.00002 in both runs. BF16 on H100 leaves the direction unresolved. FP32 on CPU slightly favors disabling feedback. These results address the immediate effect of feedback at this checkpoint. The matched L-only training comparison addresses its effect during learning.

### Step 1,250 · BF16

[Aggregate metrics](bf16-1250.json) · 196 scored pieces

| Domain | Full H/L | Feedback disabled | Difference | 95% interval |
|---|---:|---:|---:|---:|
| English | 4.7150238 | 4.7150396 | +0.0000158 | [-0.0001012, +0.0001323] |
| Chinese | 5.4594677 | 5.4595065 | +0.0000388 | [-0.0000749, +0.0001374] |
| Math | 3.5133004 | 3.5133549 | +0.0000545 | [-0.0001126, +0.0002219] |
| QA | 2.5850989 | 2.5850087 | -0.0000902 | [-0.0002168, +0.0000316] |
| Macro | 4.0682227 | 4.0682274 | +0.0000047 | [-0.0000595, +0.0000684] |

The 95% interval for the macro CE difference includes zero, so this panel cannot resolve a benefit in either direction.

| Domain | Full H/L | L-only continuation | Difference | 95% interval |
|---|---:|---:|---:|---:|
| English | 4.7150238 | 4.7131338 | -0.0018900 | [-0.0025804, -0.0010239] |
| Chinese | 5.4594677 | 5.4585940 | -0.0008736 | [-0.0021824, -0.0000044] |
| Math | 3.5133004 | 3.5120983 | -0.0012021 | [-0.0026567, +0.0005898] |
| QA | 2.5850989 | 2.5830306 | -0.0020683 | [-0.0024859, -0.0007461] |
| Macro | 4.0682227 | 4.0667142 | -0.0015085 | [-0.0020259, -0.0008915] |

The 95% interval for the macro CE difference favors the comparison arm.

| Arm | Matched updates | Active targets | Positions/s | GPU hours including validation and saves |
|---|---:|---:|---:|---:|
| HL | 296 | 154,970,536 | 36,872 | 9.65 |
| LOW | 296 | 154,970,536 | 47,374 | 7.46 |

### Step 1,250 · FP32

[Aggregate metrics](fp32-1250.json) · 196 scored pieces

| Domain | Full H/L | Feedback disabled | Difference | 95% interval |
|---|---:|---:|---:|---:|
| English | 4.7149443 | 4.7149212 | -0.0000231 | [-0.0000340, -0.0000105] |
| Chinese | 5.4593950 | 5.4593809 | -0.0000142 | [-0.0000321, +0.0000010] |
| Math | 3.5134601 | 3.5134302 | -0.0000298 | [-0.0000483, -0.0000118] |
| QA | 2.5850031 | 2.5849935 | -0.0000096 | [-0.0000332, -0.0000013] |
| Macro | 4.0682006 | 4.0681815 | -0.0000192 | [-0.0000285, -0.0000122] |

The 95% interval for the macro CE difference favors the comparison arm.

### Step 1,500 · BF16

[Aggregate metrics](bf16-1500.json) · 196 scored pieces

| Domain | Full H/L | Feedback disabled | Difference | 95% interval |
|---|---:|---:|---:|---:|
| English | 4.5645024 | 4.5644444 | -0.0000580 | [-0.0001909, +0.0000518] |
| Chinese | 5.2331738 | 5.2331115 | -0.0000623 | [-0.0001713, +0.0000424] |
| Math | 3.3781845 | 3.3781365 | -0.0000480 | [-0.0001804, +0.0001163] |
| QA | 2.4744276 | 2.4744995 | +0.0000718 | [-0.0001208, +0.0001469] |
| Macro | 3.9125721 | 3.9125479 | -0.0000241 | [-0.0000954, +0.0000350] |

The 95% interval for the macro CE difference includes zero, so this panel cannot resolve a benefit in either direction.

The repository contains aggregate metrics only. Model weights, individual document records and cluster identifiers stay on the training infrastructure.
