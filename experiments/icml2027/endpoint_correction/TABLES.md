# Holding the 10B checkpoint fixed

[Design](DESIGN.md) · [Paired training comparison](../wide_language/TABLES.md)

Positive effects mean lower text loss with the correction. The primary measurement uses F2 at 16K. All interventions share the same trained weights within each reader. The last column subtracts the 4K effect from the 16K effect. Each suffix has 256 targets.

| Reader | Effect | 4K | 16K | Change with extra history |
|---|---|---:|---:|---:|
| F2 | Full correction | -0.0000639 [-0.0002343, +0.0001087] | -0.0001048 [-0.0002818, +0.0000713] | -0.0000410 [-0.0002797, +0.0001906] |
| F2 | State alone | -0.0000655 [-0.0002357, +0.0001069] | -0.0001063 [-0.0002837, +0.0000693] | -0.0000407 [-0.0002804, +0.0001909] |
| F2 | Bias alone | +0.0000016 [-0.0000019, +0.0000052] | +0.0000015 [-0.0000022, +0.0000052] | -0.0000002 [-0.0000021, +0.0000018] |
| F2 | Interaction | +0.0000000 [-0.0000000, +0.0000001] | -0.0000000 [-0.0000001, +0.0000001] | -0.0000000 [-0.0000001, +0.0000001] |
| F2 | Full correction without pointer | -0.0000982 [-0.0002847, +0.0000897] | -0.0000968 [-0.0002812, +0.0000888] | +0.0000013 [-0.0002597, +0.0002526] |

Each estimate uses nats per target. The brackets give pointwise paired 95% intervals from 10,000 resamples of whole documents within the four domains. The sum of state alone, bias alone and interaction equals the full correction. These intervals exclude seed variation.

## What changes across documents?

| Reader | Width | English | Chinese | Math | QA | Positive / negative / tied |
|---|---|---:|---:|---:|---:|---:|
| F2 | 4K | -0.0003591 | -0.0000242 | +0.0000978 | +0.0000301 | 126 / 130 / 0 |
| F2 | 16K | -0.0003072 | -0.0000297 | -0.0002333 | +0.0001510 | 116 / 140 / 0 |
| F2 | Change | +0.0000518 | -0.0000055 | -0.0003311 | +0.0001209 | 131 / 125 / 0 |

## CPU baselines and training record

| Reader | Width | Neither | State only | Bias only | Live | GPU live | Mean CPU − GPU | Mean absolute | Max absolute |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [F2](evidence/F2.json) | 4K | 3.6766762 | 3.6767417 | 3.6766746 | 3.6767401 | 3.6767896 | -0.0000495 | 0.0013829 | 0.0058389 |
| [F2](evidence/F2.json) | 16K | 3.6757090 | 3.6758153 | 3.6757076 | 3.6758139 | 3.6756194 | +0.0001944 | 0.0015716 | 0.0115771 |

Each intervention and its baseline use the same CPU path. The GPU column is a separate reproduction check. The reader scores the original 256 documents in the later stages. The 236-document panel used in early training and the 40 long constructed histories are distinct.
