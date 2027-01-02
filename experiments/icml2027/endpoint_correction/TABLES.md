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
| H2 | Full correction | +0.0001073 [-0.0000364, +0.0002569] | -0.0001399 [-0.0003036, +0.0000232] | -0.0002472 [-0.0004709, -0.0000223] |
| H2 | State alone | +0.0001074 [-0.0000363, +0.0002571] | -0.0001394 [-0.0003030, +0.0000239] | -0.0002468 [-0.0004702, -0.0000219] |
| H2 | Bias alone | -0.0000001 [-0.0000011, +0.0000010] | -0.0000005 [-0.0000015, +0.0000006] | -0.0000004 [-0.0000010, +0.0000002] |
| H2 | Interaction | +0.0000000 [-0.0000000, +0.0000001] | +0.0000000 [-0.0000000, +0.0000001] | +0.0000000 [-0.0000001, +0.0000001] |
| H2 | Full correction without pointer | +0.0001362 [-0.0000203, +0.0002990] | -0.0001354 [-0.0003094, +0.0000350] | -0.0002716 [-0.0005173, -0.0000288] |

Each estimate uses nats per target. The brackets give pointwise paired 95% intervals from 10,000 resamples of whole documents within the four domains. The sum of state alone, bias alone and interaction equals the full correction. These intervals exclude seed variation.

## What changes across documents?

| Reader | Width | English | Chinese | Math | QA | Positive / negative / tied |
|---|---|---:|---:|---:|---:|---:|
| F2 | 4K | -0.0003591 | -0.0000242 | +0.0000978 | +0.0000301 | 126 / 130 / 0 |
| F2 | 16K | -0.0003072 | -0.0000297 | -0.0002333 | +0.0001510 | 116 / 140 / 0 |
| F2 | Change | +0.0000518 | -0.0000055 | -0.0003311 | +0.0001209 | 131 / 125 / 0 |
| H2 | 4K | -0.0000605 | +0.0001183 | +0.0002579 | +0.0001137 | 142 / 114 / 0 |
| H2 | 16K | -0.0000291 | -0.0001852 | -0.0002469 | -0.0000983 | 114 / 142 / 0 |
| H2 | Change | +0.0000315 | -0.0003034 | -0.0005048 | -0.0002120 | 112 / 144 / 0 |

## CPU baselines and training record

| Reader | Width | Neither | State only | Bias only | Live | GPU live | Mean CPU − GPU | Mean absolute | Max absolute |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [F2](evidence/F2.json) | 4K | 3.6766762 | 3.6767417 | 3.6766746 | 3.6767401 | 3.6767896 | -0.0000495 | 0.0013829 | 0.0058389 |
| [F2](evidence/F2.json) | 16K | 3.6757090 | 3.6758153 | 3.6757076 | 3.6758139 | 3.6756194 | +0.0001944 | 0.0015716 | 0.0115771 |
| [H2](evidence/H2.json) | 4K | 3.9036228 | 3.9035155 | 3.9036229 | 3.9035155 | 3.9037043 | -0.0001888 | 0.0013516 | 0.0054698 |
| [H2](evidence/H2.json) | 16K | 3.9095145 | 3.9096540 | 3.9095150 | 3.9096544 | 3.9096675 | -0.0000131 | 0.0013399 | 0.0054684 |

Each intervention and its baseline use the same CPU path. The GPU column is a separate reproduction check. The reader scores the original 256 documents in the later stages. The 236-document panel used in early training and the 40 long constructed histories are distinct.
