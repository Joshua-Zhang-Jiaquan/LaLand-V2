# One read with adaptive sparse prediction

[Protocol](DESIGN.md) · [Replay](README.md) · [Aggregate](result.json)

F1 uses one query (O). F2 uses either the first query (B) or both queries (L). All three keep their trained pointers and use the same 3,840-ID neural prefix. The index receives up to 16,128 IDs. These are 61,440 development targets from 240 documents at seed 42, step 11,778.

## Loss in nats per target

| View | Reader | Overall | English | Chinese | Math | QA |
|---|---|---:|---:|---:|---:|---:|
| native4 | O | 3.6971717 | 3.9450508 | 4.9594460 | 3.0971563 | 2.7870337 |
| native4 | B | 3.6817966 | 3.9212915 | 4.9314919 | 3.0938421 | 2.7805609 |
| native4 | L | 3.6818718 | 3.9216440 | 4.9315978 | 3.0937054 | 2.7805399 |
| adaptive4 | O | 3.3690047 | 3.6707266 | 4.5884952 | 2.7762210 | 2.4405761 |
| adaptive4 | B | 3.3552855 | 3.6520803 | 4.5640243 | 2.7688511 | 2.4361862 |
| adaptive4 | L | 3.3553955 | 3.6524784 | 4.5641187 | 2.7687779 | 2.4362069 |
| adaptive16 | O | 3.3145972 | 3.5871284 | 4.5436478 | 2.7362172 | 2.3913952 |
| adaptive16 | B | 3.3018537 | 3.5713529 | 4.5185133 | 2.7289622 | 2.3885863 |
| adaptive16 | L | 3.3019450 | 3.5717171 | 4.5185753 | 2.7288906 | 2.3885971 |

## Paired loss differences

The relative denominators for O − B, B − L and O − L are O, L and O. A positive B − L is the cost of removing the second read. The signs count positive, negative and tied pairs. Intervals use 10,000 common bootstrap draws of 30 pairs per domain.

| View | Contrast | Difference | 95% interval | Relative % | 95% interval (%) | Signs |
|---|---|---:|---:|---:|---:|---:|
| native4 | O − B | +0.0153751 | [+0.0085916, +0.0223864] | +0.415861 | [+0.2336446, +0.6025460] | 74/46/0 |
| native4 | B − L | -0.0000751 | [-0.0002388, +0.0000863] | -0.002041 | [-0.0065013, +0.0023381] | 60/60/0 |
| native4 | O − L | +0.0152999 | [+0.0085362, +0.0223077] | +0.413828 | [+0.2317153, +0.6005137] | 74/46/0 |
| adaptive4 | O − B | +0.0137192 | [+0.0075726, +0.0200087] | +0.407219 | [+0.2254336, +0.5880478] | 72/48/0 |
| adaptive4 | B − L | -0.0001100 | [-0.0002587, +0.0000381] | -0.003277 | [-0.0077338, +0.0011406] | 56/64/0 |
| adaptive4 | O − L | +0.0136093 | [+0.0074321, +0.0199030] | +0.403955 | [+0.2228887, +0.5850665] | 72/48/0 |
| adaptive16 | O − B | +0.0127435 | [+0.0066149, +0.0189127] | +0.384466 | [+0.2008779, +0.5657436] | 70/50/0 |
| adaptive16 | B − L | -0.0000913 | [-0.0002384, +0.0000546] | -0.002766 | [-0.0072499, +0.0016569] | 55/65/0 |
| adaptive16 | O − L | +0.0126521 | [+0.0065388, +0.0188326] | +0.381710 | [+0.1988111, +0.5627052] | 71/49/0 |

## Prespecified decisions on adaptive 16K

The lower bound for the relative O − B gain passed the zero threshold. The upper bound for the B − L cost passed the 0.10% margin. The joint criterion **passed**. Other views are descriptive.

## Which predictions contributed?

Each contribution to O − B at adaptive 16K divides by all 61,440 targets.

| Observed ID | Targets | Contribution |
|---|---:|---:|
| Receives a vote | 27,130 | +0.00171438 |
| No direct vote | 34,310 | +0.01102910 |

Vote status uses the answer and cannot select a model. These intervals are conditional on one training seed and familiar sources. A matched read count cannot establish training causality, latency or remote recall.

Aggregate SHA-256 `502243e7a4d5f35674ffafe32192936ed8724a2671d4b87036254b9e2c336640`
