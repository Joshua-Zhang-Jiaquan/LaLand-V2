# The fixed cue rule closes most of the 65K penalty

On the [same 40 development rows](../donor_65/README.md), F2 scored **4.93909 nats** with its native 65K reader, **4.91089** with the fixed rule, and **4.90951** with a true 4K crop. The rule recovered 95.3% of the original penalty by point estimate. Its remaining difference from 4K is uncertain. The ratio is descriptive. Estimate uncertainty on the paired loss differences below.

| Paired loss difference | Mean [95% interval] |
|---|---:|
| Native 65K minus cued 65K | 0.028195 [0.015265, 0.042624] |
| 4K crop minus cued 65K | −0.001380 [−0.006054, 0.002125] |
| Long writer with local addresses minus cued | −0.002657 [−0.007764, 0.000072] |
| Native minus cued with donated text | 0.024962 [0.015566, 0.035873] |
| Cued loss with donated text minus original | 0.003236 [−0.000044, 0.007917] |
| Change in donated minus original between cued and native | 0.003233 [−0.007057, 0.014989] |
| Native minus cued with pointer disabled | 0.004445 [0.001997, 0.006895] |

For each 32-token block the [unchanged selector](DESIGN.md) retains a remote match only if the observed query and one selected remote page share the registered terminal or extended match. This rule redirected 161 of 320 original blocks to local addresses. It left another 150 blocks local and retained nine with a remote cue. Of 20 reciprocal pairs, 17 improved and three worsened. The sign-flip sensitivity gave 66 extreme assignments out of 1,048,576. This is a symmetry calculation on reused examples.

The first prediction in each block lost 0.01715 nats on average [improvement interval −0.05882, 0.02871]. Later predictions improved by 0.02966 [0.01590, 0.04529]. A rule that benefits average loss can still discard useful cues. These data do not distinguish the cued reader from a simpler full writer using only local addresses. Neither width comparison proves dependence on the distant text. A follow-up [feedback test](../cue_feedback/DESIGN.md) keeps all original addresses and changes only the copy probability.

## Reproduction

Use the [verified donor directory](../donor_65/README.md) as `PRIVATE`. Run the following from the same environment. Each replay authenticates the parent chain, reconstructs every block from its two alternatives and checks all 640 address decisions against a separate prefix-only algorithm. Eight complete input sequences from four target rows are also checked by direct cued CPU BF16 forwards, including pointer-disabled outputs. Each scored block uses the observed prefix. These are teacher-forced losses and do not establish self-fed generation quality or deployment speed. Two executions produced identical [aggregate bytes](evidence/f2-8954.json).

```sh
python -B -m pytest --import-mode=importlib -q -p no:cacheprovider cued_65/tests
python -B -m cued_65.check --root "$ROOT" --pilot "$PILOT" --private "$PRIVATE" \
    --report donor_65/evidence/f2-8954.json \
    --expected f4bd025d5ae253bae7865ed415253c062ec1fbdc2a85d9a9c22b16be4605e826 > cued.json
cmp cued.json cued_65/evidence/f2-8954.json
```
