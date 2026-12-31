# A shared decoder with an online choice of copy strength

[Fixed comparison](DESIGN.md) · [Inference equations](runtime.py) · [F1](evidence/f1-2048.json) · [F2](evidence/f2-2048.json)

We tested the effect of taking some probability away from the copy head when earlier observations favor a vocabulary-only decoder. The two hypotheses use the same hidden states. Each 32-token block starts with equal weights. After each observation, its two likelihoods update one log-odds scalar before the next slot. We can recompute the block loss from the saved joint expert scores. The [streaming implementation](runtime.py) checks prefix causality and agrees with the closed form on synthetic probabilities.

## Development at update 2,048

| Reader | Trained 16K loss | Equal-prior mixture | Gain with 95% interval | Gain on first slot | Gain on remaining slots |
|---|---:|---:|---:|---:|---:|
| F1 | 5.32616 | 5.33515 | −0.00899 [−0.01035, −0.00754] | −0.10138 | −0.00600 |
| F2 | 5.25733 | 5.26652 | −0.00919 [−0.01051, −0.00783] | −0.10446 | −0.00612 |

Positive gain means lower loss for the mixture. All scores include 60,416 targets across 236 documents. The 95% intervals use 10,000 whole-document bootstrap draws stratified by domain. Point estimates were independently recalculated with a scalar implementation using the authenticated private receipts. The identical text, raw vocabulary scores and prefix-dependent copy scores are crucial to the likelihood identity. This calculation cannot evaluate separate free-running continuations.

The trained pointer was useful. Disabling it increased F2's 16K loss to 5.67830. The equal-prior method weakened the initial prediction and failed to compensate later. Resetting every block incurs a fresh prior cost. The corresponding 4K penalties were 0.00804 for F1 and 0.00833 for F2. The longer prefix did not reverse the effect.

The [second address gate](../cued_gate/README.md) is an independent intervention. It changes the ordered pair on 713 of 1,888 blocks here. On that gate the equal-prior update still increased loss by 0.00830 and 0.00849 respectively. The combined change relative to the original trained 16K reader was +0.00203 [−0.00885, 0.01211] and +0.00030 [−0.01048, 0.01023]. We retain the original head. These are development regrades using the archived full and substituted pairs. Later steps require direct measurements.

## Regrade

With the parent study's CPU environment, use the [address receipts](../remote_cues/README.md) for the first step. Supply each reader's own registered checkpoint hash and private directory. For the later steps use the [two-gate replay](../cued_gate/README.md), including its report and report SHA-256. The saved output is an aggregate.

```sh
python -B -m block_trust --arm "$ARM" --step 2048 --expected "$CHECKPOINT_SHA" \
  --root "$ROUND_FOUR" --pilot "$PILOT" --private "$ADDRESS_OUT" > summary.json
python -BS experiments/icml2027/block_trust/oracle.py --arm "$ARM" \
  --private "$ADDRESS_OUT" --summary summary.json
python -B -m block_trust --arm "$ARM" --step 8834 --expected "$STAGE_SHA" \
  --root "$ROUND_FOUR" --pilot "$PILOT" --private "$GATE_OUT" \
  --report "$GATE_REPORT" --pin "$GATE_REPORT_SHA"
```
