# Does the state loop help across all eight designs?

**Language prediction improved in each pair.** The average gain was 0.03117 nats per token [0.02651, 0.03552]. Net single-key recovery changed by +0.625 percentage points [−4.375, +5.625]. The same state mechanism has different effects on text and retrieval.

These are [eight 16K development screens](factorial-full.json) at seed 42. Each trained on 268,435,456 positions. A loop applies the shared deterministic state update twice. Each pair retains its base memory, lexical router and answer reader. The decoder swap changes training supervision as well as inference. The [protocol](../../../experiments/icml2027/factorial_dev/README.md) describes parameter differences, shared document resampling and when the contrasts were specified.

## Equal-position results

NLL changes are loop minus single pass. Negative favors the loop. Net single-key counts subtract successes after evidence removal. The 95% intervals use 10,000 common, stratified document draws. They condition on this training seed and do not correct for the many exploratory comparisons.

| Stack and decoder | 16K NLL, single → loop | NLL change [95% interval] | Linked exact / 512 | Net single key / 40 |
|---|---:|---:|---:|---:|
| [H/L masked](trajectory-21-17.json) | 7.0744 → 7.0249 | −0.04945 [−0.05870, −0.04005] | 235 → 242 | 4 → 6 |
| [H/L AR](trajectory-26-25.json) | 6.9662 → 6.9548 | −0.01143 [−0.02207, −0.00066] | 242 → 236 | 6 → 6 |
| [Flat masked](trajectory-28-27.json) | 6.9757 → 6.9672 | −0.00849 [−0.01191, −0.00497] | 217 → 221 | 11 → 11 |
| [Flat AR](trajectory-30-29.json) | 6.6824 → 6.6271 | −0.05530 [−0.06842, −0.04173] | 221 → 219 | 7 → 6 |

The strongest loop benefit occurred with H/L in the masked pair and with the flat stack in the AR pair. Taking the AR-minus-masked difference in these effects and then subtracting H/L from flat gives −0.08483 nats [−0.10709, −0.06198]. A single average architecture effect obscures this dependence.

S30 leads on text loss at this exposure. Its 0.83% gain over S29 appeared across all four domains. At 4K it gained 0.06542 nats compared with 0.05530 at 16K. Its 4K NLL was 0.0354 lower than its 16K NLL on the same suffix. Averaging over stacks, switching from masked to AR reduced the loop effect on the 4K-minus-16K benefit by 0.01429 nats [0.00910, 0.01944]. This experiment gives no evidence for using more distant text more effectively.

The same S30 checkpoint recovered zero net English keys and six Chinese keys. Its two-answer loss relative to S29 had a paired interval from −5 to 0 answers. Both fall short on English. The development screen cannot establish the required memory gain, sustained compute efficiency or transfer to longer input.

## Time, training cost and verification

The [clock reconstruction](timing-full.json) gives 2.2695 trainer H100-hours through exit for S29 and 2.2581 for S30. Scheduler charges were 2.302 and 2.304. Training qualification gave 361,071 and 357,389 positions/s. Through exit their rates were 262,846 and 264,174 positions/s. At the early one-hour alarms, S29 and S30 had seen 226 and 230 updates. S30 led by 54 linked answers at that point. The gap reversed by step 512. The planned longer matched-cost comparison remains necessary.

The public verifier matched 252 edge estimates with their intervals and reconstructed 399 point estimates. Joint intervals require the private shared document draws.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
python -m factorial_dev.verify results/icml2027/screens/factorial-full.json --full
```
