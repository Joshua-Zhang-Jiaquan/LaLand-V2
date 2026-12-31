# How concentrated are gains on the F2 training panel?

Call `guard_risk.summarize(values, original, child, strict, guarded)` with the five arrays from one authenticated [guard replay](../guard_replay/DESIGN.md). The caller verifies checkpoint, postings and pair order. The first three reciprocal pairs are English and the other 33 are math. Each of the 72 recipients contributes 256 targets at both neural widths. Only intact histories enter these descriptive summaries. There are no hypothesis tests or selection decisions.

[guard_stats](../guard_stats/__init__.py) validates the token losses including exchanges. Separately, sum buffered minus full and buffered minus strict-child losses over each intact sequence. These are log likelihood ratios to the buffer. Mix the sequence probabilities with the fixed priors below, in log space. Require agreement with the token sums within 10⁻⁹ nats for every recipient, width and contrast.

Under `scores.neural65` and `scores.neural131`, positive gain means lower loss than the buffered posterior B. F and S denote the full and strict-extension posteriors, β = 2^(−1/4) and r = 1 − β.

| Key | Predictor |
|---|---|
| original | (B + F) / 2 |
| strict | (B + S) / 2 |
| full_budget | U = β B + r F |
| strict_budget | V = β B + r S |
| guarded | M = (U + V) / 2 |
| over_full_budget | Full-budget loss minus guarded loss, positive for M |

`mean` is pooled nats saved per target and `total_nats` sums the 18,432 targets. Regressions count recipient mean gains below −10⁻¹². Material harms count losses strictly above 0.0001 nats per target relative to the reference. Positive harm is the negative part of each recipient gain, averaged over all 72 including zeros.

Average the two directions before counting pair signs, domain means, median, deletion statistics and concentration. Absolute pair gains up to 10⁻¹² tie. Positive mass shares use only pair gains above that threshold and are null if none qualify. The highest one or three signed pair gains are removed even when fewer are positive. `omit_pair` gives the minimum and maximum of all 36 leave-one-out means. Tied values retain their magnitude for means and harms. Thresholds apply to reconstructed endpoint gains before rounding.

Run generated cases from `experiments/icml2027`.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s guard_risk/tests -v
```

## After training at 131K

**Three of the 36 reciprocal pairs contributed 71.7% of the guarded policy's positive gains.** Its average advantage over the buffered predictor was 0.007561 nats per target. The median pair had a loss increase of 0.000097. After removing the three largest signed gains, the mean over the remaining 33 pairs was still positive at 0.002211. The deletion calculation is descriptive. It does not give a confidence limit or an independently selected subset.

The [complete result](evidence/step-11394.json) uses the same 72 later training histories with 256 forced targets per recipient. Three pairs are English and 33 are math. These results refer to the fixed 65K neural prediction. The [registered study](../guard_replay/README.md) reports pointwise intervals. The loss increases below are measured relative to the buffered cache. Average harm includes zeros for all recipients without an increase.

| Prior on distant alternatives | Mean gain | Recipients worse | Increase above 0.0001 | Average harm | Worst increase | Top three share of positive gains |
|---|---:|---:|---:|---:|---:|---:|
| Half to full | +0.007649 | 46 | 40 | 0.001025 | 0.002705 | 68.2% |
| Half to strict | +0.004668 | 24 | 21 | 0.000454 | 0.002587 | 85.6% |
| Quarter-bit budget to full | +0.007751 | 46 | 39 | 0.000270 | 0.000676 | 70.2% |
| Quarter-bit budget to strict | +0.004560 | 24 | 20 | 0.000123 | 0.000654 | 88.3% |
| Quarter-bit budget split equally | +0.007561 | 44 | 37 | 0.000182 | 0.000652 | 71.7% |

The unsplit full alternative had the highest average gain. The strict one had the lowest mean harm. Splitting the budget was intermediate on both measures. At a 131K neural width the guarded reader gained 0.007270 on average, 44 recipients still lost, and three pairs accounted for 70.3% of positive gains. These observations caution against an inference about typical prompts. Reproduction requires both authorized archives and the paired guarded report hash `006e9dfda36f00e354eedc3be1cd564df543845b1c6417790155aa995e2852cd`. The maximum sequence discrepancy across the two neural widths at 11,394 was below 3.1 × 10⁻¹⁴ nats.

Two independent CPU replays reproduced the entire paired report including step 10,882. The [paired endpoint](evidence/step-11394.json) retains each recorded maximum discrepancy and all deletion results.

## Before exposure to 131K training

At step 10,882, the **three strongest pairs contributed 71.65% of all positive paired gain** for the guarded rule at 65K neural width. Its median pair gained −0.000094 nats per target while the pooled mean gained +0.007957. Removing those three pairs still leaves a mean of +0.002335. The [authenticated report](evidence/step-10882.json) gives the same calculations for the 131K neural base.

| Intact policy, fixed 65K neural scores | Mean gain | Median pair | Loss increases over 0.0001, of 72 | Mean harm | Top three share of positive gains | Mean excluding top three |
|---|---:|---:|---:|---:|---:|---:|
| Equal prior on buffer and full | +0.008035 | −0.000820 | 38 | 0.001010 | 68.71% | +0.002098 |
| Equal prior on buffer and filtered | +0.004785 | 0.000000 | 21 | 0.000448 | 87.11% | +0.000251 |
| Quarter bit with full | +0.008140 | −0.000217 | 38 | 0.000266 | 70.40% | +0.002455 |
| Quarter bit with filtered | +0.004690 | 0.000000 | 20 | 0.000122 | 89.54% | +0.000418 |
| Quarter bit with both | +0.007957 | −0.000094 | 37 | 0.000180 | 71.65% | +0.002335 |

The unfiltered alternative has the largest observed mean gain while the filtered alternative loses less on the recipients it harms, averaged over everyone. The split policy trades mean gain for lower harm compared with spending the entire distant prior on full history. The 0.0001 cutoff is a descriptive choice made after seeing the earlier average risks. We use neither the cutoff nor the ranking to revise the registered decision. With 33 mathematics pairs and three English pairs the results cannot represent a balanced evaluation.

Two complete replays agreed exactly. The maximum discrepancy between independent sequence likelihoods and summed token contrasts was below 2.26 × 10⁻¹⁴ nats. To reproduce, take the [registered replay command](../guard_replay/README.md#verification), replace `guard_replay.run` with `guard_risk.replay`, append `--guard cc4c9431e84c0db1f3f169ec2134e7affe1ea0c15f38c3d5594271caa113aa50` before the pipe and compare with `guard_risk/evidence/step-10882.json`.
