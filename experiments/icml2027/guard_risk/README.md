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
