# One sparse lookup for two history lengths

[Study design](DESIGN.md) · [Online reader](__init__.py) · [Independent checker](../dual_history_stats/__init__.py) · [Baseline measurements](evidence/step-10882.json)

The 65K neural reader can use a 131K token index while limiting how much irrelevant history can cost it. At F2 update 10,882, a running mixture reduced average loss against either cache length on these 72 histories. Its largest loss increase against the buffered cache fell from 0.02872 to 0.00271 nats per target compared with using the full cache alone. **The benefit of adapting the length weights remains uncertain.** A fixed blend had a similar mean loss.

## After 131K training

The [primary comparison](evidence/step-11394.json) again favored the running mixture over either fixed cache length. **The fixed probability blend still explains the average performance within uncertainty.** On 65K neural context, 46 of 72 recipients lost relative to the buffered cache. The worst increase fell from 0.028218 nats per target for full history alone to 0.002705 for the running mixture. The mixture lost on 24 pairs and gained on ten, with two ties.

| Reference loss minus running mixture, nats per target | 65K neural input [95% interval] | 131K neural input [95% interval] |
|---|---:|---:|
| Buffered cache | +0.007649 [+0.001538, +0.015406] | +0.007355 [+0.001528, +0.014752] |
| Full cache | +0.003147 [+0.001845, +0.004557] | +0.003174 [+0.001866, +0.004593] |
| Fixed blend | +0.000514 [−0.000411, +0.001563] | +0.000428 [−0.000392, +0.001295] |
| Exchanged distant text | +0.008202 [+0.002073, +0.015982] | +0.007908 [+0.002063, +0.015342] |

The change in the buffered comparison for 65K was −0.000386 [−0.001147, +0.000248]. The earlier and later results share a single history panel. Two complete calculations reproduced the entire paired record. The [more conservative prior](../guard_replay/README.md) changes the loss bound and measures harm separately.

## Before 131K training

All gains are in nats per target on the same 18,432 labels. Each cell is the indicated reference loss minus the dynamic mixture loss. Only the exchange row replaces older text. Its reference is the same policy using a partner's distant history. The two columns hold the neural reader fixed at different widths.

| Reference | 65K neural input [95% interval] | 131K neural input [95% interval] |
|---|---:|---:|
| Buffered cache | +0.00804 [+0.00164, +0.01621] | +0.00771 [+0.00163, +0.01548] |
| Full cache | +0.00305 [+0.00177, +0.00445] | +0.00307 [+0.00178, +0.00447] |
| Fixed blend of cache lengths | +0.00046 [−0.00047, +0.00153] | +0.00037 [−0.00046, +0.00127] |
| Exchanged distant text | +0.00859 [+0.00217, +0.01675] | +0.00827 [+0.00215, +0.01605] |
| No external cache | +0.39835 [+0.27786, +0.53918] | +0.39624 [+0.27671, +0.53717] |

Average gains hide uneven performance. With the shorter neural input, the dynamic policy improved on the buffered cache for 10 reciprocal pairs, worsened 24 and tied two. Across individual recipients 45 of 72 got worse. The full cache alone worsened 46. Averaged over **all** recipients with improvements clipped to zero, loss increases fell from 0.00447 to 0.00101. A few large gains can dominate this average. The largest improvement in this table comes from adding a cache of any length.

These are 33 math and three English pairs reused from the [training-stream study](../cache_131/README.md). Its baseline findings motivated this analysis. All intervals resample intact pairs within language, with one trained seed. The first result fails the joint rule because the fixed blend comparison includes zero. The later comparison followed these checks. No method, checkpoint or training decision is selected here.

## How to implement it

An exact lookup returns at most four recent successors. To simulate a narrower cache, remove any successor whose four-token key starts outside the crop. Truncate the remaining match lengths at the boundary and then rerank. Excluded postings precede every retained posting, so no additional posting can enter the top four. This recovers the buffered lookup even when an excluded extension previously won. Both cache lengths share one index, with storage proportional to the full history. The four postings bound the work after the lookup. These observations say nothing about measured GPU latency.

Let P be the neural distribution. Each child has an alternative distribution Q that averages P with its empirical continuation distribution, returning P on a miss. Store two log likelihood ratios a and b for each Q against P on the tokens already observed. Each child initially puts half its weight on P. Averaging their sequence probabilities gives a next-token mixture over P, the buffered Q and the full Q with unnormalized weights **2, exp(a), exp(b)**. The reader emits a neural coefficient and sparse increments in log space. It updates the two scalars after the current label becomes visible.

For any observed suffix of length T, let B and F be its probabilities under the two child predictors, including their own evolving posteriors. The mixture assigns probability (B + F) / 2, at least half of either. Its average loss exceeds the better child's average by at most log(2) / T. At T = 256 this is 0.002708 nats per target. There is no such bound on an individual token's loss. Restarting the prior for a new episode incurs a new bound.

```python
from dual_history import Reader

reader = Reader(prefix_ids, start=65280, targets=256)
for token, base_nll in suffix:
    prediction = reader.predict()
    # prediction.dynamic.neural is the log coefficient of the neural distribution.
    # prediction.dynamic.extra contains (token_id, log_increment) pairs.
    dynamic_nll, static_nll = reader.observe(token, base_nll)
```

## Reproduction

From the experiment directory with CPU-only visibility and one math thread, run the generated tests and reproduce the original training archive first. The independent checker rebuilds all predictions from the two existing child losses and checks the one-bit identity at each prefix. The largest discrepancy in a dynamic target loss was below 2 × 10⁻¹⁴. Repeating the complete analysis produced identical aggregate bytes.

```bash
python -B -m unittest discover -s dual_history/tests
python -B -m unittest discover -s dual_history_stats/tests
python -B -c 'from historical_reader import launch; import sys; launch(["-m","dual_history.run",*sys.argv[1:]])' \
  --root "$ROUND_FOUR" --pilot "$PILOT" --archive "$PRIVATE/source-131-10882" \
  --source b7fe18366a7e27810f0d31ddc5c42b0f506c5ab33d36c6f89995ab9f74c1b00a \
  --receipt 0371f1946512d41394ba48475203fd545d536b980057a6064d5bfbe7231e1cff \
  --cache aa89a9ac1e452ac072135a741cd8725804d246d2eadc48162390fd4c9073416f \
  | cmp - dual_history/evidence/step-10882.json
```

The replayer verifies the original study, including every posting against direct scans. It checks the complete ordered posting hash again after reconstructing both crops from the full lookup. The oracle and exchange runs are validation costs. A deployed request would issue only one lookup per target.
