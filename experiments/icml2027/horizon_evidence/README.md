# Choosing a history length after seeing earlier targets

[Results](TABLES.md) · [Fixed protocol](DESIGN.md) · [Online predictor](../horizon_posterior/README.md) · [Independent reference](../horizon_oracle/README.md)

The proposed mixture improved on the full index in 18 of 20 reciprocal pairs, by 0.00771 nats per token on average. Its larger average improvement over the local index (0.11518) came from just five positive pairs. Using the simpler global posterior alone gave a slightly lower mean loss, 4.200811 against 4.201022. None of the three decision rules passed. These are development comparisons on the same 40 constructed histories used in the earlier study.

The oldest entries were helpful on a few histories. Removing the three most favorable pairs changed the mean gain against an exchanged opening from +0.08252 to −0.01345. The evidence does not justify a claim about general use of text more than 262,144 positions away. The conditional mixture and its global control use the same neural scores and one lookup. Neither measures an improvement in the learned attention weights.

## A limit on losses

All three child predictors share the same neural base. Each keeps at least half its sequence probability in the posterior mixture starting at the first scored token. For any prefix of the scored suffix, the global predictor averages three child sequence probabilities. The conditional predictor multiplies separate three-way averages within each match class. By the arithmetic–geometric mean inequality, that product is at least the geometric mean of the three child sequence probabilities. This applies even when each child updates on observations outside the current class. Both outer predictors therefore retain at least half the neural sequence probability.

On a miss, all three children assign the neural probability. At most three other classes can reduce the conditional likelihood relative to a fixed child. It retains at least 1/27 of that child's probability and the global predictor retains at least 1/3. Their equal sequence mixture retains at least 5/27. These are tighter versions of the [registered bounds](DESIGN.md). They do not depend on the observed results.

* The worst excess cumulative loss relative to the 4K neural base is log(2) nats, about 0.00271 nats per target over 256 targets.
* Relative to any fixed child, it is log(27/5) nats, about 0.00659 nats per target over 256 targets.

These guarantees start at a reset. They give no bound on an arbitrary interior interval, on added latency, or on regret to a per-token oracle. The intact observations include a worst neural regression of 0.693141 nats, close to the bound. Thirty-one of the 40 histories lost to the local index. The observed best mean can conceal frequent small errors.

## Checks and reproduction

From `experiments/icml2027`, the following tests use generated examples only.

~~~bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
for part in horizon_evidence horizon_posterior horizon_oracle
do
    python -B -m unittest discover -s "$part/tests" -q
done
python -BS -m horizon_evidence.table horizon_evidence/result.json \
  --sha256 32debaa241255d0f1c9be1c6bcc8f66f51a0ccde69c956910c5be41240521121 | cmp - horizon_evidence/TABLES.md
~~~

The full replay requires both verified [endpoint](../remote_endpoint/README.md) and [short-reader](../short_endpoint/README.md) archives. Use the same historical reader environment as the original evaluation. The command is read-only. It rejects incomplete panels, changed scores or different commitments and cannot fill missing observations. It regenerates the prior aggregate exactly before running the new predictor. The shorter index checks use separate strict-prefix scans. The new probability checks use an independent [cumulative calculation](../horizon_oracle/README.md).

~~~bash
python -B -c 'from historical_reader import launch
import sys
launch(["-m","horizon_evidence.run",*sys.argv[1:]])' \
  --root "$ROUND" --pilot "$PILOT" --private "$ENDPOINT" --rows "$SHORT" \
  | cmp - horizon_evidence/result.json
~~~

No new model loading, standalone 524K evaluation, optimizer credit or sealed data are involved.
