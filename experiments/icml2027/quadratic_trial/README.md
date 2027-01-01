# Does a learned distance improve the next-token model?

[Registered comparison](DESIGN.md) · [Aggregate results](TABLES.md) · [Frozen classifier](../value_geometry/TABLES.md)

**No on these generated layouts.** All three models retrieved both historical pages on every question with split value positions. All answered 96 of 192 correctly and solved zero complete layouts. The distance model's NLL was 2.14129, versus 0.69318 for the additive control and 0.69320 for the original P2. At the distance weights, replacing the distance with a sum of squares reduced loss by 1.40508 nats per answer [1.30398, 1.49174]. Accuracy stayed at 96. The contrast with the frozen classifier involves several changes, including preprocessing, supervision and learned weights. It cannot identify a single cause of that classifier's advantage.

Use the unmodified [tiny training environment](../soft_pairs/README.md) and independent private output folders. The additive fit completed before an interruption during scoring under shared CPU memory pressure. Resume required the independently computed digest of its completed fit and exact replay of the earlier views. The reused scoring adapter calls its intervention slot `marginal` in progress logs. The [adapter](run.py) invokes the additive branch and stores the intervention as `additive`. The native control was independently checked against the original P2 scores.

## Reproduction

Run from `experiments/icml2027`. No GPU, natural-language training data or trained project checkpoint is required. The training and prediction archives stay private.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m quadratic_trial.run --branch additive --folder "$ADDITIVE"
python -B -m quadratic_trial.run --branch distance --folder "$DISTANCE"
python -B -m quadratic_trial.summary --inputs "$NATIVE" "$ADDITIVE" "$DISTANCE" \
  --sha256 15a1523d27be900616a0d3d5df405ddc820582edc7c3fd6298d3fbddc6b7d85b \
  ba7aeeff8cd2a15bd799b90c05ca243701da35984b762cd1928ffd92bfc45ef4 \
  f050f5a0a0da059700ee9f4c5e943d78b1954096bdd2d4e3fe186b16e5fd6f86 | cmp - quadratic_trial/result.json
python -BS -m quadratic_trial.table quadratic_trial/result.json \
  --sha256 0e33bc9bd459e4865afaad74597525b7d46a6cdcfcf0d9d55b87c7c0113fe8d1 | cmp - quadratic_trial/TABLES.md
python -BS -m unittest discover -s quadratic_trial/tests -q
```

Use the [native P2](../soft_pairs/DESIGN.md) run for `NATIVE`. The short generated questions test how two selected pages are combined. Results cannot establish language quality, performance on long documents, or the benefit of two state updates.
