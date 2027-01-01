# Replay the frozen value comparison

**[Results](TABLES.md)** · [Aggregate](result.json)

The quadratic readout learned the direction that changed within each
training quartet while downweighting variation between backgrounds.
It recovered all 192 answers in each split-position panel, including
every four-query layout. Changing the value IDs or adding other examples
of the same IDs reduced accuracy to 96/192 on both sets. With unfamiliar
IDs the primary loss rose to 2.869 nats per answer, far above the 0.693
for a predictor splitting mass equally between the two common answers.
The [aligned control](../neural_views/TABLES.md) was more robust to both
changes. The new head has access to training group membership. The
original aligned head does not use that information in its feature map.

These frozen synthetic results are evidence for reading familiar
distinctions at arbitrary tested slots. They provide no evidence of a
language-model gain from a second transition. Verify the report with

```sh
python -BS -m value_contrast.table value_contrast/result.json --sha256 b2af709b89ac8cb801e8457e532d9cec023629ba1b3cecd484069c2ffd2ea712 | cmp - value_contrast/TABLES.md
```

Run from `experiments/icml2027` with the original numerical environment.
The [registered plan](DESIGN.md) fixes the two manifests and the original
fit and transfer aggregates. Use absolute directories for the authenticated
[fitting](../frozen_pairs/README.md) and [transfer](../frozen_transfer/README.md)
arrays. No original case outputs or fitted coefficients enter the report.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s value_contrast/tests
python -B -m value_contrast --training "$TRAINING" --transfer "$TRANSFER" > "$REPLAY"
sha256sum "$REPLAY"
python -BS -m value_contrast.table "$REPLAY" --sha256 "$RESULT_PIN"
```

Use the independently retained digest of the aggregate as `RESULT_PIN`.
The last command needs only the standard library and public records. It
checks original score identities, encoder sharing, coverage, signs, means,
interval consistency and decisions. Rechecking predictions, map invariance
and individual bootstrap draws requires an authenticated numerical replay.
Slot sorting fixes the order of floating-point reductions. This diagnostic
includes no timing comparison or end-to-end learning.
