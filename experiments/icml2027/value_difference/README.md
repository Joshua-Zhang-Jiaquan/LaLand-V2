# Frozen P2 distance replay

[Results](TABLES.md) · [Aggregate](result.json) · [End-to-end comparison](../soft_pairs/README.md)

On replica layouts with distractors, squared distance solved all 12 layouts after the product solved none. Subtracting the page scores cancels a shift they share. On unseen IDs the same change made predictions more confident at chance accuracy, raising loss by 2.73 nats. These are classifier results with a frozen encoder and a supervised training contrast. The full language models still need to learn the comparison.

Use the [registered manifests](DESIGN.md) and the same numerical environment
as [value_contrast](../value_contrast/README.md). From `experiments/icml2027`
run the following with absolute private capture directories.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s value_difference/tests
python -B -m value_difference --training "$TRAINING" --transfer "$TRANSFER" > "$REPLAY"
sha256sum "$REPLAY"
python -BS -m value_difference.table "$REPLAY" --sha256 "$RESULT_PIN"
```

Use an independently retained digest as `RESULT_PIN`. The last command uses
only public aggregates and the standard library. It checks parent scores,
shared encoder hashes, panel coverage, effect directions and bounds, complete
layout counts and the registered decision. Reproducing fits, scalar shifts
and bootstrap draws requires the private numerical replay. The complete-rate
gain is a fraction of 12 layouts, so a gain of one means 12 additional layouts.
