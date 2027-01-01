# Replay the P2 full-distance comparison

[Results](TABLES.md) · [Aggregate](result.json)

On the replica panel with unfamiliar IDs, the regularized full-vector distance answered all 192 questions correctly. The fitted scalar direction and the novelty control each answered 96 correctly. Unseen edits vary strongly in the full representation and very little along that single direction. The full classifier still relies on training quartets and the retrieved pages. Tests of the end-to-end language objective on new layouts remain necessary.

From `experiments/icml2027`, use the same absolute authenticated capture
directories and numerical environment as [value_difference](../value_difference/README.md).
The [design](DESIGN.md) fixes the comparison and parent commitment.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s value_geometry/tests
python -B -m value_geometry --training "$TRAINING" --transfer "$TRANSFER" > "$REPLAY"
sha256sum "$REPLAY"
python -BS -m value_geometry.table "$REPLAY" --sha256 "$RESULT_PIN"
```

The last command uses an independently retained aggregate digest and
public evidence only. It checks coverage, parent scores, geometry bounds,
null consistency and the decision. A numerical replay is needed to reproduce
the fits, individual predictions and paired draws. Keep all inputs private.
