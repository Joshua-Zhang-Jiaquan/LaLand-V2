# Which predictive information survives pooling?

[Design](DESIGN.md) · [Results](TABLES.md) · [Full aggregates](result.json) · [Capture method](../frozen_pairs/README.md)

On the original four-record layouts, the aligned classifier made 177 correct
predictions out of 192. The pooled pair made 104. With both heads fitted
on the same 768 rows, the aligned head saved 0.911075 nats per answer
[0.751179, 1.098110]. It also outperformed the matched squares and shifted
heads on all 12 layouts. Only 3 layouts were entirely correct. This is a
readout of a small frozen student on the same generated template. It
does not measure a change to the student or a natural language gain.

Use a private feature capture made separately with the published protocol.
From `experiments/icml2027` supply the new local directory as `CAPTURE`.
The command authenticates the manifest and the input sources. Keep
individual features and model parameters private. The capture came from the
same P2 initialization and 192-step fit as the previous generated exercise.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s neural_pairs/tests -q
python -B -m neural_pairs "$CAPTURE" \
  --sha256 654c4809cff6df945b616b9e198116e3562693407743cb441d5d05409e7dafa9 > "$REPLAY"
cmp "$REPLAY" neural_pairs/result.json
python -B -m neural_pairs.table neural_pairs/result.json \
  --sha256 12d0e39e799c339aa1256ed103c56eae3d3c3713eb076cd5c4d1136246fcd369
```

The table rechecks the aggregate scores and paired means. The private capture
is needed to verify whitening, fitted coefficients, individual outcomes
and layout resampling. Numerical libraries can affect whitening and fitted
digests. Two CPU processes in the same environment produced identical
aggregates. No generator IDs, offsets, task-specific weights or archive
assignments are supplied to the classifier at prediction time. The scoring
code knows the answer tokens and the precommitted ordering of the rows.
The weak performance of other readouts does not imply that pooling erases
every signal or that an aligned reader can generalize beyond this template.
