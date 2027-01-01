# Replay the comparison of page transforms

[Results](TABLES.md) · [Aggregate](result.json)

Replacing the grouped covariance with all-page covariance failed on unfamiliar IDs. The plain classifier answered 67/192 correctly and incurred 339.004 nats of mean loss. The [grouped reference](../value_geometry/TABLES.md) answered 192/192 correctly at 0.000729 nats. This very high loss warrants checking feature scale outside training. Both classifiers still train on balanced quartets. These results cannot establish that grouping is necessary for every possible reader.

From `experiments/icml2027` use the same authenticated synthetic directories
and numerical environment as [value_geometry](../value_geometry/README.md).
The [design](DESIGN.md) fixes all inputs and comparisons.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s value_plain/tests
python -B -m value_plain --training "$TRAINING" --transfer "$TRANSFER" > "$REPLAY"
sha256sum "$REPLAY"
python -BS -m value_plain.table "$REPLAY" --sha256 "$RESULT_PIN"
```

The last command checks a separately witnessed digest, the previous control
fits and panels, arithmetic, counts and the decision from public aggregates.
An authenticated replay is needed to reproduce predictions and draws.

## What changes

`Plain.fit` takes individual pages. It accepts an odd number and has no
quartet or pair axis. Removing that training structure changes the
covariance from between-centroid variation B to B plus within-quartet
variation W. Whitening can therefore attenuate the edit direction.
Original pairs and balanced training batches remain in the classifier.
This diagnostic cannot establish how a random unpaired text stream behaves.

The following counts are products in the principal forward operations for
one pair of 16 × 16 pages. They describe each head separately as written.

| Head | Slot transform | Full Gram matrices | Page transform |
|---|---:|---:|---:|
| Grouped full or plain | 8,192 | 8,192 | 36,992 |
| Diagonal | 8,192 | 8,192 | 272 |
| Euclidean | 8,192 | 8,192 | 0 |
| Raw | 0 | 8,192 | 0 |
| First | 8,192 | 0 | 512 |

The dense transform has 136² entries. Both full variants have the same
inference cost here. Plain fits its page covariance on 1,536 pages versus
384 grouped centroids. Counts exclude fitting, retrieval, slot sorting for
deterministic reductions, normalization, final distance, 96-way output and
audit repeats. Wall time and end-to-end efficiency remain unmeasured.
