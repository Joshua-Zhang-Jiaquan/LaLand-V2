# Replay scale and ordering diagnostics

[Results](TABLES.md) · [Aggregate](result.json)

For unfamiliar replica IDs, the ungrouped classifier ranked every matched comparison in the wrong direction. Of 192 examples, 102 lay outside the training feature range. Those 102 contributed 338.53 nats to the overall mean of 339.00. The binary answers account for essentially all of the loss. Arbitrary grouping also reversed the ranking. Future tests must address the geometry and generalization as well as the extrapolated confidence.

From `experiments/icml2027` use the original [plain fit](../value_plain/README.md)
environment and authenticated generated input directories.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s value_shift/tests
python -B -m value_shift --training "$TRAINING" --transfer "$TRANSFER" > "$REPLAY"
sha256sum "$REPLAY"
python -BS -m value_shift.table "$REPLAY" --sha256 "$RESULT_PIN"
```

The [design](DESIGN.md) fixes both original fits and the new shuffle.
The 88th PCG64 permutation is the first satisfying the family constraint.
Only 17 of its 192 groups contain all four row variants. The order digest
uses little-endian uint16 indices. The implementation first verifies that
the unshuffled version exactly reproduces the original grouped distances.

The table checker reads public aggregates only. It checks provenance,
score reconciliation, loss decomposition, count bounds and decision.
Reproducing the ranks, extrapolation counts and individual resamples
requires the authenticated numerical replay.
