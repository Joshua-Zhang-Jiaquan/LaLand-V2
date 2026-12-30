# Reviewing the S17 frequency comparison

Use [review.py](review.py) on the output of the [two-precision protocol](../frequency_audit/DESIGN.md). It pins both the source and the published protected-reader measurements. It requires the first failed comparison at each length, checks the number of failed blocks and the hierarchy of precision bounds, and reconciles 128 reported contrasts across both precisions. The frequency and generation decisions each require agreement of the two readouts under their respective rules. A smaller FP64 discrepancy cannot cancel a failed native comparison.

From the repository root, run these synthetic and mutation tests without training dependencies.

```bash
export PYTHONPATH="$PWD/experiments/icml2027"
python -B -S -m unittest discover -s "$PYTHONPATH/frequency_results/tests" -q
```

After both readings finish, record the digest separately. Run `python -B -S -m frequency_results.review --sha256 "$DIGEST" --pair "$FIRST" "$SECOND"` on two distinct absolute paths to verify that the private review files agree byte for byte and to emit the canonical aggregate. Omit `--pair` to check the release in [screens](../../../results/icml2027/screens). The checks here concern aggregate consistency. Reconstructing each interval needs the private document sums and independent resampling. No live score is implied by the checker tests.
