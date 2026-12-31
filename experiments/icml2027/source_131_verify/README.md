# Independent replay of the F2 131K intervention

Run with NumPy from `experiments/icml2027`. The verifier opens no model,
training rows or token data. It reads the aggregate report, binding and
36 pair files. Supply the independently recorded SHA-256 of the exact
report bytes and the final cumulative receipt witnessed during collection.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s source_131_verify/tests -v
python -B -m source_131_verify --private "$ARCHIVE" --report "$SUMMARY" \
    --expected "$SHA256" --receipt "$RECEIPT"
```

For a paired change, list inputs for step 10,882 before step 11,394.
Omitting both trajectory options computes the changes only. With both
options the verifier also checks the complete registered trajectory.

```sh
python -B -m source_131_verify --private "$EARLY" "$LATE" \
    --report "$A" "$B" --expected "$PIN_A" "$PIN_B" --receipt "$RA" "$RB" \
    --trajectory "$CHANGE" --trajectory-sha256 "$CHANGE_PIN"
```

The Python entry points are `audit(private, report, expected, receipt)`
and `trajectory(early, late, path=None, pin=None)`. Each endpoint argument
to `trajectory` is a tuple of the four arguments to `audit`.

## Scope

- Check the file digest chain in numeric order, binding, stage, model
  identity, route commitments, loss columns, flag consistency, and the
  original and donated forced losses wherever addresses were unchanged.
  The reader pins cover the historical snapshot and checkout 5998721.
  The archive binds model and gate digests. Payload and gate replay still
  belong to the [original procedure](../source_131/README.md).
- Rebuild 30 contrasts in FP64 on all positions, the first position in
  each block and the other 31. Each of 10,000 PCG64 draws at seed 42
  samples three English and 33 math pairs with replacement. Each sampled
  index keeps both directions. Sort the sampled means and interpolate
  both limits directly. Numeric tolerance is 2e-12 absolute or 1e-12
  relative. The paired change subtracts earlier from later on each pair.
- Verify the zero-control discrepancies and both interpretation flags.
  An accurately reported failed control remains a failure. The address
  flags support recomputing route summaries. The archive lacks per-block
  repetition labels, so the verifier checks only the published group
  counts, finite means and the weighted identity for the complementary
  groups. It cannot independently assign membership or recover raw pages.
- The cohort comes from later training packets. This is a mechanism
  diagnostic on one seed, with no confirmation or promotion decision.
