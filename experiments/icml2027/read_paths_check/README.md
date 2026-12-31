# Independent F2 second-query replay at steps 8,954 and 10,882

Run from `experiments/icml2027` in the scoring source snapshot. The checker requires Python and NumPy. Supply an absolute path to the complete private pair archive and the SHA-256 of the separately authenticated summary.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest read_paths_check.test_check -v
python -B -m read_paths_check --private "$PRIVATE" --report "$SUMMARY" \
  --expected "$SUMMARY_SHA256"
```

The checker reconstructs the [experiment](../read_paths/DESIGN.md) from all 55 reciprocal pair records. It verifies the ordered receipt, route digest, page availability, scoring implementation hashes, public aggregate bindings and pointer-off invariance. For each target, it splits every interaction equally among its participating paths by Möbius inversion. It also computes each conditional removal effect directly.

The 65K minus 16K change uses paired observations. The bootstrap draws whole pairs within each domain 10,000 times with seed 42 and averages the sampled rows directly. Linear interpolation of the sorted draws gives the two percentile limits. The checker compares 126 effect summaries, 32 mean losses and 18 native summaries from the [prior study](../source_65/evidence/step-8954.json). Each summary includes the mean, both interval endpoints and four domain means. The absolute tolerance is 1e-12 nats. Metadata and the decision must agree exactly.

The archive supports numerical replay only. Forward passes, dense audit errors, parent identities and the original per-token study alignment rely on the scoring run. The linear length criterion requires positive lower limits for both the 65K level and its paired change. These descriptive intervals concern one checkpoint on future training members. They cannot establish use of distant information or an advantage over a separately trained one-read model.

## Endpoint and paired change

At step 10,882 the maximum discrepancy over the registered summaries was 1.31 × 10⁻¹⁸ nats or less. The [change check](trajectory.py) authenticates both archives, verifies matching addresses, and computes contributions by subset inversion at each endpoint. It subtracts those contributions on the same targets and resamples pairs within domain. The largest absolute discrepancy among the 126 paired effects and their summaries was 1.74 × 10⁻¹⁸. The panels are from the training stream.

~~~sh
python -B -m read_paths_check --step 10882 --private "$LATER" \
  --report read_paths/evidence/step-10882.json \
  --expected 1db77ccfe9f8798c56855763a6e57b354df5a8776eff276c18fe495010c91ea7 \
  | cmp - read_paths/evidence/check-10882.json
python -B -m read_paths_check.trajectory "$EARLIER" "$LATER" \
  | cmp - read_paths/evidence/check-change-10882.json
~~~
