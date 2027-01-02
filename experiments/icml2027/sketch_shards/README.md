# Reusing the two training passes safely

[Fixed study](../sketch_trial/DESIGN.md) · [Registered learner](../sketch_trial/training.py) · [Tests](tests/test_shards.py)

Each fitting history can produce one pair of L and S rows and a later pair of F and R rows. L and S use one frozen transform. F and R use that transform and the S vector trained on the opposing fold. Keeping the feature rows locally avoids repeating the first search for every fit. The [primary timing](../sketch_clock/DESIGN.md) rebuilds the entire index at each request. It cannot reuse these rows.

## Fit sequence

The caller supplies a trusted receipt for each input, authenticates the checkpoint and native trace, and verifies that training and development have disjoint rows and target suffixes. Keep the private cache, the fitted vectors and individual scores outside version control.

1. Call `fit_transform` on the 16,128 prompt positions for each of the 192 training histories in order. Check `transform_signature` on reload. Freeze the training code and trace receipts too.
2. For each training row call `requirements` with stage LS, the implementation and capture digests and the transform signature. Pass the pair and changed-code count from `generate` into `encode`. Store the bytes privately. Retain a separate, authenticated receipt for the returned metadata.
3. Given verified metadata and the expected requirements, call `decode` with L or S. Stream these batches to `optimize` in the exact order of `FITS[name]`. Reuse the S input rows, with disjoint subsets, for S_even and S_odd. Require convergence. Use `check_fit` to match each returned coefficient vector to the objective, expected row count and cumulative candidate count.
4. Generate FR using the two opposite-fold S fits. Each cached pair binds only the applicable coefficient digest. The same F and R labels are attached after constructing both proposals. Preserve the registered identical-address negative control. Fit F and R separately on these 192 pairs.
5. Run `evaluate` on training-validation rows 192 through 239 with the four complete fits. For these rows the feedback source is S fitted on all 192 fitting documents. Call `validation` for every row and `summarize` in original order. Authenticate the complete report together with source, code, normalizer and all six coefficient digests before opening the development comparison. Keep all four readers.

## Checks

The cache contains candidate features and native log probabilities for optimization. It intentionally omits ranking metadata. Do not use it to score greedy predictions. Rebuild each scoring batch from the causal trace. A changed parent, row, capture, fold, archive or candidate count invalidates the corresponding private cache. A checksum from the same unverified sidecar is insufficient to authenticate a cache. Match it against the separate receipt log.

Run from the experiment directory with a C++17 compiler, NumPy and SciPy installed.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s sketch_shards/tests -v
~~~

The generated checks compare in-memory and reloaded arrays, exact optimization outputs and paired validation totals. They reject changed inputs and folds, corrupted archives, incomplete validation and mixed labels. They do not establish the quality of a fitted reader.
