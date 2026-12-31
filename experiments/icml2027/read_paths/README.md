# Second-query contributions

[End of 65K training](ENDPOINT.md) · [Interpretation](RESULTS.md#end-of-65k-training) · [Paired verification](../read_paths_check/README.md)

[Results for step 8,954](RESULTS.md) · [Numerical audit](../read_paths_check/README.md)

The [protocol](DESIGN.md) decomposes the residual correction at fixed F2 weights. There are eight subsets. In each index bit 0 enables the second linear read, bit 1 the second sparse read and bit 2 the pointer correction. Index 0 gives the first-read result and index 7 the trained result. For each path, average the NLL reduction when enabling it under all six orders. The contributions sum to the measured second-read gain for each target. Removing a path from the trained result measures its contribution conditional on both others being enabled.

The [sparse read](../cycle_four/reader.py) sees **48 positions**. The most recent 16 positions are included alongside the 32 positions in the two retrieved pages. The pointer score change uses only the latter 32 positions. A positive sparse contribution alone cannot establish use of distant information. The linear summary also contains recent content. Use the matched [prefix exchange](../source_far/BOUNDARY.md) for the distant identity question.

## Execution

First authenticate a complete [ordinary training archive](../source_65/DESIGN.md) with both F2 and F1, including the independent promotion checks for step 10,882. Use an empty, private folder for each checkpoint. The runner verifies the source scores and retains the per-parent records privately.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m read_paths.run --root "$CYCLE_FOUR" --pilot "$PILOT" \
  --step "$STEP" --profile "$WINDOWS" --records "$SOURCE_PRIVATE" \
  --report "$SOURCE_JSON" --expected "$SOURCE_SHA256" --private "$PRIVATE"
```

For an interrupted attempt, supply `--receipt` with the last separately recorded cumulative digest. A complete rerun adds `--replay` and requires the final digest. Check all 55 pairs. The summary must reproduce before interpreting results. For analysis at two endpoints, place `profile.json`, `source.json`, `paths.json`, `source/` and `paths/` in each private step folder. Call `python -B -m read_paths.trajectory` with the same roots, `--folder` and the two path summary hashes in chronological order under `--expected`.
