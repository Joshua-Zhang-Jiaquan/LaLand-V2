# Validate the packed index on the two F2 development replays

**January 1, 2027**. After the [generated timing comparison](TABLES.md) and before applying either packed build to the development text, use only the eager version for this check. The first replay covers step 11,650. The final replay covers step 11,778 and depends on its own complete development evidence. Keep both main readers and both original statistical decisions frozen.

Only run after the [tracking table](../copy_path/table.py) verifies the four-reader parent or final matched endpoint. Use its original 40 packed histories, reciprocal partners and exact archived neural losses. Rebuild both the intact and exchanged index, starting empty for each history. Call lookup before every observed target, compare ordered triples to the original Python implementation and to its independent direct scan. Shorter views must match their direct scans after cropping. The packed table has no access to the next label at query time. Verify 80 fill operations, 20,480 online decisions and 10,240 accepted target positions per history treatment. Use one packed index at a time.

Require byte-identical public aggregate tables before accepting the packed computation. Run twice. Reveal only digest bindings and aggregate counts. The comparator also constructs the original Python index, so neither memory nor elapsed time of this audit can support a deployment claim. This check establishes implementation equivalence over the registered prefixes. It does not add statistical evidence of a benefit to distant or ordinary prediction, nor does it permit changing a running training or evaluation job.

## Local reproduction

From `experiments/icml2027` use the [reader environment](../historical_reader/README.md) with NumPy and the original dependency paths. Set `FIRST`, `SECOND`, `PILOT` and `PRIVATE` as in the [tracking replay](../copy_path/README.md). Supply the public tracking file as `TRACKING` and its independently recorded SHA-256 as `EXPECTED`. Its parent must have passed publication checks. Run the replay twice and compare outputs in full.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest discover -s suffix_packed/panel_tests -v
python -B -m suffix_packed.replay --first "$FIRST" --second "$SECOND" \
  --pilot "$PILOT" --private "$PRIVATE" --tracking "$TRACKING" --expected "$EXPECTED"
```
