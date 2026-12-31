# Test whether old linear evidence deserves less weight

[Registered protocol](DESIGN.md) · [Implementation](observation.py) · [Private input checks](capture.py) · [Analysis](effects.py)

The treatment halves the carried linear state once after 65,536 positions. New writes enter at full weight. The latest page and two recent lexical pages remain exact. The first test is whether that limited change helps the next predictions at step 11,394, under a fixed causal read and with no fitting. The matched controls include complete linear history, a reset, a change in background counts alone at fixed half state, ordinary 65K and the original global 131K reader. The training workers remain unchanged.

## Verification

Run these tests from `experiments/icml2027` with generated examples and the project packages.

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider aged_linear/tests
~~~

The archive reuses the [original 131K custody checks](../source_131/README.md). Supply the signed source and private mounts, checkpoint step and a fresh destination. The inputs are restricted to training data scheduled after the two checkpoints. Never publish individual histories, token losses, selections or the private paths. Use the environment variable `SOURCE` for the current private source archive and `SOURCE_PIN` for the matching public source report. A different receipt identifies the original private archive.

~~~sh
python -B -m aged_linear.capture --step "$STEP" --root "$ROUND_FOUR" --pilot "$PILOT" \
    --source "$SOURCE" --expected "$SOURCE_PIN" --source-receipt "$SOURCE_RECEIPT" \
    --private "$DESTINATION" > "$OUTPUT"
~~~

Each completed pair writes one cumulative receipt to stderr. To continue an interrupted measurement use the exact last witnessed receipt and add `--receipt "$RECEIPT"`. Recheck the complete archive using both that option and `--replay`. Require byte-identical summaries. The replay reads and validates all private records. It does not rerun the model. The eight detailed checks compare independent reconstruction against absolute page totals clamped below by one, with a limit of 64 times FP32 epsilon. All pairs require the recent-page Full scores from the original run and invariant Reset results under exchange.

After both snapshots pass, run `python -B -m aged_linear.report` with `--root`, `--pilot` and paired arguments in increasing step order for `--source`, `--private`, `--archive` (capture summaries), `--pins` (their file hashes) and `--receipt` (private receipts). The paired analysis uses the same 10,000 draws as the [trained-reader comparison](../reader_transfer_131/DESIGN.md). It checks 36 original estimates per snapshot, including their two domain means and both interval endpoints. This repeated, domain-skewed sample cannot qualify a training recipe.
