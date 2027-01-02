# One-read calibration replay

[Observed results](TABLES.md) · [Aggregate](result.json) · [Protocol](DESIGN.md)

The step 11,778 replay covers 240 development texts. The SHA-256 digest of the aggregate is `42df3723c9907ee92c1e09c3fcfc5ab9d19e36081a5c1f9c5d5b7275e0ddb149`.

[Protocol](DESIGN.md) · [Adaptive parent](../single_backoff/README.md) · [Calibration parent](../calibrated_cache/README.md)

This comparison uses existing 4K neural terms for F1, F2 with one read
and F2 with both reads. Only the sparse index sees the intact 16K history.
It makes no neural predictions and sets no selection criterion. The
60 documents per domain exclude the same 16 shared sources as the
two parent analyses.

## Inputs and custody

Start in `experiments/icml2027`. Obtain independent SHA-256 witnesses for
both complete public parent results and the private [single-query
archives](../single_terms/README.md). Supply the original adaptive result
as a canonical JSON file, once that analysis has finished. The calibration
result must match the registered pin below. Failure to authenticate any
result stops the comparison.

Use the same canonical absolute private directories as `single_backoff.run`.
`ORIGINAL` contains F1, `CONVERTED` contains single-read F2 and
`ORDINARY` contains two-read F2. Keep these inputs immutable. The
historical child uses one CPU thread and requires its original Torch and
tokenizer environment for validation only. It never loads model weights,
extends an archive or submits a job.

```bash
umask 077
parents=(
  --backoff "$BACKOFF" --backoff-sha256 "$BACKOFF_PIN"
  --calibrated "$CALIBRATED"
  --calibrated-sha256 f2f49014a4770d95ebe93e77769615b147dc41bf91c1f8d18573968eb5add947
)
replay='from historical_reader import launch
import sys
launch(["-m", "single_calibration.run", *sys.argv[1:]])'
python -B -c "$replay" "${parents[@]}" \
  --root "$ROOT" --pilot "$PILOT" --endpoint "$ENDPOINT" --one "$ONE" \
  --shared "$SHARED" --primary "$PRIMARY" --base "$BASE" \
  --ordinary "$ORDINARY" --ordinary-receipt "$ORDINARY_PIN" \
  --original "$ORIGINAL" --original-receipt "$ORIGINAL_PIN" \
  --converted "$CONVERTED" --converted-receipt "$CONVERTED_PIN" > "$RESULT"
```

Record the complete output commitment separately. Replay into a different
location and compare the bytes before reviewing an aggregate for release.
Keep raw scores, IDs, paths and execution logs private.

## Aggregate review

The public reader takes all three result paths and independently supplied
pins. It uses the standard library only.

```bash
python -BS -m single_calibration.table "$RESULT" --sha256 "$RESULT_PIN" "${parents[@]}"
```

The reader checks both original schemas, matching receipts, the new code
and protocol commitments, domain means, contributions, sign counts, scales,
band arithmetic, likelihood checks and the intact F2 projection commitment.
Only full private replay can verify individual forecasts or reconstruct the
sampling distribution.

## What is verified privately

The adapter observes the already computed postings through private
function bindings. It verifies the original adaptive aggregate byte for
byte, reuses the very same ordered lists for all readers, and checks
the sequential calibrated forecasts against the original observer exactly
and against its independent decimal products within the original tolerance.
The calibration control must reproduce all published intact F2 levels,
including constant mixing and redistributed carry, the work counts,
contributions, prefix audit maxima and carry diagnostics. The old aggregate
contains no per-token digest.

Positive O − B favors F2 at equal reads. Positive B − L is the cost of
removing the second query. Gap change is calibrated (O − B) minus adaptive
(O − B). Direct votes are classified after prediction. A no-vote term
can still change because the neural probability is rescaled. All nine
absolute differences use one paired uncertainty calculation. The relative
intervals are pointwise. The estimates describe familiar development
documents at one training seed.

## Generated checks

The numerical checks use generated rows only and require NumPy.

```bash
PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.." \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s single_calibration/tests -v
```
