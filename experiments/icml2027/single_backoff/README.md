# Adaptive inference at one read

[Observed results](TABLES.md) · [Aggregate](result.json) · [Protocol](DESIGN.md)

The step 11,778 replay covers 240 development texts. The SHA-256 digest of the aggregate is `502243e7a4d5f35674ffafe32192936ed8724a2671d4b87036254b9e2c336640`.

[Design and decision rule](DESIGN.md) · [Two-query control](../ordinary_backoff/TABLES.md) · [Reader terms](../single_terms/README.md)

The question is whether the single read preserves both the native F2
advantage over F1 and a small loss margin after adaptive sparse prediction.
We compare three forecasts per accepted target. The two F2 modes share all
trained parameters. With the sparse predictor the same postings can lead
to different posterior trajectories because the neural probabilities
change. Forcing the weights to be identical would suppress this response.

## Replay from complete authenticated inputs

Use the original development environment and the two private captures.
Use the existing ordinary F2 and shared receipt directories and the native
one-query and intervention archives. Check both new receipts independently.
Keep all input directories immutable and the output under private control
until its projection passes review. Run from `experiments/icml2027`.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
replay='from historical_reader import launch
import sys
launch(["-m", "single_backoff.run", *sys.argv[1:]])'
python -B -c "$replay" --root "$ROOT" --pilot "$PILOT" \
  --endpoint "$ENDPOINT" --one "$ONE" --ordinary "$ORDINARY" \
  --ordinary-receipt "$ORDINARY_PIN" --shared "$SHARED" \
  --primary "$PRIMARY" --base "$BASE" \
  --original "$ORIGINAL" --original-receipt "$ORIGINAL_PIN" \
  --converted "$CONVERTED" --converted-receipt "$CONVERTED_PIN" \
  > "$RESULT"
python -BS -m single_backoff.table "$RESULT" --sha256 "$RESULT_PIN"
```

Here the original folder is the F1 single-query capture. The converted
folder contains the first query at F2 weights. Both captures independently
authenticate the original F2 token losses. The analyzer checks source order,
exclusions, equality of archived probabilities and document bytes, and
the two-read means by domain against the [prior comparison](../ordinary_backoff/TABLES.md).
It checks vote counts against the [decomposition](../repeat_contribution/TABLES.md)
and verifies the contribution identity. The public renderer also checks
cross-reader differences, percentages, signs, decision margins and
implementation digests. Reproducing the paired intervals requires a full
private replay.

## Generated checks

Run `python -B -m unittest discover -s single_backoff/tests -v` with a single
CPU thread. The tests include a direct implementation of the bootstrap,
no-decision cases and changes to future targets. Results on these
development sources cannot justify a larger model or a benchmark claim.
