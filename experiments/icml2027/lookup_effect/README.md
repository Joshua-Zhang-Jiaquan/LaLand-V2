# Comparing the value of history without changing the reader

[Analysis plan](DESIGN.md) · [Predictor](../calibrated_cache/README.md)

The three rules use different transformations of identical postings.
A comparison of their separate confidence intervals cannot test a change
in the effect of history. Here every resampled pair contributes to all
twelve contrasts, including the differences of differences. The original
posterior is A. C and F share a pooling rule. C maintains two sets of
weights on possible copy fractions, while F keeps the original constant
fractions on every step. A compared with C changes pooling, weights and
address use together.

## Reproduction

Use the original NumPy 1.26.4 environment, a single CPU thread and the
[calibration archive arguments](../calibrated_cache/README.md). From
the ICML experiment root, test the paired algebra with generated data.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s lookup_effect/tests
~~~

Authorized development replay uses a private output and the exact inputs
to the original calibration analysis. Run twice to separate files.
Compare both digests and the report bytes.

~~~sh
python -B -c 'from historical_reader import launch; import sys; launch(["-m","lookup_effect.run",*sys.argv[1:]])' \
    --root "$ROOT" --pilot "$PILOT" --endpoint "$ENDPOINT" --shared "$SHARED" \
    --primary "$PRIMARY" --base "$BASE" --private "$PRIVATE" --receipt "$RECEIPT" > "$OUT"
sha256sum "$OUT"
python -BS -m lookup_effect.table "$OUT" --sha256 "$PIN"
~~~

Using an independently supplied digest, the last command can also verify
an aggregate on the standard library alone. It checks the source,
protocol and schema, twelve overall and 48 domain identities, counts,
scale rules and interval arithmetic. Only the private replay verifies
case-level scores, bootstrap draws and signs. No target ID or case-level
score is published.
