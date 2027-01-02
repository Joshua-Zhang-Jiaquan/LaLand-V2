# Short-key continuation after an exact miss

[Design and proof](DESIGN.md) · [Authenticated baseline](../copy_path/PRIMARY.md)

This is a fixed-checkpoint development diagnostic. The experiment leaves
the full keyed predictor B and the intact four-token lookup unchanged.
Support for shorter keys can change the forecast only at a miss. The
same short-key recurrence can run with the intact, cropped or exchanged
prefix. The **fixed** mode uses the prior every time.

## Predict before appending

The following example uses one intact history. Give Index only the
524,032 visible IDs as a one-dimensional uint32 array. Each exact row
is the verified full four-key lookup at the current cursor. Obtain B's
likelihood on the accepted ID independently of this intervention.

~~~python
from backoff_state import EMPTY, State
from backoff_state.lookup import Index

index = Index(prefix)
state = State()  # or State("fixed")
for exact in original_postings:
    short = EMPTY if exact else index.lookup()
    forecast = state.predict(exact, short)
    # P(y) = forecast.base * B(y) plus exp(log_mass) when present
    # in forecast.log_atoms as a (token, log_mass) pair.
    y, keyed_nll = observe_next()
    loss, state = forecast.observe(int(y), float(keyed_nll))
    index.append(int(y))
~~~

Three stable sorts of packed 18-bit IDs index only the prefill. At most
three binary searches and twelve posting reads are needed per miss.
Accepted suffix IDs update small maps for up to 256 steps. Storage grows
linearly with the prefill. Sorted arrays use 12 bytes per entry per length,
plus the prefix, sorting scratch and Python overhead. The full replay also
runs independent prefix scans and high-precision sequence checks. This is
an audit implementation and provides no serving measurement.

## Reproduce

Use the archived CPU environment with NumPy 1.26.4. From experiments/icml2027
the following commands run generated tests only.

~~~bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -BS -m unittest discover -s backoff_state/tests -p test_kernel.py -q
python -B -m unittest discover -s backoff_state/tests -q
~~~

The operator uses the same absolute PILOT, PRIVATE, FIRST and SECOND paths
as the [prior replay](../alignment_repair/README.md). These identify the
development bundle, authenticated short-reader score archive and separate
byte-identical short-reader aggregates. Set OUTPUT to a fresh path stem
outside the repository. The command first requires a byte-identical
reproduction of the keyed result, then writes an aggregate on stdout.

~~~bash
set -euo pipefail
for pass in 1 2; do
  python -B -m backoff_state.run \
    --pilot "$PILOT" --private "$PRIVATE" --first "$FIRST" --second "$SECOND" \
    --expected 6f61ff6cc9ba85143cf30bb63c13df01642e31c53b6d2bff967773f0216498b0 \
    --receipt c63a07ffe0aa23d3329bb2d31abacacff4afd56c0876deb1e5c065f7d7afe8a0 \
    --source fafb4781809b22d609156bfe9491625212d00adaf46b5e02966bb81e24290335 \
    --keyed 7a389cbb4ad5d81ad0f28232e93bcc671b04c53e7641a634f60b8f01d539769b \
    > "$OUTPUT.$pass.json"
done
cmp "$OUTPUT.1.json" "$OUTPUT.2.json"
sha256sum "$OUTPUT.1.json"
~~~

For the public replay, supply a separately witnessed digest PIN and the
result file RESULT. The standard-library checker verifies public identities,
count and likelihood constraints, linked estimates, concentration checks
and joint criteria. Resampling whole pairs and the underlying scans require
the original private records.

~~~bash
python -BS -m backoff_state.table "$RESULT" --sha256 "$PIN" > backoff_state/TABLES.md
~~~

## Interpretation

* The decision uses all four simultaneous bands over all targets. The
  separate first-slot and later-slot summaries are descriptive. Language
  averages weight English and Chinese equally.
* Changed-list contributions compare the position and ID tuples before
  pooling by ID. The current votes can agree after an earlier difference
  changed the posterior. Conversely, two distinct lists can yield the same
  empirical distribution. All contributions include inactive sites in
  their denominator.
* Each eligible target is counted once per view even if all three key
  lengths vote. Vote counts retain multiplicity. Pair signs and token
  wins use tolerance 1e-12. The two trimmed means remove gains and losses
  separately and are descriptive.
* A cumulative excess from reset compares complete prefix losses. It
  gives no guarantee for arbitrary intervals or for the fixed prior.
  Any measured gain concerns reused packed examples and a sparse decoding
  rule. It cannot establish a neural attention or natural-document gain.
