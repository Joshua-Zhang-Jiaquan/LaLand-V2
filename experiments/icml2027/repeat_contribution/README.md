# Contributions from repeated and unsupported tokens

[Decomposition](DESIGN.md) · [Original ordinary comparison](../ordinary_backoff/README.md) · [Receipt protocol](../ordinary_terms/README.md)

Reproduce the registered causal paths on the same 240 development texts.
Only the current target's **scoring and explanation** use its observed ID.
[The observer](measure.py) takes the original posting lists and five
per-token scores from each unchanged call to `ordinary_backoff.score.policy`.
It uses private function bindings to leave the original modules intact.
The local lists are lifted by 12,288 positions **after** the independent
prefix scans, preserving their crop and the chronology of inherited
position weights. The additional recurrence checks every online, keyed
and adaptive term against the archived rule within 2 × 10⁻¹⁰ nats. Single-step
state substitutions never affect subsequent predictions.

## Reproduction

From `experiments/icml2027`, reuse the original eight arguments with a
separately witnessed term receipt. Only the historical authentication
path needs its existing CPU PyTorch and tokenizer environment. It checks
the entire term archive, source and reader identities, source exclusion
and ordinary suffix alignment. There is no model inference or resampling.
Inputs must be private immutable directories. Keep stderr private.

~~~bash
python -B -c 'from historical_reader import launch; import sys; launch(["-m","repeat_contribution.run",*sys.argv[1:]])' \
  --pilot "$PILOT" --root "$ROOT" --private "$PRIVATE" --receipt "$RECEIPT" \
  --endpoint "$ENDPOINT" --shared "$SHARED" --primary "$PRIMARY" --base "$BASE" \
  > "$RESULT"
python -BS -m repeat_contribution.table "$RESULT" --sha256 "$RESULT_SHA256"
~~~

The public verifier takes an independent digest for the canonical aggregate.
It checks the parent pin, sparse loss levels, first and later slot contrasts,
support counts, contributions, domains and decomposition identities.
Recovering original candidate identities or membership of outcome groups
requires private replay.

## Reading the result

The pooled panel and each domain have levels, support, slot contrasts
and five effects. Each effect gives target count, gain, current and
carried contributions. Current plus carried equals gain. Each margin
partitions all targets and reconstructs its effect total. Every sum uses
the **full panel denominator** for that table. The directly supported row
is a subtotal across all supported lengths. Source distance uses the
newest eligible successor voting for the accepted ID. It can differ from
the source of the longest supporting key. Earlier support can coexist with
a copy of the ID in the local fragment that did not qualify. Likewise a
missed ID can be present without ever following the queried key.

Crossing two histories substitutes the control state at the same accepted
position, including its keyed credit. This is an ordered accounting identity.
An exchanged position can refer to different content, and interactions go
to the carried term. The resulting components depend on this ordering.
These are descriptive development statistics. No additional significance
test, claim of learned distant recall or deployment decision follows.

## Tests and cost

~~~bash
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -m unittest discover -s repeat_contribution/tests -v
~~~

The tests use NumPy and the Python standard library with generated inputs.
The public renderer uses the standard library alone. After authentication
the work is three original policy replays per recipient plus constant-sized
state and vote calculations for each suffix position. Each policy retains
the original direct prefix scans and Decimal likelihood checks. Only one
recipient's scores and postings need to be retained at a time beyond the
source archive. Runtime does not measure a deployed decoder.
