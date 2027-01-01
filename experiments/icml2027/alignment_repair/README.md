# Repairing a failed distant match

[Results](TABLES.md) · [Aggregate](result.json)

[Prospective comparison](DESIGN.md) · [Keyed baseline](../copy_path/PRIMARY.md) ·
[Verified neural inputs](../short_endpoint/README.md)

## Causal API

Call once per recipient, separately for each view. The default mode learns
alignment weights online. The uniform control uses the identical lookup
stream. Give the exchange loop the partner opening and lookup stream for
that exchanged history. Supply the **intact keyed** NLL to every observation.

~~~python
from alignment_repair import State

state = State()  # or State("uniform")
for row in posting_rows:
    forecast = state.predict(row, opening)
    # Distribution is forecast.base times B plus exp(log_mass) for each
    # (token, log_mass) in forecast.log_atoms. No target is required here.
    token, intact_keyed_nll = observe_next()
    loss, state = forecast.observe(token, intact_keyed_nll)
~~~

The caller authenticates the complete newest-four posting list before each
target, ordered by decreasing absolute successor position. Each entry gives
position, successor ID and match length. Supply only the visible opening
slice of exactly 258,048 IDs. Never pass the current or future token to
the lookup or to the baseline. The state stores at most twelve starts
and twelve relative log weights. On each of up to four misses it reads at
most twelve additional IDs. It coalesces repeated IDs for prediction and
keeps their weights distinct for updating. This is extra work on top of
the unmodified full index and short neural reader. The audit includes
linear scans and high-precision arithmetic and measures no serving time.

## Reproduce

Run from experiments/icml2027 in the archived CPU environment with NumPy
1.26.4. Unit tests use generated inputs only. The first command below the
environment settings runs the causal and product checks without NumPy.

~~~bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -BS -m unittest discover -s alignment_repair/tests -p test_forecast.py -q
python -B -m unittest discover -s alignment_repair/tests -q
~~~

The full replay requires the original operator's authenticated development
bundle and short-reader archive. Use the same absolute PILOT and PRIVATE
paths and distinct independently captured FIRST and SECOND short-reader
aggregates as the [step 11,778 keyed replay](../copy_path/README.md).
OUTPUT is a fresh path stem outside the repository. The original runner
checks the receipts and every posting. The observer retains its intact and
exchanged posting streams in memory. The command checks a byte-identical
reconstruction of the prior aggregate before it scores any intervention.

~~~bash
set -euo pipefail
for pass in 1 2; do
  python -B -m alignment_repair.run \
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

## Reading the aggregate

Only the all-target simultaneous lower bands determine the joint decision.
Levels, contrasts, medians, directions and trimmed means use whole reciprocal
pairs. The first and later slots refer to each 32-token prediction block.
No case-level outputs are written.

* Armed counts eligible mismatches. Windows count those followed by a
  scored miss. Active counts repaired sites, including the first in a
  window. Post-update skips that first site. Hypotheses counts total votes
  before coalescing. Covered counts sites with the target among the votes.
* Distribution changed counts sites where any pooled atom differs from
  uniform by more than 1e-12. Win and loss counts compare adaptive to base
  or uniform within that view in nats, with the same tolerance. Exchanged
  uniform is an audit control only. Joint active counts simultaneous
  activation under intact and exchanged lookups.
* Maximum error compares every adaptive and uniform target in both views
  with an independent decimal product calculation. Maximum excess compares
  each policy against the intact keyed predictor at a single target.

A small number of repairs can leave the proposed mechanism unresolved.
Exchanging the opening can change which sites activate. Success would
concern a causal continuation policy on reused development histories.

## Verify a public result

From experiments/icml2027, use an independently witnessed SHA-256 for
the published aggregate. The standard-library verifier requires the
pinned [keyed result](../copy_path/trained-11778.json) and its public
dependencies. It checks source identities, arithmetic, feasible counts,
the decision and the per-target excess bound.

~~~bash
python -BS -m unittest discover -s alignment_repair/tests -p test_table.py -q
python -BS -m alignment_repair.table "$RESULT" --sha256 "$PIN" > alignment_repair/TABLES.md
~~~

The table uses the joint bands to classify gains. A band containing zero
leaves that comparison unresolved. The public aggregate contains no raw
observations from which to reconstruct the resampling or individual
activations. Those checks require the authorized full replay.
