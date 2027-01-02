# Can a sparse reader learn from its own mistakes?

[Evaluation design](DESIGN.md) · [Frozen base reader](../prefix_ridge/README.md) · [Streaming state](state.py) · [Independent reference](reference.py) · [Paired checks](report.py)

Consider a name that the model expects several times but never sees.
Those misses can matter even when the true words never reach the sparse
list. This experiment asks whether remembering the conditions of each
miss helps more than tracking the total error for that name.

M stores the signed error on each earlier offer in the direction of
its key. At the next offer, the reader uses the same linear solve
that produced E to query that memory. The error always comes from
E, so none of the new fitted heads alter their own future inputs.
Memory starts empty after the prompt. Even a successful result would
test online adaptation during the last 256 positions.

## Result on the reused histories

[Paired results](TABLES.md) · [Aggregate record](result.json) · [Six fits](registration.json) · [Training validation](training-validation.json)

The scalar correction **L** and the signed vector **M** each gained
12 correct predictions over E on the same 16,384 targets. They made
different decisions. M fixed 50 L errors and introduced 50 new ones.

| Reader | Mean loss in nats | Correct | Additional reserved bytes |
|---|---:|---:|---:|
| E, fixed reader | 2.879262 | 7,860 | 0 |
| L, three scalars per word | 2.874891 | 7,872 | 981,516 |
| M, scalars plus signed vector | 2.875186 | 7,872 | 11,174,412 |

L gained 0.004371 nats over E with a joint 95% interval of
[0.001803, 0.006939]. M gained 0.004076 [0.001591, 0.006561].
M also beat both one-sided writes using either expected mass alone
or observed hits alone. The pairing test failed. Shifting the errors
and refitting the head cost only 0.000571 nats with a joint interval
that crossed zero. With the head held fixed, shifting cost 0.000901
[0.000019, 0.001784].

The gain of M over L was −0.000295 [−0.001574, 0.000984]. Even its
upper limit fell below the 0.010 target on these histories.
**Do not advance M to timing.** Keep L as the inexpensive comparison.
These decisions concern adaptation during a supplied continuation.
They give no evidence of access beyond 262K or of a runtime benefit.

## Checks on the measurements

All six fits on 192 histories repeated exactly. The 48 training
validation histories and 64 development histories were replayed in
full. The development run used 516,668 offered entries, of which
391,074 had at least two earlier offers. A shift could affect
16,229 of 16,384 rows. The observed number of active words ranged
from 80 to 2,271, with a mean of 1,238.625. Every altered prefix
check passed. Direct summation and streaming calculations agreed
within 3 × 10⁻¹⁴. The independent bootstrap calculation differed
by at most 3.5 × 10⁻¹⁸ across the eleven effects.

The first completed scoring pass failed an import check meant for
the fitting phase. The rerun kept that check before development
and verified the loaded evaluation code by digest afterward. Every
array and summary agreed exactly with the first pass. A subsequent
reducer required unsigned IDs for the occurrence groups. Range
checks and a byte-exact round trip verified the integer conversion.
An independent occurrence scan agreed on all 16,384 labels. Both
final reductions produced identical records and tables.

## Reproduction

Run the generated cases from the repository root with NumPy, SciPy
and pytest installed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider \
    experiments/icml2027/signed_error/tests
```

For an authorized replay, supply the original one-update forecast
`once` on the fixed S list, the normalized FP64 matrix of 16,384
pre-emission keys, the corresponding int32 word IDs, and the frozen
56-element E head. The final 256 rows are the continuation.
The prompt enters E's linear memory only. The additional writes touch
every listed word after observing the accepted token.

```python
from signed_error import panel, report

p = panel.prepare(once, keys, words, exact_head)
for arm in panel.FITS:
    examples = p.examples(arm, native_logp)
    # Accumulate the examples for this arm over the fitting split only.
```

`native_logp` contains the native model log probability of each
observed suffix token. The [scoring module](../prefix_ridge/scoring.py)
joins the training examples and fits one head per arm. Verify all six
heads and freeze training validation before development. With a
dictionary of fitted coefficients keyed by D, L, W, Y, P and M, score
each whole history as follows.

```python
forecasts = p.forecasts(heads)
locked_rows = panel.shift_check(p, forecasts)
observations = {arm: f.observe(p.labels, native_logp)
                for arm, f in forecasts.items()}
```

The panel checks every state against a direct sum over earlier offers.
The extra A prediction uses the shifted P features with M's fitted
coefficients. Rows without any word offered twice previously must
produce identical M and A scores. For the final paired table pass
`report.summarize(loss, hit, groups)` FP64 losses and Boolean hits
by arm in `report.PATHS` order and integer previous-occurrence groups.
Every matrix is 64 × 256 in the frozen domain and history order.
Use `report.render` on the result. The paired decision is fixed in
[the design](DESIGN.md).

## State budget

Each path reserves space for up to 79 × 256 distinct IDs. The numbers
include a 496,140-byte int16 lookup table. They exclude the base
model, the E reader, output features, transient calculations and
array headers. The verification path materializes all variants.

| State | FP64 values per active word | Reserved bytes for one path |
|---|---:|---:|
| L, scalar information and latest error | 3 | 981,516 |
| W, Y or M, one 64-dimensional vector | 66 | 11,174,412 |
| P, shifted errors with first error and last key | 131 | 21,690,892 |

`state.storage(mode, d=64, n=256)` reproduces these totals.
E and D do not require a new word state. A reuses P during evaluation.
The experiment makes no end-to-end performance claim.
