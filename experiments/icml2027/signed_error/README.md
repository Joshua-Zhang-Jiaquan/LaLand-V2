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
