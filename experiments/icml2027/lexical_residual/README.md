# Rank the existing lexical candidates using prompt codes

[Protocol](DESIGN.md) · [Feature association](features.py) · [Opposite-fold training](training.py) · [Causal checks](panel.py) · [Paired evaluation](report.py)

An inferred key can be wrong without the underlying lexical posting
being wrong. This test keeps every candidate the lexical reader
already proposed. A small correction uses agreement between an active
query and the estimated keys of recent prompt positions that offered
that candidate. It cannot introduce or delete a word. Changing the
score of some words can still change the normalizer for all words.

## A small gain fell short of the target

[All paired comparisons](TABLES.md) · [Fit record](registration.json) · [Training validation](training-validation.json) · [Development result](result.json)

The aligned correction A reduced loss by 0.003984 nats per token on
64 reused 16K histories. Its simultaneous 95% interval was
[0.001496, 0.006472], entirely below the 0.010 target. It fixed
61 predictions and broke 47. A six-weight correction using only
lexical variables (C) beat A by 0.005263 [0.002505, 0.008020].
The decision is to stop before timing A. C was a diagnostic control
and would require a separate evaluation before selection.

| Reader | 48 training-validation histories, NLL | 64 development histories, NLL | Development hits / 16,384 |
|---|---:|---:|---:|
| Original lexical (GL) | 3.643494 | 3.004065 | 7,522 |
| Aligned (A) | 3.642691 | 3.000081 | 7,536 |
| Lexical variables (C) | 3.640663 | 2.994818 | 7,554 |
| Rotated and fitted (B) | 3.642862 | 3.003293 | 7,521 |
| Neural prompt states (GS) | Outside this check | 2.974253 | 7,597 |

The two columns use different histories and neural context lengths.
Each fitting and training-validation example used a 16K neural trace.
Each development example used a 4K neural trace and 16K lexical
history. The improvement of A over rotating and refitting was 0.003213,
below the required 0.005. Using the aligned coefficients with rotated
keys cost 0.006419. The gap to GS was 0.025828.

The two upstream fits used 96 histories each. Opposite-fold scoring
covered all 878,241 candidates and 49,152 fitting positions. On the
development panel, 49,294 of 291,852 entries had prompt evidence.
Across 70 edits, 7,050 prefix positions agreed exactly. The independent
calculation of all eight joint limits differed by at most 8.33 × 10⁻¹⁷.
All fits, records and reductions reproduced twice.

Two checks initially stopped the private replay. The training receipt
reader assumed the development limit of 64 histories. Its training
copy now checks all 192. The reducer also treated the earlier study's
A and B as shared paths because their labels matched. Only GL, GS
and PS are shared. All three matched the earlier aggregate and
per-target records exactly. Both fixes preserved the protocol,
archived scores and decision thresholds.

## Verification

Run from the repository root with the original NumPy, SciPy, C++17
and pytest environment.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m pytest -p no:cacheprovider --import-mode=importlib -q \
  experiments/icml2027/lexical_residual/tests
```

Tests use generated histories and the published aggregates. The production comparison requires
the original authenticated fitting histories, the frozen lexical
head, the [PS tables](../prompt_codes/README.md) and the aligned
[development traces](../sketch_local/README.md). Keep the split
identities and hashes fixed and never substitute a full-width state
for a cropped development state.

## Reproduction

1. Decode the [archived lexical rows](../sketch_shards/__init__.py).
   Use `training.fit_fold(rows, name)` separately on `L_even` and
   `L_odd` in their original order. Recheck the coefficient hashes
   before using either fit.
2. For each fitting row choose `opposite(index)` to supply the
   lexical offset. Prepare the candidates and verify their identity
   with the lexical archive. Here `trace` contains the same causal
   native evidence and target columns as the original experiment.

```python
from lexical_residual import opposite, panel, training

head = opposite(index)
data = panel.prepare(ids, states[-256:], trace, projection, slots, table, weights[head])
example = training.Example(index, head, data.proposal.batch, data.offset,
                           data.z[arm], labels, native_target_logp, arm)
```

3. Feed all 192 examples in order to `training.fit(rows, arm)`
   for each of `aligned`, `rotated` and `control`. Repeat fits.
   The base score is already computed per history. Recomputing the
   product after concatenation could change floating-point rounding.
4. Freeze the fits. For the 48 training-validation histories prepare
   inputs as above with the earlier full lexical weights. For the
   64 familiar histories switch to the 4K neural traces while keeping
   the lexical history at 16K. Always form the forecast before scoring.

```python
predictions = data.forecast(fitted)
outcomes = predictions.observe(ids, trace)
```

5. Check the earlier GL record and attach the earlier GS and PS scores
   for exactly those labels. Replay all inputs, compare against the
   specified future edits with `panel.compare`, and independently
   check observed losses before each edit. Supply `report.summarize`
   with dictionaries of FP64 losses and Boolean hits keyed by each
   path and the full-prefix [prior-occurrence
   groups](../history_profile/README.md), each shaped 64 × 256.
   Verify the joint intervals by counting resamples. Use
   `report.render` to regenerate the paired tables.

All additional signals use only the last 4K. The study cannot
demonstrate an improvement in long-range recall.
