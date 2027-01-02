# Rank the existing lexical candidates using prompt codes

[Protocol](DESIGN.md) · [Feature association](features.py) · [Opposite-fold training](training.py) · [Causal checks](panel.py) · [Paired evaluation](report.py)

An inferred key can be wrong without the underlying lexical posting
being wrong. This test keeps every candidate the lexical reader
already proposed. A small correction uses agreement between an active
query and the estimated keys of recent prompt positions that offered
that candidate. It cannot introduce or delete a word. Changing the
score of some words can still change the normalizer for all words.

## Generated checks

Run from the repository root with the original NumPy, SciPy, C++17
and pytest environment.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m pytest -p no:cacheprovider --import-mode=importlib -q \
  experiments/icml2027/lexical_residual/tests
```

The tests use generated histories. The production comparison requires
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
