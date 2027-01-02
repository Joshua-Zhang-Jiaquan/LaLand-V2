# Online trust by position in the opening

[Design and thresholds](DESIGN.md) · [Update](state.py) · [Independent products](reference.py) · [Earlier global rule](../vote_state/README.md)

When a matching phrase points to a continuation early in the history,
how much of its assigned probability should the reader keep? The new
rule learns one retention probability per 4,096 earlier positions.
An interleaved control has the same number of persistent scalars. The
comparison holds the neural model, proposed continuations and
per-occurrence assignments fixed.

## Verification

From `experiments/icml2027` in the original CPU environment, run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m pytest --import-mode=importlib -p no:cacheprovider -q \
  region_trust/tests vote_state/tests remote_abstain/tests
```

The generated checks cover multi-group updates, assignment to
overlapping words, the earlier global posterior, independently
recomputed probabilities and both stratified resampling layouts.
They contain no language-model benchmarks.

In the authorized development environment, use the same arguments,
CPU interpreter and receipt checks as the
[earlier runner](../vote_state/README.md), replacing only the Python
module `vote_state.run` with `region_trust.run`. Reproduce each panel
twice in a fresh process. The command emits an aggregate on standard
output only after verifying the earlier panel. Run
`python -B -m region_trust.verify FILE` on the emitted JSON to check
the source pins, totals, retained measurements and decision boundaries
and regenerate a table. Individual scores require the private inputs.
