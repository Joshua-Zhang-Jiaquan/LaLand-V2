# Reviewing the S30 loop comparison

The [fixed-weight protocol](../ar_effect/DESIGN.md) separates two inference updates from the effect of the projection and from changes learned during training. These checks use only standard Python and aggregate development results. The private [worker and independent procedure](../ar_effect/README.md) remain responsible for the case-level pairing, draws, checkpoints, and evaluation of inputs.

* [Text](text.py) pins S30 and S29 at both lengths. It checks 310 estimates for the S30 interventions and 180 for the S29 decomposition, including domain weights, the matched suffix and context differences. The S30 two-minus-one 16K interval sets the direction. The paired bypass-minus-S29 residual concerns separately trained weights.
* [Answers](generation.py) pins S30 only and checks 432 estimates and 30 paired transition tables. Exact sequence accuracy cannot exceed first-token accuracy on an ordinary level. Subtractions and the net supported-minus-removed result are signed. Answer effects and text effects remain separate.

From the repository root, run the synthetic and mutation tests with no model dependencies.

```bash
export PYTHONPATH="$PWD/experiments/icml2027"
python -B -S -m unittest discover -s "$PYTHONPATH/ar_results/tests" -q
```

For either `ar_results.text` or `ar_results.generation`, pass `--sha256 "$DIGEST" --pair "$FIRST" "$SECOND"` to verify two independently written, identical review files via their absolute paths and emit the canonical aggregate. Record the digest separately from the reviewer. With only `--sha256 "$DIGEST"` the module checks the corresponding release in [screens](../../../results/icml2027/screens). Tests of the checker are independent of the measurement status. They do not establish either result.
