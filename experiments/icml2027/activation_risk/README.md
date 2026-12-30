# What zero text activations could mean

[Registered assumptions and derivation](DESIGN.md) · [Fixed lookup decision](../signature_dev/DESIGN.md) · [Earlier gate](../copy_calibration/DESIGN.md)

Even if no document triggers a gate at either context, a 256-document panel cannot clear a 0.001 nat/token population penalty ceiling with this bound. That is a statement about sample size under the stated assumptions. The paired development decision continues to use the observed sample.

| Hypothetical case with zero activations | Event probability upper limit | Mean penalty upper limit in nats/token | Minimum balanced documents at zero activations to reach 0.001 |
|---|---:|---:|---:|
| One fixed gate, 95% | 1.1634% | 0.001008 | 260 |
| Three fixed gates, simultaneous 95% | 1.5867% | 0.001375 | 356 |

The penalty covers mixing into the first four slots of each 32-token block with the same protected neural reader. One trigger anywhere on a document counts for both lengths. Multiplying this probability by the largest possible extra loss on an entire suffix is conservative. Most triggers may affect fewer slots, and a correct copy may improve a prediction. Correlated examples and domain shifts can invalidate the sampling model.

Run these commands from the repository root. They require only Python's standard library and do not load examples.

```bash
export PYTHONPATH="$PWD/experiments/icml2027"
python -S -m unittest activation_risk.tests.test_bound
python -S -c 'from activation_risk.bound import sensitivity; print(sensitivity(0, 0))'
```

Nine synthetic tests include exhaustive outcomes for six independent documents with unequal event probabilities, agreement with the likelihood-ratio equation and checks of the balanced sample size boundaries.

## Observed panel

[Verified values](sensitivity.json) · [Reproduction](result.py) · [Paired lookup](../signature_dev/README.md#ordinary-text-decision)

On the union of both lengths the two affine rules each affected zero documents. The lookup affected one of 256. Under the registered independent-document model the one-sided 95% event-rate limit for the lookup is 2.2230%. Applying the worst entire-suffix cost gives **0.001926 nats per token** as the individual upper bound. With simultaneous coverage across all three fixed rules the lookup limit becomes 2.7204%, or **0.002357 nats per token**. For either affine rule the corresponding figures are in the table above.

These conservative limits exceed 0.001 even though the [measured sample effects](../signature_dev/text.json) meet the rule for mixing on a fixed protected bank. They do not establish an excess population loss. They show how little the development panel constrains that possibility. This bound excludes the cost of changing neural pages. Do not apply it to a joint switch that can change all 32 slots.

```sh
export PYTHONPATH="$PWD/experiments/icml2027"
python -S -m unittest discover experiments/icml2027/activation_risk/tests
python -S -m activation_risk.result | cmp - experiments/icml2027/activation_risk/sensitivity.json
```

All twelve checks passed, including independent reconciliation with the locked aggregate inputs.
