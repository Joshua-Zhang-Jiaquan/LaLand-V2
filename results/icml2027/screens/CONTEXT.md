# Does the distant prefix help?

On 256 natural development documents, all five models scored the final 256 tokens slightly worse at 16K than at 4K on average. Permuting just the distant prefix yielded no clear improvement or degradation for any model. A separate controlled binding test shows that some answers depend on a specific distant record. These are different capabilities.

## Natural continuation

English, Chinese, math and QA contribute 64 documents each. The shuffled input reorders the first 12,288 tokens as 96 blocks of 128, preserving the entire last 4,096 and all absolute target positions. The 4K comparison also changes positions and may change latent noise. Positive numbers favor the intact 16K input. Intervals are marginal paired 95% percentiles from 10,000 stratified document resamples in nats per token.

| Model at update 512 | 4K − intact 16K | Shuffled − intact 16K |
|---|---:|---:|
| S17 no state loop | −0.01173 [−0.02139, −0.00209] | +0.00195 [−0.00314, +0.00709] |
| S21 local | −0.00947 [−0.01923, +0.00027] | +0.00277 [−0.00222, +0.00779] |
| S22 persistent | −0.01055 [−0.02030, −0.00074] | +0.00384 [−0.00159, +0.00926] |
| S23 latent local | −0.00655 [−0.01594, +0.00295] | −0.00000 [−0.00450, +0.00450] |
| S24 latent persistent | −0.00658 [−0.01622, +0.00331] | +0.00289 [−0.00228, +0.00759] |

## Distant binding

Of 40 English and Chinese probes, 32 place the evidence outside the last 4K, 16 in each language. For those trials restore the twelve original tokens in place of the evidence. Measure causal answer loss on four known answer tokens separately from free generation. Net exact subtracts exact answers after removal from exact answers with the evidence available.

| Model | Net exact out of 32 | Removed − intact answer NLL |
|---|---:|---:|
| S17 | 4 | +6.37 |
| S21 | 6 | +6.27 |
| S22 | 9 | +7.15 |
| S23 | 3 | +6.04 |
| S24 | 6 | +6.72 |

S22's net advantage over S17 was 15.63 points [0.00, 31.25]. These few prompts cannot resolve a reliable difference between architectures. Per-token likelihood can improve considerably even when the model fails to generate all four answer tokens. No transport to 524K or to another training seed has been demonstrated.

The [H100 aggregate](prefix-order.json) covers 203.03 observed seconds on eight H100s, 0.4512 H100-hours before startup and final handling. The [replay protocol](../../../experiments/icml2027/context_dev/README.md) validates the full private packet against completion SHA-256 `8f699c551813e2ae5e8c8b9cc5c75f7f9083919f7eb58f6687a3ed84ee2d04da`. This is a development intervention. It does not authorize any promotion.
