# What changes when we remove the second correction?

At step 8,834 each two-query reader predicts the same 256 final tokens on 236 development documents. Each row compares two inference paths within a single trained checkpoint. The percentages measure the reduction in mean NLL relative to the named control. Positive values favor adding the component or using the intact 16K input.

| Intervention | F2 gain [95% interval] | H2 gain [95% interval] |
|---|---:|---:|
| Both corrections | -0.00140% [-0.00520, +0.00243] | -0.00251% [-0.00613, +0.00109] |
| State at original bias | -0.00145% [-0.00527, +0.00237] | -0.00248% [-0.00610, +0.00112] |
| State at corrected bias | -0.00145% [-0.00527, +0.00237] | -0.00248% [-0.00610, +0.00113] |
| Bias at original state | +0.00005% [-0.00007, +0.00017] | -0.00003% [-0.00006, -0.00001] |
| Bias at corrected state | +0.00005% [-0.00007, +0.00017] | -0.00003% [-0.00006, -0.00001] |
| State with pointer disabled | -0.00196% [-0.00574, +0.00179] | -0.00279% [-0.00644, +0.00079] |
| Entire pointer | +5.04197% [+4.10768, +6.11225] | +5.49076% [+4.58487, +6.50026] |
| 16K vs. 4K | -0.14530% [-0.34113, +0.06750] | -0.38651% [-0.60163, -0.15982] |
| Intact vs. shuffled | +0.07205% [-0.03981, +0.21009] | +0.04555% [-0.05649, +0.16289] |

## Absolute language losses and exact answers

NLL is in nats per target. The eight exact counts use a separate panel of 20 English and 20 Chinese repeated spans per reader. Removing both corrections leaves the first state and its pointer active. Pointer removal disables all copying.

| Reader | Live NLL | Neither correction | No pointer | Live exact | State only | Bias only | Neither | No memory | No pointer | No alignment | Forced pages |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F2 | 4.010000 | 4.009944 | 4.222918 | 40 | 40 | 40 | 40 | 0 | 0 | 0 | 40 |
| H2 | 4.274901 | 4.274794 | 4.523263 | 40 | 40 | 40 | 40 | 0 | 0 | 0 | 40 |

The [intervention](../../../scripts/icml2027-cycle-four-mechanism.py) swaps the predictive state and copy bias independently. An original component comes from the one-query path through the same weights. A corrected component comes from the full two-query path. The bias cannot affect the base distribution once the pointer is disabled. The state can still influence the pointer through the decoder. The shuffle permutes 128-token blocks before the final 4,096 positions.

Intervals use 10,000 paired draws of 59 documents per domain in English, Chinese, math and QA. They are conditional on training seed 42, with no adjustment for multiple comparisons. The two model columns give separate within-checkpoint estimates. A difference between columns would require its own paired interval. The CPU BF16 live retrieval outcomes agreed with the original GPU records in both languages for both readers.

[F2 record](../../../results/icml2027/cycle-four/mechanism-F2-8834.json) · [H2 record](../../../results/icml2027/cycle-four/mechanism-H2-8834.json) · [Verifier](mechanism.py)
