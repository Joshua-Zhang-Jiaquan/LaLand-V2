# Causal prediction and token decoding

The autoregressive H/L model [S25](s25-hl-ar-s42.json) lowered mean 16K causal loss by 1.53% versus the masked-block H/L model [S17](s17-lexical-s42.json) after 268,435,456 positions. Its training throughput was 13.0% lower. Both models made heavy use of the GPUs. This comparison alone cannot select a production decoder.

The two runs have 199,690,785 parameters, the same seed-42 order and the same reconstructed starting weights. See the [initialization audit](../../../experiments/icml2027/initial_weights/README.md). They use additive corrected memory, lexical lookup and a copy head without a state loop. Decoder changes affect the loss, target exposure and execution cost. Both inference procedures score the identical suffix from the prefix and previous target tokens only.

## Learning by update

| Updates | S17 | S25 | S25 − S17 in nats per token, paired 95% interval |
|---:|---:|---:|---:|
| 128 | 7.4902 | 7.4723 | −0.0178 [−0.0278, −0.0072] |
| 256 | 7.2471 | 7.2489 | +0.0018 [−0.0118, +0.0135] |
| 384 | 7.1592 | 7.1341 | −0.0251 [−0.0343, −0.0166] |
| 512 | 7.0744 | 6.9662 | −0.1082 [−0.1251, −0.0905] |

At step 512 the per-domain differences were −0.1791 for English, +0.0023 for Chinese, −0.1814 for math and −0.0746 for QA. Short-input NLL also fell from 7.0627 to 6.9663. The short-minus-full contrast improved by 0.0119 [0.0077, 0.0160] nats. The main change was the disappearance of S17's long-prefix penalty. S25's own 16K advantage over 4K was only 0.0001.

## Answers and cost

Both systems selected all required pages in 359 of 512 linked tasks. S25 generated 242 exact answers, seven more than S17, a difference of +1.37 percentage points [0.39, 2.34]. Span recovery fell from 122 to 121 and latest-value recovery rose from 113 to 121. Both returned zero correct answers on the arithmetic and related-key categories. On the separate 40 single-key probes, the net improvement was +5 points [−7.5, 17.5].

Timing changes the picture. At their first training clock alarms S25 had completed 257 updates and S17 had completed 273. Text NLL was 7.2408 and 7.2427, respectively, while S25 had 111 exact answers versus 199. The endpoint used 2.0142 versus 1.8917 training H100-hours including saves. The 100-update S25 profile measured 366,933 positions/s versus 421,739 for S17, with 99.34% GPU activity and 91.23% board memory (72.66 GiB) on S25. Estimated matrix work per position rose from 1.179 to 1.322 GFLOPs.

[Paired trajectory and endpoint statistics](trajectory-25-17.json) use 10,000 stratified paired document draws. They measure development-panel uncertainty at one training seed. The [finalist procedure](../../../experiments/icml2027/nomination/README.md) requires a separate common-cost comparison.

## Does the loop depend on how tokens are decoded?

The same two local updates improved text loss more with masked decoding. In the [four-model analysis](factorial-hl.json) each contrast below is loop minus no loop at step 512. The final column subtracts the masked effect from the AR effect. The intervals use shared paired document draws for the entire difference of differences.

| Metric | Masked, S21 − S17 | AR, S26 − S25 | Interaction and 95% interval |
|---|---:|---:|---:|
| 16K NLL, nats per token | −0.0495 | −0.0114 | +0.0380 [0.0236, 0.0525] |
| Exact answers out of 512 | +7 | −6 | −13 [−19, −7] |
| Short minus long NLL | +0.0023 | −0.0132 | −0.0155 [−0.0214, −0.0100] |
| Net single-key recovery, points | +5 | 0 | −5 [−17.5, 7.5] |

[S26](s26-hl-ar-loop-s42.json) reached 6.9548 long NLL versus 6.9662 for S25, a 0.16% improvement. Its 4K NLL was 6.9417. The 16K penalty increased under the AR loop, while Chinese improved by 0.0650 nats and math regressed by 0.0296. S26's exact count was 236, including 121 spans and 115 updates. Its net single-key counts were one in English and five in Chinese. Averaging over decoding choices, the loop gained just 0.10 percentage points on linked exact recovery [−0.49, 0.68].

The learning curves matter. At the first one-H100-hour alarms the interaction on exact recovery was +10.16 points [1.95, 17.77]. Its sign reversed at equal final positions. The alarms crossed at different steps. The [S26 versus S25](trajectory-26-25.json) and [S26 versus S21](trajectory-26-21.json) comparisons retain both readings. S26 processed 360,934 positions/s, with 98.29% activity and 90.99% board memory over 100 measured updates. The [factorial verifier](../../../experiments/icml2027/factorial_dev/README.md) reproduced all 84 simple differences and intervals, plus 147 point estimates. This is a single training seed and the interaction analysis followed observation of the H/L outcomes.
