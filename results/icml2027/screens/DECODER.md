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
