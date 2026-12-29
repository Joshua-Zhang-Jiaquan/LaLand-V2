# Where does the hierarchy help?

For the first masked comparison we moved the H layers into the decoder. The same trained parameter budget, lexical routing method and supervision were used on both arms, without a state refinement loop. This changes what the model stores and which layers run at every reveal. Both systems have 199,690,785 parameters. [S27](s27-flat-s42.json) is the flat model and [S17](s17-lexical-s42.json) is the H/L reference.

## Lower text loss and fewer linked answers

| Development metric at 268,435,456 positions | S17 | S27 | S27 − S17 with paired 95% interval |
|---|---:|---:|---:|
| 16K NLL | 7.0744 | 6.9757 | −0.0987 [−0.1169, −0.0818] |
| 4K NLL | 7.0627 | 6.9517 | −0.1110 [−0.1289, −0.0943] |
| 4K minus 16K NLL | −0.0117 | −0.0241 | −0.0123 [−0.0159, −0.0086] |
| Linked exact answers | 235/512 | 217/512 | −3.52 points [−5.27, −1.95] |
| Net single-key recoveries | 4/40 | 11/40 | +17.50 points [5.00, 30.00] |

S27 improved natural NLL in all four domains. The changes in Chinese, English, math and QA were −0.2215, −0.0382, −0.0308 and −0.1042 nats respectively. Short-input gains were larger than long-input gains. Both arms selected all required pages in 359 linked trials. S27 recovered one more span but 19 fewer updated values. Neither solved an arithmetic or related-key task. The separate controlled single-key probes favored S27, especially in Chinese, with eight net recoveries in Chinese and three in English.

The [paired trajectory](trajectory-27-17.json) includes 10,000 stratified paired document draws and the actual first trainer-hour alarm. That alarm fell at step 257 on S27 and 273 on S17. S27's recorded time was 1.2598 H100-hours versus 1.0711 on S17, so this comparison misses the 2% price tolerance. Neither reading settles the matched-cost ranking.

## Where the time went

| Elapsed interval on eight H100s | S17 seconds | S27 seconds |
|---|---:|---:|
| Startup through second restore | 46.90 | 43.29 |
| Training after replay | 636.72 | 640.08 |
| Validation and synchronization residual | 130.15 | 298.51 |
| Other update residual | 3.31 | 3.26 |
| Later saves and pruning | 34.16 | 38.08 |
| Exit | 0.03 | 0.03 |
| Total trainer clock | 851.26 | 1,023.25 |

[Timing receipts](timing-stack.json) show that 168.35 of the additional 171.98 seconds accrued in validation windows. Each residual includes the time between trainer events after subtracting recorded update durations. The [timing audit](../../../experiments/icml2027/timing_dev/README.md) also covers the [H/L decoders](timing-hl.json). The flat model ran at 417,887 positions/s during qualification and 262,337 over the entire training job. S17 reached 421,739 and 315,337 respectively.

The [batched mask scorer](../../../experiments/icml2027/packed_suffix/README.md) independently groups clamped prefix positions for development scoring. It remains a CPU-tested prototype. All reported training, cost and validation numbers above use the original serial path.

## Does the flat stack benefit from a loop?

Adding the two local updates to the flat model reduced 16K causal NLL from 6.9757 to 6.9672. The [S28 minus S27](trajectory-28-27.json) difference was −0.0085 [−0.0119, −0.0050], a 0.12% gain. S28 lowered NLL in all four domains. It gained four linked answers on updates and kept all 123 recovered spans. The total rose to 221/512, a change of 0.78 percentage points [0.00, 1.56]. Net single-key answers stayed at 11/40, now four in English and seven in Chinese.

[S28 versus S21](trajectory-28-21.json) compares both stacks with the same number of state updates. Removing the hierarchy lowered NLL by 0.0577 [0.0400, 0.0771] and lost 21 linked answers [14, 29]. The net single-key difference was +12.5 points [−2.5, 27.5]. The 4K NLL advantage over 16K was 0.0211 nats for S28, so the loop has not resolved the natural-context penalty.

[All four masked timers](timing-masked.json) retain the original scoring costs. S28 reached 409,380 positions/s in qualification and 257,414 including startup, validation and saves. Its full trainer charge exceeded S21's. The separate common-cost gate remains necessary.

## What changes with a flat autoregressive decoder?

At equal positions, [S29 versus S25](trajectory-29-25.json) lowered 16K causal NLL by 0.2838 nats [0.2594, 0.3085] with improvements in every domain. It lost 21 of 512 linked answers [15, 27]. Net single-key recovery rose by one of 40 [−4, 6]. The 4K advantage over 16K widened by 0.0254 nats [0.0184, 0.0329]. This is a substantial language gain alongside weaker use of longer context.

Within the flat single-pass pair, [S29 versus S27](trajectory-29-27.json) lowered NLL by 0.2933 [0.2708, 0.3151]. The difference was only 0.0271 in Chinese and 0.4417 in math. At step 384 the average gap had been 0.0274. At step 512 the linked difference was +4 answers [−1, 9] and net single-key recovery changed by −4 [−9, 0]. S29 had zero net recovery in English. All intervals reflect paired development resampling under one training seed.

S29 averaged 361,071 positions/s during qualification. Measured board use was 71.68 GiB (89.99%) with 99.35% sampled GPU activity. Its first common-clock snapshot was at step 226, compared with step 257 for both S25 and S27. The first snapshots and equal-position endpoints answer different questions.
