# Frozen transfer at update 2,048

**Decision on 31 December 2026.** The four-weight recurrent correction passed the [development criteria](DEVELOPMENT.md). The result permits a separate exploratory refit at the end of 16K training. It does not justify changing live training or claiming longer usable context.

Use [exactly the weights learned on training rows](evidence/training-2048.json) and the [complete 236-document development replay](evidence/development-2048.json). F2 saw 1,073,741,824 training positions by this checkpoint. There are 59 documents per domain, each contributing 256 held-out development targets. The same 60,416 targets are compared at each input length. Positive loss differences favor the scalar correction D. Intervals use 10,000 paired whole-document bootstrap samples within domain. Reader seed and sampling seed are both 42.

| 16K comparison with D | Nats per target [95% interval] |
|---|---:|
| Static calibration C | 0.004950 [0.003854, 0.006223] |
| Original head A | 0.006519 [0.005110, 0.008077] |
| D with state clamped to zero | 0.005848 [0.004479, 0.007397] |
| Previous residual only | 0.002040 [0.001123, 0.003105] |
| Prior gate average | 0.004615 [0.003558, 0.005777] |
| Slot within the block | 0.004946 [0.003848, 0.006220] |

The original head scored 5.257376 nats and D scored 5.250858. C minus D was positive in each domain by point estimate, ranging from 0.003558 in English to 0.006816 in Chinese. The first prediction of each block sees zero state. Its 0.000363 improvement over C comes from the different fitted static coefficients. The following 31 slots improved by 0.005098 on average.

At 4K the C minus D gain was 0.005023 [0.003987, 0.006169]. The change at 16K relative to 4K was −0.000073 [−0.000550, 0.000419]. D's 4K minus 16K gain was 0.000440 [−0.012899, 0.015015]. The evidence favors local feedback about copy reliability. It leaves long-range benefit unresolved.

The maximum discrepancy on eight dense numerical checks was 3.56×10⁻¹⁵ nats or less. Maximum per-target discrepancy against the deployed head was 0.000171. Mean absolute CPU versus training-side GPU differences for unmodified document losses were 0.001398 at 16K and 0.001326 at 4K, with maximum below 0.01 at both. All 236 private receipts were replayed and the aggregate matched byte for byte. The reused development corpus, single reader and teacher-forced scoring limit interpretation. Self-fed reliability, throughput and independent benchmark results remain open.
