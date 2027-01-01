# When can one view generate the mixture?

**Likelihood evaluation** needs the probabilities from both readers on a common observed suffix. Weighted next-token decoding also needs both to expose a combined distribution for user-supplied text. Sampling one view and reporting its conditional loss would give the wrong metric.

**Unconstrained ancestral generation** permits a narrower shortcut. On a fresh 256-token episode with a fixed prefix, draw one fair bit, pass either the 3,840 most recent prefix tokens or the whole prefix to the frozen reader, and sample all 256 tokens from that view. The [reference function](sampling.py) invokes one user-supplied sampler once. The registered short view reserves 256 of 4,096 positions for the continuation.

For any complete suffix y, this procedure assigns probability (P_short(y) + P_full(y))/2. The sequential posterior predictor in the [scoring design](DESIGN.md) has exactly this marginal probability, since its predictive ratios telescope. A fresh fair bit at every token generally yields a different law. After externally supplied continuation tokens, a fresh fair bit is no longer the right posterior.

## Operation counts for one 256-token suffix

The count below assumes independent prefills from scratch and no cache reuse. A dual score visits 512 output positions across both views. A single ancestral sample visits 256. These are logical token counts only. They omit lexical lookup, which is part of the native reader, along with decoder invocations, batching, kernel work and memory traffic. The proof assumes the very same conditional distributions used in scoring. Numerical parity with incremental BF16 decoding has yet to be established.

| Native view including suffix | Native prefix | Both prefixes for scoring | Expected prefix for one sample |
|---:|---:|---:|---:|
| 16,384 | 16,128 | 19,968 | 9,984 |
| 65,536 | 65,280 | 69,120 | 34,560 |
| 131,072 | 130,816 | 134,656 | 67,328 |
| 262,144 | 261,888 | 265,728 | 132,864 |
| 524,288 | 524,032 | 527,872 | 263,936 |

The worst-case sample still needs the full view. A short sample lacks direct access to distant records. With perfect long retrieval and no short retrieval, uniform selection would achieve only 50% expected retrieval on that illustration. The identity gives no accuracy guarantee for greedy, top-k, temperature-modified or user-constrained generation. The proof covers the marginal distribution at a fixed length and original sampling probabilities. It makes no statement about hardware speed, generated quality or policy suitability.

This is a consequence of the fixed likelihood comparison, added after seeing interim score means. It does not alter the primary endpoint. The [generated test](tests/test_sampling.py) checks every binary suffix through length eight on two history-dependent predictors using exact rational arithmetic and verifies that one path runs. No learned model was sampled.
