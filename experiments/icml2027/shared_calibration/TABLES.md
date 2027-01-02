# Cache calibration on the shared development texts

[Design](DESIGN.md) · [Replay](README.md) · [Earlier comparison](../backoff_shared/TABLES.md)

The criterion for lower loss on all five readers was **unmet**. The 16 texts are familiar development sources. The four students trained for 10B positions at seed 42. Each reader uses its own native predictions on the same 3,840-token prefix and 256 accepted targets per text.

All rates are bits per UTF-8 target byte, averaged equally over four domain ratios. Lower loss is better. Positive gain favors calibration over original adaptive backoff.

| Reader | Adaptive | Calibrated | Gain | Paired 95% | Simultaneous 95% | Texts + / − / = | Calibrated loss |
|---|---:|---:|---:|---:|---:|---:|---|
| F1 | 1.115988 | 1.099424 | +0.016564 | [+0.005388, +0.031671] | [+0.001513, +0.031615] | 13/3/0 | lower |
| F2 | 1.119841 | 1.102815 | +0.017026 | [+0.005696, +0.032996] | [+0.001974, +0.032077] | 10/6/0 | lower |
| H1 | 1.156918 | 1.141665 | +0.015254 | [+0.004515, +0.029296] | [+0.000203, +0.030305] | 11/5/0 | lower |
| H2 | 1.170040 | 1.151824 | +0.018216 | [+0.005938, +0.034517] | [+0.003165, +0.033267] | 13/3/0 | lower |
| Qwen3.5-4B | 0.562091 | 0.560621 | +0.001470 | [-0.000833, +0.008600] | [-0.013581, +0.016521] | 4/12/0 | unresolved |

Each of 10,000 paired draws resamples four texts per domain and recomputes the byte totals. The common 95% radius uses the largest absolute centered error across the five gains and equals 0.0150512.

## Descriptive comparisons

Vote and other split the adaptive gain using the observed answer. A direct vote covered 2,024 of 4,096 targets. Both contributions use the full byte denominator. Gains without a vote mean a smaller penalty. Constant uses the same successor distribution with fixed copy fractions. Intervals below are pointwise.

| Reader | Vote | Other | Native | Constant | Native − calibrated | Constant − calibrated |
|---|---:|---:|---:|---:|---:|---:|
| F1 | +0.042966 | -0.026402 | 1.289796 | 1.115905 | +0.190372 [+0.113112, +0.290870] | +0.016481 [+0.006021, +0.027835] |
| F2 | +0.042325 | -0.025299 | 1.297862 | 1.122183 | +0.195046 [+0.119544, +0.295683] | +0.019367 [+0.008477, +0.033394] |
| H1 | +0.040217 | -0.024963 | 1.327601 | 1.156985 | +0.185936 [+0.116568, +0.271490] | +0.015321 [+0.004968, +0.026315] |
| H2 | +0.046724 | -0.028508 | 1.364050 | 1.170944 | +0.212225 [+0.130004, +0.317477] | +0.019119 [+0.008409, +0.031762] |
| Qwen3.5-4B | -0.000554 | +0.002024 | 0.564480 | 0.574833 | +0.003859 [-0.001914, +0.023599] | +0.014212 [+0.007960, +0.026342] |

Calibrated F2 minus calibrated Qwen3.5-4B is +0.542195 [+0.450406, +0.656122]. Positive favors Qwen. The study cannot isolate how training shaped the scores, identify which component of the original policy mattered, or measure distant context, generation quality or speed.
