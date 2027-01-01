# Variation in GPU activity across aligned eight-card readings

Share of busy variation refers to squared deviations in percentage points. The power shares use squared deviations in watts. All-low is the weighted share of polls where all eight cards read below 50% busy. Each sampled update has equal weight. The two ranges compare card means over the profile and card readings within a poll, respectively.

| Reader | Width | Polls | Busy | Range of means (pp) | Mean range (pp) | Persistent card | Common time | Residual | All-low |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [F1](evidence/F1-131072.json) | 131,072 | 1,714 | 46.92% | 4.09 | 42.99 | 0.545% | 36.228% | 63.227% | 32.68% |
| [F2](evidence/F2-131072.json) | 131,072 | 1,751 | 46.43% | 2.82 | 42.34 | 0.256% | 34.589% | 65.155% | 36.73% |
| [H1](evidence/H1-131072.json) | 131,072 | 1,775 | 45.29% | 2.59 | 42.60 | 0.205% | 34.533% | 65.262% | 37.48% |
| [H2](evidence/H2-131072.json) | 131,072 | 1,810 | 45.10% | 3.29 | 44.03 | 0.233% | 35.786% | 63.980% | 38.09% |
| [F1](evidence/F1-262144.json) | 262,144 | 3,480 | 46.59% | 3.54 | 43.78 | 0.394% | 33.692% | 65.914% | 31.68% |
| [F2](evidence/F2-262144.json) | 262,144 | 3,528 | 46.31% | 3.18 | 43.08 | 0.316% | 33.256% | 66.428% | 34.31% |
| [H1](evidence/H1-262144.json) | 262,144 | 3,591 | 45.23% | 2.36 | 45.40 | 0.170% | 33.387% | 66.443% | 34.04% |
| [H2](evidence/H2-262144.json) | 262,144 | 3,584 | 45.21% | 1.87 | 43.62 | 0.099% | 32.286% | 67.615% | 35.66% |
| [F1](evidence/F1-524288.json) | 524,288 | 6,947 | 46.88% | 2.39 | 44.79 | 0.128% | 32.270% | 67.602% | 29.66% |
| [F2](evidence/F2-524288.json) | 524,288 | 7,057 | 46.35% | 2.73 | 44.54 | 0.241% | 30.815% | 68.944% | 31.37% |
| [H1](evidence/H1-524288.json) | 524,288 | 7,159 | 45.17% | 1.68 | 46.54 | 0.075% | 29.851% | 70.074% | 32.98% |
| [H2](evidence/H2-524288.json) | 524,288 | 7,502 | 43.90% | 3.64 | 44.23 | 0.268% | 32.693% | 67.039% | 33.32% |

## Board power

| Reader | Width | Mean (W) | Range of means (W) | Persistent card | Common time | Residual | Mean skew (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1 | 131,072 | 239.3 | 14.9 | 2.046% | 34.714% | 63.239% | 1.30 |
| F2 | 131,072 | 239.3 | 18.2 | 3.203% | 33.581% | 63.216% | 1.90 |
| H1 | 131,072 | 234.6 | 14.4 | 1.545% | 35.481% | 62.974% | 1.64 |
| H2 | 131,072 | 229.0 | 9.3 | 0.718% | 35.810% | 63.472% | 1.91 |
| F1 | 262,144 | 241.3 | 19.0 | 2.091% | 32.201% | 65.708% | 1.11 |
| F2 | 262,144 | 238.5 | 12.8 | 1.587% | 32.022% | 66.390% | 1.70 |
| H1 | 262,144 | 229.5 | 21.8 | 3.656% | 33.111% | 63.233% | 1.73 |
| H2 | 262,144 | 234.7 | 11.9 | 1.760% | 32.341% | 65.899% | 1.55 |
| F1 | 524,288 | 241.6 | 16.1 | 1.446% | 30.517% | 68.037% | 1.17 |
| F2 | 524,288 | 238.1 | 14.7 | 1.993% | 29.421% | 68.586% | 1.27 |
| H1 | 524,288 | 229.7 | 5.8 | 0.322% | 31.013% | 68.666% | 1.15 |
| H2 | 524,288 | 224.9 | 8.4 | 0.681% | 32.033% | 67.286% | 1.60 |

[Method and limits](README.md) · [Source comparisons](../width_activity/TABLES.md). Indices identify cards within a profile. Polls are asynchronous and can capture different parts of a kernel or collective. These descriptive variances cannot separate compute, communication and input delays. A quiet card could finish early or receive less work. A busy card could be waiting in a collective.
