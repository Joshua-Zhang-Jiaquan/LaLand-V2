# Language prediction and fact revision at the same checkpoint

Each row uses 40 bilingual constructed histories, 256 ordinary histories capped at 16K and 40 separately injected facts. The 4K and longer inputs predict the same 256 tokens. Positive differences favor the longer input. Loss is in nats per target. Brackets give pointwise 95% paired intervals.

| Step | Reader | Long width | Long loss | 4K minus long | Ordinary 16K loss | 4K minus 16K | Exact / removed | Latest / stale |
|---:|---|---:|---:|---|---:|---|---:|---:|
| [8,954](evidence/windows-8954.json) | F1 | 65,536 | 4.98525 | -0.03211 [-0.04743, -0.01924] | 3.96799 | +0.00047 [-0.00860, +0.01147] | 40 / 0 | 24 / 16 |
| [8,954](evidence/windows-8954.json) | F2 | 65,536 | 4.93926 | -0.02989 [-0.04603, -0.01612] | 3.94980 | +0.00109 [-0.00785, +0.01198] | 40 / 0 | 24 / 16 |
| [8,954](evidence/windows-8954.json) | H1 | 65,536 | 5.24273 | -0.06015 [-0.07976, -0.04238] | 4.16869 | -0.00826 [-0.01854, +0.00377] | 40 / 0 | 31 / 9 |
| [8,954](evidence/windows-8954.json) | H2 | 65,536 | 5.29474 | -0.04839 [-0.06610, -0.03279] | 4.22473 | -0.00953 [-0.01945, +0.00227] | 40 / 0 | 35 / 5 |
| [10,882](evidence/windows-10882.json) | F1 | 65,536 | 4.58339 | -0.02081 [-0.03233, -0.01085] | 3.80475 | +0.00175 [-0.00681, +0.01194] | 40 / 0 | 23 / 17 |
| [10,882](evidence/windows-10882.json) | F2 | 65,536 | 4.55613 | -0.02167 [-0.03488, -0.01089] | 3.78672 | +0.00250 [-0.00599, +0.01278] | 40 / 0 | 25 / 15 |
| [10,882](evidence/windows-10882.json) | H1 | 65,536 | 4.79224 | -0.04003 [-0.05802, -0.02376] | 3.94615 | -0.00600 [-0.01478, +0.00453] | 40 / 0 | 35 / 5 |
| [10,882](evidence/windows-10882.json) | H2 | 65,536 | 4.87711 | -0.03584 [-0.05015, -0.02311] | 4.03416 | -0.00499 [-0.01402, +0.00581] | 40 / 0 | 33 / 7 |
| [11,002](evidence/windows-11002.json) | F1 | 131,072 | 4.60544 | -0.02410 [-0.03624, -0.01299] | 3.79369 | +0.00058 [-0.00777, +0.01074] | 40 / 0 | 19 / 20 |
| [11,002](evidence/windows-11002.json) | F2 | 131,072 | 4.57575 | -0.02279 [-0.03694, -0.01048] | 3.77416 | +0.00123 [-0.00718, +0.01135] | 40 / 0 | 24 / 16 |
| [11,002](evidence/windows-11002.json) | H1 | 131,072 | 4.83026 | -0.04069 [-0.05958, -0.02299] | 3.93817 | -0.00795 [-0.01657, +0.00246] | 40 / 0 | 29 / 11 |
| [11,002](evidence/windows-11002.json) | H2 | 131,072 | 4.89676 | -0.03804 [-0.05322, -0.02414] | 4.01997 | -0.00464 [-0.01366, +0.00625] | 40 / 0 | 35 / 5 |
| [11,394](evidence/windows-11394.json) | F1 | 131,072 | 4.58931 | -0.02353 [-0.03517, -0.01312] | 3.74246 | +0.00027 [-0.00773, +0.00982] | 40 / 0 | 20 / 20 |
| [11,394](evidence/windows-11394.json) | F2 | 131,072 | 4.56422 | -0.02241 [-0.03463, -0.01157] | 3.72807 | +0.00068 [-0.00744, +0.01027] | 40 / 0 | 26 / 14 |
| [11,394](evidence/windows-11394.json) | H1 | 131,072 | 4.79632 | -0.04117 [-0.05935, -0.02454] | 3.88086 | -0.00781 [-0.01612, +0.00220] | 40 / 0 | 33 / 7 |
| [11,394](evidence/windows-11394.json) | H2 | 131,072 | 4.87760 | -0.03986 [-0.05427, -0.02667] | 3.96754 | -0.00659 [-0.01513, +0.00366] | 40 / 0 | 34 / 6 |
| [11,514](evidence/windows-11514.json) | F1 | 262,144 | 4.59030 | -0.02920 [-0.04374, -0.01651] | 3.71614 | +0.00110 [-0.00687, +0.01075] | 40 / 0 | 27 / 13 |
| [11,514](evidence/windows-11514.json) | F2 | 262,144 | 4.56001 | -0.02733 [-0.04139, -0.01440] | 3.70007 | +0.00126 [-0.00667, +0.01085] | 40 / 0 | 33 / 7 |
| [11,514](evidence/windows-11514.json) | H1 | 262,144 | 4.80418 | -0.04678 [-0.06601, -0.02853] | 3.85298 | -0.00726 [-0.01558, +0.00274] | 40 / 0 | 31 / 9 |
| [11,514](evidence/windows-11514.json) | H2 | 262,144 | 4.88337 | -0.04555 [-0.06121, -0.03047] | 3.93858 | -0.00581 [-0.01428, +0.00441] | 40 / 0 | 36 / 4 |
| [11,650](evidence/windows-11650.json) | F1 | 262,144 | 4.52329 | -0.02741 [-0.04162, -0.01479] | 3.70178 | +0.00150 [-0.00647, +0.01117] | 40 / 0 | 25 / 15 |
| [11,650](evidence/windows-11650.json) | F2 | 262,144 | 4.49613 | -0.02570 [-0.04000, -0.01272] | 3.68742 | +0.00157 [-0.00635, +0.01109] | 40 / 0 | 28 / 12 |
| [11,650](evidence/windows-11650.json) | H1 | 262,144 | 4.72673 | -0.04241 [-0.05984, -0.02569] | 3.83618 | -0.00655 [-0.01471, +0.00309] | 40 / 0 | 30 / 10 |
| [11,650](evidence/windows-11650.json) | H2 | 262,144 | 4.80329 | -0.04236 [-0.05804, -0.02757] | 3.92182 | -0.00549 [-0.01397, +0.00474] | 40 / 0 | 35 / 5 |

Exact / removed gives the number of correct responses with the original fact and after removal. Latest / stale counts responses after replacing the fact. A response can match neither. These probes measure different abilities from next-token prediction.

All observations reuse the same seed and suffixes. Across widths the prefix and retrieval distances can change. The [paired design](DESIGN.md) describes the private bootstrap. The public script verifies identities and means. It cannot regenerate intervals from aggregates.
