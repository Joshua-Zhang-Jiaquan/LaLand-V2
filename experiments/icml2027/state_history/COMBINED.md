# Historical billing gaps and student bookings

This [sensitivity](README.md) uses eight H100s per reader. The graph study and any combined study are generated D2 observations at 131K only. All student costs and required rates below are conditional.

Both combined closures and the matched timing passed the public checks.

Remaining H100-hours after closed charges and the 1,530.6667 QR7 transfer reservation are 4,758.6422 overall, 435.4089 in diagnosis, 327.1733 in screen, 112.6489 in finalist and 523.0956 in reserve.

## Four completed readers

Mean billed time beyond credited updates was **24.2777 worker minutes per reader**, or 12.9481 H100-hours across four. Seconds below are per eight-card worker. Min and max span F1, F2, H1 and H2.

| Stop | Mean bill | Mean optimizer | Mean gap | Min gap | Max gap | Illustrative fixed |
|---:|---:|---:|---:|---:|---:|---:|
| 11,002 | 4,617.000 | 4,297.228 | 319.772 | 309.331 | 324.960 | 570.000 |
| 11,394 | 14,381.000 | 14,130.766 | 250.234 | 243.373 | 261.207 | 870.000 |
| 11,514 | 9,082.000 | 8,609.500 | 472.500 | 450.051 | 484.779 | 870.000 |
| 11,650 | 10,126.250 | 9,712.096 | 414.154 | 347.676 | 515.571 | 1,410.000 |

The historical scenario carries forward each entire mean gap once. The illustrative scenario uses fixed allowances plus variable replay and overhead. Zero removes all overhead.

## Common optimizer rates

All rates are positions/s per reader. The 131K lower bound leaves the final 262K opening and slack available. Bills cover both widths. Fit includes all bookings with immediate settlement in the most favorable order. At that threshold, overhead is billed H100-hours outside credited updates. Spare seconds measure the smallest remaining room after the 45-second safety allowance. The round ceiling comes from 500 genuine optimizer H100-hours over all five widths.

| Roster | Scenario | 131K lower | Bills | Fit | Overhead h | Spare s | Round ceiling |
|---|---|---:|---:|---:|---:|---:|---:|
| P1/P2 | Zero | 65,779 | 84,727 | 87,540 | 0.000 | 0.25620 | 88,888 |
| P1/P2 | Historical | 68,159 | 89,893 | 92,174 | 6.474 | 0.10584 | 88,888 |
| P1/P2 | Illustrative | 76,624 | 106,070 | 106,209 | 22.659 | 0.00185 | 88,888 |
| P1/P2/D2 | Zero | 98,669 | 127,091 | 130,994 | 0.000 | 0.32397 | 133,333 |
| P1/P2/D2 | Historical | 104,123 | 139,080 | 142,418 | 9.711 | 0.25114 | 133,333 |
| P1/P2/D2 | Illustrative | 120,779 | 174,077 | 174,397 | 30.396 | 0.12337 | 133,333 |
| P1/P2/D1/D2 | Zero | 131,558 | 169,454 | 177,809 | 0.000 | 0.07698 | 177,777 |
| P1/P2/D1/D2 | Historical | 141,436 | 191,461 | 200,519 | 12.948 | 0.01674 | 177,777 |
| P1/P2/D1/D2 | Illustrative | 169,663 | 256,212 | 256,554 | 38.138 | 0.03791 | 177,777 |

## Graph D2 at 137,632.9391 positions/s

Fix D2 only for all 512 updates at 131K. The other stages use a common unknown rate. The final column is a separate stress test assuming all four students sustain the D2 rate at 131K. It gives seconds left for variable work in the first three 262K openings before booking the fourth.

| Scenario | Three fit | Four fit | Four at D2, seconds left |
|---|---:|---:|---:|
| Zero | 129,643 | 190,424 | 1,441.045 |
| Historical | 143,277 | 223,718 | -2,256.478 |
| Illustrative | 184,311 | 316,403 | -8,867.137 |

The historical gaps would exhaust that opening allowance even before paying for those three opening profiles. No 262K student rate has been measured here.

## Combined D2 at 158,938.5477 positions/s

Fix D2 only for all 512 updates at 131K. The other stages use a common unknown rate. The final column is a separate stress test assuming all four students sustain the D2 rate at 131K. It gives seconds left for variable work in the first three 262K openings before booking the fourth.

| Scenario | Three fit | Four fit | Four at D2, seconds left |
|---|---:|---:|---:|
| Zero | 126,433 | 182,733 | 5,624.183 |
| Historical | 139,423 | 213,176 | 1,926.660 |
| Illustrative | 177,877 | 295,853 | -4,424.187 |

The historical gaps would require at least 783,714 positions/s for those three opening profiles on average. No 262K student rate has been measured here.

No fit means these assumptions cannot cover the preferred uninterrupted bookings. Passing a bound grants no credit or authority. Smaller rosters change the research questions and need prior review.

## Input SHA-256

- Stage `854900121854c3fde39c515218acce759c636e9cd27934110de70784b537cbb8`
- Boundary set `cb5b8dfc1a707d78d4b18cebc40404b72c80fbe198952e6659b5ed82a4bbd1fc`
- Graph timing `559de73465ecfb3fdd054fa63b9e326336a169eeb79c82fea4323c4a5449ebe1`
- charges `9138b5652ecb630dea4418c29349fad6aadb3b29a100786a90c8e78caaaa4684`
- arithmetic `6476582d61396caa18315ca7e546180c461ef56aa28f38b0f568291983e78d65`
- matches `877905656217530d4a62dac1abc0179a05744634e34768e08ba542eff94d7749`
- timing `50faf577fa8794fdd356043fb1d019365e8aad14c5ec7df037b3ad975513d487`
