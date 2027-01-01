# What if D2 retained its generated 131K rate?

D2 processed **78,518.1 physical positions/s** on eight H100s (26.709 s/update, synchronized updates 21–120). The reported 95% interval was [78,469.5, 78,565.5] on one generated run including the teacher. This observation alone cannot settle feasibility for all four students.

Assume this rate persists for all 512 D2 updates at 131K. That would consume 30.389 of 112.6489 finalist H100-hours before overhead. The diagnostic earns zero training credit.

## Remaining work

The other students require three 131K stages. All four students require 262K. Each adds 1,073,741,824 positions. The first three limits are separate necessary rates. The last column gives the smallest common integer rate fitting uninterrupted bookings for all seven.

| Overhead | Other three 131K | All four 262K alone | Seven by bill | Seven with holds |
|---|---:|---:|---:|---:|
| Ideal | 169,790 | 116,028 | 203,048 | 249,378 |
| Illustrative | 276,747 | 216,734 | 377,452 | 518,796 |

Ideal assumes zero overhead. The 131K bound retains the last 300-minute opening at 262K. The 262K-only bound lets the other three 131K rates approach infinity. Bills include all fixed costs of the indicated model. Rates are per eight-card worker, rounded up.

## Minimum common 262K rate if the other three 131K rates are fixed

| Other three 131K each | Ideal, bills only | Ideal with holds | Illustrative bills | Illustrative with holds |
|---:|---:|---:|---:|---:|
| 200,000 | 205,395 | 526,888 | 1,103,475 | No fit |
| 250,000 | 177,978 | 248,061 | 606,880 | No fit |
| 300,000 | 163,435 | 183,369 | 466,824 | No fit |
| 400,000 | 148,288 | 155,977 | 362,307 | 1,366,007 |
| 500,000 | 140,476 | 147,510 | 319,401 | 562,993 |

## If all four started at the observed D2 rate

Here D2 can speed up too. The time column converts each rate to the equivalent 131K update of 2,097,152 physical positions. At 262K the same rate allows twice as many seconds per update.

| Target | Positions/s | s/update | Speed factor needed | Update time to remove |
|---|---:|---:|---:|---:|
| 131K, last opening only | 131,558 | 15.941 | 1.676× | 40.32% |
| Both widths, ideal bills only | 169,454 | 12.376 | 2.158× | 53.66% |
| Both widths, ideal with holds | 177,809 | 11.794 | 2.265× | 55.84% |
| Both widths, illustrative bills | 256,212 | 8.185 | 3.263× | 69.35% |
| Both widths, illustrative with holds | 256,554 | 8.174 | 3.267× | 69.40% |

## Optimistic backward-only limit

Removing all backward time in warmup updates 9–16 would save at most **59.67%** of summed slowest-rank time with everything else fixed, reselecting the slowest rank each update. If that fraction carried over, the synchronized ceiling would be **194,667.0 positions/s** (2.479×). Warmup and the measured window differ. This calculation cannot predict overlap or achieved acceleration.

These are conditional middle-width calculations only. The other rates, actual bills, full curriculum, credit floor and admission remain unresolved. [Derivation and assumptions](README.md)
