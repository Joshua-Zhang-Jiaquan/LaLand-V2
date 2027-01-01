# Conditional bounds for 10B positions per student

Rates count positions per second across eight H100s. Hours count H100-hours.
Four students are the proposed comparison. Two require a revised review.
See [derivation and assumptions](README.md).

The failed diagnostic charged 0.8822 hours once.
QR7 retains 1,530.6667 hours in holds.

## Room after the first failed diagnostic

| Pool | Hours |
|---|---:|
| diagnose | 454.3200 |
| screen | 327.1733 |
| finalist | 112.6489 |
| reserve | 523.0956 |
| campaign | 4,777.5533 |

## Minimum rates for screen and equal-rate middle widths

| Overhead | Students | Screen mean | Middle bills only | Fit holds | Preferred holds | Fit after 4 h redo |
|---|---:|---:|---:|---:|---:|---:|
| illustrative | 4 | 193,380 | 256,212 | 256,554 | 272,723 | 275,839 |
| illustrative | 2 | 96,690 | 106,070 | 106,209 | 114,852 | 110,823 |
| higher overhead | 4 | 211,797 | 458,362 | 460,514 | 466,011 | 501,960 |
| higher overhead | 2 | 105,899 | 138,247 | 138,419 | 142,778 | 145,697 |

## Illustrative width splits with fit holds

| Students | Given 16K | Min 65K | Given 131K | Min 262K | Min 131K if 262K takes 25% longer per position |
|---|---:|---:|---:|---:|---:|
| 4 | 240,000 | 136,286 | 250,000 | 271,687 | 289,142 |
| 2 | 120,000 | 68,143 | 100,000 | 113,098 | 119,654 |

## Upper credit bounds and remaining minimum credit in hours

| Overhead | Students | Screen max | Middle max | 524K needed | 524K needed after 4 h redo |
|---|---:|---:|---:|---:|---:|
| illustrative | 4 | 311.594 | 75.426 | 112.980 | 116.771 |
| illustrative | 2 | 311.594 | 91.096 | 97.310 | 101.101 |
| higher overhead | 4 | 284.499 | 42.117 | 173.385 | 176.848 |
| higher overhead | 2 | 284.499 | 69.820 | 145.682 | 149.145 |

## 524K qualification and floor constraints

| Overhead | Students | Opening min | Min with 10% cushion | Mean max | Profile max with variable tail | Round hours max at 57K opening |
|---|---:|---:|---:|---:|---:|---:|
| illustrative | 4 | 37,494 | 41,453 | 84,478 | 90,729 | 562.871 |
| illustrative | 2 | 37,494 | 41,453 | 49,040 | 51,271 | 490.615 |
| higher overhead | 4 | 43,033 | 47,833 | 55,047 | 54,059 | 490.833 |
| higher overhead | 2 | 43,033 | 47,833 | 32,757 | 32,435 | 436.427 |

All thresholds use exact arithmetic before rounding. Displayed hours are rounded.
