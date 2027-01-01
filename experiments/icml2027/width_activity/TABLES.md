# Training activity after warmup

## Paired activity on eight H100s

Each reader’s 65,536 baseline appears once. Reader links open the paired records and step links open boundary receipts. After 20 warmups we omit the evaluation update from telemetry. Each observed update has equal weight. A sample contains all eight cards within 100 ms in the same update.

Gap is endpoint minus periodic busy. Its 95% interval uses 4,000 circular bootstrap draws of paired updates in blocks of ten. Gaps and changes are in percentage points. Each change subtracts that reader’s 65,536 baseline.

| Reader | Width | Step | Updates | Samples | Endpoint | Periodic | Gap [95%] | Δ periodic | Δ gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [F1](evidence/F1-131072.json) | 65,536 | [8,954](../boundary_snapshot/evidence/F1-8954.json) | 99/99 | 698 | 90.62% | 47.96% | +42.66 [+41.52, +43.74] | — | — |
| [F2](evidence/F2-131072.json) | 65,536 | [8,954](../boundary_snapshot/evidence/F2-8954.json) | 99/99 | 695 | 87.10% | 48.51% | +38.60 [+37.29, +39.86] | — | — |
| [H1](evidence/H1-131072.json) | 65,536 | [8,954](../boundary_snapshot/evidence/H1-8954.json) | 99/99 | 707 | 93.29% | 47.67% | +45.61 [+44.86, +46.29] | — | — |
| [H2](evidence/H2-131072.json) | 65,536 | [8,954](../boundary_snapshot/evidence/H2-8954.json) | 99/99 | 721 | 92.79% | 47.76% | +45.03 [+44.38, +45.71] | — | — |
| [F1](evidence/F1-131072.json) | 131,072 | [11,002](../boundary_snapshot/evidence/F1-11002.json) | 99/99 | 1,714 | 90.32% | 46.92% | +43.39 [+42.62, +44.13] | -1.03 | +0.73 |
| [F2](evidence/F2-131072.json) | 131,072 | [11,002](../boundary_snapshot/evidence/F2-11002.json) | 99/99 | 1,751 | 91.40% | 46.43% | +44.97 [+44.46, +45.44] | -2.07 | +6.37 |
| [H1](evidence/H1-131072.json) | 131,072 | [11,002](../boundary_snapshot/evidence/H1-11002.json) | 99/99 | 1,775 | 90.23% | 45.29% | +44.94 [+44.24, +45.66] | -2.38 | -0.67 |
| [H2](evidence/H2-131072.json) | 131,072 | [11,002](../boundary_snapshot/evidence/H2-11002.json) | 99/99 | 1,810 | 90.44% | 45.10% | +45.34 [+44.47, +46.04] | -2.66 | +0.31 |
| [F1](evidence/F1-262144.json) | 262,144 | [11,514](../boundary_snapshot/evidence/F1-11514.json) | 99/99 | 3,480 | 85.78% | 46.59% | +39.18 [+38.29, +40.10] | -1.36 | -3.48 |
| [F2](evidence/F2-262144.json) | 262,144 | [11,514](../boundary_snapshot/evidence/F2-11514.json) | 99/99 | 3,528 | 84.63% | 46.31% | +38.31 [+37.49, +39.05] | -2.19 | -0.28 |
| [H1](evidence/H1-262144.json) | 262,144 | [11,514](../boundary_snapshot/evidence/H1-11514.json) | 99/99 | 3,591 | 86.45% | 45.23% | +41.22 [+40.61, +41.81] | -2.45 | -4.39 |
| [H2](evidence/H2-262144.json) | 262,144 | [11,514](../boundary_snapshot/evidence/H2-11514.json) | 99/99 | 3,584 | 83.28% | 45.21% | +38.07 [+36.72, +39.34] | -2.55 | -6.96 |
| [F1](evidence/F1-524288.json) | 524,288 | [11,770](../boundary_snapshot/evidence/F1-11770.json) | 99/99 | 6,947 | 79.55% | 46.88% | +32.67 [+31.46, +33.87] | -1.08 | -9.99 |
| [F2](evidence/F2-524288.json) | 524,288 | [11,770](../boundary_snapshot/evidence/F2-11770.json) | 99/99 | 7,057 | 77.84% | 46.35% | +31.48 [+29.50, +33.34] | -2.15 | -7.11 |
| [H1](evidence/H1-524288.json) | 524,288 | [11,770](../boundary_snapshot/evidence/H1-11770.json) | 99/99 | 7,159 | 82.54% | 45.17% | +37.37 [+36.14, +38.49] | -2.51 | -8.25 |
| [H2](evidence/H2-524288.json) | 524,288 | [11,770](../boundary_snapshot/evidence/H2-11770.json) | 99/99 | 7,502 | 83.34% | 43.90% | +39.43 [+37.71, +41.03] | -3.85 | -5.60 |

## Throughput and sampled board use

Eight-card training rates use the 100 measured update durations. The rate ratio uses the same reader at 65,536. Memory use and power are per-card means. Brackets give the largest sampled memory use on any card. Regular counts observed updates with no sampling gap over three seconds, including the update edges.

| Reader | Width | Positions/s | Rate ratio | GiB/card [peak] | W/card | Est. mJ/position | Regular | Mean capacity used |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F1 | 65,536 | 74,396 | 1.000× | 8.17 [8.21] | 243.2 | 26.16 | 99/99 | 10.25% |
| F2 | 65,536 | 74,570 | 1.000× | 8.22 [8.29] | 245.1 | 26.30 | 99/99 | 10.32% |
| H1 | 65,536 | 72,398 | 1.000× | 8.24 [8.29] | 237.7 | 26.27 | 93/99 | 10.35% |
| H2 | 65,536 | 71,983 | 1.000× | 8.29 [8.33] | 237.7 | 26.41 | 99/99 | 10.41% |
| F1 | 131,072 | 59,543 | 0.800× | 8.23 [8.41] | 239.3 | 32.15 | 84/99 | 10.33% |
| F2 | 131,072 | 59,068 | 0.792× | 8.31 [8.43] | 239.3 | 32.41 | 95/99 | 10.43% |
| H1 | 131,072 | 58,386 | 0.806× | 8.31 [8.37] | 234.6 | 32.15 | 98/99 | 10.43% |
| H2 | 131,072 | 57,314 | 0.796× | 8.34 [8.47] | 229.0 | 31.97 | 99/99 | 10.47% |
| F1 | 262,144 | 59,591 | 0.801× | 8.44 [8.51] | 241.3 | 32.40 | 97/99 | 10.60% |
| F2 | 262,144 | 58,788 | 0.788× | 8.44 [8.47] | 238.5 | 32.46 | 99/99 | 10.59% |
| H1 | 262,144 | 57,657 | 0.796× | 8.47 [8.51] | 229.5 | 31.85 | 95/99 | 10.63% |
| H2 | 262,144 | 57,834 | 0.803× | 8.51 [8.55] | 234.7 | 32.46 | 96/99 | 10.68% |
| F1 | 524,288 | 59,728 | 0.803× | 8.98 [9.06] | 241.6 | 32.36 | 99/99 | 11.27% |
| F2 | 524,288 | 58,763 | 0.788× | 9.03 [9.10] | 238.1 | 32.41 | 96/99 | 11.33% |
| H1 | 524,288 | 57,941 | 0.800× | 9.03 [9.12] | 229.7 | 31.71 | 96/99 | 11.33% |
| H2 | 524,288 | 55,242 | 0.767× | 9.08 [9.19] | 224.9 | 32.57 | 92/99 | 11.40% |

For each observed update we multiply the sum of the eight boards’ mean sampled power by update duration and divide by physical positions. Polling can miss brief changes. Host and facility energy are excluded. These single-seed comparisons span different training stages. GPU busy alone cannot identify useful throughput or establish a speedup from context length. See the [sampling protocol](README.md).
