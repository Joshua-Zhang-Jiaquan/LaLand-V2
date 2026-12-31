# Generated 131K request with two completed blocks

These CPU timings include prefill and all 64 forced predictions. The lexical index always sees 130,816 positions. Times are in seconds.

| Path | Neural prompt | Queries | Body positions per layer | Pointer rows | Vocabulary rows | Peak scratch bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 65,280 | 1 | 2,048 | 2,048 | 64 | 0 |
| B | 65,280 | 1 | 64 | 2,048 | 64 | 1,132,544 |
| C | 130,816 | 2 | 2,048 | 2,048 | 64 | 0 |
| D | 130,816 | 2 | 64 | 2,048 | 64 | 1,132,544 |

A and C recompute all 32 positions per decision. B and D append one position. Scratch counts only the per-layer copies of history and decoded keys and values.

## Timing

Median seconds across four repetitions. A larger original / incremental ratio favors incremental decoding.

### Process CPU

| Path | Prefill | Through first prediction | 64 decisions after prefill | Total |
| --- | ---: | ---: | ---: | ---: |
| A | 2.3693 | 2.6574 | 17.3981 | 19.7749 |
| B | 2.3475 | 2.6027 | 15.1740 | 17.5393 |
| C | 4.6168 | 4.9070 | 17.4618 | 22.0501 |
| D | 4.6238 | 4.8775 | 15.3398 | 19.9680 |

| Ratio | Prefill | Through first prediction | 64 decisions after prefill | Total |
| --- | ---: | ---: | ---: | ---: |
| A / B | 1.0097 | 1.0228 | 1.1485 | 1.1301 |
| C / D | 1.0004 | 1.0069 | 1.1431 | 1.1119 |

| Total ratio | ABDC | BCAD | CDBA | DACB | Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| A / B | 1.1378 | 1.1037 | 1.1276 | 1.1327 | 1.1037–1.1378 |
| C / D | 1.1155 | 1.1134 | 1.1105 | 1.0927 | 1.0927–1.1155 |

### Elapsed

| Path | Prefill | Through first prediction | 64 decisions after prefill | Total |
| --- | ---: | ---: | ---: | ---: |
| A | 2.4022 | 2.6896 | 18.4345 | 20.8706 |
| B | 2.3480 | 2.6032 | 15.7997 | 18.1963 |
| C | 4.6250 | 4.9153 | 18.3755 | 22.9340 |
| D | 4.7727 | 5.0307 | 15.9032 | 20.7738 |

| Ratio | Prefill | Through first prediction | 64 decisions after prefill | Total |
| --- | ---: | ---: | ---: | ---: |
| A / B | 1.0185 | 1.0327 | 1.1886 | 1.1662 |
| C / D | 0.9995 | 1.0060 | 1.1453 | 1.1029 |

| Total ratio | ABDC | BCAD | CDBA | DACB | Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| A / B | 1.1467 | 1.1857 | 1.2036 | 1.1091 | 1.1091–1.2036 |
| C / D | 1.1132 | 1.0813 | 1.1549 | 1.0925 | 1.0813–1.1549 |

## Numerical comparisons on fresh requests

Each comparison covers 64 positions. The second input has no exact lexical hits. The record count includes any changed stored field, including a loss or prior weight.

| Input | Paths | Logit vectors changed | Pointer supports changed | Base choices changed | Final choices changed | Records changed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| repeat | A / B | 49 | 0 | 0 | 0 | 62 |
| repeat | C / D | 26 | 0 | 0 | 0 | 26 |
| clean | A / B | 52 | 0 | 0 | 0 | 52 |
| clean | C / D | 58 | 0 | 1 | 1 | 58 |

| Input | Paths | Max logit change | Max base TV | Max final TV | Max final NLL change | Original mean NLL | Incremental mean NLL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| repeat | A / B | 0.125 | 0.0141183 | 0.00705915 | 6.924681e-06 | 0.70394711 | 0.70394704 |
| repeat | C / D | 0.125 | 0.009460483 | 0.004730241 | 4.022533e-06 | 0.70394574 | 0.70394580 |
| clean | A / B | 0.125 | 0.02200851 | 0.02200851 | 0.09534538 | 11.63553917 | 11.63833383 |
| clean | C / D | 0.125 | 0.008304939 | 0.008304939 | 0.05805953 | 11.58820804 | 11.58790560 |

TV denotes total variation distance between the full distributions. NLL uses natural logarithms. The [record](trained-11394.json) includes both loss definitions and pointer statistics. See the [study design](DESIGN.md).
