# Parameter reuse and incremental decoding at 131K

A and B enable the native BF16 autocast cache. C and D build a new prepared replica. A and C recompute the full block. B and D append one slot per decision.

## Process CPU time

Median seconds. Prefill includes setup. Total includes synchronous release.

| Path | Setup | Prefill | Through first | 64 decisions | Release | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.00032 | 4.63384 | 4.94837 | 10.20404 | 0.02103 | 14.87692 |
| B | 0.00032 | 4.63468 | 4.92392 | 8.52708 | 0.01939 | 13.19561 |
| C | 0.23748 | 4.75834 | 4.86693 | 6.14468 | 0.02060 | 10.92929 |
| D | 0.23020 | 4.80197 | 4.87803 | 4.43584 | 0.02130 | 9.21238 |

Median of ratios within each order. Values above one favor the denominator.

| Ratio | Setup | Prefill | Through first | 64 decisions | Release | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A / D | 0.0014 | 0.9660 | 1.0149 | 2.3158 | 0.9140 | 1.6080 |
| A / B | 1.0085 | 0.9961 | 1.0014 | 1.1994 | 1.0907 | 1.1259 |
| C / D | 0.9989 | 0.9974 | 1.0027 | 1.3870 | 0.9675 | 1.1834 |
| A / C | 0.0014 | 0.9650 | 1.0073 | 1.6671 | 0.9683 | 1.3599 |
| B / D | 0.0014 | 0.9698 | 1.0135 | 1.9267 | 0.9286 | 1.4274 |

| Total ratio | ABDC | BCAD | CDBA | DACB | Minimum | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A / D | 1.5953 | 1.5931 | 1.6206 | 1.6217 | 1.5931 | 1.6217 |
| A / B | 1.1206 | 1.1206 | 1.1324 | 1.1312 | 1.1206 | 1.1324 |
| C / D | 1.1780 | 1.1664 | 1.1888 | 1.1954 | 1.1664 | 1.1954 |
| A / C | 1.3543 | 1.3658 | 1.3633 | 1.3566 | 1.3543 | 1.3658 |
| B / D | 1.4236 | 1.4216 | 1.4312 | 1.4336 | 1.4216 | 1.4336 |

## Elapsed time

Median seconds. Prefill includes setup. Total includes synchronous release.

| Path | Setup | Prefill | Through first | 64 decisions | Release | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.00032 | 4.65414 | 4.97020 | 10.62111 | 0.02103 | 15.32373 |
| B | 0.00031 | 4.71069 | 4.99675 | 8.53960 | 0.01939 | 13.51720 |
| C | 0.23777 | 4.81847 | 4.92706 | 6.24361 | 0.02060 | 11.04253 |
| D | 0.23413 | 4.94588 | 5.02194 | 4.43897 | 0.02130 | 9.33275 |

Median of ratios within each order. Values above one favor the denominator.

| Ratio | Setup | Prefill | Through first | 64 decisions | Release | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A / D | 0.0014 | 0.9370 | 0.9869 | 2.3869 | 0.9140 | 1.6330 |
| A / B | 1.0116 | 0.9701 | 0.9783 | 1.2158 | 1.0907 | 1.1182 |
| C / D | 0.9906 | 0.9872 | 0.9941 | 1.4031 | 0.9675 | 1.1833 |
| A / C | 0.0014 | 0.9606 | 1.0021 | 1.7011 | 0.9683 | 1.3798 |
| B / D | 0.0013 | 0.9736 | 1.0169 | 1.9355 | 0.9286 | 1.4244 |

| Total ratio | ABDC | BCAD | CDBA | DACB | Minimum | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A / D | 1.6422 | 1.5500 | 1.6821 | 1.6239 | 1.5500 | 1.6821 |
| A / B | 1.1746 | 1.1048 | 1.1132 | 1.1232 | 1.1048 | 1.1746 |
| C / D | 1.1567 | 1.1193 | 1.2235 | 1.2098 | 1.1193 | 1.2235 |
| A / C | 1.4198 | 1.3848 | 1.3748 | 1.3422 | 1.3422 | 1.4198 |
| B / D | 1.3981 | 1.4030 | 1.5111 | 1.4458 | 1.3981 | 1.5111 |

## Separate checks of numerical agreement and work

| Input | Path | Body slots per layer | Parameter casts in setup (values) | Parameter casts after setup (values) | Tied table calls with casts after setup |
| --- | --- | ---: | ---: | ---: | ---: |
| repeat | A | 2048 | 0 | 4,211,733,891 | 64 |
| repeat | B | 64 | 0 | 4,211,733,891 | 64 |
| repeat | C | 2048 | 200,603,011 | 0 | 0 |
| repeat | D | 64 | 200,603,011 | 0 | 0 |
| clean | A | 2048 | 0 | 4,211,733,891 | 64 |
| clean | B | 64 | 0 | 4,211,733,891 | 64 |
| clean | C | 2048 | 200,603,011 | 0 | 0 |
| clean | D | 64 | 200,603,011 | 0 | 0 |

The source has 802,773,132 bytes of tensor storage. The prepared replica adds 401,567,110 bytes. These sizes exclude activations, allocator effects, request data and the built-in cache. The [archive](trained-11394.json) includes the trial order and all integer clock intervals.

The full trace digests match across weight formats within each decoder on both inputs. The two decoder shapes have [separate numerical differences](../incremental_time/README.md).
