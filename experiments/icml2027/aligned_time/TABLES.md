# Native attention dimensions with incremental projections at 131K

A and B enable the native BF16 autocast cache. C and D build a new prepared replica. A and C recompute the full block. B and D append one slot per decision. Both incremental paths here retain 32 query rows and 80 exact key columns.

## Process CPU time

Median seconds. Prefill includes setup. Total includes synchronous release.

| Path | Setup | Prefill | Through first | 64 decisions | Release | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.00032 | 4.53014 | 4.83822 | 9.69706 | 0.01839 | 14.23763 |
| B | 0.00032 | 4.57032 | 4.86966 | 9.33631 | 0.01956 | 13.88894 |
| C | 0.23230 | 4.78182 | 4.88394 | 6.04964 | 0.02209 | 10.87392 |
| D | 0.22516 | 4.66659 | 4.76887 | 5.47804 | 0.02150 | 10.14328 |

Median of ratios within each order. Values above one favor the denominator.

| Ratio | Setup | Prefill | Through first | 64 decisions | Release | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A / D | 0.0015 | 0.9715 | 1.0173 | 1.7704 | 0.8474 | 1.4016 |
| A / B | 1.0192 | 0.9903 | 0.9923 | 1.0431 | 0.8996 | 1.0259 |
| C / D | 1.0211 | 1.0247 | 1.0242 | 1.1031 | 1.0387 | 1.0641 |
| A / C | 0.0014 | 0.9476 | 0.9922 | 1.6047 | 0.8589 | 1.3117 |
| B / D | 0.0014 | 0.9816 | 1.0246 | 1.6957 | 0.8679 | 1.3682 |

| Total ratio | ABDC | BCAD | CDBA | DACB | Minimum | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A / D | 1.3986 | 1.4145 | 1.3929 | 1.4046 | 1.3929 | 1.4145 |
| A / B | 1.0376 | 1.0310 | 1.0208 | 1.0126 | 1.0126 | 1.0376 |
| C / D | 1.0609 | 1.0604 | 1.0674 | 1.0776 | 1.0604 | 1.0776 |
| A / C | 1.3183 | 1.3340 | 1.3050 | 1.3035 | 1.3035 | 1.3340 |
| B / D | 1.3479 | 1.3720 | 1.3645 | 1.3871 | 1.3479 | 1.3871 |

## Elapsed time

Median seconds. Prefill includes setup. Total includes synchronous release.

| Path | Setup | Prefill | Through first | 64 decisions | Release | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.00032 | 4.54181 | 4.84626 | 9.72994 | 0.01839 | 14.28661 |
| B | 0.00031 | 4.58306 | 4.88856 | 9.43117 | 0.01956 | 14.01543 |
| C | 0.23231 | 5.13670 | 5.23889 | 6.07729 | 0.02208 | 11.22439 |
| D | 0.22517 | 4.67106 | 4.77736 | 5.65514 | 0.02150 | 10.36968 |

Median of ratios within each order. Values above one favor the denominator.

| Ratio | Setup | Prefill | Through first | 64 decisions | Release | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A / D | 0.0014 | 0.9774 | 1.0231 | 1.7349 | 0.8474 | 1.3894 |
| A / B | 1.0208 | 0.9894 | 0.9906 | 1.0271 | 0.8996 | 1.0145 |
| C / D | 1.0211 | 1.0951 | 1.0919 | 1.0951 | 1.0387 | 1.0776 |
| A / C | 0.0014 | 0.8963 | 0.9436 | 1.6010 | 0.8590 | 1.2980 |
| B / D | 0.0014 | 0.9812 | 1.0233 | 1.6675 | 0.8679 | 1.3502 |

| Total ratio | ABDC | BCAD | CDBA | DACB | Minimum | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A / D | 1.4389 | 1.4169 | 1.3588 | 1.3619 | 1.3588 | 1.4389 |
| A / B | 1.0633 | 1.0077 | 1.0182 | 1.0109 | 1.0077 | 1.0633 |
| C / D | 1.0830 | 1.0632 | 1.0722 | 1.1067 | 1.0632 | 1.1067 |
| A / C | 1.3287 | 1.3327 | 1.2673 | 1.2305 | 1.2305 | 1.3327 |
| B / D | 1.3532 | 1.4060 | 1.3346 | 1.3472 | 1.3346 | 1.4060 |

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

Every path reproduced the same dense trace on both forced sequences. A and D agreed on 64 additional greedy decisions per prefix without forcing. The [attention layout comparison](../attention_numerics/README.md) explains why restoring both axes matters.
