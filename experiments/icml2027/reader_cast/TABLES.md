# Reuse of BF16 weights on the trained F2 reader

Each row gives medians across two clean pairs in one process. The ratio is the median of the two uncached / cached quotients. First includes prefill. Total includes 64 forced decisions.

| Process | Clock | First uncached / cached (s) | Next 63 ratio | Total uncached / cached (s) | Total ratio |
|---|---|---:|---:|---:|---:|
| [primary](evidence/primary.json) | cpu | 3.212 / 3.191 | 2.881× | 26.251 / 11.186 | 2.347× |
| [primary](evidence/primary.json) | wall | 3.644 / 3.335 | 2.946× | 29.286 / 12.040 | 2.434× |
| [repeat](evidence/repeat.json) | cpu | 3.162 / 3.169 | 2.838× | 25.627 / 11.083 | 2.312× |
| [repeat](evidence/repeat.json) | wall | 3.971 / 3.476 | 2.598× | 30.508 / 13.696 | 2.227× |

Logical BF16 conversion output during emission was 23.677 GiB uncached, 7.844 GiB with native caching and 0.372 GiB with request caching. The last retained 137 copies totaling 381.40 MiB. These are instrumented counts. The clean timings exclude tracing. The native cache had no clean timing arm in this study.
