# Short-key index on generated 524K streams

[Design](DESIGN.md) · [Measurements](result.json) · [Reproduction](README.md)

One CPU thread and eight measured pairs per stream after one discarded warmup pair. Times are medians in milliseconds. Ratios divide the original NumPy time by packed time within each pair. Wins count pairs with a lower packed time.

| Stream | Stage | Clock | NumPy ms | Packed ms | Median ratio | Range | Wins |
|---|---|---|---:|---:|---:|---:|---:|
| ordinary | prefill | cpu | 186.480 | 4.053 | 46.48× | 43.73–61.61 | 8/8 |
| ordinary | prefill | wall | 502.673 | 4.106 | 127.41× | 7.66–163.27 | 8/8 |
| ordinary | online | cpu | 2.468 | 0.820 | 2.99× | 2.06–3.47 | 8/8 |
| ordinary | online | wall | 2.470 | 0.821 | 2.99× | 2.06–3.47 | 8/8 |
| duplicate | prefill | cpu | 180.342 | 4.156 | 42.99× | 40.48–54.46 | 8/8 |
| duplicate | prefill | wall | 495.279 | 4.158 | 120.08× | 6.65–137.48 | 8/8 |
| duplicate | online | cpu | 2.916 | 1.303 | 2.20× | 1.82–2.55 | 8/8 |
| duplicate | online | wall | 2.918 | 1.388 | 2.06× | 0.05–56.75 | 7/8 |
| concentrated | prefill | cpu | 106.090 | 1.922 | 54.86× | 52.03–62.78 | 8/8 |
| concentrated | prefill | wall | 302.710 | 1.924 | 158.92× | 152.25–212.01 | 8/8 |
| concentrated | online | cpu | 2.497 | 1.389 | 1.78× | 1.59–2.12 | 8/8 |
| concentrated | online | wall | 2.509 | 1.390 | 1.83× | 1.59–51.67 | 8/8 |

The original arrays occupy 20,961,208 bytes. Packed arrays occupy 8,388,608 bytes (59.98% less), plus 116 bytes for counters and the output buffer. Array counts exclude Python objects, transient allocations and caller inputs.

Prefill covers 524,032 accepted IDs. Online times cover 256 lookup and append pairs through Python. Both paths materialized identical ordered results at every query and the final untimed lookup. The four-ID gate, scoring, compilation and loading are excluded.

These synthetic timings depend on the machine and stream. They cannot establish end-to-end inference speed. Collisions can require linear searches.
