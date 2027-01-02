# CPU diagnostic after a failed shape check

Each cell in milliseconds is the median across eight history medians. Ratios divide the compiled time by the comparator within history first. Lower is faster. A batch produces 258 rows. Single produces one.

| Shape | Clock | Q ms | Python ms | Compiled ms | Compiled / Q | Compiled / Python |
|---|---|---:|---:|---:|---:|---:|
| single | cpu | 1.214221 | 4.592956 | 2.400665 | 1.9740 [1.8891, 2.0607] (0/8) | 0.5246 [0.5107, 0.5333] (8/8) |
| single | wall | 1.216902 | 5.142755 | 2.437584 | 2.0227 [1.7610, 2.1698] (0/8) | 0.4717 [0.2717, 0.5794] (8/8) |
| batch | cpu | 33.636241 | 743.159367 | 167.044702 | 4.9655 [4.1004, 5.4469] (0/8) | 0.2222 [0.1868, 0.2481] (8/8) |
| batch | wall | 35.728054 | 1004.661107 | 226.692491 | 5.0179 [4.0112, 7.4569] (0/8) | 0.2273 [0.1922, 0.2553] (8/8) |

Brackets show the minimum and maximum ratios. Counts give strict wins. This entire clock is descriptive. The [original comparison](INCIDENT.md) failed. No larger clock follows from this table. Both measured shapes keep their original implementations. The clock excludes writes, model inference, search, reranking and decoding.
