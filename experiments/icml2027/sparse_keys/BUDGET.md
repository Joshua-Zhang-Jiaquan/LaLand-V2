# Work per query and retained event storage

One query scores 12,288 earlier keys. All paths other than H use the same 160-byte M codes in this comparison. Each event also holds one byte of write surprise. The last column charges the codebook, entire earlier archive, 4,096 recent BF16 states and all 16,384 token IDs.

| Path | Byte reads | Query projection MACs | Table MACs | Items ranked | Retained bytes |
|---|---:|---:|---:|---:|---:|
| M | 1,966,080 | 307,840 | 122,880 | 0 | 8,546,944 |
| H | 983,040 | 154,240 | 61,440 | 0 | 6,935,104 |
| S | 983,040 | 307,840 | 122,880 | 12,288 | 8,546,944 |
| C | 786,432 | 307,840 | 32,768 | 0 | 8,546,944 |
| P | 983,040 | 307,840 | 40,960 | 0 | 8,546,944 |
| Stride | 983,040 | 307,840 | 122,880 | 0 | 8,546,944 |
| Recent | 983,040 | 307,840 | 122,880 | 0 | 8,546,944 |
| Rotate | 983,040 | 307,840 | 122,880 | 12,288 | 8,546,944 |
| Cascade | 983,040 | 307,840 | 122,880 | 16,896 | 8,546,944 |

One byte read means using a stored code byte to look up one term and add it. A MAC is one multiply and accumulate. Table work charges all 256 entries per byte. Items ranked counts inputs to score-dependent selection, including both rounds for Cascade. It omits sorting comparisons, index writes and data movement. Stride and Recent use fixed positions.

C and P could omit unused code bytes and directions in a dedicated store. They retain the full M archive here. H uses a separate shorter book. All methods still scan the full earlier history. The paired study forms 258 queries per history, with 256 scored targets.

These counts exclude training, key construction, neural inference, the lexical index, surprise calculation, local scores, subsequent ranking, scratch arrays, allocator overhead and hardware effects such as cache-line fetches. Selection can outweigh the saved lookups. No speed or peak memory conclusion follows from this table.
