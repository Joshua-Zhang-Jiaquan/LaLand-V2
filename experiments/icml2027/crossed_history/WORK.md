# Offline work and missing semantic addresses

The ledger covers 64 matched development histories with 16,384 scored targets. All crossed readers keep the 16K word history. The local path uses 4K neural states. Archive and rotation both require earlier neural computation to supply the additional 12,288 states.

## Work per history

| Quantity | Local | Archive or rotation |
|---|---:|---:|
| Full ID bytes | 65,536 | 65,536 |
| Earlier ID bytes | 49,152 | 49,152 |
| BF16 key bytes | 5,242,880 | 20,971,520 |
| Earlier BF16 key bytes | 0 | 15,728,640 |
| Expanded FP32 bytes | 10,485,760 | 41,943,040 |
| Eligible query and earlier position pairs | 1,015,680 | 4,161,408 |
| Address matrix cells | 1,056,768 | 4,227,072 |
| Opportunity matrix cells | 1,048,576 | 4,194,304 |
| Similarity multiply-accumulates | 1,347,420,160 | 5,389,680,640 |

Earlier bytes are included in the corresponding full buffers. Eligible positions sum the visible prefix lengths at the 256 predictions. The two dense products use 258 and 256 rows respectively, including masked cells, at width 640. The figures exclude other work such as projections, lexical indexing and vocabulary scoring. Buffer sizes do not measure peak memory.

## Lexical work

| Count | Panel total | Median per history |
|---|---:|---:|
| Distinct IDs at the final prediction | 133,360 | 1,922.0 |
| Visible word columns summed over predictions | 33,987,108 | 490,610.0 |
| Nonpadding successor matches | 129,790 | 1,937.5 |

Distinct IDs are counted separately within each history. The calibrated lookup used 5,126 exact and 10,014 short matches, with 1,244 empty lookups. Rounding left 6 ambiguous top-one decisions.

## Starting residual probabilities

Count each prediction and residual word slot once per setting. Missing slots are previously seen words absent from both semantic addresses. Mass columns average the starting probabilities over all targets, including zeros. L, Z and U have identical starting support and masses, so their counts are shown together.

| Keys | Affected rows | Residual slots | Missing slots | Mean residual mass | Mean missing mass | Full-key checks |
|---|---:|---:|---:|---:|---:|---:|
| Local | 16,128 | 32,981,540 | 19,974,083 | 0.06924591 | 0.02269080 | 0 |
| Archive | 0 | 32,981,540 | 0 | 0.07395310 | 0.00000000 | 1 |
| Rotation | 0 | 32,981,540 | 0 | 0.08895697 | 0.00000000 | 1 |

The [missing-address rule](MISSING.md) uses a share of 1/2 in L, with Z and U checking 0 and 1. Only the missing share feature changes. The residual normalization can also shift probability on supported words.

## Offline increments in seconds

| Stage | Wall total | Wall median | CPU total | CPU median |
|---|---:|---:|---:|---:|
| capture | 2464.883917 | 39.088184 | 735.617506 | 11.524919 |
| copy | 8.187284 | 0.110203 | 2.585634 | 0.041388 |
| source | 5.500109 | 0.092480 | 1.610795 | 0.024120 |
| lexical | 20.375564 | 0.299572 | 6.403950 | 0.092598 |
| shared | 13.351264 | 0.200037 | 4.147714 | 0.062759 |
| L | 257.451034 | 3.950325 | 74.917452 | 1.104645 |
| Z | 241.540569 | 3.549645 | 72.067656 | 1.066472 |
| U | 240.658165 | 3.588740 | 71.453986 | 1.066028 |
| A | 407.855983 | 6.098292 | 123.473382 | 1.897172 |
| P | 417.036501 | 6.188822 | 125.329550 | 1.895580 |

Medians are across all histories. Each of L, Z, U, A and P includes both contextual readers and their controls. A uses archived keys and P rotates them. The first history includes extra verification. Wall increments include checks and contention from other work. These measurements cannot establish per-reader latency, a serving speedup or constant memory.
