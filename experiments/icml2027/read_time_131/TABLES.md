# Timing a single F2 request on generated IDs

Each entry reports the median of four measured requests, in milliseconds. First includes one complete predict and append after prefill. The other 63 steps include both block commits. The median total is computed on entire requests.

## Process CPU time

| Setup | Neural prefix | Queries per block | Prefill | First | Prefill + first | Following 63 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 65,280 | 1 | 2,324.90 | 292.66 | 2,625.32 | 17,494.23 | 20,107.11 |
| B | 65,280 | 2 | 2,283.20 | 282.81 | 2,565.14 | 17,210.52 | 19,753.42 |
| C | 130,816 | 1 | 4,543.11 | 274.24 | 4,813.32 | 16,210.02 | 21,025.70 |
| D | 130,816 | 2 | 4,587.76 | 283.97 | 4,871.99 | 16,538.94 | 21,410.93 |

| Paired total time ratio | Each of the four orders | Median |
|---|---|---:|
| B / A | 0.992, 1.010, 1.006, 0.971 | 0.999 |
| C / A | 1.060, 1.057, 1.034, 1.032 | 1.046 |
| D / A | 1.059, 1.071, 1.058, 1.078 | 1.065 |
| D / B | 1.067, 1.061, 1.052, 1.110 | 1.064 |
| D / C | 0.999, 1.013, 1.023, 1.045 | 1.018 |

## Elapsed time

| Setup | Neural prefix | Queries per block | Prefill | First | Prefill + first | Following 63 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 65,280 | 1 | 2,325.03 | 308.44 | 2,633.47 | 17,657.57 | 20,291.04 |
| B | 65,280 | 2 | 2,283.51 | 282.82 | 2,565.47 | 17,477.58 | 20,043.05 |
| C | 130,816 | 1 | 4,564.47 | 276.30 | 4,846.32 | 16,564.89 | 21,401.05 |
| D | 130,816 | 2 | 4,588.12 | 283.98 | 4,873.59 | 16,786.49 | 21,658.84 |

| Paired total time ratio | Each of the four orders | Median |
|---|---|---:|
| B / A | 0.991, 1.004, 1.004, 0.939 | 0.997 |
| C / A | 1.072, 1.042, 1.062, 1.003 | 1.052 |
| D / A | 1.077, 1.071, 1.059, 1.048 | 1.065 |
| D / B | 1.087, 1.067, 1.055, 1.116 | 1.077 |
| D / C | 1.005, 1.028, 0.998, 1.044 | 1.016 |

## Timings across four paired orders

Each ratio divides the first named path by the second. Entries are median [minimum, maximum] of the four paired ratios. A value above one favors the denominator. Both paths index the same 130,816 prompt IDs. The range describes these requests on a shared CPU.

### CPU time

| Ratio | Prefill | Through first prediction | All 64 predictions including prefill |
|---|---:|---:|---:|
| D / A | 1.9613 [1.9267, 2.0456] | 1.8486 [1.8249, 1.9243] | 1.0649 [1.0585, 1.0782] |
| C / A | 1.9466 [1.9323, 1.9737] | 1.8312 [1.8298, 1.8551] | 1.0458 [1.0318, 1.0598] |
| D / B | 2.0119 [1.9078, 2.0312] | 1.9004 [1.8034, 1.9126] | 1.0639 [1.0524, 1.1101] |
| B / A | 0.9920 [0.9486, 1.0360] | 0.9887 [0.9552, 1.0319] | 0.9989 [0.9713, 1.0099] |
| D / C | 1.0076 [0.9971, 1.0365] | 1.0099 [0.9965, 1.0373] | 1.0183 [0.9988, 1.0450] |

### Elapsed time

| Ratio | Prefill | Through first prediction | All 64 predictions including prefill |
|---|---:|---:|---:|
| D / A | 1.9700 [1.9136, 2.0981] | 1.8506 [1.7870, 1.9709] | 1.0651 [1.0479, 1.0772] |
| C / A | 1.9632 [1.9277, 1.9824] | 1.8403 [1.8007, 1.8629] | 1.0519 [1.0033, 1.0721] |
| D / B | 2.0241 [1.9078, 2.0762] | 1.9083 [1.8033, 1.9588] | 1.0768 [1.0546, 1.1161] |
| B / A | 0.9920 [0.9421, 1.0360] | 0.9858 [0.9353, 1.0319] | 0.9975 [0.9389, 1.0043] |
| D / C | 1.0035 [0.9927, 1.0584] | 1.0056 [0.9924, 1.0580] | 1.0161 [0.9978, 1.0444] |
