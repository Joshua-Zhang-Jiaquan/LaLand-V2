# A fixed 4 MiB continuation index at 524,288 positions

Each implementation matched all returned triples from the 28-byte reference at 6,352,914 generated prefix positions, including empty lookups. The two studies reuse the same streams. Each packed array holds 8 bytes per token, saving 71.43%.

## Primary comparison

On the doubled 524,288 stream, each pair starts with a full prompt and includes 524,288 online decisions. A positive CPU timing decision requires a ratio strictly below 1 in all eight measured pairs. The original implementation is measured again in each study.

| Implementation | Reference CPU ms | Packed CPU ms | Paired CPU ratio [range] | Faster pairs | Criterion met |
|---|---:|---:|---:|---:|---|
| Eager | 43.158 | 46.871 | 1.090 [1.025, 1.117] | 0/8 | No |
| Delayed | 42.405 | 40.971 | 0.964 [0.933, 1.010] | 7/8 | No |

Times are medians. The ratio is the median of the individual packed times divided by their paired reference times. The two sets of times are separate measurements. Their difference cannot isolate the effect of changing the filtering rule.

## Storage and collision stress

Array sizes in MiB exclude input vectors, allocator overhead, stack and other model state. Each packed object adds 24 bytes and the reference object adds 40. The collision columns count entries examined on a query with zero matches under a forced single bucket.

| Tokens | Reference MiB | Packed MiB | Reference visits | Eager visits | Delayed visits |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 0.109 | 0.031 | 4 | 7 | 4,092 |
| 16,384 | 0.438 | 0.125 | 4 | 7 | 16,380 |
| 65,536 | 1.750 | 0.500 | 4 | 7 | 65,532 |
| 131,072 | 3.500 | 1.000 | 4 | 7 | 131,068 |
| 262,144 | 7.000 | 2.000 | 4 | 7 | 262,140 |
| 524,288 | 14.000 | 4.000 | 4 | 7 | 524,284 |

The reference visits one record per distinct key. Eager and delayed count posting visits. On the all-zero hit, the reference locates the first record in one visit and both packed versions stop after four visits. All three return the same four triples. These forced collisions show a possible cost of delaying removal.

## All recorded timings

Ratios below 1 favor packed. Each value shows the median and range of eight matched ratios. Fill covers H appends. Online covers max(H, 65,536) lookups followed by appends. Process CPU and elapsed time exclude construction. The experiment uses one CPU core on a shared host. Elapsed time includes scheduling delays.

### Eager

| H | Stream | Fill CPU | Online CPU | Fill elapsed | Online elapsed |
|---:|---|---:|---:|---:|---:|
| 4,096 | uniform | 1.256 [1.170, 1.313] | 1.372 [1.352, 1.393] | 1.256 [1.170, 1.304] | 1.369 [0.071, 18.016] |
| 4,096 | doubled | 1.493 [1.469, 1.515] | 1.257 [1.236, 1.297] | 1.484 [1.346, 1.516] | 1.257 [1.236, 14.181] |
| 4,096 | cyclic | 3.865 [3.847, 3.887] | 1.270 [1.230, 1.316] | 3.865 [3.837, 3.893] | 1.271 [1.230, 7.594] |
| 16,384 | uniform | 1.240 [1.195, 1.260] | 1.388 [1.366, 1.422] | 1.241 [1.198, 1.262] | 1.387 [1.366, 14.193] |
| 16,384 | doubled | 1.467 [1.427, 1.546] | 1.253 [1.223, 1.271] | 1.469 [1.426, 1.541] | 1.245 [0.108, 12.561] |
| 16,384 | cyclic | 4.125 [4.065, 4.218] | 1.246 [1.229, 1.266] | 4.125 [4.061, 4.227] | 1.242 [0.189, 1.275] |
| 65,536 | uniform | 1.221 [1.209, 1.253] | 1.277 [1.264, 1.344] | 1.221 [1.209, 1.253] | 1.281 [1.265, 12.282] |
| 65,536 | doubled | 1.453 [1.424, 1.479] | 1.216 [1.193, 1.235] | 1.453 [1.425, 1.479] | 1.211 [0.106, 1.235] |
| 65,536 | cyclic | 4.220 [4.116, 4.244] | 1.238 [1.232, 1.294] | 4.226 [4.120, 81.726] | 1.238 [0.175, 1.294] |
| 131,072 | uniform | 1.114 [1.090, 1.139] | 1.028 [0.930, 1.060] | 1.115 [1.090, 1.139] | 1.032 [0.193, 6.176] |
| 131,072 | doubled | 1.378 [1.362, 1.390] | 1.149 [1.085, 1.163] | 1.379 [1.362, 1.391] | 1.149 [0.177, 6.157] |
| 131,072 | cyclic | 4.195 [4.114, 4.270] | 1.255 [1.240, 1.291] | 4.196 [4.116, 4.272] | 2.636 [0.287, 4.323] |
| 262,144 | uniform | 1.101 [1.052, 1.174] | 0.936 [0.821, 0.953] | 1.101 [1.052, 8.630] | 0.961 [0.289, 3.339] |
| 262,144 | doubled | 1.347 [1.222, 1.373] | 1.110 [1.049, 1.137] | 1.347 [1.223, 10.964] | 1.079 [0.317, 3.823] |
| 262,144 | cyclic | 3.988 [3.888, 4.114] | 1.244 [1.226, 1.264] | 4.001 [3.891, 22.007] | 1.254 [0.497, 2.637] |
| 524,288 | uniform | 1.193 [1.142, 1.243] | 0.897 [0.795, 0.969] | 1.169 [0.327, 1.232] | 0.940 [0.517, 1.420] |
| 524,288 | doubled | 1.383 [1.331, 1.451] | 1.090 [1.025, 1.117] | 1.367 [0.466, 1.424] | 1.013 [0.702, 1.782] |
| 524,288 | cyclic | 3.830 [3.778, 3.880] | 1.234 [1.226, 1.246] | 3.879 [0.342, 13.817] | 1.122 [1.036, 1.611] |

### Delayed

| H | Stream | Fill CPU | Online CPU | Fill elapsed | Online elapsed |
|---:|---|---:|---:|---:|---:|
| 4,096 | uniform | 0.978 [0.876, 1.042] | 1.242 [1.235, 1.259] | 0.976 [0.877, 1.042] | 1.241 [0.101, 1.259] |
| 4,096 | doubled | 1.076 [0.993, 1.093] | 1.101 [1.097, 1.120] | 1.079 [1.012, 1.093] | 1.100 [1.088, 9.387] |
| 4,096 | cyclic | 1.924 [1.910, 1.933] | 0.955 [0.932, 1.027] | 1.925 [1.898, 1.938] | 0.949 [0.152, 5.909] |
| 16,384 | uniform | 0.954 [0.947, 0.961] | 1.262 [1.250, 1.281] | 0.953 [0.947, 0.959] | 1.258 [0.102, 1.281] |
| 16,384 | doubled | 1.064 [1.038, 1.104] | 1.109 [1.092, 1.132] | 1.064 [1.039, 1.103] | 1.117 [1.092, 12.002] |
| 16,384 | cyclic | 1.942 [1.888, 1.971] | 0.962 [0.945, 1.017] | 1.946 [1.898, 1.971] | 0.961 [0.138, 6.116] |
| 65,536 | uniform | 0.934 [0.917, 0.955] | 1.138 [1.119, 1.151] | 0.929 [0.727, 0.955] | 1.138 [0.094, 10.606] |
| 65,536 | doubled | 1.057 [1.027, 1.065] | 1.078 [1.067, 1.094] | 1.057 [1.027, 1.065] | 1.078 [1.067, 11.987] |
| 65,536 | cyclic | 2.007 [1.953, 2.023] | 0.956 [0.930, 1.017] | 2.008 [1.953, 2.024] | 0.963 [0.938, 10.614] |
| 131,072 | uniform | 0.862 [0.849, 0.875] | 0.939 [0.852, 0.967] | 0.863 [0.727, 0.875] | 0.937 [0.180, 3.880] |
| 131,072 | doubled | 1.019 [1.004, 1.056] | 1.015 [0.957, 1.072] | 1.018 [1.004, 20.166] | 1.015 [0.186, 5.941] |
| 131,072 | cyclic | 2.048 [2.025, 2.093] | 0.967 [0.937, 0.994] | 2.048 [2.026, 2.092] | 0.982 [0.201, 4.968] |
| 262,144 | uniform | 0.868 [0.860, 0.895] | 0.829 [0.764, 0.859] | 0.867 [0.122, 0.895] | 1.261 [0.328, 2.343] |
| 262,144 | doubled | 1.006 [0.990, 1.028] | 1.002 [0.919, 1.017] | 1.009 [0.990, 4.441] | 1.002 [0.322, 2.359] |
| 262,144 | cyclic | 2.033 [1.996, 2.068] | 0.958 [0.943, 0.972] | 2.034 [0.177, 2.068] | 0.957 [0.473, 1.879] |
| 524,288 | uniform | 0.935 [0.893, 0.992] | 0.764 [0.727, 0.774] | 1.548 [0.350, 3.884] | 0.605 [0.495, 0.984] |
| 524,288 | doubled | 1.021 [0.941, 1.060] | 0.964 [0.933, 1.010] | 1.021 [0.263, 1.060] | 0.949 [0.534, 1.549] |
| 524,288 | cyclic | 1.859 [1.836, 1.894] | 0.943 [0.928, 0.969] | 1.864 [1.839, 10.852] | 0.972 [0.934, 1.046] |

Both used Intel(R) Xeon(R) CPU Max 9462 at CPU 0 with niceness 15. A warmup pair is retained but excluded in every case. These isolated measurements cannot establish serving speed, peak process memory or behavior on a GPU.

[First design](DESIGN.md) · [Eager raw trials](eager.json) · [Follow-up design](DELAYED.md) · [Delayed raw trials](delayed.json)

Eager SHA-256 `a275dc9aa72f62304911d26f06f99a1af07f09c8276139a0072adac11c67489a`

Delayed SHA-256 `4549e5476e82bf13827952902c0ccf226795019da4ce93c6ebcf933ad21dd41d`
