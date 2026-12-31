# F2 CPU caching on the generated D request

U disables caching, T enables native CPU autocast caching, and R retains eligible linear copies during emission. Each entry gives a median and the observed minimum to maximum across six triplets. Policy times are in milliseconds. The paired ratio T/R for the whole request is primary. Values above one favor R.

## Process CPU

| Stage | U | T | R | T/R | U/T | U/R |
|---|---:|---:|---:|---:|---:|---:|
| Prefill | 2781.459 [2729.013, 2823.890] | 2780.694 [2763.052, 2807.962] | 2774.712 [2756.228, 2803.009] | 1.004 [0.987, 1.018] | 0.998 [0.979, 1.021] | 1.005 [0.983, 1.013] |
| First | 364.858 [358.231, 366.419] | 392.750 [383.613, 397.736] | 414.294 [410.616, 425.665] | 0.938 [0.924, 0.966] | 0.925 [0.914, 0.955] | 0.877 [0.845, 0.892] |
| Prefill + first | 3146.317 [3092.167, 3190.090] | 3175.322 [3150.693, 3204.056] | 3192.745 [3170.046, 3213.626] | 0.995 [0.980, 1.009] | 0.988 [0.971, 1.013] | 0.990 [0.965, 0.993] |
| Next 63 | 22503.741 [22115.140, 22917.962] | 11455.360 [11340.445, 11617.690] | 7937.340 [7852.167, 8127.510] | 1.440 [1.429, 1.450] | 1.969 [1.930, 1.982] | 2.827 [2.794, 2.863] |
| Whole request | 25596.449 [25290.943, 26058.580] | 14650.510 [14491.138, 14782.090] | 11149.271 [11022.213, 11307.530] | 1.312 [1.302, 1.324] | 1.757 [1.724, 1.763] | 2.302 [2.274, 2.326] |

## Elapsed wall

| Stage | U | T | R | T/R | U/T | U/R |
|---|---:|---:|---:|---:|---:|---:|
| Prefill | 3237.870 [2747.307, 3909.572] | 3094.101 [2770.819, 4206.375] | 2984.465 [2907.942, 3986.694] | 1.043 [0.933, 1.240] | 0.976 [0.713, 1.297] | 1.022 [0.864, 1.338] |
| First | 395.450 [366.235, 526.236] | 436.903 [393.569, 523.662] | 469.221 [414.935, 510.719] | 0.950 [0.844, 1.032] | 0.913 [0.840, 1.043] | 0.873 [0.775, 1.030] |
| Prefill + first | 3631.397 [3113.543, 4320.057] | 3527.064 [3212.618, 4730.037] | 3449.055 [3322.877, 4497.413] | 1.029 [0.939, 1.198] | 0.968 [0.725, 1.268] | 1.005 [0.869, 1.275] |
| Next 63 | 25522.479 [24096.119, 29028.891] | 12773.285 [12096.868, 14422.239] | 8652.319 [8137.190, 9183.365] | 1.506 [1.384, 1.617] | 1.998 [1.792, 2.221] | 2.936 [2.815, 3.161] |
| Whole request | 28769.293 [27707.143, 33348.948] | 16432.031 [15858.851, 18172.371] | 12332.641 [11614.389, 13058.467] | 1.369 [1.311, 1.429] | 1.756 [1.545, 2.024] | 2.393 [2.149, 2.653] |

The first step after prefill predicts an ID and appends the accepted ID. The next 63 include both commits and cache teardown. Native caching may warm during prefill while R pays for copies during emission. These ranges describe one host and input. They do not measure peak memory, production gains or accelerator speed.
