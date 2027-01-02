# CPU cost of the bounded reader

This supplementary comparison measures reader overhead given F2 states and scores. It covers the first 16 development documents, four per domain, with a single CPU thread and one pass per combination. Each of the 128 requests uses a fresh 16K index, a 16,128-token prompt and 256 accepted tokens. Each implementation scores the same 4,096 targets under each policy.

**S** performs one external search. **R** performs S once and uses feedback for a second search. **Original** uses the registered reader. **Projection** uses matrix multiplication on prompt rows that pass an FP64 exactness check. **Features** packs candidate features in C++. **Both** applies the two changes.

## Mean milliseconds per request

| Policy | Implementation | Process CPU | Thread CPU | Wall |
| --- | --- | ---: | ---: | ---: |
| S | original | 415.842571 | 415.846564 | 1332.668739 |
| S | projection | 284.759424 | 284.763593 | 918.692912 |
| S | features | 340.318599 | 340.323138 | 1043.138273 |
| S | both | 208.148182 | 208.152069 | 650.530545 |
| R | original | 621.314741 | 621.317923 | 2033.311134 |
| R | projection | 488.045752 | 488.049410 | 1502.661560 |
| R | features | 478.212744 | 478.216732 | 1513.401577 |
| R | both | 346.874011 | 346.877857 | 1157.881426 |

## Clock checks

A zero tick means the clock failed to advance during a call. Its duration is unresolved. Inactive phases have zero calls and contribute no zero ticks.

| Clock | Zero ticks across 128 requests |
| --- | ---: |
| Process CPU | 0 |
| Thread CPU | 0 |
| Wall | 0 |

All three clocks agree on the direction of each pooled comparison.

Shared-host contention can affect wall time. The rotation balances request positions. The preceding request may still influence each measurement.

## Paired comparisons

Each ratio divides summed baseline time by summed candidate time. Above 1 favors the candidate. Savings are baseline minus candidate in ms per request. A win means the candidate took less time on that document. Ties use exact totals.

### Process CPU

| Policy | Baseline | Candidate | Ratio | Saved ms/request | Wins | Ties | Losses |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| S | original | projection | 1.460329 | 131.083147 | 16 | 0 | 0 |
| S | original | features | 1.221921 | 75.523973 | 16 | 0 | 0 |
| S | original | both | 1.997820 | 207.694389 | 16 | 0 | 0 |
| S | features | both | 1.634982 | 132.170417 | 16 | 0 | 0 |
| S | projection | both | 1.368061 | 76.611242 | 16 | 0 | 0 |
| R | original | projection | 1.273067 | 133.268989 | 16 | 0 | 0 |
| R | original | features | 1.299243 | 143.101996 | 16 | 0 | 0 |
| R | original | both | 1.791183 | 274.440729 | 16 | 0 | 0 |
| R | features | both | 1.378635 | 131.338733 | 16 | 0 | 0 |
| R | projection | both | 1.406983 | 141.171740 | 16 | 0 | 0 |

### Thread CPU

| Policy | Baseline | Candidate | Ratio | Saved ms/request | Wins | Ties | Losses |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| S | original | projection | 1.460322 | 131.082970 | 16 | 0 | 0 |
| S | original | features | 1.221917 | 75.523426 | 16 | 0 | 0 |
| S | original | both | 1.997802 | 207.694495 | 16 | 0 | 0 |
| S | features | both | 1.634974 | 132.171069 | 16 | 0 | 0 |
| S | projection | both | 1.368056 | 76.611524 | 16 | 0 | 0 |
| R | original | projection | 1.273064 | 133.268513 | 16 | 0 | 0 |
| R | original | features | 1.299239 | 143.101191 | 16 | 0 | 0 |
| R | original | both | 1.791172 | 274.440066 | 16 | 0 | 0 |
| R | features | both | 1.378631 | 131.338875 | 16 | 0 | 0 |
| R | projection | both | 1.406978 | 141.171553 | 16 | 0 | 0 |

### Wall

| Policy | Baseline | Candidate | Ratio | Saved ms/request | Wins | Ties | Losses |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| S | original | projection | 1.450614 | 413.975826 | 15 | 0 | 1 |
| S | original | features | 1.277557 | 289.530466 | 16 | 0 | 0 |
| S | original | both | 2.048587 | 682.138194 | 16 | 0 | 0 |
| S | features | both | 1.603519 | 392.607728 | 16 | 0 | 0 |
| S | projection | both | 1.412221 | 268.162368 | 15 | 0 | 1 |
| R | original | projection | 1.353140 | 530.649574 | 15 | 0 | 1 |
| R | original | features | 1.343537 | 519.909556 | 16 | 0 | 0 |
| R | original | both | 1.756062 | 875.429708 | 16 | 0 | 0 |
| R | features | both | 1.307044 | 355.520151 | 16 | 0 | 0 |
| R | projection | both | 1.297768 | 344.780134 | 15 | 0 | 1 |

<details>
<summary>Domain ratios over four documents each</summary>

Each domain uses the same baseline divided by candidate convention.

**Process CPU**

| Policy | Baseline | Candidate | English | Chinese | math | QA |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| S | original | projection | 1.450489 | 1.459133 | 1.465309 | 1.466529 |
| S | original | features | 1.229713 | 1.217335 | 1.224895 | 1.215785 |
| S | original | both | 2.012073 | 1.990012 | 2.013031 | 1.976482 |
| S | features | both | 1.636213 | 1.634728 | 1.643432 | 1.625684 |
| S | projection | both | 1.387168 | 1.363832 | 1.373793 | 1.347728 |
| R | original | projection | 1.272503 | 1.273974 | 1.271194 | 1.274597 |
| R | original | features | 1.298218 | 1.299775 | 1.297294 | 1.301691 |
| R | original | both | 1.792444 | 1.787838 | 1.794406 | 1.790063 |
| R | features | both | 1.380695 | 1.375498 | 1.383191 | 1.375183 |
| R | projection | both | 1.408596 | 1.403355 | 1.411591 | 1.404415 |

**Thread CPU**

| Policy | Baseline | Candidate | English | Chinese | math | QA |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| S | original | projection | 1.450476 | 1.459126 | 1.465303 | 1.466525 |
| S | original | features | 1.229711 | 1.217328 | 1.224885 | 1.215785 |
| S | original | both | 2.012056 | 1.989999 | 2.013013 | 1.976458 |
| S | features | both | 1.636201 | 1.634727 | 1.643430 | 1.625664 |
| S | projection | both | 1.387169 | 1.363829 | 1.373786 | 1.347715 |
| R | original | projection | 1.272497 | 1.273971 | 1.271193 | 1.274595 |
| R | original | features | 1.298211 | 1.299771 | 1.297295 | 1.301684 |
| R | original | both | 1.792427 | 1.787826 | 1.794401 | 1.790054 |
| R | features | both | 1.380690 | 1.375493 | 1.383187 | 1.375183 |
| R | projection | both | 1.408590 | 1.403349 | 1.411588 | 1.404410 |

**Wall**

| Policy | Baseline | Candidate | English | Chinese | math | QA |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| S | original | projection | 1.480769 | 1.564514 | 1.302815 | 1.465517 |
| S | original | features | 1.431768 | 1.207272 | 1.291826 | 1.204316 |
| S | original | both | 2.189510 | 2.011105 | 2.165497 | 1.868878 |
| S | features | both | 1.529235 | 1.665826 | 1.676307 | 1.551817 |
| S | projection | both | 1.478630 | 1.285451 | 1.662167 | 1.275234 |
| R | original | projection | 1.545222 | 1.275717 | 1.227799 | 1.384323 |
| R | original | features | 1.374894 | 1.299653 | 1.311077 | 1.385057 |
| R | original | both | 1.880186 | 1.573323 | 1.894532 | 1.714174 |
| R | features | both | 1.367514 | 1.210571 | 1.445020 | 1.237619 |
| R | projection | both | 1.216774 | 1.233286 | 1.543032 | 1.238276 |

</details>

### Interaction

Interaction equals original + both − projection − features in ms per request. A positive value means the combined saving falls short of the sum of the two individual savings. A negative value means it exceeds that sum.

| Policy | Process CPU | Thread CPU | Wall |
| --- | ---: | ---: | ---: |
| S | -1.087270 | -1.088098 | 21.368098 |
| R | 1.930256 | 1.929638 | 175.129422 |

## Checks and scope

The numerical guard found 258,048 of 258,048 prompt rows eligible (100.00%). Eligible batches can still fall back to the original projection. Single-token suffix calls use the original path.

The reducer requires byte agreement across implementations within a policy and between S and the first pass of R. Against the independent batch replay the maximum absolute errors were 4.44089e-15 for the law and 1.77636e-15 nats for target loss. The limit is 1e-12.

The clocks include index creation through release, trace adaptation, prompt projection, ranking, scoring, acceptance and result recording. They exclude compilation, generated warm-up, input binding, independent verification and the neural work that supplies states, scores, leading words and entropy. These single-pass timings cannot establish serving latency, accuracy gains or longer-context scaling. The primary timing study remains separate.

## Array inventory

Sizes are bytes for one request. The index includes its native arrays. Fixed arrays can be reused. Inputs, recorded results and temporary blocks have different lifetimes. These figures exclude runtime overhead, libraries, masks, alignment copies and other scratch space. Peak memory was unmeasured.

| Component | Bytes |
| --- | ---: |
| 16K index including header | 7424072 |
| Native arrays within that index | 7424048 |
| Fixed projection, transform and weights | 2314544 |
| Offline score resolver | 992280 |
| Offline dictionary range | 1008640–4444160 |
| Offline state input (BF16) | 20971520 |
| Added persistent arrays | 0 |
| FP64 projection input block | 1310720 |
| FP64 projection output block | 131072 |

| Policy | Retained diagnostic bytes | Maximum native packing array bytes |
| --- | ---: | ---: |
| S | 343296 | 18668 |
| R | 814336 | 26220 |

## Phase totals

Each table sums 16 requests. Times are milliseconds, with one nanosecond shown as 0.000001 ms. Each zero count is the number of unresolved calls.

<details>
<summary>S · original</summary>

| Phase | Calls | Process CPU ms | Process zeros | Thread CPU ms | Thread zeros | Wall ms | Wall zeros |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `init` | 16 | 9.852753 | 0 | 9.900895 | 0 | 9.846930 | 0 |
| `trace_setup` | 16 | 3.945478 | 0 | 3.953366 | 0 | 3.940664 | 0 |
| `prompt_projection` | 1008 | 2978.734587 | 0 | 2977.353532 | 0 | 9819.801789 | 0 |
| `prefill` | 1008 | 77.916276 | 0 | 79.302725 | 0 | 77.561990 | 0 |
| `native_row` | 4096 | 289.300198 | 0 | 288.985672 | 0 | 420.319696 | 0 |
| `query_projection` | 4096 | 259.014930 | 0 | 258.956541 | 0 | 324.193758 | 0 |
| `first_retrieval` | 4096 | 181.846949 | 0 | 182.120550 | 0 | 181.843185 | 0 |
| `first_features` | 4096 | 1866.902340 | 0 | 1864.667200 | 0 | 8805.956202 | 0 |
| `first_prediction` | 4096 | 482.791246 | 0 | 484.422635 | 0 | 963.949306 | 0 |
| `feedback` | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 | 0 |
| `second_retrieval` | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 | 0 |
| `second_features` | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 | 0 |
| `second_prediction` | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 | 0 |
| `observe` | 4096 | 303.867938 | 0 | 304.137301 | 0 | 373.386883 | 0 |
| `commit` | 4096 | 32.034012 | 0 | 32.709292 | 0 | 174.664506 | 0 |
| `trace_commit` | 4096 | 28.914056 | 0 | 29.005201 | 0 | 28.807370 | 0 |
| `record` | 4096 | 138.112627 | 0 | 137.782186 | 0 | 138.179815 | 0 |
| `release` | 16 | 0.247752 | 0 | 0.247922 | 0 | 0.247724 | 0 |
| Total | 38928 | 6653.481142 | 0 | 6653.545018 | 0 | 21322.699818 | 0 |

</details>

<details>
<summary>S · projection</summary>

| Phase | Calls | Process CPU ms | Process zeros | Thread CPU ms | Thread zeros | Wall ms | Wall zeros |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `init` | 16 | 11.533519 | 0 | 11.586651 | 0 | 11.525556 | 0 |
| `trace_setup` | 16 | 3.872415 | 0 | 3.878492 | 0 | 3.868295 | 0 |
| `prompt_projection` | 1008 | 858.966636 | 0 | 858.092109 | 0 | 2864.767363 | 0 |
| `prefill` | 1008 | 75.476408 | 0 | 76.355195 | 0 | 285.166560 | 0 |
| `native_row` | 4096 | 289.044414 | 0 | 288.717256 | 0 | 423.537735 | 0 |
| `query_projection` | 4096 | 262.922121 | 0 | 262.890031 | 0 | 464.690773 | 0 |
| `first_retrieval` | 4096 | 182.138133 | 0 | 182.430486 | 0 | 245.078673 | 0 |
| `first_features` | 4096 | 1878.796369 | 0 | 1876.505054 | 0 | 8754.035770 | 0 |
| `first_prediction` | 4096 | 486.935434 | 0 | 488.653740 | 0 | 786.111272 | 0 |
| `feedback` | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 | 0 |
| `second_retrieval` | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 | 0 |
| `second_features` | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 | 0 |
| `second_prediction` | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 | 0 |
| `observe` | 4096 | 305.325803 | 0 | 305.576309 | 0 | 599.240572 | 0 |
| `commit` | 4096 | 32.661996 | 0 | 33.321914 | 0 | 32.578954 | 0 |
| `trace_commit` | 4096 | 28.988524 | 0 | 29.083006 | 0 | 28.889679 | 0 |
| `record` | 4096 | 139.255974 | 0 | 138.893465 | 0 | 199.362451 | 0 |
| `release` | 16 | 0.233043 | 0 | 0.233782 | 0 | 0.232946 | 0 |
| Total | 38928 | 4556.150789 | 0 | 4556.217490 | 0 | 14699.086599 | 0 |

</details>

<details>
<summary>S · features</summary>

| Phase | Calls | Process CPU ms | Process zeros | Thread CPU ms | Thread zeros | Wall ms | Wall zeros |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `init` | 16 | 10.722444 | 0 | 10.779542 | 0 | 10.714324 | 0 |
| `trace_setup` | 16 | 4.076658 | 0 | 4.085220 | 0 | 4.071591 | 0 |
| `prompt_projection` | 1008 | 2971.617633 | 0 | 2970.135575 | 0 | 9322.212391 | 0 |
| `prefill` | 1008 | 78.918436 | 0 | 80.403564 | 0 | 78.573855 | 0 |
| `native_row` | 4096 | 273.349117 | 0 | 273.038839 | 0 | 559.429584 | 0 |
| `query_projection` | 4096 | 237.570039 | 0 | 237.565137 | 0 | 579.110740 | 0 |
| `first_retrieval` | 4096 | 165.977233 | 0 | 166.226408 | 0 | 570.034865 | 0 |
| `first_features` | 4096 | 779.247792 | 0 | 778.191230 | 0 | 3329.654123 | 0 |
| `first_prediction` | 4096 | 438.538568 | 0 | 439.025863 | 0 | 1065.999031 | 0 |
| `feedback` | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 | 0 |
| `second_retrieval` | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 | 0 |
| `second_features` | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 | 0 |
| `second_prediction` | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 | 0 |
| `observe` | 4096 | 296.984203 | 0 | 297.220226 | 0 | 783.615173 | 0 |
| `commit` | 4096 | 28.721773 | 0 | 29.349456 | 0 | 28.634919 | 0 |
| `trace_commit` | 4096 | 27.508112 | 0 | 27.577640 | 0 | 153.620588 | 0 |
| `record` | 4096 | 131.641335 | 0 | 131.345857 | 0 | 204.317068 | 0 |
| `release` | 16 | 0.224235 | 0 | 0.225645 | 0 | 0.224115 | 0 |
| Total | 38928 | 5445.097578 | 0 | 5445.170202 | 0 | 16690.212367 | 0 |

</details>

<details>
<summary>S · both</summary>

| Phase | Calls | Process CPU ms | Process zeros | Thread CPU ms | Thread zeros | Wall ms | Wall zeros |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `init` | 16 | 10.746400 | 0 | 10.796744 | 0 | 10.738082 | 0 |
| `trace_setup` | 16 | 4.134077 | 0 | 4.139839 | 0 | 4.129762 | 0 |
| `prompt_projection` | 1008 | 857.629535 | 0 | 856.714564 | 0 | 2792.836074 | 0 |
| `prefill` | 1008 | 73.770932 | 0 | 74.688729 | 0 | 73.534327 | 0 |
| `native_row` | 4096 | 272.738394 | 0 | 272.427470 | 0 | 625.394350 | 0 |
| `query_projection` | 4096 | 239.665715 | 0 | 239.628266 | 0 | 426.941327 | 0 |
| `first_retrieval` | 4096 | 165.123205 | 0 | 165.328144 | 0 | 793.185507 | 0 |
| `first_features` | 4096 | 782.090005 | 0 | 781.082775 | 0 | 3047.549036 | 0 |
| `first_prediction` | 4096 | 439.796793 | 0 | 440.176600 | 0 | 1421.654891 | 0 |
| `feedback` | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 | 0 |
| `second_retrieval` | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 | 0 |
| `second_features` | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 | 0 |
| `second_prediction` | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 | 0 |
| `observe` | 4096 | 296.746061 | 0 | 297.115991 | 0 | 704.613829 | 0 |
| `commit` | 4096 | 28.789812 | 0 | 29.436089 | 0 | 149.033818 | 0 |
| `trace_commit` | 4096 | 27.536832 | 0 | 27.635427 | 0 | 94.846414 | 0 |
| `record` | 4096 | 131.384716 | 0 | 131.041384 | 0 | 263.812964 | 0 |
| `release` | 16 | 0.218433 | 0 | 0.221082 | 0 | 0.218337 | 0 |
| Total | 38928 | 3330.370910 | 0 | 3330.433104 | 0 | 10408.488718 | 0 |

</details>

<details>
<summary>R · original</summary>

| Phase | Calls | Process CPU ms | Process zeros | Thread CPU ms | Thread zeros | Wall ms | Wall zeros |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `init` | 16 | 11.030121 | 0 | 11.073352 | 0 | 11.024901 | 0 |
| `trace_setup` | 16 | 4.107878 | 0 | 4.113147 | 0 | 4.115328 | 0 |
| `prompt_projection` | 1008 | 2975.421495 | 0 | 2973.975080 | 0 | 9991.208188 | 0 |
| `prefill` | 1008 | 81.893156 | 0 | 83.346792 | 0 | 151.175925 | 0 |
| `native_row` | 4096 | 299.860066 | 0 | 299.529315 | 0 | 1578.000825 | 0 |
| `query_projection` | 4096 | 269.026805 | 0 | 269.068693 | 0 | 1019.497266 | 0 |
| `first_retrieval` | 4096 | 184.671352 | 0 | 184.922692 | 0 | 746.416154 | 0 |
| `first_features` | 4096 | 1871.512016 | 0 | 1869.953914 | 0 | 3883.582532 | 0 |
| `first_prediction` | 4096 | 483.093234 | 0 | 484.075901 | 0 | 1767.114361 | 0 |
| `feedback` | 4096 | 637.978498 | 0 | 637.701743 | 0 | 2137.623046 | 0 |
| `second_retrieval` | 4096 | 214.053476 | 0 | 214.712303 | 0 | 923.792637 | 0 |
| `second_features` | 4096 | 1857.459984 | 0 | 1856.022594 | 0 | 4826.985344 | 0 |
| `second_prediction` | 4096 | 465.988762 | 0 | 467.024280 | 0 | 2135.109232 | 0 |
| `observe` | 4096 | 308.444697 | 0 | 308.734517 | 0 | 1909.086117 | 0 |
| `commit` | 4096 | 32.683531 | 0 | 33.413419 | 0 | 246.345006 | 0 |
| `trace_commit` | 4096 | 29.319353 | 0 | 29.410021 | 0 | 168.646496 | 0 |
| `record` | 4096 | 214.251611 | 0 | 213.776115 | 0 | 958.248630 | 0 |
| `release` | 16 | 0.239817 | 0 | 0.232896 | 0 | 75.006148 | 0 |
| Total | 55312 | 9941.035852 | 0 | 9941.086774 | 0 | 32532.978136 | 0 |

</details>

<details>
<summary>R · projection</summary>

| Phase | Calls | Process CPU ms | Process zeros | Thread CPU ms | Thread zeros | Wall ms | Wall zeros |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `init` | 16 | 11.077456 | 0 | 11.123113 | 0 | 11.107342 | 0 |
| `trace_setup` | 16 | 3.888537 | 0 | 3.893768 | 0 | 3.883443 | 0 |
| `prompt_projection` | 1008 | 844.285114 | 0 | 843.348431 | 0 | 2884.075196 | 0 |
| `prefill` | 1008 | 75.310624 | 0 | 76.251509 | 0 | 146.566524 | 0 |
| `native_row` | 4096 | 300.452307 | 0 | 300.273011 | 0 | 1105.555437 | 0 |
| `query_projection` | 4096 | 272.307620 | 0 | 272.249653 | 0 | 727.418617 | 0 |
| `first_retrieval` | 4096 | 184.844539 | 0 | 185.154066 | 0 | 572.451519 | 0 |
| `first_features` | 4096 | 1872.522640 | 0 | 1870.923556 | 0 | 4048.509832 | 0 |
| `first_prediction` | 4096 | 483.420148 | 0 | 484.406309 | 0 | 1417.729749 | 0 |
| `feedback` | 4096 | 638.983377 | 0 | 638.710699 | 0 | 2198.655009 | 0 |
| `second_retrieval` | 4096 | 213.175628 | 0 | 213.905029 | 0 | 709.885871 | 0 |
| `second_features` | 4096 | 1859.193723 | 0 | 1857.876685 | 0 | 3614.574493 | 0 |
| `second_prediction` | 4096 | 464.629614 | 0 | 465.441358 | 0 | 2790.851912 | 0 |
| `observe` | 4096 | 308.972721 | 0 | 309.278283 | 0 | 1794.051586 | 0 |
| `commit` | 4096 | 32.296854 | 0 | 33.062655 | 0 | 301.061099 | 0 |
| `trace_commit` | 4096 | 29.172817 | 0 | 29.233667 | 0 | 158.719276 | 0 |
| `record` | 4096 | 213.961604 | 0 | 213.421524 | 0 | 1557.251388 | 0 |
| `release` | 16 | 0.236706 | 0 | 0.237243 | 0 | 0.236660 | 0 |
| Total | 55312 | 7808.732029 | 0 | 7808.790559 | 0 | 24042.584953 | 0 |

</details>

<details>
<summary>R · features</summary>

| Phase | Calls | Process CPU ms | Process zeros | Thread CPU ms | Thread zeros | Wall ms | Wall zeros |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `init` | 16 | 10.313788 | 0 | 10.363929 | 0 | 10.306939 | 0 |
| `trace_setup` | 16 | 4.007990 | 0 | 4.012954 | 0 | 4.003337 | 0 |
| `prompt_projection` | 1008 | 2967.277881 | 0 | 2965.849667 | 0 | 9378.667342 | 0 |
| `prefill` | 1008 | 78.392218 | 0 | 79.827146 | 0 | 145.124903 | 0 |
| `native_row` | 4096 | 293.925199 | 0 | 293.665923 | 0 | 908.854040 | 0 |
| `query_projection` | 4096 | 256.932521 | 0 | 256.924506 | 0 | 756.908617 | 0 |
| `first_retrieval` | 4096 | 169.416601 | 0 | 169.711843 | 0 | 514.750249 | 0 |
| `first_features` | 4096 | 793.089504 | 0 | 792.088655 | 0 | 2595.390615 | 0 |
| `first_prediction` | 4096 | 448.882353 | 0 | 449.206592 | 0 | 1751.073806 | 0 |
| `feedback` | 4096 | 621.257881 | 0 | 620.989706 | 0 | 1885.013327 | 0 |
| `second_retrieval` | 4096 | 199.437799 | 0 | 200.189612 | 0 | 616.736466 | 0 |
| `second_features` | 4096 | 795.645521 | 0 | 794.971354 | 0 | 2106.565972 | 0 |
| `second_prediction` | 4096 | 435.621204 | 0 | 435.830411 | 0 | 1460.424293 | 0 |
| `observe` | 4096 | 308.190191 | 0 | 308.502346 | 0 | 1332.786064 | 0 |
| `commit` | 4096 | 29.309572 | 0 | 30.002776 | 0 | 29.217706 | 0 |
| `trace_commit` | 4096 | 28.345828 | 0 | 28.421144 | 0 | 28.267025 | 0 |
| `record` | 4096 | 211.131072 | 0 | 210.681332 | 0 | 690.107820 | 0 |
| `release` | 16 | 0.226786 | 0 | 0.227821 | 0 | 0.226712 | 0 |
| Total | 55312 | 7651.403909 | 0 | 7651.467717 | 0 | 24214.425233 | 0 |

</details>

<details>
<summary>R · both</summary>

| Phase | Calls | Process CPU ms | Process zeros | Thread CPU ms | Thread zeros | Wall ms | Wall zeros |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `init` | 16 | 10.820324 | 0 | 10.867945 | 0 | 10.813261 | 0 |
| `trace_setup` | 16 | 4.004816 | 0 | 4.005298 | 0 | 79.030229 | 0 |
| `prompt_projection` | 1008 | 851.830167 | 0 | 850.789279 | 0 | 3152.689720 | 0 |
| `prefill` | 1008 | 75.613947 | 0 | 76.664698 | 0 | 75.372513 | 0 |
| `native_row` | 4096 | 293.793344 | 0 | 293.565741 | 0 | 1090.040582 | 0 |
| `query_projection` | 4096 | 261.679186 | 0 | 261.643271 | 0 | 601.662608 | 0 |
| `first_retrieval` | 4096 | 169.820434 | 0 | 170.122948 | 0 | 443.479915 | 0 |
| `first_features` | 4096 | 792.200624 | 0 | 791.136583 | 0 | 3031.737372 | 0 |
| `first_prediction` | 4096 | 452.270585 | 0 | 452.632200 | 0 | 1830.707034 | 0 |
| `feedback` | 4096 | 623.268768 | 0 | 623.056464 | 0 | 1935.401914 | 0 |
| `second_retrieval` | 4096 | 199.589574 | 0 | 200.336183 | 0 | 696.445281 | 0 |
| `second_features` | 4096 | 798.393155 | 0 | 797.627545 | 0 | 2192.340061 | 0 |
| `second_prediction` | 4096 | 437.465581 | 0 | 437.795205 | 0 | 1319.083707 | 0 |
| `observe` | 4096 | 309.332081 | 0 | 309.614700 | 0 | 1159.495137 | 0 |
| `commit` | 4096 | 29.445330 | 0 | 30.158490 | 0 | 29.362608 | 0 |
| `trace_commit` | 4096 | 28.473078 | 0 | 28.507744 | 0 | 28.387559 | 0 |
| `record` | 4096 | 211.731777 | 0 | 211.269186 | 0 | 849.801725 | 0 |
| `release` | 16 | 0.251410 | 0 | 0.252234 | 0 | 0.251583 | 0 |
| Total | 55312 | 5549.984181 | 0 | 5550.045714 | 0 | 18526.102809 | 0 |

</details>

## Aggregate bindings

The reducer reports SHA-256 digests below. Verifying the underlying receipts requires their authenticated records.

| Binding | SHA-256 |
| --- | --- |
| primary_sha256 | `c9a4e131de509e3bcae856b7ae5c34babc75692fead7a90f290f5dcc05726b60` |
| manifest_sha256 | `4e606546ff84b8ab13938f1585f5b724a8a8bf27f51b4f364adca378b4d49925` |
| records_sha256 | `329d97ac56716c99cde7596314a9907990cddb6caf2db3192553276562eaf77a` |
| source | `12517328e11d54eb1d4a8f9b25be513c47e06e6b5e728b84c2c8911932f89cc2` |
