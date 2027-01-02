# Incremental CPU cost of the bounded reader

All 64 requests contribute to the comparison. Each policy has 16 documents with a 16,128-position prompt and 256 accepted predictions. The clocks cover initialization through index release, including the trace adapter and result records. Verification runs separately. The three clocks are process CPU (cpu), thread CPU (thread) and elapsed time (wall).

## Request time

| Mode | Clock | Requests | Total ms | Mean ms/request |
| --- | --- | --- | --- | --- |
| L | cpu | 16 | 6569.071028 | 410.566939 |
| L | thread | 16 | 6569.132864 | 410.570804 |
| L | wall | 16 | 20759.385284 | 1297.461580 |
| S | cpu | 16 | 6655.740617 | 415.983789 |
| S | thread | 16 | 6655.805311 | 415.987832 |
| S | wall | 16 | 21384.528146 | 1336.533009 |
| F | cpu | 16 | 9297.880440 | 581.117528 |
| F | thread | 16 | 9297.945904 | 581.121619 |
| F | wall | 16 | 29981.370379 | 1873.835649 |
| R | cpu | 16 | 9950.380340 | 621.898771 |
| R | thread | 16 | 9950.436327 | 621.902270 |
| R | wall | 16 | 32257.537466 | 2016.096092 |

Ratios divide summed times in the order shown. Below one favors the first mode. Δ is the signed difference of mean request times, first minus second. ∣Δ∣ is its magnitude. Mean absolute ms averages the magnitudes of the paired request differences. Wins count documents where the first mode was faster.

| Pair | Clock | Ratio | Δ ms | ∣Δ∣ ms | Mean absolute ms | Wins | Ties | Losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R/F | cpu | 1.070177 | +40.781244 | 40.781244 | 40.781244 | 0 | 0 | 16 |
| R/F | thread | 1.070176 | +40.780651 | 40.780651 | 40.780651 | 0 | 0 | 16 |
| R/F | wall | 1.075919 | +142.260443 | 142.260443 | 261.875804 | 6 | 0 | 10 |
| R/S | cpu | 1.495007 | +205.914983 | 205.914983 | 205.914983 | 0 | 0 | 16 |
| R/S | thread | 1.495001 | +205.914438 | 205.914438 | 205.914438 | 0 | 0 | 16 |
| R/S | wall | 1.508452 | +679.563082 | 679.563082 | 679.563082 | 0 | 0 | 16 |
| S/L | cpu | 1.013194 | +5.416849 | 5.416849 | 6.608063 | 1 | 0 | 15 |
| S/L | thread | 1.013194 | +5.417028 | 5.417028 | 6.609104 | 1 | 0 | 15 |
| S/L | wall | 1.030114 | +39.071429 | 39.071429 | 101.281605 | 5 | 0 | 11 |

<details>
<summary>Domain comparisons, four documents each</summary>

| Domain | Pair | Clock | Ratio | Δ ms | ∣Δ∣ ms | Mean absolute ms | Wins | Ties | Losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| English | R/F | cpu | 1.070284 | +40.676196 | 40.676196 | 40.676196 | 0 | 0 | 4 |
| Chinese | R/F | cpu | 1.070104 | +40.920293 | 40.920293 | 40.920293 | 0 | 0 | 4 |
| math | R/F | cpu | 1.070695 | +41.121619 | 41.121619 | 41.121619 | 0 | 0 | 4 |
| QA | R/F | cpu | 1.069626 | +40.406866 | 40.406866 | 40.406866 | 0 | 0 | 4 |
| English | R/F | thread | 1.070280 | +40.674146 | 40.674146 | 40.674146 | 0 | 0 | 4 |
| Chinese | R/F | thread | 1.070103 | +40.920061 | 40.920061 | 40.920061 | 0 | 0 | 4 |
| math | R/F | thread | 1.070693 | +41.121043 | 41.121043 | 41.121043 | 0 | 0 | 4 |
| QA | R/F | thread | 1.069626 | +40.407355 | 40.407355 | 40.407355 | 0 | 0 | 4 |
| English | R/F | wall | 0.988635 | -21.068704 | 21.068704 | 213.209712 | 3 | 0 | 1 |
| Chinese | R/F | wall | 1.185755 | +343.981556 | 343.981556 | 343.981556 | 0 | 0 | 4 |
| math | R/F | wall | 1.157741 | +290.132417 | 290.132417 | 333.020730 | 1 | 0 | 3 |
| QA | R/F | wall | 0.977438 | -44.003497 | 44.003497 | 157.291219 | 2 | 0 | 2 |
| English | R/S | cpu | 1.494865 | +205.054161 | 205.054161 | 205.054161 | 0 | 0 | 4 |
| Chinese | R/S | cpu | 1.494873 | +206.781594 | 206.781594 | 206.781594 | 0 | 0 | 4 |
| math | R/S | cpu | 1.493657 | +205.836398 | 205.836398 | 205.836398 | 0 | 0 | 4 |
| QA | R/S | cpu | 1.496641 | +205.987778 | 205.987778 | 205.987778 | 0 | 0 | 4 |
| English | R/S | thread | 1.494857 | +205.053063 | 205.053063 | 205.053063 | 0 | 0 | 4 |
| Chinese | R/S | thread | 1.494868 | +206.781350 | 206.781350 | 206.781350 | 0 | 0 | 4 |
| math | R/S | thread | 1.493649 | +205.835176 | 205.835176 | 205.835176 | 0 | 0 | 4 |
| QA | R/S | thread | 1.496638 | +205.988166 | 205.988166 | 205.988166 | 0 | 0 | 4 |
| English | R/S | wall | 1.465529 | +582.195199 | 582.195199 | 582.195199 | 0 | 0 | 4 |
| Chinese | R/S | wall | 1.526507 | +757.348641 | 757.348641 | 757.348641 | 0 | 0 | 4 |
| math | R/S | wall | 1.601577 | +799.846094 | 799.846094 | 799.846094 | 0 | 0 | 4 |
| QA | R/S | wall | 1.436055 | +578.862397 | 578.862397 | 578.862397 | 0 | 0 | 4 |
| English | S/L | cpu | 1.003469 | +1.432385 | 1.432385 | 6.197241 | 1 | 0 | 3 |
| Chinese | S/L | cpu | 1.020584 | +8.427601 | 8.427601 | 8.427601 | 0 | 0 | 4 |
| math | S/L | cpu | 1.017647 | +7.230663 | 7.230663 | 7.230663 | 0 | 0 | 4 |
| QA | S/L | cpu | 1.011158 | +4.576749 | 4.576749 | 4.576749 | 0 | 0 | 4 |
| English | S/L | thread | 1.003467 | +1.431804 | 1.431804 | 6.200107 | 1 | 0 | 3 |
| Chinese | S/L | thread | 1.020584 | +8.427620 | 8.427620 | 8.427620 | 0 | 0 | 4 |
| math | S/L | thread | 1.017650 | +7.231766 | 7.231766 | 7.231766 | 0 | 0 | 4 |
| QA | S/L | thread | 1.011158 | +4.576922 | 4.576922 | 4.576922 | 0 | 0 | 4 |
| English | S/L | wall | 1.063062 | +74.188132 | 74.188132 | 74.188132 | 0 | 0 | 4 |
| Chinese | S/L | wall | 1.102778 | +134.061616 | 134.061616 | 136.332385 | 1 | 0 | 3 |
| math | S/L | wall | 0.931890 | -97.176326 | 97.176326 | 140.542970 | 2 | 0 | 2 |
| QA | S/L | wall | 1.035259 | +45.212292 | 45.212292 | 54.062931 | 2 | 0 | 2 |

</details>

## Clock checks

**Zero ticks** no. **Clock gap over 5%** yes. **Different policy orderings** yes.

A zero tick flags a measured interval with no clock advance. The gap count uses a descriptive warning when the larger clock exceeds the smaller by more than 5% on the same request. Inter-clock ratios divide the first clock by the second. Wall time is sensitive to contention on the shared host.

| Clock | Zero ticks |
| --- | --- |
| cpu | 0 |
| thread | 0 |
| wall | 0 |

| Clocks | Total ratio | Min ratio | Max ratio | Max gap ms | Gaps >5% (of 64) |
| --- | --- | --- | --- | --- | --- |
| cpu/thread | 0.999992 | 0.999976 | 0.999996 | 0.011137 | 0 |
| wall/cpu | 3.214442 | 2.456218 | 4.290072 | 2073.638563 | 64 |
| wall/thread | 3.214418 | 2.456159 | 4.290047 | 2073.634907 | 64 |

An ordering differs if any two clocks disagree on faster, tied or slower for the same policy pair. All observations remain in the totals.

| Pair | Documents of 16 | Domains of 4 | Overall disagreement |
| --- | --- | --- | --- |
| R/F | 6 | 2 | no |
| R/S | 0 | 0 | no |
| S/L | 6 | 1 | no |

## Verification

Each request requires a matching verification record. The numerical tolerance is 1e−12. The reducer relies on the caller to bind the exact discrete checks to the correct inputs and runs.

| Mode | Verifications | Targets | Reader passes | Max law error | Max NLL error |
| --- | --- | --- | --- | --- | --- |
| L | 16 | 4096 | 16 | 3.55271e-15 | 1.77636e-15 |
| S | 16 | 4096 | 16 | 4.44089e-15 | 1.77636e-15 |
| F | 16 | 4096 | 32 | 4.44089e-15 | 1.77636e-15 |
| R | 16 | 4096 | 32 | 4.44089e-15 | 1.77636e-15 |

## Storage

Per-request bytes refer to separate array payloads. The native array count is included in the index. Dictionary statistics count each document once.

| Component | Bytes |
| --- | --- |
| Native index at 16K | 7424072 |
| Of which native arrays | 7424048 |
| Fixed projection, transform and coefficients | 2314544 |
| Offline score-column resolver | 992280 |
| Offline dictionary, minimum | 1008640 |
| Offline dictionary, mean | 2384704.0 |
| Offline dictionary, maximum | 4444160 |
| Offline dictionaries, sum over 16 documents | 38155264 |

| Mode | Retained diagnostic arrays, bytes | Digest text, ASCII bytes |
| --- | --- | --- |
| L | 212224 | 64 |
| S | 343296 | 64 |
| F | 814336 | 128 |
| R | 814336 | 128 |

Retained diagnostics are derived from the frozen Run layout. These counts exclude Python containers, allocator overhead, the supplied state matrix and temporary workspaces. They are not peak memory measurements.

## Phase totals

Each row sums 16 requests. Inactive phases have zero calls.

<details>
<summary>L elapsed milliseconds and zero ticks</summary>

| Phase | Calls | CPU ms | Thread ms | Wall ms | CPU zeros | Thread zeros | Wall zeros |
| --- | --- | --- | --- | --- | --- | --- | --- |
| init | 16 | 11.322946 | 11.366348 | 11.314298 | 0 | 0 | 0 |
| trace_setup | 16 | 3.765321 | 3.774347 | 3.760650 | 0 | 0 | 0 |
| prompt_projection | 1008 | 2968.107692 | 2966.675038 | 8981.061474 | 0 | 0 | 0 |
| prefill | 1008 | 79.711749 | 81.150905 | 285.916844 | 0 | 0 | 0 |
| native_row | 4096 | 286.255097 | 286.033814 | 513.911925 | 0 | 0 | 0 |
| query_projection | 4096 | 256.154351 | 256.175002 | 328.618264 | 0 | 0 | 0 |
| first_retrieval | 4096 | 179.153048 | 179.304355 | 249.410136 | 0 | 0 | 0 |
| first_features | 4096 | 1804.301909 | 1802.046282 | 7731.771631 | 0 | 0 | 0 |
| first_prediction | 4096 | 481.394493 | 482.970039 | 1529.028478 | 0 | 0 | 0 |
| feedback | 0 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 | 0 |
| second_retrieval | 0 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 | 0 |
| second_features | 0 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 | 0 |
| second_prediction | 0 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 | 0 |
| observe | 4096 | 305.182324 | 305.586504 | 583.958812 | 0 | 0 | 0 |
| commit | 4096 | 31.838475 | 32.524054 | 31.741327 | 0 | 0 | 0 |
| trace_commit | 4096 | 31.236437 | 31.241213 | 110.017792 | 0 | 0 | 0 |
| record | 4096 | 130.432009 | 130.069065 | 398.658599 | 0 | 0 | 0 |
| release | 16 | 0.215177 | 0.215898 | 0.215054 | 0 | 0 | 0 |

</details>

<details>
<summary>S elapsed milliseconds and zero ticks</summary>

| Phase | Calls | CPU ms | Thread ms | Wall ms | CPU zeros | Thread zeros | Wall zeros |
| --- | --- | --- | --- | --- | --- | --- | --- |
| init | 16 | 14.864338 | 14.906698 | 14.900334 | 0 | 0 | 0 |
| trace_setup | 16 | 3.854310 | 3.861490 | 3.849941 | 0 | 0 | 0 |
| prompt_projection | 1008 | 2957.143509 | 2955.600376 | 9463.946985 | 0 | 0 | 0 |
| prefill | 1008 | 80.795511 | 82.351370 | 80.489673 | 0 | 0 | 0 |
| native_row | 4096 | 287.358071 | 287.064943 | 424.780410 | 0 | 0 | 0 |
| query_projection | 4096 | 257.486344 | 257.511774 | 548.159584 | 0 | 0 | 0 |
| first_retrieval | 4096 | 183.826694 | 184.012965 | 255.511236 | 0 | 0 | 0 |
| first_features | 4096 | 1876.781474 | 1874.322094 | 8982.454493 | 0 | 0 | 0 |
| first_prediction | 4096 | 487.026881 | 488.821288 | 967.068028 | 0 | 0 | 0 |
| feedback | 0 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 | 0 |
| second_retrieval | 0 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 | 0 |
| second_features | 0 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 | 0 |
| second_prediction | 0 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 | 0 |
| observe | 4096 | 304.028086 | 304.453293 | 376.082659 | 0 | 0 | 0 |
| commit | 4096 | 31.534281 | 32.135857 | 31.457941 | 0 | 0 | 0 |
| trace_commit | 4096 | 31.271131 | 31.339974 | 31.253409 | 0 | 0 | 0 |
| record | 4096 | 139.552266 | 139.204159 | 204.355843 | 0 | 0 | 0 |
| release | 16 | 0.217721 | 0.219030 | 0.217610 | 0 | 0 | 0 |

</details>

<details>
<summary>F elapsed milliseconds and zero ticks</summary>

| Phase | Calls | CPU ms | Thread ms | Wall ms | CPU zeros | Thread zeros | Wall zeros |
| --- | --- | --- | --- | --- | --- | --- | --- |
| init | 16 | 11.616677 | 11.662278 | 11.610113 | 0 | 0 | 0 |
| trace_setup | 16 | 3.767612 | 3.778450 | 3.762660 | 0 | 0 | 0 |
| prompt_projection | 1008 | 2959.154385 | 2957.789590 | 9482.696243 | 0 | 0 | 0 |
| prefill | 1008 | 79.637579 | 81.009421 | 208.883133 | 0 | 0 | 0 |
| native_row | 4096 | 299.289788 | 299.174074 | 299.354243 | 0 | 0 | 0 |
| query_projection | 4096 | 269.637500 | 269.615713 | 759.338737 | 0 | 0 | 0 |
| first_retrieval | 4096 | 186.267346 | 186.274301 | 1707.876370 | 0 | 0 | 0 |
| first_features | 4096 | 1869.608184 | 1867.571527 | 7105.692515 | 0 | 0 | 0 |
| first_prediction | 4096 | 481.916636 | 483.464047 | 1526.163902 | 0 | 0 | 0 |
| feedback | 0 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 | 0 |
| second_retrieval | 4096 | 213.457652 | 213.923746 | 417.034208 | 0 | 0 | 0 |
| second_features | 4096 | 1870.963930 | 1868.957898 | 6562.986663 | 0 | 0 | 0 |
| second_prediction | 4096 | 463.774644 | 465.435133 | 878.035763 | 0 | 0 | 0 |
| observe | 4096 | 310.361970 | 310.657603 | 603.864141 | 0 | 0 | 0 |
| commit | 4096 | 33.043489 | 33.687459 | 32.961171 | 0 | 0 | 0 |
| trace_commit | 4096 | 31.263536 | 31.316350 | 99.764736 | 0 | 0 | 0 |
| record | 4096 | 213.900095 | 213.407358 | 281.126511 | 0 | 0 | 0 |
| release | 16 | 0.219417 | 0.220956 | 0.219270 | 0 | 0 | 0 |

</details>

<details>
<summary>R elapsed milliseconds and zero ticks</summary>

| Phase | Calls | CPU ms | Thread ms | Wall ms | CPU zeros | Thread zeros | Wall zeros |
| --- | --- | --- | --- | --- | --- | --- | --- |
| init | 16 | 12.528098 | 12.558338 | 79.123671 | 0 | 0 | 0 |
| trace_setup | 16 | 3.759730 | 3.777710 | 3.754378 | 0 | 0 | 0 |
| prompt_projection | 1008 | 2955.084388 | 2953.619332 | 9832.148070 | 0 | 0 | 0 |
| prefill | 1008 | 80.115956 | 81.586206 | 79.796273 | 0 | 0 | 0 |
| native_row | 4096 | 301.217785 | 301.036289 | 1018.871346 | 0 | 0 | 0 |
| query_projection | 4096 | 267.637322 | 267.606346 | 1204.990819 | 0 | 0 | 0 |
| first_retrieval | 4096 | 185.784507 | 186.060495 | 245.490875 | 0 | 0 | 0 |
| first_features | 4096 | 1879.200844 | 1877.361992 | 4205.213323 | 0 | 0 | 0 |
| first_prediction | 4096 | 486.815304 | 487.975245 | 1457.876618 | 0 | 0 | 0 |
| feedback | 4096 | 638.886835 | 638.600718 | 2195.336205 | 0 | 0 | 0 |
| second_retrieval | 4096 | 214.087061 | 214.936519 | 406.871274 | 0 | 0 | 0 |
| second_features | 4096 | 1864.865297 | 1863.023026 | 5730.928348 | 0 | 0 | 0 |
| second_prediction | 4096 | 469.824731 | 470.993039 | 2475.628971 | 0 | 0 | 0 |
| observe | 4096 | 311.072971 | 311.398395 | 2382.253158 | 0 | 0 | 0 |
| commit | 4096 | 33.206306 | 34.035772 | 172.358943 | 0 | 0 | 0 |
| trace_commit | 4096 | 31.292830 | 31.371938 | 101.068279 | 0 | 0 | 0 |
| record | 4096 | 214.775854 | 214.268392 | 665.602755 | 0 | 0 | 0 |
| release | 16 | 0.224521 | 0.226575 | 0.224160 | 0 | 0 | 0 |

</details>

These partial CPU timings omit neural emissions, access outside the supplied trace, vocabulary normalization, native leading-ID search and entropy computation. They cannot establish training speed, full model service latency or 524K performance. They do not select a configuration or change quality criteria.
