# Paired serial GR reader cost

**Process CPU threshold met.** The optimized reader recorded 16 strict wins in 16 pairs. The ratio of totals (3.05405766× rounded) reached the 1.5× cutoff before rounding. An integrated test requires both that ratio and at least 12 strict wins, plus separate equivalence checks on all 64 development histories.

The timing panel uses the first 16 histories, four per domain, on one CPU thread. Each fresh replay consumes 12,288 lexical IDs and 3,840 local prompt states, then scores and accepts 256 tokens. All 4,096 neural states come from the short context. Each request includes 3,861 intervals per clock through return.

## Paired request times

Ratios divide original by optimized time. A ratio above one favors the optimized reader. Wins use strict comparisons of integer nanoseconds. The median paired ratio averages the two middle sorted ratios. Each order places its named reader first.

| Clock | First | Pairs | Original total ms | Optimized total ms | Total ratio | Median paired ratio | Original wins | Ties | Optimized wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Process CPU | Both orders | 16 | 13546.383294 | 4435.536199 | 3.05405766 | 3.0525073 | 0 | 0 | 16 |
| Process CPU | original | 8 | 6766.946550 | 2211.904434 | 3.05933043 | 3.05693048 | 0 | 0 | 8 |
| Process CPU | optimized | 8 | 6779.436744 | 2223.631765 | 3.04881269 | 3.04815756 | 0 | 0 | 8 |
| Thread CPU | Both orders | 16 | 13546.305942 | 4435.483826 | 3.05407628 | 3.05253578 | 0 | 0 | 16 |
| Thread CPU | original | 8 | 6766.888944 | 2211.882817 | 3.05933429 | 3.05695383 | 0 | 0 | 8 |
| Thread CPU | optimized | 8 | 6779.416998 | 2223.601009 | 3.04884598 | 3.04819119 | 0 | 0 | 8 |
| Wall | Both orders | 16 | 45907.158324 | 15235.073364 | 3.01325483 | 2.96844412 | 0 | 0 | 16 |
| Wall | original | 8 | 22734.500742 | 7564.440692 | 3.00544372 | 2.96844412 | 0 | 0 | 8 |
| Wall | optimized | 8 | 23172.657582 | 7670.632672 | 3.0209578 | 2.97391644 | 0 | 0 | 8 |

| Clock | First | Original median ms | Optimized median ms |
| --- | --- | ---: | ---: |
| Process CPU | Both orders | 846.4886540 | 277.3506580 |
| Process CPU | original | 845.7265825 | 276.7946850 |
| Process CPU | optimized | 847.3736520 | 277.9400805 |
| Thread CPU | Both orders | 846.4778260 | 277.3469520 |
| Thread CPU | original | 845.7154425 | 276.7913755 |
| Thread CPU | optimized | 847.3712770 | 277.9367050 |
| Wall | Both orders | 2712.3129230 | 902.5008260 |
| Wall | original | 2695.2603950 | 893.9393025 |
| Wall | optimized | 2754.5665720 | 908.1956405 |

## Cost by stage

Mean time includes a fresh index for each request. The stage columns sum 16 requests. Prefill covers initialization through local ingestion. Serial work runs from the native row to acceptance and recording. Closing includes release and return.

| Clock | Reader | Mean ms/request | Prefill ms | Serial ms | Closing ms | Zero marks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Process CPU | original | 846.648955875 | 799.730832 | 12746.232284 | 0.420178 | 0 |
| Process CPU | optimized | 277.2210124375 | 280.613328 | 4154.490335 | 0.432536 | 0 |
| Thread CPU | original | 846.644121375 | 799.665261 | 12746.220854 | 0.419827 | 0 |
| Thread CPU | optimized | 277.217739125 | 280.572747 | 4154.478743 | 0.432336 | 0 |
| Wall | original | 2869.19739525 | 2674.779609 | 43231.959101 | 0.419614 | 0 |
| Wall | optimized | 952.19208525 | 977.614727 | 14257.026077 | 0.432560 | 0 |

## Phase totals

Calls, elapsed times and zero marks sum over all 16 requests per reader. A zero mark means the clock did not advance. Callback overhead is included.

### Original

| Phase | Calls | Process CPU ms | Process zeros | Thread CPU ms | Thread zeros | Wall ms | Wall zeros |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `init` | 16 | 24.374207 | 0 | 24.336679 | 0 | 94.071077 | 0 |
| `trace_setup` | 16 | 5.022794 | 0 | 4.991813 | 0 | 4.988146 | 0 |
| `prompt_projection` | 240 | 737.618357 | 0 | 737.646401 | 0 | 2400.776746 | 0 |
| `global_prefill` | 16 | 21.444205 | 0 | 21.441028 | 0 | 163.687474 | 0 |
| `local_prefill` | 16 | 11.271269 | 0 | 11.249340 | 0 | 11.256166 | 0 |
| `native_row` | 4,096 | 308.977160 | 0 | 309.376831 | 0 | 1012.479183 | 0 |
| `query_projection` | 4,096 | 323.854337 | 0 | 324.017502 | 0 | 1242.813485 | 0 |
| `global_retrieval` | 4,096 | 188.281490 | 0 | 187.873827 | 0 | 756.800687 | 0 |
| `global_lexical` | 4,096 | 2255.580168 | 0 | 2258.687789 | 0 | 8584.910804 | 0 |
| `local_retrieval` | 4,096 | 186.969286 | 0 | 184.053759 | 0 | 1281.907078 | 0 |
| `local_lexical` | 4,096 | 2154.067409 | 0 | 2156.330495 | 0 | 5781.170176 | 0 |
| `first_prediction` | 4,096 | 2138.239513 | 0 | 2138.385212 | 0 | 7101.317445 | 0 |
| `feedback` | 4,096 | 644.447251 | 0 | 642.896895 | 0 | 2586.220243 | 0 |
| `second_retrieval` | 4,096 | 226.635241 | 0 | 225.778886 | 0 | 798.930465 | 0 |
| `second_prediction` | 4,096 | 2282.168565 | 0 | 2284.578765 | 0 | 5873.015861 | 0 |
| `composition` | 4,096 | 1595.574248 | 0 | 1595.406436 | 0 | 7417.362432 | 0 |
| `observe` | 4,096 | 310.607834 | 0 | 308.370002 | 0 | 532.082323 | 0 |
| `commit` | 4,096 | 33.019881 | 0 | 32.433244 | 0 | 96.165879 | 0 |
| `trace_commit` | 4,096 | 18.887302 | 0 | 18.714275 | 0 | 18.646768 | 0 |
| `record` | 4,096 | 78.922599 | 0 | 79.316936 | 0 | 148.136272 | 0 |
| `release` | 16 | 0.256008 | 0 | 0.255399 | 0 | 0.255112 | 0 |
| `return` | 16 | 0.164170 | 0 | 0.164428 | 0 | 0.164502 | 0 |

### Optimized

| Phase | Calls | Process CPU ms | Process zeros | Thread CPU ms | Thread zeros | Wall ms | Wall zeros |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `init` | 16 | 27.079235 | 0 | 27.072313 | 0 | 97.766822 | 0 |
| `trace_setup` | 16 | 4.945689 | 0 | 4.910086 | 0 | 4.905827 | 0 |
| `prompt_projection` | 240 | 218.056008 | 0 | 218.060394 | 0 | 844.402650 | 0 |
| `global_prefill` | 16 | 19.736821 | 0 | 19.744205 | 0 | 19.754530 | 0 |
| `local_prefill` | 16 | 10.795575 | 0 | 10.785749 | 0 | 10.784898 | 0 |
| `native_row` | 4,096 | 302.814088 | 0 | 303.395370 | 0 | 1840.154304 | 0 |
| `query_projection` | 4,096 | 281.972525 | 0 | 281.924006 | 0 | 894.373552 | 0 |
| `global_retrieval` | 4,096 | 160.462273 | 0 | 160.070511 | 0 | 737.875315 | 0 |
| `global_lexical` | 4,096 | 535.925309 | 0 | 536.625296 | 0 | 1463.188039 | 0 |
| `local_retrieval` | 4,096 | 142.611431 | 0 | 141.976131 | 0 | 488.557377 | 0 |
| `local_lexical` | 4,096 | 486.917238 | 0 | 487.513435 | 0 | 1483.697619 | 0 |
| `first_prediction` | 4,096 | 484.973002 | 0 | 484.873541 | 0 | 1490.255930 | 0 |
| `feedback` | 4,096 | 256.719476 | 0 | 256.525551 | 0 | 1033.822979 | 0 |
| `second_retrieval` | 4,096 | 184.568980 | 0 | 184.376462 | 0 | 605.756897 | 0 |
| `second_prediction` | 4,096 | 534.062774 | 0 | 534.541405 | 0 | 1452.577352 | 0 |
| `composition` | 4,096 | 532.093447 | 0 | 532.065848 | 0 | 1623.702508 | 0 |
| `observe` | 4,096 | 146.940628 | 0 | 146.506302 | 0 | 834.757883 | 0 |
| `commit` | 4,096 | 25.511271 | 0 | 24.957183 | 0 | 24.855697 | 0 |
| `trace_commit` | 4,096 | 15.368688 | 0 | 15.248522 | 0 | 15.199300 | 0 |
| `record` | 4,096 | 63.549205 | 0 | 63.879180 | 0 | 268.251325 | 0 |
| `release` | 16 | 0.270090 | 0 | 0.270237 | 0 | 0.270069 | 0 |
| `return` | 16 | 0.162446 | 0 | 0.162099 | 0 | 0.162491 | 0 |

## Interpretation

This comparison covers reader replay on precomputed inputs. Compilation, warm-up, data reads, training, neural computation, native scoring, GPU transfers and equivalence checks are outside the clocks. Shared CPU load can affect wall time. The threshold is descriptive and supports no claim about service latency or longer-context quality.

The reducer checks execution order, phase multiplicities and elapsed sums for each request. The recorder must verify history identity, mark sequence, output bytes and work, and disclose any interrupted pairs.
