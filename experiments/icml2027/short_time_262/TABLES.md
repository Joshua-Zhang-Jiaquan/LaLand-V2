# F2 step 11,650 with a 262K continuation index

Median paired savings in total time were **+58.95%** in process CPU time and **+61.01%** in elapsed time.

S used 3,840 neural prompt tokens and L used 261,888. Both indexed all 261,888 prompt tokens and made two evidence queries per block. Each timed request prepared a fresh BF16 replica on one CPU thread, scored 64 forced decisions and released it.

## Total time by pair

Times are in seconds. Savings are 100 × (1 − S/L) within each pair. Negative values mean S took longer. Both warmups are excluded.

| Pair and order | CPU S | CPU L | CPU savings | Elapsed S | Elapsed L | Elapsed savings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 · SL | 7.036998342 | 18.381693192 | +61.72% | 12.222847318 | 33.056854456 | +63.02% |
| 2 · LS | 7.984597489 | 19.489868656 | +59.03% | 14.598294411 | 35.595028545 | +58.99% |
| 3 · LS | 7.929309929 | 19.107106524 | +58.50% | 14.856682282 | 33.817970578 | +56.07% |
| 4 · SL | 7.775970206 | 18.906732629 | +58.87% | 12.793754692 | 35.309680452 | +63.77% |

Phase medians are in seconds. Cumulative rows include setup. Ratios and savings are medians across pairs. Brackets show the observed range.

## Process CPU time

| Phase | S | L | L/S | Savings [min, max] |
| --- | ---: | ---: | ---: | ---: |
| Setup | 1.411772636 | 1.437305443 | 1.0290 | +2.73% [-1.95%, +67.59%] |
| Prefill only | 0.393242586 | 11.4856458935 | 29.6922 | +96.63% [+96.23%, +96.71%] |
| Through prefill | 1.8208485865 | 12.9503688885 | 7.1684 | +86.05% [+85.74%, +93.51%] |
| First decision only | 0.1009472535 | 0.135046070 | 1.3378 | +25.25% [-4.82%, +27.04%] |
| Through first decision | 1.921795840 | 13.087497060 | 6.8621 | +85.43% [+85.12%, +92.74%] |
| Next 63 decisions | 5.9799722105 | 5.975162237 | 1.0004 | +0.04% [-1.03%, +1.11%] |
| All 64 decisions | 6.081012666 | 6.110208307 | 1.0029 | +0.28% [-0.38%, +1.64%] |
| Release | 0.026829324 | 0.032982000 | 1.1153 | +9.59% [+1.02%, +32.02%] |
| Total | 7.8526400675 | 19.0069195765 | 2.4362 | +58.95% [+58.50%, +61.72%] |

## Elapsed time

| Phase | S | L | L/S | Savings [min, max] |
| --- | ---: | ---: | ---: | ---: |
| Setup | 2.4336839125 | 2.581384333 | 1.1563 | +13.33% [-13.20%, +74.14%] |
| Prefill only | 0.603866100 | 20.0813115925 | 33.7258 | +97.03% [+96.10%, +97.12%] |
| Through prefill | 3.0375500125 | 22.6626959255 | 7.7085 | +86.91% [+83.47%, +94.41%] |
| First decision only | 0.1845563675 | 0.251197366 | 1.3227 | +23.64% [-39.32%, +57.87%] |
| Through first decision | 3.192539232 | 22.9599408765 | 7.4226 | +86.40% [+82.82%, +93.51%] |
| Next 63 decisions | 10.821297542 | 11.9593036705 | 1.1091 | +9.56% [-1.14%, +19.71%] |
| All 64 decisions | 11.0143678305 | 12.2204403665 | 1.1064 | +9.38% [-0.29%, +20.63%] |
| Release | 0.0468331695 | 0.0758424425 | 2.0081 | +38.20% [-151.63%, +72.68%] |
| Total | 13.6960245515 | 34.563825515 | 2.5714 | +61.01% [+56.07%, +63.77%] |

## Retained storage in bytes

| Path | Neural state after prefill | Neural state after 64 | Containers after prefill | Containers after 64 | Block KV scratch |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 9,520,896 | 9,553,920 | 44,223,120 | 44,223,632 | 1,132,544 |
| L | 143,722,240 | 143,755,264 | 44,223,120 | 44,223,632 | 1,132,544 |

Source tensors occupied 802,773,132 bytes. Each replica added 401,567,110 bytes. Neural state includes archived keys, values, IDs and the neural page index. The separate continuation containers exclude Python integers. Adding the snapshots would count retained state twice. They exclude temporary tensors and allocator overhead and cannot establish peak memory.

Both prepared paths matched their own native decoder on repeated and no-hit inputs. Only one generated repeated case was timed. Four pairs on a shared CPU cannot establish statistical confidence, GPU speed or language quality during unforced generation. See the [timing design](DESIGN.md) and [separate likelihood study](../short_reader_262/DESIGN.md).

Verified aggregate SHA-256 `90322ea56982be605571c65245eeafec74823abc991641b1b67d05d1f7118ae5`.
