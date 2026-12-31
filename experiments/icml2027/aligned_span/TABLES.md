# Neural span and query count with matched attention

Across four paired orders the median D/A total process CPU ratio was **1.2847** (range 1.2777–1.3047). The ratio divides the time of the first path by that of the second. Above one means the first took longer.

All paths keep the same 130,816-ID lexical prefix, use a fresh prepared F2 and score the same 64 repeated successors. C/A and D/B vary neural span at one and two queries. D/C and B/A vary query count at full and shorter span. D/A changes both.

## Process CPU time

Medians in milliseconds. To ready includes setup and prefill, through first adds the first prediction, and decode covers all 64 decisions. Total includes synchronous release. Phase medians need not add to the total.

| Path | Setup | Prefix only | To ready | First only | Through first | Next 63 | Decode | Release | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 238.432 | 2583.125 | 2821.557 | 111.019 | 2932.576 | 5674.907 | 5807.006 | 23.803 | 8678.315 |
| B | 240.043 | 2621.652 | 2861.073 | 97.090 | 2973.785 | 5719.926 | 5833.208 | 22.136 | 8645.882 |
| C | 238.065 | 5312.601 | 5550.665 | 111.029 | 5649.496 | 5737.486 | 5850.580 | 26.167 | 11426.391 |
| D | 237.573 | 5163.283 | 5407.610 | 117.535 | 5523.396 | 5674.066 | 5789.852 | 25.893 | 11221.758 |

Within-order ratios, shown as median [minimum, maximum].

| Ratio | Setup | Prefix only | To ready | First only | Through first | Next 63 | Decode | Release | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D/A | 0.9996 [0.9854, 1.0528] | 1.9813 [1.9518, 2.0158] | 1.8986 [1.8721, 1.9326] | 1.0375 [0.9530, 1.1059] | 1.8711 [1.8308, 1.8952] | 0.9904 [0.9753, 1.0035] | 0.9909 [0.9756, 1.0051] | 1.0509 [1.0059, 1.1744] | 1.2847 [1.2777, 1.3047] |
| C/A | 0.9951 [0.9896, 0.9998] | 2.0161 [1.9885, 2.0909] | 1.9317 [1.9031, 1.9966] | 1.0172 [0.8078, 1.2818] | 1.8966 [1.8827, 1.9447] | 1.0059 [0.9905, 1.0152] | 1.0085 [0.9907, 1.0107] | 1.1117 [0.9887, 1.1950] | 1.3065 [1.3002, 1.3291] |
| D/B | 0.9896 [0.9761, 1.0526] | 1.9621 [1.9373, 1.9852] | 1.8800 [1.8580, 1.9058] | 1.0621 [0.9633, 1.4016] | 1.8596 [1.8288, 1.8666] | 0.9915 [0.9581, 1.0297] | 0.9917 [0.9603, 1.0359] | 1.1264 [0.9362, 1.3245] | 1.2843 [1.2577, 1.3226] |
| D/C | 1.0046 [0.9958, 1.0530] | 0.9757 [0.9641, 0.9957] | 0.9767 [0.9679, 0.9963] | 0.9598 [0.8628, 1.3332] | 0.9777 [0.9715, 0.9933] | 0.9865 [0.9762, 0.9931] | 0.9881 [0.9738, 0.9945] | 0.9836 [0.9114, 1.0174] | 0.9824 [0.9816, 0.9845] |
| B/A | 1.0071 [0.9949, 1.0210] | 1.0108 [0.9976, 1.0234] | 1.0105 [0.9974, 1.0232] | 1.0247 [0.6799, 1.0427] | 1.0112 [0.9831, 1.0236] | 0.9978 [0.9711, 1.0238] | 0.9986 [0.9643, 1.0236] | 0.9455 [0.8093, 1.1633] | 1.0053 [0.9748, 1.0178] |

| Total ratio | ABDC | BCAD | CDBA | DACB |
| --- | ---: | ---: | ---: | ---: |
| D/A | 1.2777 | 1.2893 | 1.3047 | 1.2801 |
| C/A | 1.3004 | 1.3126 | 1.3291 | 1.3002 |
| D/B | 1.2783 | 1.3226 | 1.2903 | 1.2577 |
| D/C | 0.9825 | 0.9823 | 0.9816 | 0.9845 |
| B/A | 0.9996 | 0.9748 | 1.0111 | 1.0178 |

## Elapsed time

Medians in milliseconds. To ready includes setup and prefill, through first adds the first prediction, and decode covers all 64 decisions. Total includes synchronous release. Phase medians need not add to the total.

| Path | Setup | Prefix only | To ready | First only | Through first | Next 63 | Decode | Release | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 245.584 | 2809.250 | 3078.096 | 123.870 | 3198.985 | 5972.255 | 6141.098 | 23.802 | 9314.519 |
| B | 278.903 | 2793.673 | 3072.577 | 97.091 | 3190.017 | 6364.398 | 6458.776 | 22.143 | 9763.568 |
| C | 281.006 | 5926.890 | 6189.948 | 153.063 | 6338.823 | 6754.928 | 6955.409 | 28.181 | 13536.787 |
| D | 244.569 | 5416.632 | 5688.225 | 119.791 | 5829.797 | 6499.832 | 6619.623 | 25.892 | 12270.977 |

Within-order ratios, shown as median [minimum, maximum].

| Ratio | Setup | Prefix only | To ready | First only | Through first | Next 63 | Decode | Release | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D/A | 0.9677 [0.8102, 1.2688] | 1.9181 [1.8065, 2.0327] | 1.8561 [1.7086, 1.9432] | 1.0291 [0.7092, 1.2298] | 1.8288 [1.6514, 1.9154] | 1.1005 [0.9105, 1.4055] | 1.0932 [0.9124, 1.4013] | 1.1317 [1.0128, 2.3743] | 1.3386 [1.2332, 1.5297] |
| C/A | 1.0054 [0.9653, 1.4540] | 2.1440 [1.8883, 2.4664] | 2.0482 [1.8044, 2.3885] | 1.2542 [0.9287, 1.5271] | 2.0231 [1.7543, 2.3502] | 1.1413 [1.1249, 1.1473] | 1.1406 [1.1307, 1.1492] | 1.1659 [1.0326, 2.3762] | 1.4380 [1.3585, 1.5578] |
| D/B | 0.8787 [0.7074, 1.2512] | 1.9278 [1.6219, 2.1300] | 1.8327 [1.5375, 2.0538] | 1.0476 [1.0024, 1.9135] | 1.8025 [1.5469, 2.0224] | 0.9814 [0.9605, 1.2891] | 0.9824 [0.9612, 1.2980] | 1.2874 [0.9362, 2.3639] | 1.3002 [1.2003, 1.3828] |
| D/C | 0.8837 [0.6777, 1.2993] | 0.9156 [0.7506, 1.0109] | 0.9127 [0.7472, 1.0229] | 0.8071 [0.7637, 0.8322] | 0.9095 [0.7489, 1.0181] | 0.9637 [0.7950, 1.2494] | 0.9595 [0.7956, 1.2352] | 0.9835 [0.4583, 2.0808] | 0.9685 [0.8329, 0.9898] |
| B/A | 1.0254 [0.9632, 1.3930] | 0.9949 [0.9319, 1.1415] | 0.9953 [0.9385, 1.1608] | 0.8202 [0.6427, 1.0360] | 0.9881 [0.9383, 1.1378] | 1.0771 [0.9179, 1.2160] | 1.0707 [0.9196, 1.2001] | 0.9455 [0.8100, 1.1633] | 1.0632 [0.9529, 1.1203] |

| Total ratio | ABDC | BCAD | CDBA | DACB |
| --- | ---: | ---: | ---: | ---: |
| D/A | 1.2332 | 1.5297 | 1.3447 | 1.3325 |
| C/A | 1.4806 | 1.5578 | 1.3585 | 1.3953 |
| D/B | 1.2942 | 1.3828 | 1.2003 | 1.3063 |
| D/C | 0.8329 | 0.9820 | 0.9898 | 0.9550 |
| B/A | 0.9529 | 1.1063 | 1.1203 | 1.0201 |

## Separate numerical and work checks

Every path matched its own historical decoder on both the repeated and no-hit fixtures, including full logits, pointer terms, postings, decision positions, losses and both committed states. Each path scored 64 decisions per fixture.

| Path | Neural IDs | Queries per block | Body rows per projection per layer | Native cast values | Replica setup values | Later weight cast values | KV peak bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 65,280 | 1 | 64 | 12,724,757,632 | 200,603,011 | 0 | 1,132,544 |
| B | 65,280 | 2 | 64 | 12,724,881,472 | 200,603,011 | 0 | 1,132,544 |
| C | 130,816 | 1 | 64 | 12,736,554,112 | 200,603,011 | 0 | 1,132,544 |
| D | 130,816 | 2 | 64 | 12,736,677,952 | 200,603,011 | 0 | 1,132,544 |

The source occupies 802,773,132 bytes of tensor storage. Each preparation adds 401,567,110 bytes. The KV column counts local scratch only. These counts exclude allocator overhead, archive and activation storage. All paths retain 32 attention rows and 80 columns.

The [archive](trained-11394.json) retains all timestamps and the excluded warmup. These generated CPU requests on one shared host do not measure language quality, GPU speed or statistical confidence. No timing selects a model or context policy.
