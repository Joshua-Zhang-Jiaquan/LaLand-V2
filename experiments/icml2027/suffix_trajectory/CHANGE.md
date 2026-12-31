# Change in the value of older sparse history

[8,954](../suffix_history/f2-f1-8954.json) · [10,882](../suffix_history/f2-f1-10882.json) · [Paired changes](change.json) · [Design](DESIGN.md)

All effects are in nats per target. A positive length gain favors 65K over 16K sparse history. A positive swap cost means exchanging the older region hurt. The change column pairs each target before resampling the same 55 within-domain pairs 10,000 times. Intervals are pointwise 95% estimates on one seed. Both endpoints use the same 110 training histories.

## Native 16K neural base

| Reader | Measure | 8,954 | 10,882 | Late minus early |
|---|---|---:|---:|---:|
| F2 | Length gain | +0.06138 [+0.01344, +0.12342] | +0.05670 [+0.01176, +0.11516] | -0.00467 [-0.01009, -0.00100] |
| F2 | Swap cost | +0.06305 [+0.01498, +0.12511] | +0.05845 [+0.01344, +0.11693] | -0.00461 [-0.01002, -0.00092] |
| F2 | Advantage over fixed Q | +0.00281 [-0.00010, +0.00612] | +0.00322 [+0.00013, +0.00676] | +0.00041 [-0.00003, +0.00095] |
| F2 | Extra length gain over fixed Q | +0.00216 [+0.00069, +0.00387] | +0.00223 [+0.00076, +0.00392] | +0.00007 [-0.00021, +0.00042] |
| F2 | Gain over neural base | +0.35473 [+0.25914, +0.45498] | +0.32683 [+0.23462, +0.42334] | -0.02791 [-0.03665, -0.02033] |
| F1 | Length gain | +0.06246 [+0.01351, +0.12577] | +0.05704 [+0.01147, +0.11594] | -0.00541 [-0.01234, -0.00113] |
| F1 | Swap cost | +0.06405 [+0.01512, +0.12747] | +0.05869 [+0.01303, +0.11764] | -0.00536 [-0.01231, -0.00110] |
| F1 | Advantage over fixed Q | +0.00308 [-0.00003, +0.00664] | +0.00359 [+0.00011, +0.00754] | +0.00050 [-0.00008, +0.00126] |
| F1 | Extra length gain over fixed Q | +0.00216 [+0.00072, +0.00389] | +0.00217 [+0.00069, +0.00391] | +0.00001 [-0.00017, +0.00019] |
| F1 | Gain over neural base | +0.35933 [+0.26249, +0.46213] | +0.32787 [+0.23457, +0.42529] | -0.03146 [-0.04174, -0.02301] |

| F2 change minus F1 change | All targets | First in block | Later in block |
|---|---:|---:|---:|
| Length gain | +0.00074 [-0.00092, +0.00280] | -0.00579 [-0.01643, +0.00270] | +0.00095 [-0.00081, +0.00320] |
| Gain over neural base | +0.00356 [-0.00035, +0.00752] | -0.00307 [-0.01882, +0.01208] | +0.00377 [-0.00036, +0.00807] |
| Extra length gain over fixed Q | +0.00007 [-0.00017, +0.00031] | +0.00128 [-0.00166, +0.00471] | +0.00003 [-0.00021, +0.00027] |

## Cued 65K neural base

| Reader | Measure | 8,954 | 10,882 | Late minus early |
|---|---|---:|---:|---:|
| F2 | Length gain | +0.05351 [+0.01296, +0.10493] | +0.04921 [+0.01134, +0.09655] | -0.00430 [-0.00923, -0.00094] |
| F2 | Swap cost | +0.05520 [+0.01457, +0.10671] | +0.05096 [+0.01308, +0.09864] | -0.00424 [-0.00915, -0.00087] |
| F2 | Advantage over fixed Q | +0.00283 [-0.00012, +0.00620] | +0.00327 [+0.00014, +0.00686] | +0.00044 [-0.00001, +0.00099] |
| F2 | Extra length gain over fixed Q | +0.00210 [+0.00062, +0.00384] | +0.00217 [+0.00069, +0.00386] | +0.00007 [-0.00022, +0.00042] |
| F2 | Gain over neural base | +0.35353 [+0.25541, +0.46283] | +0.32603 [+0.23024, +0.43181] | -0.02750 [-0.03616, -0.01994] |
| F1 | Length gain | +0.05551 [+0.01301, +0.11005] | +0.04997 [+0.01116, +0.09859] | -0.00554 [-0.01269, -0.00113] |
| F1 | Swap cost | +0.05712 [+0.01451, +0.11162] | +0.05162 [+0.01277, +0.10038] | -0.00550 [-0.01266, -0.00110] |
| F1 | Advantage over fixed Q | +0.00313 [-0.00004, +0.00674] | +0.00359 [+0.00008, +0.00759] | +0.00046 [-0.00008, +0.00118] |
| F1 | Extra length gain over fixed Q | +0.00212 [+0.00067, +0.00384] | +0.00210 [+0.00063, +0.00385] | -0.00002 [-0.00018, +0.00012] |
| F1 | Gain over neural base | +0.35904 [+0.25844, +0.47058] | +0.32809 [+0.23170, +0.43481] | -0.03095 [-0.04144, -0.02241] |

| F2 change minus F1 change | All targets | First in block | Later in block |
|---|---:|---:|---:|
| Length gain | +0.00124 [-0.00079, +0.00392] | -0.00189 [-0.01042, +0.00593] | +0.00135 [-0.00072, +0.00412] |
| Gain over neural base | +0.00345 [-0.00078, +0.00781] | +0.00152 [-0.01398, +0.01603] | +0.00351 [-0.00092, +0.00810] |
| Extra length gain over fixed Q | +0.00008 [-0.00018, +0.00038] | +0.00305 [-0.00109, +0.00852] | -0.00001 [-0.00030, +0.00029] |

The JSON report includes both block positions, the pooled estimate and all four domain means for each comparison. The table generator checked all 390 mean differences against the two pinned endpoints. Intervals come from the paired analysis. These observations cannot isolate a causal training effect or support promotion.
