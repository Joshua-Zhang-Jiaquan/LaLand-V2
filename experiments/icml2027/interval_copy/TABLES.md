# What did the interval limit change?

The three-part criterion **passed**. The stronger likelihood criterion for clipping **failed**. Both use F2 at update 11,394, a 65,536-position neural input and a 131,072-position sparse index.

Positive means favor the clipped predictor. The first three lines test the joint criterion. The next two compare mean likelihood with controls using exactly the same votes. Interval reductions use cumulative nats per recipient. Other differences use nats per target. Signs count reciprocal pairs.

| Comparison | Mean [95% CI] | English | Math | + / − / tied |
|---|---:|---:|---:|---:|
| Gain over buffer | +0.0016516 [+0.0001065, +0.0041753] | +0.0014769 | +0.0016675 | 5 / 4 / 27 |
| Cost of exchanged prefix | +0.0016561 [+0.0001110, +0.0041807] | +0.0014769 | +0.0016724 | 5 / 3 / 28 |
| Worst interval reduction vs earlier full only | +0.3531461 [+0.1854857, +0.5559438] | +0.6357800 | +0.3274521 | 35 / 0 / 1 |
| Gain over unclipped odds | -0.0012660 [-0.0032777, -0.0000302] | -0.0003900 | -0.0013456 | 1 / 4 / 31 |
| Gain over fixed odds | -0.0000642 [-0.0001646, +0.0000042] | -0.0003839 | -0.0000351 | 1 / 2 / 33 |
| Gain over earlier split | -0.0059094 [-0.0116208, -0.0015560] | -0.0082849 | -0.0056935 | 23 / 11 / 2 |
| Gain over earlier full only | -0.0060995 [-0.0118606, -0.0016428] | -0.0086995 | -0.0058631 | 23 / 11 / 2 |
| Gain over earlier strict only | -0.0029085 [-0.0064207, -0.0002710] | -0.0059998 | -0.0026274 | 18 / 7 / 11 |
| Worst interval reduction vs unclipped odds | +0.0183028 [+0.0007459, +0.0425778] | +0.0208370 | +0.0180725 | 4 / 0 / 32 |
| Worst interval reduction vs fixed odds | +0.0010755 [+0.0000000, +0.0026888] | +0.0064532 | +0.0005867 | 2 / 0 / 34 |
| Worst interval reduction vs earlier split | +0.3100045 [+0.1515963, +0.5002853] | +0.5568235 | +0.2875664 | 35 / 0 / 1 |
| Worst interval reduction vs earlier strict only | +0.1507573 [+0.0675530, +0.2575979] | +0.1325257 | +0.1524148 | 27 / 0 / 9 |

## Primary losses and exposure to copying errors

Harm averages the positive part of each recipient’s mean increase over the buffer across all 72 recipients. Worst span sums excess nats over a contiguous part of the 256 targets. The threshold is 0.1732868 nats. The count above it refers to recipients whose worst span crossed that threshold.

| Predictor | Mean NLL | Hurt / improved | Mean harm | Max harm | Mean worst span | Largest span | Above threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Buffered | 3.1406462 | 0 / 0 | 0.0000000 | 0.0000000 | 0.0000000 | 0.0000000 | 0 |
| Clipped odds | 3.1389946 | 5 / 5 | 0.0000249 | 0.0004964 | 0.0115889 | 0.1270697 | 0 |
| Unclipped odds | 3.1377287 | 6 / 4 | 0.0000257 | 0.0004964 | 0.0298917 | 0.6916130 | 3 |
| Fixed odds | 3.1389305 | 5 / 5 | 0.0000270 | 0.0006476 | 0.0126644 | 0.1657891 | 0 |
| Earlier split | 3.1330852 | 44 / 14 | 0.0001818 | 0.0006518 | 0.3215934 | 3.4657358 | 13 |
| Earlier full only | 3.1328952 | 46 / 12 | 0.0002700 | 0.0006764 | 0.3647350 | 3.7406655 | 16 |
| Earlier strict only | 3.1360862 | 24 / 10 | 0.0001231 | 0.0006538 | 0.1623462 | 2.1938836 | 10 |

| Prefix | Active targets | Correct votes | Recipients with activity | English active / correct | Math active / correct |
|---|---:|---:|---:|---:|---:|
| Intact | 70 | 58 | 10 | 7 / 5 | 63 / 53 |
| Exchanged | 1 | 0 | 1 | 0 / 0 | 1 / 0 |

## Neural input of 65,536 positions

| Comparison | Step 10,882 | Step 11,394 | Paired change |
|---|---:|---:|---:|
| Gain over buffer | +0.0017919 [+0.0001770, +0.0043150] | +0.0016516 [+0.0001065, +0.0041753] | -0.0001404 [-0.0004174, +0.0000912] |
| Cost of exchanged prefix | +0.0017964 [+0.0001811, +0.0043175] | +0.0016561 [+0.0001110, +0.0041807] | -0.0001404 [-0.0004174, +0.0000912] |
| Worst interval reduction vs earlier full only | +0.3675025 [+0.1908657, +0.5810979] | +0.3531461 [+0.1854857, +0.5559438] | -0.0143564 [-0.0293884, -0.0021052] |
| Gain over unclipped odds | -0.0012962 [-0.0033610, -0.0000369] | -0.0012660 [-0.0032777, -0.0000302] | +0.0000302 [-0.0000120, +0.0000849] |
| Gain over fixed odds | -0.0000539 [-0.0001423, +0.0000042] | -0.0000642 [-0.0001646, +0.0000042] | -0.0000103 [-0.0000310, +0.0000002] |
| Gain over earlier split | -0.0061648 [-0.0122272, -0.0015627] | -0.0059094 [-0.0116208, -0.0015560] | +0.0002554 [-0.0001501, +0.0007464] |
| Gain over earlier full only | -0.0063478 [-0.0124704, -0.0016664] | -0.0060995 [-0.0118606, -0.0016428] | +0.0002483 [-0.0001632, +0.0007389] |
| Gain over earlier strict only | -0.0028978 [-0.0063583, -0.0002679] | -0.0029085 [-0.0064207, -0.0002710] | -0.0000107 [-0.0001258, +0.0001081] |
| Worst interval reduction vs unclipped odds | +0.0186239 [+0.0008230, +0.0428457] | +0.0183028 [+0.0007459, +0.0425778] | -0.0003211 [-0.0008291, +0.0000505] |
| Worst interval reduction vs fixed odds | +0.0010755 [+0.0000000, +0.0026888] | +0.0010755 [+0.0000000, +0.0026888] | +0.0000000 [+0.0000000, +0.0000000] |
| Worst interval reduction vs earlier split | +0.3292302 [+0.1573294, +0.5360324] | +0.3100045 [+0.1515963, +0.5002853] | -0.0192256 [-0.0444991, +0.0009045] |
| Worst interval reduction vs earlier strict only | +0.1544833 [+0.0689960, +0.2623669] | +0.1507573 [+0.0675530, +0.2575979] | -0.0037260 [-0.0166099, +0.0059398] |

## Neural input of 131,072 positions

| Comparison | Step 10,882 | Step 11,394 | Paired change |
|---|---:|---:|---:|
| Gain over buffer | +0.0017544 [+0.0001781, +0.0042044] | +0.0016307 [+0.0001058, +0.0041105] | -0.0001237 [-0.0003822, +0.0000901] |
| Cost of exchanged prefix | +0.0017589 [+0.0001825, +0.0042104] | +0.0016352 [+0.0001103, +0.0041128] | -0.0001237 [-0.0003822, +0.0000901] |
| Worst interval reduction vs earlier full only | +0.3683122 [+0.1920217, +0.5811731] | +0.3557094 [+0.1878211, +0.5577202] | -0.0126028 [-0.0295416, +0.0002974] |
| Gain over unclipped odds | -0.0012207 [-0.0031451, -0.0000374] | -0.0011857 [-0.0030558, -0.0000303] | +0.0000350 [-0.0000065, +0.0000967] |
| Gain over fixed odds | -0.0000547 [-0.0001437, +0.0000042] | -0.0000647 [-0.0001645, +0.0000042] | -0.0000100 [-0.0000310, +0.0000009] |
| Gain over earlier split | -0.0058836 [-0.0117401, -0.0014921] | -0.0056393 [-0.0111435, -0.0015205] | +0.0002444 [-0.0001469, +0.0007061] |
| Gain over earlier full only | -0.0060652 [-0.0120224, -0.0015867] | -0.0058277 [-0.0114375, -0.0016007] | +0.0002374 [-0.0001595, +0.0007031] |
| Gain over earlier strict only | -0.0026404 [-0.0059197, -0.0002759] | -0.0026200 [-0.0059326, -0.0002859] | +0.0000204 [-0.0000952, +0.0001363] |
| Worst interval reduction vs unclipped odds | +0.0148044 [+0.0008451, +0.0351498] | +0.0137905 [+0.0007526, +0.0338103] | -0.0010139 [-0.0025654, +0.0000000] |
| Worst interval reduction vs fixed odds | +0.0010755 [+0.0000000, +0.0026888] | +0.0010755 [+0.0000000, +0.0026888] | +0.0000000 [+0.0000000, +0.0000000] |
| Worst interval reduction vs earlier split | +0.3302914 [+0.1585397, +0.5375239] | +0.3124404 [+0.1538249, +0.5021601] | -0.0178510 [-0.0453332, +0.0031306] |
| Worst interval reduction vs earlier strict only | +0.1485243 [+0.0632499, +0.2568466] | +0.1454022 [+0.0620773, +0.2540103] | -0.0031221 [-0.0139815, +0.0056346] |

One seed, 18,432 targets per condition, 10,000 shared draws of 36 whole reciprocal pairs within domain. Three pairs are English and 33 are math. The intervals do not account for repeated use of training histories, multiplicity or changes of seed. All ceilings are relative to the buffered predictor within a single recipient.

The largest difference from the [independent calculation](../interval_reference/__init__.py) across log odds and losses was 3.55e-15. On [generated inputs](greedy-10882.json), four greedy replays had zero token mismatches and maximum dense loss disagreement 8.88e-16 nats. These are implementation checks.

The [registered design](DESIGN.md) specifies the decisions. File digests use SHA-256.

- [Paired aggregate](comparison.json) `a661a7686681ce992db0d502e693c49cfe7f8b9154d283ac157bf9d1924cd8bd`
- [Generated inputs report](greedy-10882.json) `d916c2c62bb875ee130fccd3bce3884da267458394e7cc25abcc7b5b3d4739fa`
