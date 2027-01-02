# Shorter keys after an exact lookup misses

[Design](DESIGN.md) · [Keyed baseline](../copy_path/PRIMARY.md) · [Replay](README.md)

The joint criterion was **unmet**. The intact adaptive mixture scored 4.0955466 nats per target. 1 of 4 simultaneous lower bounds exceeded zero.

All policies retain the same final F2 keyed prediction and intact four-ID lookup. Only its 8,390 misses admit shorter keys. Within each length, up to four recent observed successors vote with multiplicity. The adaptive mixture starts with half its weight on the baseline and one sixth on each short-key predictor.

## All 10,240 targets

Positive gain means lower NLL for the intact adaptive mixture. The criterion requires strictly positive lower bounds against all four controls. The fixed prior reuses the same weights at each step. Recent keys use the last 266,240 positions. Exchange swaps the first 258,048 IDs for short-key retrieval alone.

| Control | NLL | Gain | Paired 95% | Joint 95% | Adaptive loss | Pairs + / − / = |
|---|---:|---:|---:|---:|---|---:|
| Keyed baseline | 4.1879807 | +0.0924341 | [+0.0715483, +0.11509] | [+0.0705868, +0.114281] | lower | 20 / 0 / 0 |
| Fixed prior | 4.1110007 | +0.0154541 | [+0.00988579, +0.0209715] | [-0.00639317, +0.0373014] | unresolved | 17 / 3 / 0 |
| Recent keys | 4.0951309 | -0.000415677 | [-0.00154583, +0.000833982] | [-0.022263, +0.0214316] | unresolved | 6 / 14 / 0 |
| Exchanged opening | 4.0910579 | -0.00448871 | [-0.0130309, +0.000962712] | [-0.026336, +0.0173586] | unresolved | 9 / 11 / 0 |

## Where the differences occur

All entries are gains in nats per target. Trimmed means separately drop up to three largest positive or three most negative pair effects. Counts in parentheses give omitted pairs. Block starts cover 320 targets and later slots cover 9,920.

| Control | English | Chinese | Block starts | Later slots | Pair median | Drop gains | Drop losses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Keyed baseline | +0.0743838 | +0.110484 | +0.104902 | +0.0920319 | +0.0865579 | +0.074745 (3) | +0.0924341 (0) |
| Fixed prior | +0.00901722 | +0.0218911 | +0.0270358 | +0.0150805 | +0.0171379 | +0.0107979 (3) | +0.0188809 (3) |
| Recent keys | -0.00126973 | +0.000438374 | -0.00299814 | -0.000332372 | -0.000636925 | -0.00132433 (3) | +0.000243249 (3) |
| Exchanged opening | -0.00284191 | -0.00613551 | -0.00830655 | -0.00436556 | -0.000212962 | -0.00606168 (3) | +0.000802935 (3) |

## Support at the misses

Active means at least one available posting. Covered means the accepted token had a vote. Remote counts sites with a successor in the opening, at least 265,985 positions back. A crossing key starts there but its successor lies outside it. Length rows are pooled over both languages and can overlap.

| View | Group | Misses | Active | Covered | Remote | Remote correct | Crossing | Active pairs | Votes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| intact | all | 8390 | 8208 | 2586 | 2155 | 338 | 0 | 20 | — |
| intact | english | 3901 | 3832 | 1399 | 1109 | 212 | 0 | 10 | — |
| intact | chinese | 4489 | 4376 | 1187 | 1046 | 126 | 0 | 10 | — |
| intact | length 1 | 8390 | 8208 | 2139 | 543 | 64 | 0 | — | 32022 |
| intact | length 2 | 8390 | 4848 | 1389 | 1326 | 217 | 0 | — | 15444 |
| intact | length 3 | 8390 | 1559 | 491 | 561 | 114 | 0 | — | 3832 |
| buffer | all | 8390 | 8092 | 2458 | 0 | 0 | 0 | 20 | — |
| buffer | english | 3901 | 3801 | 1325 | 0 | 0 | 0 | 10 | — |
| buffer | chinese | 4489 | 4291 | 1133 | 0 | 0 | 0 | 10 | — |
| buffer | length 1 | 8390 | 8092 | 2105 | 0 | 0 | 0 | — | 31085 |
| buffer | length 2 | 8390 | 4338 | 1250 | 0 | 0 | 0 | — | 13298 |
| buffer | length 3 | 8390 | 1277 | 411 | 0 | 0 | 0 | — | 2994 |
| exchange | all | 8390 | 8217 | 2604 | 2031 | 323 | 0 | 20 | — |
| exchange | english | 3901 | 3837 | 1387 | 1000 | 176 | 0 | 10 | — |
| exchange | chinese | 4489 | 4380 | 1217 | 1031 | 147 | 0 | 10 | — |
| exchange | length 1 | 8390 | 8217 | 2151 | 535 | 70 | 0 | — | 31992 |
| exchange | length 2 | 8390 | 4826 | 1380 | 1241 | 204 | 0 | — | 15282 |
| exchange | length 3 | 8390 | 1576 | 516 | 555 | 136 | 0 | — | 3842 |

## Token contributions

Counts compare NLLs at tolerance 1e-12. Each contribution uses all 10,240 targets as denominator. Changed and unchanged split the gain by whether the current short posting lists differ. Previous observations can change posterior weights even when current lists agree.

| Control | Wins | Losses | Positive | Negative | Changed sites | Changed | Unchanged |
|---|---:|---:|---:|---:|---:|---:|---:|
| Keyed baseline | 1728 | 6480 | +0.10634 | -0.0139054 | — | — | — |
| Fixed prior | 2621 | 5547 | +0.0334761 | -0.018022 | — | — | — |
| Recent keys | 3815 | 3585 | +0.00466528 | -0.00508096 | 2155 | -0.000441892 | +2.62144e-05 |
| Exchanged opening | 3792 | 3686 | +0.00751987 | -0.0120086 | 2982 | -0.00474407 | +0.000255363 |

## Loss increases over the keyed baseline

Each adaptive prefix from reset has at most log(2) nats cumulative excess. The fixed prior has no such guarantee. The prefix column includes the reset. Regressions count complete 256-token suffixes worse by over 2e-10 nats.

| Policy | Worst token | Worst prefix | Worst suffix | Regressions /40 |
|---|---:|---:|---:|---:|
| Fixed prior | +0.0157484 | +0.865311 | +0.104658 | 1 |
| Recent keys | +0.0317487 | +0.355881 | +0.084278 | 1 |
| Exchanged opening | +0.0317487 | +0.365307 | +0.084278 | 1 |
| Adaptive intact | +0.0317487 | +0.399747 | +0.0948344 | 1 |

Maximum absolute error against independent sequence products was 5.33e-15 nats.

The 10,000 bootstrap draws preserve both directions of ten reciprocal pairs per language. The joint radius is the 95th percentile of the maximum absolute centered error over the four contrasts. Pair ties use tolerance 1e-12. The same 40 packed development histories and one training seed informed this study. The intervals omit that reuse and seed variance. These results cannot establish natural long-document performance, an improvement to learned attention or a serving speedup.

Aggregate SHA-256 `95233e82803a5dc6ed2d749cf9ebc70291dc45ae9ecacbc2ab54b2204db2b98b`
