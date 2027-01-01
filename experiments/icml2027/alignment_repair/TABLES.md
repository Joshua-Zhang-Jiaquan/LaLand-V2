# Can a distant continuation resume after a mismatch?

[Design](DESIGN.md) · [Keyed prediction](../copy_path/PRIMARY.md) · [Replay](README.md)

The joint criterion was **unmet**. Strictly positive simultaneous lower bounds favored repair in 0 of 3 comparisons. The intact repair scored 4.1882608 nats per target.

F2 at 10B positions, seed 42. Each policy retains the same keyed baseline with a 4K neural window and a 524K continuation index. After an incorrect distant match, repair tracks three shifts per eligible position for up to four empty lookups. Uniform fixes their weights. Exchange changes the first 258,048 IDs for repair alone, changing both the opportunities and the candidate tokens.

## All 10,240 targets

Gain is control minus intact repair NLL. Positive gains favor repair. The joint criterion requires all three lower bounds above zero. Counts give positive, negative and tied pairs with tolerance 1e-12. The last column omits up to three largest positive pairs.

| Control | NLL | Gain | Paired 95% | Joint 95% | Repair loss | + / − / = | Median | Omitted | Remaining |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Keyed baseline | 4.1879807 | -0.000280131 | [-0.0013359, +0.00140133] | [-0.0019971, +0.00143684] | unresolved | 2 / 18 / 0 | -0.000992147 | 2 | -0.00120369 |
| Uniform starts | 4.1883426 | +8.17759e-05 | [+3.65742e-07, +0.000209626] | [-0.00163519, +0.00179875] | unresolved | 6 / 1 / 13 | 0 | 3 | +2.87036e-07 |
| Exchanged opening | 4.1871386 | -0.00112222 | [-0.00275538, +0.000281862] | [-0.00283919, +0.000594747] | unresolved | 7 / 10 / 3 | -6.31753e-06 | 3 | -0.00169751 |

## Descriptive gains

| Control | English | Chinese | 320 block starts | 9,920 later positions |
|---|---:|---:|---:|---:|
| Keyed baseline | -0.00134574 | +0.000785474 | -0.00134993 | -0.000245621 |
| Uniform starts | +0.00010889 | +5.46615e-05 | 0 | +8.44139e-05 |
| Exchanged opening | -0.00199137 | -0.00025308 | -6.01343e-05 | -0.00115648 |

## Activation and support

Armed counts eligible mismatches. Windows start at a subsequent miss. Covered counts active sites with the target among the votes. Changed compares pooled probability mass against uniform. Wins and losses compare token NLLs in each view, with tolerance 1e-12.

| Language | View | Armed | Windows | Active | After update | Votes | Covered | Changed | Active histories / pairs | W / L vs base | W / L vs uniform |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | intact | 189 | 164 | 562 | 398 | 2325 | 55 | 62 | 34 / 20 | 33 / 529 | 11 / 4 |
| All | exchanged | 161 | 135 | 465 | 330 | 1911 | 41 | 49 | 30 / 19 | 25 / 440 | 10 / 3 |
| English | intact | 142 | 127 | 425 | 298 | 1791 | 40 | 50 | 20 / 10 | 21 / 404 | 5 / 2 |
| English | exchanged | 121 | 99 | 334 | 235 | 1422 | 35 | 40 | 18 / 10 | 20 / 314 | 7 / 3 |
| Chinese | intact | 47 | 37 | 137 | 100 | 534 | 15 | 12 | 14 / 10 | 12 / 125 | 6 / 2 |
| Chinese | exchanged | 40 | 36 | 131 | 95 | 489 | 6 | 9 | 12 / 9 | 5 / 126 | 3 / 0 |

Both views activated on 209 targets (171 English and 38 Chinese). The largest absolute difference from the product calculation was 8.88e-16 nats.

A single active prediction can add at most log(32/31) nats over the baseline. The observed maximum excesses in nats were repair 0.0317487, uniform 0.0317487, exchange 0.0317487. These one-step penalties can accumulate.

Each of 10,000 draws resamples ten reciprocal pairs per language and retains both recipients. The simultaneous radius uses the 95th percentile of the maximum absolute centered error across the three comparisons. These 40 packed development histories informed the design. The intervals exclude seed variation and panel reuse. The experiment concerns causal copying and cannot establish distant reasoning or generalization.

Aggregate SHA-256 `ab7f235745f4eb0e02feec58bbe08f7f7506ad5b18478d02278460751c782bea`
