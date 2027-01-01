# Two distant operands at 262,144 positions

**Joint exact generation** was 2/40 families for F1 and 0/40 for F2. The readers generated all three digits correctly on 8/160 and 0/160 prompts respectively. The mean x and y margins were +4.4877 and +5.3996 nats for F1 and +3.7898 and +4.7955 for F2. A joint success requires all four answers in a family. A reader blind to one operand can still solve two variants. Even two positive mean margins can coexist with zero joint successes.

Both flat readers passed the 262,144-position development check and its additional 131,072-position check at update 11,650. Each operand is 137,920 to 255,552 positions from the query, measured page end to page start. This tests two deliberately easy-to-locate records within 262,144 positions.

## Generation and first-digit scores

Each language has 20 families and 80 prompts. Joint counts use families. First and exact count unconstrained greedy answers. Choice sums four-way first-digit credit after decoding, splitting ties. Joint choice requires four unique correct maxima. Retrieval counts prompts with both pages selected. Exposure counts prompts with the correct or an alternative leading digit on selected pages respectively. Margins are mean log odds against the alternative obtained by changing one operand. Loss and margins use nats.

| Reader | Language | Mode | First | Exact | Joint | Choice | Joint choice | Retrieval | Exposure | First NLL | x margin | y margin |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F1 | all | live | 114 | 8 | 2 | 139.500 | 22 | 160 | 0 / 0 | 0.60934 | +4.4877 | +5.3996 |
| F1 | all | feedback off | 114 | 8 | 2 | 139.500 | 22 | 160 | 0 / 0 | 0.60934 | +4.4877 | +5.3996 |
| F1 | all | copy off | 114 | 0 | 0 | 139.500 | 22 | 160 | 0 / 0 | 0.6076 | +4.4877 | +5.3996 |
| F1 | all | linear off | 89 | 7 | 1 | 127.500 | 15 | 160 | 0 / 0 | 0.85467 | +3.0383 | +3.65 |
| F1 | all | sparse off | 0 | 0 | 0 | 40.000 | 0 | 0 | 0 / 0 | 11.491 | +0.0015373 | +0.00029906 |
| F1 | all | memory off | 0 | 0 | 0 | 40.000 | 0 | 0 | 0 / 0 | 10.517 | +0 | +0 |
| F1 | english | live | 61 | 0 | 0 | 71.000 | 11 | 80 | 0 / 0 | 0.52585 | +3.2344 | +6.5016 |
| F1 | english | feedback off | 61 | 0 | 0 | 71.000 | 11 | 80 | 0 / 0 | 0.52585 | +3.2344 | +6.5016 |
| F1 | english | copy off | 61 | 0 | 0 | 71.000 | 11 | 80 | 0 / 0 | 0.52479 | +3.2344 | +6.5016 |
| F1 | english | linear off | 46 | 0 | 0 | 62.500 | 6 | 80 | 0 / 0 | 0.83723 | +2.0898 | +4.3898 |
| F1 | english | sparse off | 0 | 0 | 0 | 20.000 | 0 | 0 | 0 / 0 | 8.8412 | +0.0050781 | +0.00019531 |
| F1 | english | memory off | 0 | 0 | 0 | 20.000 | 0 | 0 | 0 / 0 | 11.222 | +0 | +0 |
| F1 | chinese | live | 53 | 8 | 2 | 68.500 | 11 | 80 | 0 / 0 | 0.69283 | +5.741 | +4.2977 |
| F1 | chinese | feedback off | 53 | 8 | 2 | 68.500 | 11 | 80 | 0 / 0 | 0.69283 | +5.741 | +4.2977 |
| F1 | chinese | copy off | 53 | 0 | 0 | 68.500 | 11 | 80 | 0 / 0 | 0.69041 | +5.741 | +4.2977 |
| F1 | chinese | linear off | 43 | 7 | 1 | 65.000 | 9 | 80 | 0 / 0 | 0.87211 | +3.9867 | +2.9102 |
| F1 | chinese | sparse off | 0 | 0 | 0 | 20.000 | 0 | 0 | 0 / 0 | 14.14 | -0.0020035 | +0.00040282 |
| F1 | chinese | memory off | 0 | 0 | 0 | 20.000 | 0 | 0 | 0 / 0 | 9.8123 | +0 | +0 |
| F2 | all | live | 81 | 0 | 0 | 118.000 | 15 | 160 | 0 / 0 | 0.98238 | +3.7898 | +4.7955 |
| F2 | all | feedback off | 82 | 0 | 0 | 118.000 | 15 | 160 | 0 / 0 | 0.98288 | +3.7889 | +4.793 |
| F2 | all | copy off | 81 | 0 | 0 | 118.000 | 15 | 160 | 0 / 0 | 0.98221 | +3.7898 | +4.7955 |
| F2 | all | linear off | 59 | 0 | 0 | 105.000 | 6 | 160 | 0 / 0 | 1.4565 | +3.6896 | +4.665 |
| F2 | all | sparse off | 0 | 0 | 0 | 39.833 | 0 | 0 | 0 / 0 | 6.8904 | -0.0008789 | -0.0003418 |
| F2 | all | memory off | 0 | 0 | 0 | 40.000 | 0 | 0 | 0 / 0 | 9.2663 | +0 | +0 |
| F2 | english | live | 41 | 0 | 0 | 58.000 | 7 | 80 | 0 / 0 | 0.98186 | +2.4891 | +5.7797 |
| F2 | english | feedback off | 41 | 0 | 0 | 58.000 | 7 | 80 | 0 / 0 | 0.98008 | +2.4906 | +5.7797 |
| F2 | english | copy off | 41 | 0 | 0 | 58.000 | 7 | 80 | 0 / 0 | 0.9817 | +2.4891 | +5.7797 |
| F2 | english | linear off | 29 | 0 | 0 | 52.000 | 4 | 80 | 0 / 0 | 1.3802 | +2.4344 | +5.7043 |
| F2 | english | sparse off | 0 | 0 | 0 | 19.333 | 0 | 0 | 0 / 0 | 6.755 | +0 | -0.00097656 |
| F2 | english | memory off | 0 | 0 | 0 | 20.000 | 0 | 0 | 0 / 0 | 8.904 | +0 | +0 |
| F2 | chinese | live | 40 | 0 | 0 | 60.000 | 8 | 80 | 0 / 0 | 0.9829 | +5.0906 | +3.8113 |
| F2 | chinese | feedback off | 41 | 0 | 0 | 60.000 | 8 | 80 | 0 / 0 | 0.98568 | +5.0871 | +3.8062 |
| F2 | chinese | copy off | 40 | 0 | 0 | 60.000 | 8 | 80 | 0 / 0 | 0.98272 | +5.0906 | +3.8113 |
| F2 | chinese | linear off | 30 | 0 | 0 | 53.000 | 2 | 80 | 0 / 0 | 1.5327 | +4.9449 | +3.6258 |
| F2 | chinese | sparse off | 0 | 0 | 0 | 20.500 | 0 | 0 | 0 / 0 | 7.0259 | -0.0017578 | +0.00029296 |
| F2 | chinese | memory off | 0 | 0 | 0 | 20.000 | 0 | 0 | 0 / 0 | 9.6286 | +0 | +0 |

## Paired gains and 95% intervals

Positive favors the live reader on the left. Exact and choice use fractions. First-digit NLL gains are reductions. Both operand margins use left minus right. Sparse off also disables copying. Memory off retains the encoded prefix.

| Comparison | Exact | Choice | First NLL | x margin | y margin |
|---|---:|---:|---:|---:|---:|
| F2 vs F1 | -0.05 [-0.125, +0] | -0.13437 [-0.20312, -0.06875] | -0.37304 [-0.55946, -0.20061] | -0.69785 [-1.043, -0.31386] | -0.6041 [-0.98555, -0.17988] |
| F1 vs feedback off | +0 [+0, +0] | +0 [+0, +0] | +0 [+0, +0] | +0 [+0, +0] | +0 [+0, +0] |
| F1 vs copy off | +0.05 [+0, +0.125] | +0 [+0, +0] | -0.0017404 [-0.0024465, -0.001113] | +1.1176e-08 [-1.8626e-08, +4.0047e-08] | +2.5705e-08 [-6.0536e-10, +5.1503e-08] |
| F1 vs linear off | +0.00625 [-0.01875, +0.0375] | +0.075 [+0.03125, +0.125] | +0.24533 [+0.15767, +0.33062] | +1.4494 [+1.1955, +1.7203] | +1.7496 [+1.4953, +2.0201] |
| F1 vs sparse off | +0.05 [+0, +0.125] | +0.62187 [+0.57188, +0.66875] | +10.881 [+10.353, +11.412] | +4.4862 [+3.7581, +5.2579] | +5.3993 [+4.6686, +6.1278] |
| F1 vs memory off | +0.05 [+0, +0.125] | +0.62187 [+0.57188, +0.66875] | +9.908 [+9.679, +10.13] | +4.4877 [+3.7617, +5.2575] | +5.3996 [+4.6679, +6.1268] |
| F2 vs feedback off | +0 [+0, +0] | +0 [+0, +0] | +0.00049787 [-0.0034062, +0.004291] | +0.00097656 [-0.006255, +0.0083984] | +0.0025391 [-0.0048828, +0.0095703] |
| F2 vs copy off | +0 [+0, +0] | +0 [+0, +0] | -0.00017327 [-0.00021543, -0.00013432] | -8.3819e-10 [-3.241e-08, +2.8687e-08] | -3.0734e-09 [-3.3993e-08, +2.8221e-08] |
| F2 vs linear off | +0 [+0, +0] | +0.08125 [+0.025, +0.14375] | +0.47407 [+0.34856, +0.61239] | +0.1002 [-0.053911, +0.26974] | +0.13047 [-0.021289, +0.29259] |
| F2 vs sparse off | +0 [+0, +0] | +0.48854 [+0.41042, +0.56563] | +5.908 [+5.5946, +6.2194] | +3.7907 [+2.968, +4.6995] | +4.7958 [+3.9413, +5.6907] |
| F2 vs memory off | +0 [+0, +0] | +0.4875 [+0.40625, +0.5625] | +8.2839 [+8.0792, +8.4767] | +3.7898 [+2.9668, +4.6996] | +4.7955 [+3.9412, +5.6899] |

The replay uses 10,000 language-stratified whole-family draws at seed 2027, conditional on this reused development panel and training seed 42. No multiplicity correction. Zero-width intervals can reflect common failure. The public audit checks aggregate identities and gain arithmetic. Reproducing the interval endpoints requires private families. This diagnostic cannot select a model, establish general reasoning or demonstrate dependencies beyond 262,144 positions. H1 and H2 were outside scope.

[Design](DESIGN.md) · [F1](evidence/F1-11650.json) · [F2](evidence/F2-11650.json) · [Paired replay](evidence/paired-11650.json) · [F1 gates](../gate_margins/evidence/F1-11650.json) · [F2 gates](../gate_margins/evidence/F2-11650.json)
