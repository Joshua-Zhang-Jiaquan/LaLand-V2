# One or two neural queries with a fixed reader blend

The 64 matched development histories contribute 256 predictions each. Each prediction uses the accepted prefix. Single uses one internal F2 query throughout the prompt and suffix. Intact uses both. Initial and final refer to the first and second external reads. Each mix combines 75% contextual and 25% transferred probability before computing loss or taking the greedy maximum.

## Forecasts

| Mode | Path | Loss in nats | Correct | Hit fraction |
|---|---:|---:|---:|---:|
| single | contextual | 2.6402099 | 8,258 | 0.5040283 |
| single | credit.initial | 2.7499233 | 8,211 | 0.5011597 |
| single | credit.final | 2.7219052 | 8,293 | 0.5061646 |
| single | plain.initial | 2.7604199 | 8,186 | 0.4996338 |
| single | plain.final | 2.7325795 | 8,242 | 0.5030518 |
| single | mix.credit.initial | 2.6274162 | 8,310 | 0.5072021 |
| single | mix.credit.final | 2.6219705 | 8,338 | 0.5089111 |
| single | mix.plain.initial | 2.6278701 | 8,300 | 0.5065918 |
| single | mix.plain.final | 2.6239929 | 8,325 | 0.5081177 |
| intact | contextual | 2.6402395 | 8,252 | 0.5036621 |
| intact | credit.initial | 2.7503565 | 8,213 | 0.5012817 |
| intact | credit.final | 2.7220187 | 8,287 | 0.5057983 |
| intact | plain.initial | 2.7608435 | 8,181 | 0.4993286 |
| intact | plain.final | 2.7329025 | 8,238 | 0.5028076 |
| intact | mix.credit.initial | 2.6275222 | 8,310 | 0.5072021 |
| intact | mix.credit.final | 2.6219997 | 8,340 | 0.5090332 |
| intact | mix.plain.initial | 2.6279914 | 8,304 | 0.5068359 |
| intact | mix.plain.final | 2.6240997 | 8,314 | 0.5074463 |

D is single minus intact loss or intact minus single hit fraction. Positive D favors the second neural query. For single-query comparisons, positive values favor the forecast on the right. Gains are decreases in loss or increases in greedy hit fraction. The two differences of D compare changes across forecasts and have no paired correction counts.

Intervals use 20,000 paired document resamples within four domains. Each metric has its own simultaneous 95% family over twelve contrasts. The maximum absolute standardized deviation excludes constant contrasts. W/T/L counts documents with positive, zero and negative differences.

## Loss reduction in nats

Critical value 2.7534348.

| Contrast | Mean | Joint 95% | Pointwise 95% | W/T/L | English | Chinese | math | QA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. D(contextual) | -0.0000296 | [-0.0006291, +0.0005699] | [-0.0004682, +0.0003821] | 34/0/30 | +0.0001702 | -0.0012024 | +0.0009823 | -0.0000684 |
| 2. D(mix.credit.final) | -0.0000292 | [-0.0006096, +0.0005511] | [-0.0004561, +0.0003681] | 37/0/27 | +0.0002529 | -0.0009901 | +0.0006488 | -0.0000285 |
| 3. D(mix.credit.initial) | -0.0001060 | [-0.0006910, +0.0004789] | [-0.0005376, +0.0002927] | 35/0/29 | +0.0002166 | -0.0010886 | +0.0006073 | -0.0001594 |
| 4. D(mix.plain.final) | -0.0001068 | [-0.0006964, +0.0004829] | [-0.0005436, +0.0002944] | 35/0/29 | +0.0002632 | -0.0011361 | +0.0006494 | -0.0002035 |
| 5. D(mix.plain.initial) | -0.0001213 | [-0.0007083, +0.0004658] | [-0.0005547, +0.0002787] | 36/0/28 | +0.0002604 | -0.0011447 | +0.0006260 | -0.0002268 |
| 6. D(mix.credit.final) − D(contextual) | +0.0000004 | [-0.0001756, +0.0001764] | [-0.0001216, +0.0001296] | 32/0/32 | +0.0000828 | +0.0002124 | -0.0003336 | +0.0000399 |
| 7. D(mix.credit.final) − D(mix.plain.final) | +0.0000775 | [-0.0000521, +0.0002071] | [-0.0000074, +0.0001769] | 34/0/30 | -0.0000103 | +0.0001461 | -0.0000006 | +0.0001751 |
| 8. Single contextual → mix.credit.final | +0.0182395 | [+0.0091497, +0.0273292] | [+0.0123339, +0.0252567] | 55/0/9 | +0.0168363 | +0.0269526 | +0.0155934 | +0.0135755 |
| 9. Single mix.plain.final → mix.credit.final | +0.0020224 | [+0.0000312, +0.0040136] | [+0.0006531, +0.0034749] | 41/0/23 | +0.0023706 | +0.0021752 | +0.0021639 | +0.0013800 |
| 10. Single mix.credit.initial → mix.credit.final | +0.0054457 | [+0.0029884, +0.0079029] | [+0.0037954, +0.0072582] | 55/0/9 | +0.0053417 | +0.0067457 | +0.0037597 | +0.0059356 |
| 11. Single credit.final → mix.credit.final | +0.0999348 | [+0.0778171, +0.1220524] | [+0.0848572, +0.1162076] | 62/0/2 | +0.1108810 | +0.1250673 | +0.0693304 | +0.0944603 |
| 12. Single mix.plain.initial → mix.plain.final | +0.0038772 | [+0.0024152, +0.0053392] | [+0.0028346, +0.0049144] | 52/0/12 | +0.0040188 | +0.0038338 | +0.0026342 | +0.0050219 |

## Gain in hit fraction

Critical value 2.8299801.

| Contrast | Mean | Joint 95% | Pointwise 95% | W/T/L | Fixed / lost | English | Chinese | math | QA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. D(contextual) | -0.0003662 | [-0.0016438, +0.0009114] | [-0.0012207, +0.0004883] | 13/32/19 | 21 / 27 | +0.0000000 | -0.0004883 | -0.0002441 | -0.0007324 |
| 2. D(mix.credit.final) | +0.0001221 | [-0.0009595, +0.0012037] | [-0.0006104, +0.0008545] | 13/38/13 | 20 / 18 | -0.0007324 | +0.0007324 | +0.0014648 | -0.0009766 |
| 3. D(mix.credit.initial) | +0.0000000 | [-0.0009852, +0.0009852] | [-0.0006714, +0.0006714] | 14/37/13 | 20 / 20 | -0.0007324 | +0.0014648 | +0.0000000 | -0.0007324 |
| 4. D(mix.plain.final) | -0.0006714 | [-0.0016795, +0.0003367] | [-0.0013428, +0.0000610] | 7/39/18 | 16 / 27 | -0.0012207 | +0.0002441 | -0.0009766 | -0.0007324 |
| 5. D(mix.plain.initial) | +0.0002441 | [-0.0006043, +0.0010926] | [-0.0003662, +0.0008545] | 13/41/10 | 19 / 15 | -0.0004883 | +0.0007324 | -0.0002441 | +0.0009766 |
| 6. D(mix.credit.final) − D(contextual) | +0.0004883 | [-0.0009879, +0.0019645] | [-0.0005493, +0.0015259] | 21/27/16 | — | -0.0007324 | +0.0012207 | +0.0017090 | -0.0002441 |
| 7. D(mix.credit.final) − D(mix.plain.final) | +0.0007935 | [-0.0005921, +0.0021790] | [-0.0001831, +0.0017700] | 20/31/13 | — | +0.0004883 | +0.0004883 | +0.0024414 | -0.0002441 |
| 8. Single contextual → mix.credit.final | +0.0048828 | [+0.0018539, +0.0079118] | [+0.0027466, +0.0070190] | 41/9/14 | 193 / 113 | +0.0058594 | +0.0031738 | +0.0053711 | +0.0051270 |
| 9. Single mix.plain.final → mix.credit.final | +0.0007935 | [-0.0012097, +0.0027966] | [-0.0006104, +0.0021973] | 30/12/22 | 79 / 66 | +0.0009766 | +0.0007324 | -0.0007324 | +0.0021973 |
| 10. Single mix.credit.initial → mix.credit.final | +0.0017090 | [-0.0002371, +0.0036551] | [+0.0003662, +0.0030518] | 28/25/11 | 69 / 41 | +0.0026855 | +0.0009766 | +0.0004883 | +0.0026855 |
| 11. Single credit.final → mix.credit.final | +0.0027466 | [-0.0015869, +0.0070801] | [-0.0001831, +0.0057983] | 32/11/21 | 401 / 356 | +0.0012207 | +0.0021973 | +0.0019531 | +0.0056152 |
| 12. Single mix.plain.initial → mix.plain.final | +0.0015259 | [-0.0000254, +0.0030772] | [+0.0004883, +0.0026245] | 21/34/9 | 57 / 32 | +0.0014648 | +0.0009766 | +0.0026855 | +0.0009766 |

## Loss criteria

A material gain requires at least 0.01 nats and a positive joint lower bound. The single-query tolerance instead requires the joint upper bound below 0.001 nats. A contrast constant within domains cannot pass either criterion.

| Criterion | Rows | Met |
|---|---:|---:|
| Second neural query in the Credit blend | 2 | No |
| Single neural query within tolerance | 2 | Yes |
| Single-query blend over both components | 8 and 11 | Yes |
| Credit over Plain at the same blend weight | 9 | No |
| Second external read in the Credit blend | 10 | No |

The results are conditional on these reused histories and fixed checkpoints. Changing the neural query count can change the reader's inputs and candidate set. This comparison does not establish training effects, latency or free generation quality.
