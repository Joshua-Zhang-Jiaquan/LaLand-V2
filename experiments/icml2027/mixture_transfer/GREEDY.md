# Does the fixed blend predict more next tokens correctly?

The selected blend got **8,340 of 16,384 right (50.903%)** on 64 reused development histories. It corrected 195 contextual errors and introduced 107, a net gain of **88 correct predictions** (+0.537 percentage points). It improved accuracy on 41 histories, tied on 11 and declined on 12. Omitting its strongest history leaves +0.508 percentage points. Domain gains range from +0.439 to +0.708 points.

One F2 step 11,778 pass supplies the true prefix to all forecasts. Each blend mixes 75% contextual and 25% transferred probability before choosing the highest-probability token. The four transferred heads come from step 4,096. The first 15 rows compare the selected two-read Credit blend with each alternative. The final three compare two reads with one for the named head.

| Alternative or within-head change | Comparator hits | Corrected / lost | Gain in points | Pointwise 95% | Adjusted p | Pass |
|---|---:|---:|---:|---:|---:|---|
| Native | 6,361 | 2,463 / 484 | +12.079 | [9.680, 14.655] | 0.000360 | Yes |
| Edit | 7,863 | 871 / 394 | +2.911 | [2.313, 3.564] | 0.000360 | Yes |
| Complete lexical | 7,878 | 850 / 388 | +2.820 | [2.289, 3.412] | 0.000360 | Yes |
| Neural cache | 7,351 | 1,380 / 391 | +6.036 | [4.694, 7.538] | 0.000360 | Yes |
| Shared | 7,920 | 787 / 367 | +2.563 | [2.081, 3.095] | 0.000360 | Yes |
| Alternative contextual | 8,244 | 294 / 198 | +0.586 | [0.360, 0.812] | 0.000360 | Yes |
| Contextual | 8,252 | 195 / 107 | +0.537 | [0.342, 0.739] | 0.000360 | Yes |
| Credit alone | 8,287 | 416 / 363 | +0.323 | [0.043, 0.623] | 0.459715 | No |
| Plain blend ×1 | 8,304 | 100 / 64 | +0.220 | [0.079, 0.354] | 0.102079 | No |
| Plain blend ×2 | 8,314 | 89 / 63 | +0.159 | [0.037, 0.281] | 0.284057 | No |
| Confidence blend ×1 | 8,310 | 78 / 48 | +0.183 | [0.061, 0.305] | 0.148799 | No |
| Confidence blend ×2 | 8,318 | 63 / 41 | +0.134 | [0.018, 0.250] | 0.459715 | No |
| Follow blend ×1 | 8,307 | 76 / 43 | +0.201 | [0.073, 0.330] | 0.120599 | No |
| Follow blend ×2 | 8,329 | 39 / 28 | +0.067 | [-0.031, 0.177] | 1.000000 | No |
| Credit blend ×1 | 8,310 | 69 / 39 | +0.183 | [0.061, 0.305] | 0.144899 | No |
| Plain second read | 8,304 | 49 / 39 | +0.061 | [-0.037, 0.159] | 1.000000 | No |
| Confidence second read | 8,310 | 50 / 42 | +0.049 | [-0.067, 0.165] | 1.000000 | No |
| Follow second read | 8,307 | 64 / 42 | +0.134 | [-0.006, 0.262] | 0.733753 | No |

The [protocol](MIXTURE_CHECK.md) requires a positive lower limit and adjusted p below 0.05 for accuracy. Only 7 of 18 comparisons pass. Accuracy remains unresolved against Credit alone and between the blends. A positive pointwise interval can miss the multiplicity criterion.

On the same targets the blend scored 2.622000 nats per token, compared with 2.640240 for contextual alone. Credit’s second external read corrected 69 decisions and lost 39 (adjusted p 0.144899). Its [loss gain](FIXED.md) of 0.005523 nats falls short of the 0.01-nat materiality threshold. Assigning more probability to the observed token can leave the winning token unchanged. These results do not identify the best reader, measure free generation or establish speed. The other 172 development histories are outside this comparison.

## Verification

The [aggregate](mix-dense-primary.json) supplies pointwise intervals from resampling documents within domains and raw sign-flip probabilities. The [verifier](greedy.py) checks coverage, hit accounting, domain totals and rounding. It recomputes Holm adjustments separately for the 18 accuracy and 18 loss contrasts, then doubles each for the two planned groups and caps it at one. Across 16 mean losses the [fixed-weight calculation](mix-fixed-primary.json) has a maximum discrepancy of 4.175051e-10 nats. The source reports a maximum target-level discrepancy of 7.074649e-07 nats. Public aggregates cannot reconstruct the per-token predictions, private document resamples or raw tests.

SHA-256 digests

- Public aggregate `43ff40cf450dd8d9603294323f6f840251a726a1fb505b9336ebeb60eef1708b`
- Fixed-weight aggregate `49691df3d91eb8274f6dc8807047fbbb209621fbde7da1cd12daf63269c076fc`
- Protocol `937e17efc6586ee2bec3e542330bbbebe40df468aa7f1d782350920044923405`
- Original METHOD manifest `e7f8a7eb7dc8d9d139c15f51ace2428e6f05baa945065c010fb764113f3c6add`

Run from `experiments/icml2027` with Python 3.10 or newer.

~~~bash
python -B -S -m mixture_transfer.greedy | cmp - mixture_transfer/GREEDY.md
python -B -S -m unittest discover -s mixture_transfer/tests -p test_greedy.py
~~~
