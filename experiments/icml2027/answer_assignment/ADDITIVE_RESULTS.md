# Reconstructing a missing pair of edits

[Method](ADDITIVE.md) · [Aggregates](additive_results.json) · [Answers without assistance](../sums_262/README.md)

Each cell contains a distribution over the ten digits. Digit losses and KL from the live reader use nats per prompt. Matching loss uses nats per family and supplies the four correct leading digits to the scorer. Credit splits ties. A held cell is reconstructed from three other predictions in the same family. All 40 families were inspected previously.

| Reader | Intervention | Score | KL | Digit NLL | Digit credit | Matching NLL | Matching credit |
|---|---|---|---:|---:|---:|---:|---:|
| F1 | Intact | live | 0.000000 | 0.60866 | 71.88% | 0.08137 | 100.00% |
| F1 | Intact | projected | 0.237621 | 0.80734 | 62.50% | 0.47687 | 90.00% |
| F1 | Intact | held | 4.779472 | 5.23237 | 5.00% | 16.91530 | 0.00% |
| F1 | No pointer | live | 0.000000 | 0.60692 | 71.88% | 0.08137 | 100.00% |
| F1 | No pointer | projected | 0.235989 | 0.80394 | 63.12% | 0.47687 | 90.00% |
| F1 | No pointer | held | 4.771954 | 5.22302 | 5.00% | 16.91530 | 0.00% |
| F1 | No feedback | live | 0.000000 | 0.60866 | 71.88% | 0.08137 | 100.00% |
| F1 | No feedback | projected | 0.237621 | 0.80734 | 62.50% | 0.47687 | 90.00% |
| F1 | No feedback | held | 4.779472 | 5.23237 | 5.00% | 16.91530 | 0.00% |
| F1 | No linear | live | 0.000000 | 0.85313 | 56.56% | 0.29710 | 97.50% |
| F1 | No linear | projected | 0.154444 | 1.02221 | 54.37% | 0.77080 | 85.00% |
| F1 | No linear | held | 2.922517 | 3.83419 | 7.19% | 10.96441 | 0.00% |
| F1 | No sparse or pointer | live | 0.000000 | 3.17563 | 5.31% | 3.17836 | 0.00% |
| F1 | No sparse or pointer | projected | 0.000082 | 3.17638 | 5.00% | 3.18146 | 0.00% |
| F1 | No sparse or pointer | held | 0.001310 | 3.17960 | 5.00% | 3.19330 | 1.25% |
| F1 | No memory | live | 0.000000 | 4.80307 | 1.25% | 3.17805 | 4.17% |
| F1 | No memory | projected | 0.000000 | 4.80307 | 1.25% | 3.17805 | 4.17% |
| F1 | No memory | held | 0.000000 | 4.80307 | 1.25% | 3.17805 | 4.17% |
| F2 | Intact | live | 0.000000 | 0.98181 | 50.62% | 0.23324 | 97.50% |
| F2 | Intact | projected | 0.169870 | 1.08961 | 54.37% | 0.63983 | 92.50% |
| F2 | Intact | held | 3.228940 | 3.96247 | 13.75% | 11.50556 | 0.00% |
| F2 | No pointer | live | 0.000000 | 0.98165 | 51.56% | 0.23324 | 97.50% |
| F2 | No pointer | projected | 0.167363 | 1.08818 | 53.75% | 0.63983 | 92.50% |
| F2 | No pointer | held | 3.200896 | 3.93922 | 13.75% | 11.50556 | 0.00% |
| F2 | No feedback | live | 0.000000 | 0.98231 | 51.25% | 0.23232 | 97.50% |
| F2 | No feedback | projected | 0.169793 | 1.09011 | 54.37% | 0.64258 | 95.00% |
| F2 | No feedback | held | 3.229694 | 3.96405 | 13.75% | 11.51587 | 0.00% |
| F2 | No linear | live | 0.000000 | 1.45592 | 36.88% | 0.43297 | 92.50% |
| F2 | No linear | projected | 0.181521 | 1.45157 | 42.50% | 0.84365 | 65.00% |
| F2 | No linear | held | 3.654643 | 4.36707 | 15.62% | 11.75476 | 0.00% |
| F2 | No sparse or pointer | live | 0.000000 | 3.74011 | 0.00% | 3.17994 | 4.03% |
| F2 | No sparse or pointer | projected | 0.000058 | 3.73975 | 0.00% | 3.17851 | 8.44% |
| F2 | No sparse or pointer | held | 0.000926 | 3.73935 | 0.00% | 3.17680 | 2.81% |
| F2 | No memory | live | 0.000000 | 4.63460 | 0.00% | 3.17805 | 4.17% |
| F2 | No memory | projected | 0.000000 | 4.63460 | 0.00% | 3.17805 | 4.17% |
| F2 | No memory | held | 0.000000 | 4.63460 | 0.00% | 3.17805 | 4.17% |

## Paired changes for intact readers

Positive numbers favor the reconstruction. The intervals are pointwise 95% ranges over 10,000 resamples of families within each language, conditional on training seed 42. Credit changes use percentage points. The [aggregate](additive_results.json) includes every intervention.

| Reader | Score | Digit loss saved | Digit credit gain | Matching loss saved | Matching credit gain |
|---|---|---:|---:|---:|---:|
| F1 | projected | -0.19868 [-0.24683, -0.14975] | -9.37500 [-15.31250, -3.43750] | -0.39550 [-0.47156, -0.32484] | -10.00000 [-20.00000, -2.50000] |
| F1 | held | -4.62371 [-5.42918, -3.92160] | -66.87500 [-78.12500, -54.37500] | -16.83393 [-19.84536, -14.24890] | -100.00000 [-100.00000, -100.00000] |
| F2 | projected | -0.10780 [-0.17035, -0.04440] | +3.75000 [-3.75000, +11.25000] | -0.40658 [-0.45429, -0.35714] | -5.00000 [-12.50000, +0.00000] |
| F2 | held | -2.98066 [-3.57132, -2.46096] | -36.87500 [-51.87500, -20.62500] | -11.27232 [-13.49657, -9.35003] | -97.50000 [-100.00000, -92.50000] |
