# Relay9 final read versus frozen readers at step 25,344

This endpoint covers 64 familiar development documents with 256 targets each. Each trained arm uses its final read. Positive changes favor the trained arm. Counts in +/0/− order describe documents with positive, zero or negative differences. Each domain cell gives the mean and those counts for 16 documents.

## Reader levels

| Reader | NLL (nats/target) | Hits | Top one % |
| --- | --- | --- | --- |
| plain | 2.680013 | 8381 | 51.1536 |
| confidence | 2.663039 | 8437 | 51.4954 |
| follow | 2.657467 | 8442 | 51.5259 |
| credit | 2.658184 | 8480 | 51.7578 |
| contextual | 2.640240 | 8252 | 50.3662 |
| context_alternative | 2.642820 | 8244 | 50.3174 |
| calibrated | 3.040960 | 7539 | 46.0144 |

## Loss reduction in nats per target, reference minus trained

The joint family covers 12 pairs. The standardized critical value is 2.408815.

| Trained | Reference | Mean | Pointwise 95% | Joint 95% | +/0/− |
| --- | --- | --- | --- | --- | --- |
| plain | contextual | -0.039774 | [-0.055784, -0.023808] | [-0.059348, -0.020199] | 19/0/45 |
| plain | context_alternative | -0.037193 | [-0.054348, -0.020257] | [-0.058132, -0.016254] | 18/0/46 |
| plain | calibrated | 0.360947 | [0.317553, 0.406973] | [0.305960, 0.415933] | 64/0/0 |
| confidence | contextual | -0.022800 | [-0.037506, -0.008065] | [-0.040856, -0.004743] | 23/0/41 |
| confidence | context_alternative | -0.020219 | [-0.035856, -0.004421] | [-0.039639, -0.000799] | 25/0/39 |
| confidence | calibrated | 0.377921 | [0.334033, 0.424578] | [0.322324, 0.433517] | 64/0/0 |
| follow | contextual | -0.017227 | [-0.032782, -0.001833] | [-0.036122, 0.001667] | 27/0/37 |
| follow | context_alternative | -0.014647 | [-0.031037, 0.001551] | [-0.034767, 0.005473] | 28/0/36 |
| follow | calibrated | 0.383493 | [0.338786, 0.430996] | [0.326912, 0.440074] | 64/0/0 |
| credit | contextual | -0.017944 | [-0.033142, -0.002922] | [-0.036439, 0.000550] | 30/0/34 |
| credit | context_alternative | -0.015364 | [-0.031499, 0.000588] | [-0.035130, 0.004402] | 30/0/34 |
| credit | calibrated | 0.382776 | [0.337365, 0.431104] | [0.325054, 0.440498] | 64/0/0 |

| Trained | Reference | English | Chinese | math | QA |
| --- | --- | --- | --- | --- | --- |
| plain | contextual | -0.045285 (5/0/11) | -0.049931 (5/0/11) | -0.019212 (5/0/11) | -0.044667 (4/0/12) |
| plain | context_alternative | -0.047211 (5/0/11) | -0.041679 (4/0/12) | -0.018200 (5/0/11) | -0.041684 (4/0/12) |
| plain | calibrated | 0.277200 (16/0/0) | 0.396223 (16/0/0) | 0.331108 (16/0/0) | 0.439256 (16/0/0) |
| confidence | contextual | -0.033184 (6/0/10) | -0.036706 (5/0/11) | 0.001513 (7/0/9) | -0.022822 (5/0/11) |
| confidence | context_alternative | -0.035110 (7/0/9) | -0.028454 (5/0/11) | 0.002525 (8/0/8) | -0.019839 (5/0/11) |
| confidence | calibrated | 0.289300 (16/0/0) | 0.409447 (16/0/0) | 0.351833 (16/0/0) | 0.461102 (16/0/0) |
| follow | contextual | -0.025869 (7/0/9) | -0.028613 (5/0/11) | 0.007863 (8/0/8) | -0.022291 (7/0/9) |
| follow | context_alternative | -0.027795 (7/0/9) | -0.020361 (7/0/9) | 0.008876 (8/0/8) | -0.019308 (6/0/10) |
| follow | calibrated | 0.296616 (16/0/0) | 0.417540 (16/0/0) | 0.358183 (16/0/0) | 0.461632 (16/0/0) |
| credit | contextual | -0.026993 (8/0/8) | -0.025166 (7/0/9) | 0.002442 (8/0/8) | -0.022060 (7/0/9) |
| credit | context_alternative | -0.028919 (7/0/9) | -0.016914 (7/0/9) | 0.003454 (9/0/7) | -0.019077 (7/0/9) |
| credit | calibrated | 0.295491 (16/0/0) | 0.420987 (16/0/0) | 0.352762 (16/0/0) | 0.461863 (16/0/0) |

## Accuracy change in percentage points, trained minus reference

The joint family covers 12 pairs. The standardized critical value is 2.610243.

| Trained | Reference | Mean | Pointwise 95% | Joint 95% | +/0/− |
| --- | --- | --- | --- | --- | --- |
| plain | contextual | 0.787354 | [0.372314, 1.202393] | [0.237443, 1.337264] | 41/5/18 |
| plain | context_alternative | 0.836182 | [0.408936, 1.257324] | [0.267484, 1.404880] | 38/8/18 |
| plain | calibrated | 5.139160 | [4.455566, 5.834961] | [4.223887, 6.054433] | 63/0/1 |
| confidence | contextual | 1.129150 | [0.701904, 1.550293] | [0.567627, 1.690674] | 48/1/15 |
| confidence | context_alternative | 1.177979 | [0.756836, 1.599121] | [0.617515, 1.738442] | 44/8/12 |
| confidence | calibrated | 5.480957 | [4.833984, 6.140137] | [4.612208, 6.349706] | 63/0/1 |
| follow | contextual | 1.159668 | [0.756836, 1.562500] | [0.624382, 1.694954] | 43/8/13 |
| follow | context_alternative | 1.208496 | [0.817871, 1.599121] | [0.689131, 1.727861] | 47/7/10 |
| follow | calibrated | 5.511475 | [4.833984, 6.195068] | [4.604668, 6.418282] | 61/2/1 |
| credit | contextual | 1.391602 | [0.982666, 1.800537] | [0.844694, 1.938509] | 50/2/12 |
| credit | context_alternative | 1.440430 | [1.037445, 1.849365] | [0.897364, 1.983496] | 50/2/12 |
| credit | calibrated | 5.743408 | [5.010986, 6.506348] | [4.749790, 6.737026] | 63/1/0 |

| Trained | Reference | English | Chinese | math | QA |
| --- | --- | --- | --- | --- | --- |
| plain | contextual | 1.098633 (10/2/4) | 0.146484 (8/0/8) | 1.000977 (11/2/3) | 0.903320 (12/1/3) |
| plain | context_alternative | 1.098633 (9/4/3) | 0.292969 (7/4/5) | 1.049805 (11/0/5) | 0.903320 (11/0/5) |
| plain | calibrated | 3.857422 (16/0/0) | 4.394531 (15/0/1) | 5.493164 (16/0/0) | 6.811523 (16/0/0) |
| confidence | contextual | 1.269531 (13/1/2) | 0.878906 (9/0/7) | 1.123047 (13/0/3) | 1.245117 (13/0/3) |
| confidence | context_alternative | 1.269531 (11/3/2) | 1.025391 (10/1/5) | 1.171875 (12/2/2) | 1.245117 (11/2/3) |
| confidence | calibrated | 4.028320 (15/0/1) | 5.126953 (16/0/0) | 5.615234 (16/0/0) | 7.153320 (16/0/0) |
| follow | contextual | 1.293945 (11/3/2) | 0.659180 (8/1/7) | 1.123047 (11/3/2) | 1.562500 (13/1/2) |
| follow | context_alternative | 1.293945 (11/3/2) | 0.805664 (11/1/4) | 1.171875 (14/0/2) | 1.562500 (11/3/2) |
| follow | calibrated | 4.052734 (15/0/1) | 4.907227 (15/1/0) | 5.615234 (15/1/0) | 7.470703 (16/0/0) |
| credit | contextual | 1.416016 (13/1/2) | 1.171875 (11/0/5) | 1.342773 (14/1/1) | 1.635742 (12/0/4) |
| credit | context_alternative | 1.416016 (13/0/3) | 1.318359 (12/0/4) | 1.391602 (14/1/1) | 1.635742 (11/1/4) |
| credit | calibrated | 4.174805 (15/1/0) | 5.419922 (16/0/0) | 5.834961 (16/0/0) | 7.543945 (16/0/0) |

## Interpretation

Both metrics use the same 20,000 paired document resamples with NumPy PCG64 seed 177313, stratified by domain. Each metric has its own two-sided family at this step. The bands do not adjust for repeated checks across steps or selection on familiar data. Fixed differences remain descriptive.

Equal hit totals can conceal different predictions. Document counts cannot recover token-level corrections, regressions or ties. Greedy scores inherit the source readers’ tie rules and numerical precision. Rounded candidate scores can change the ordering of near ties.

These comparisons describe one training seed. Readers may have different search, storage and compute costs. Quality differences alone establish neither a serving speed advantage nor the contribution of an individual mechanism.
