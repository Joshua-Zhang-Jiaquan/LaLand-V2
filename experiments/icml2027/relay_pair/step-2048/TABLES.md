# Relay9 final read versus frozen readers at step 2,048

This early checkpoint covers 64 familiar development documents with 256 targets each. Each trained arm uses its final read. Positive changes favor the trained arm. Counts in +/0/− order describe documents with positive, zero or negative differences. Each domain cell gives the mean and those counts for 16 documents.

## Reader levels

| Reader | NLL (nats/target) | Hits | Top one % |
| --- | --- | --- | --- |
| plain | 2.705447 | 8308 | 50.7080 |
| confidence | 2.692722 | 8335 | 50.8728 |
| follow | 2.692240 | 8351 | 50.9705 |
| credit | 2.688154 | 8363 | 51.0437 |
| contextual | 2.640240 | 8252 | 50.3662 |
| context_alternative | 2.642820 | 8244 | 50.3174 |
| calibrated | 3.040960 | 7539 | 46.0144 |

## Loss reduction in nats per target, reference minus trained

The joint family covers 12 pairs. The standardized critical value is 2.403402.

| Trained | Reference | Mean | Pointwise 95% | Joint 95% | +/0/− |
| --- | --- | --- | --- | --- | --- |
| plain | contextual | -0.065207 | [-0.082256, -0.048123] | [-0.086130, -0.044284] | 7/0/57 |
| plain | context_alternative | -0.062627 | [-0.080494, -0.044905] | [-0.084406, -0.040848] | 14/0/50 |
| plain | calibrated | 0.335513 | [0.291150, 0.382760] | [0.279189, 0.391838] | 64/0/0 |
| confidence | contextual | -0.052483 | [-0.068146, -0.036759] | [-0.071776, -0.033189] | 12/0/52 |
| confidence | context_alternative | -0.049902 | [-0.066447, -0.033441] | [-0.070191, -0.029614] | 14/0/50 |
| confidence | calibrated | 0.348238 | [0.304075, 0.395362] | [0.292317, 0.404158] | 64/0/0 |
| follow | contextual | -0.052001 | [-0.067449, -0.036465] | [-0.071064, -0.032938] | 13/0/51 |
| follow | context_alternative | -0.049420 | [-0.065840, -0.033185] | [-0.069523, -0.029318] | 14/0/50 |
| follow | calibrated | 0.348719 | [0.304268, 0.396023] | [0.292517, 0.404922] | 64/0/0 |
| credit | contextual | -0.047914 | [-0.063724, -0.032165] | [-0.067275, -0.028554] | 15/0/49 |
| credit | context_alternative | -0.045334 | [-0.061993, -0.028808] | [-0.065886, -0.024781] | 19/0/45 |
| credit | calibrated | 0.352806 | [0.307498, 0.401569] | [0.295163, 0.410449] | 64/0/0 |

| Trained | Reference | English | Chinese | math | QA |
| --- | --- | --- | --- | --- | --- |
| plain | contextual | -0.080987 (1/0/15) | -0.070791 (1/0/15) | -0.044098 (3/0/13) | -0.064953 (2/0/14) |
| plain | context_alternative | -0.082912 (5/0/11) | -0.062539 (1/0/15) | -0.043086 (5/0/11) | -0.061970 (3/0/13) |
| plain | calibrated | 0.241498 (16/0/0) | 0.375363 (16/0/0) | 0.306222 (16/0/0) | 0.418970 (16/0/0) |
| confidence | contextual | -0.068438 (4/0/12) | -0.063398 (3/0/13) | -0.025849 (4/0/12) | -0.052247 (1/0/15) |
| confidence | context_alternative | -0.070363 (5/0/11) | -0.055146 (2/0/14) | -0.024836 (5/0/11) | -0.049264 (2/0/14) |
| confidence | calibrated | 0.254047 (16/0/0) | 0.382756 (16/0/0) | 0.324471 (16/0/0) | 0.431676 (16/0/0) |
| follow | contextual | -0.066159 (4/0/12) | -0.062661 (3/0/13) | -0.023190 (5/0/11) | -0.055994 (1/0/15) |
| follow | context_alternative | -0.068085 (5/0/11) | -0.054409 (2/0/14) | -0.022177 (5/0/11) | -0.053011 (2/0/14) |
| follow | calibrated | 0.256326 (16/0/0) | 0.383492 (16/0/0) | 0.327130 (16/0/0) | 0.427930 (16/0/0) |
| credit | contextual | -0.065572 (4/0/12) | -0.053743 (4/0/12) | -0.024119 (5/0/11) | -0.048222 (2/0/14) |
| credit | context_alternative | -0.067498 (6/0/10) | -0.045491 (5/0/11) | -0.023107 (5/0/11) | -0.045239 (3/0/13) |
| credit | calibrated | 0.256913 (16/0/0) | 0.392410 (16/0/0) | 0.326201 (16/0/0) | 0.435701 (16/0/0) |

## Accuracy change in percentage points, trained minus reference

The joint family covers 12 pairs. The standardized critical value is 2.619856.

| Trained | Reference | Mean | Pointwise 95% | Joint 95% | +/0/− |
| --- | --- | --- | --- | --- | --- |
| plain | contextual | 0.341797 | [-0.048828, 0.732422] | [-0.183063, 0.866656] | 32/9/23 |
| plain | context_alternative | 0.390625 | [-0.018311, 0.793610] | [-0.152898, 0.934148] | 35/9/20 |
| plain | calibrated | 4.693604 | [4.052734, 5.358887] | [3.826901, 5.560306] | 63/0/1 |
| confidence | contextual | 0.506592 | [0.128174, 0.872803] | [0.010995, 1.002189] | 37/5/22 |
| confidence | context_alternative | 0.555420 | [0.152588, 0.933838] | [0.036431, 1.074409] | 38/8/18 |
| confidence | calibrated | 4.858398 | [4.223633, 5.505371] | [4.004027, 5.712770] | 62/0/2 |
| follow | contextual | 0.604248 | [0.244141, 0.958252] | [0.128727, 1.079769] | 36/6/22 |
| follow | context_alternative | 0.653076 | [0.280762, 1.019287] | [0.164721, 1.141432] | 41/4/19 |
| follow | calibrated | 4.956055 | [4.321289, 5.596924] | [4.109184, 5.802926] | 62/1/1 |
| credit | contextual | 0.677490 | [0.299072, 1.049805] | [0.177302, 1.177678] | 38/2/24 |
| credit | context_alternative | 0.726318 | [0.335693, 1.110840] | [0.214459, 1.238178] | 41/2/21 |
| credit | calibrated | 5.029297 | [4.370117, 5.694580] | [4.153586, 5.905008] | 62/1/1 |

| Trained | Reference | English | Chinese | math | QA |
| --- | --- | --- | --- | --- | --- |
| plain | contextual | 0.561523 (10/2/4) | -0.122070 (7/2/7) | 0.732422 (7/4/5) | 0.195312 (8/1/7) |
| plain | context_alternative | 0.561523 (9/3/4) | 0.024414 (7/3/6) | 0.781250 (10/1/5) | 0.195312 (9/2/5) |
| plain | calibrated | 3.320312 (16/0/0) | 4.125977 (15/0/1) | 5.224609 (16/0/0) | 6.103516 (16/0/0) |
| confidence | contextual | 0.537109 (10/3/3) | 0.366211 (10/1/5) | 0.488281 (7/0/9) | 0.634766 (10/1/5) |
| confidence | context_alternative | 0.537109 (10/3/3) | 0.512695 (9/2/5) | 0.537109 (7/2/7) | 0.634766 (12/1/3) |
| confidence | calibrated | 3.295898 (15/0/1) | 4.614258 (15/0/1) | 4.980469 (16/0/0) | 6.542969 (16/0/0) |
| follow | contextual | 0.927734 (10/3/3) | 0.146484 (8/0/8) | 0.463867 (8/2/6) | 0.878906 (10/1/5) |
| follow | context_alternative | 0.927734 (12/1/3) | 0.292969 (8/1/7) | 0.512695 (9/2/5) | 0.878906 (12/0/4) |
| follow | calibrated | 3.686523 (15/1/0) | 4.394531 (15/0/1) | 4.956055 (16/0/0) | 6.787109 (16/0/0) |
| credit | contextual | 0.854492 (12/0/4) | 0.317383 (8/0/8) | 0.537109 (8/0/8) | 1.000977 (10/2/4) |
| credit | context_alternative | 0.854492 (12/0/4) | 0.463867 (9/1/6) | 0.585938 (9/0/7) | 1.000977 (11/1/4) |
| credit | calibrated | 3.613281 (15/0/1) | 4.565430 (15/1/0) | 5.029297 (16/0/0) | 6.909180 (16/0/0) |

## Interpretation

Both metrics use the same 20,000 paired document resamples with NumPy PCG64 seed 177313, stratified by domain. Each metric has its own two-sided family at this step. The bands do not adjust for repeated checks across steps or selection on familiar data. Fixed differences remain descriptive.

Equal hit totals can conceal different predictions. Document counts cannot recover token-level corrections, regressions or ties. Greedy scores inherit the source readers’ tie rules and numerical precision. Rounded candidate scores can change the ordering of near ties.

These comparisons describe one training seed. Readers may have different search, storage and compute costs. Quality differences alone establish neither a serving speed advantage nor the contribution of an individual mechanism.
