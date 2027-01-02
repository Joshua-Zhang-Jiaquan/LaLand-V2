# Reading across a constructed interruption

Each of 240 ordinary development histories supplies one opening of 12,288 tokens. We insert 22 same-domain distractors of that length before the final 4,096 tokens, giving 286,720 lexical positions. F2 at step 11,778 keeps the same 4K neural window. All readers score the final 256 supplied tokens. Gains are comparator minus posterior loss in nats per target. Positive gains favor the posterior.

The posterior starts with weight 1/2 on the calibrated recent reader and 1/46 on each of 23 calibrated readers that combine one opening with the recent text. Each observed target updates the weights for the next prediction. Removed replaces the first expert with a duplicate of the recent reader. Exchange gives the first expert the partner’s opening. Rotate shifts the first opening’s values. Pooled first averages the 23 experts uniformly, then adapts one weight against recent. Fixed leaves the outer weights unchanged. Global keeps the latest four matches in a merged index. Alone uses only the first expert. Native uses the frozen neural forecast.

## Development decisions

Each required gain must have positive bootstrap scale, a strictly positive joint lower limit and a positive trimmed mean in both splits. We use unrounded values. Fixed, alone and native are diagnostic. The estimates condition on the frozen donor bank. The splits do not provide independent replications.

| Criterion | Requirements in both splits | Result |
| --- | ---: | ---: |
| Distance | Gains over recent, removed and exchange | Did not pass |
| Mechanism | Distance and gains over rotate and pooled | Did not pass |
| Advance | Mechanism and a gain over global | Did not pass |

Each split contains 60 reciprocal pairs, 15 per domain. Both directions of a pair are averaged before resampling. All nine contrasts share 10,000 draws of pairs within domains (PCG64 seed 42). The joint limits use the 97.5th percentile of the maximum absolute standardized deviation within each split. Pointwise limits use the 2.5th and 97.5th percentiles. A dagger marks zero scale.

Absolute gains at most 10⁻¹² count as ties. Trimming drops up to three pairs with the largest positive gains in each comparison. The unflagged column separately averages all pairs without filler overlap, with equal pair weights and no trimming. A dash means none remain. This sensitivity check does not affect decisions.

## Split 0

The critical value is 2.8353989. 0 of 60 pairs overlap fillers.

| Contrast | Gain | Joint 97.5% | Pointwise 95% | Wins / losses / ties | Removed | Trimmed gain | Unflagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| recent − posterior | +0.0476968 | [-0.0163068, +0.1117005] | [+0.0168025, +0.0978945] | 41 / 19 / 0 | 3 | +0.0176377 | +0.0476968 |
| removed − posterior | +0.0483315 | [-0.0156686, +0.1123317] | [+0.0174285, +0.0985776] | 47 / 13 / 0 | 3 | +0.0182361 | +0.0483315 |
| exchange − posterior | +0.0483886 | [-0.0156113, +0.1123886] | [+0.0174809, +0.0986304] | 49 / 11 / 0 | 3 | +0.0182929 | +0.0483886 |
| rotate − posterior | +0.0484299 | [-0.0155704, +0.1124302] | [+0.0175217, +0.0986800] | 60 / 0 / 0 | 3 | +0.0183332 | +0.0484299 |
| pooled − posterior | +0.0207062 | [-0.0128733, +0.0542858] | [+0.0046647, +0.0469700] | 30 / 30 / 0 | 3 | +0.0049737 | +0.0207062 |
| fixed − posterior | +0.0250353 | [-0.0144712, +0.0645419] | [+0.0061626, +0.0558714] | 35 / 25 / 0 | 3 | +0.0065287 | +0.0250353 |
| global − posterior | +0.0269877 | [+0.0209117, +0.0330637] | [+0.0227928, +0.0311633] | 58 / 2 / 0 | 3 | +0.0252894 | +0.0269877 |
| alone − posterior | -0.0001844 | [-0.0043531, +0.0039844] | [-0.0029835, +0.0027333] | 23 / 37 / 0 | 3 | -0.0014529 | -0.0001844 |
| native − posterior | +0.4159098 | [+0.2810844, +0.5507351] | [+0.3290052, +0.5135252] | 60 / 0 / 0 | 3 | +0.3567432 | +0.4159098 |

### Gain by domain

| Comparator | English | Chinese | Math | QA |
| --- | ---: | ---: | ---: | ---: |
| recent | +0.1022958 | +0.0326022 | +0.0244738 | +0.0314156 |
| removed | +0.1033453 | +0.0329728 | +0.0251978 | +0.0318103 |
| exchange | +0.1033979 | +0.0330423 | +0.0252645 | +0.0318498 |
| rotate | +0.1034540 | +0.0330598 | +0.0252960 | +0.0319098 |
| pooled | +0.0517937 | +0.0102732 | +0.0102117 | +0.0105464 |
| fixed | +0.0601477 | +0.0139836 | +0.0123757 | +0.0136345 |
| global | +0.0285749 | +0.0199578 | +0.0298044 | +0.0296136 |
| alone | +0.0005083 | -0.0043633 | +0.0035925 | -0.0004749 |
| native | +0.4263687 | +0.3385872 | +0.3984161 | +0.5002671 |

### Mean negative log likelihood

| Reader | Overall | English | Chinese | Math | QA |
| --- | ---: | ---: | ---: | ---: | ---: |
| posterior | 3.2882561 | 3.5240229 | 4.6650014 | 2.6108867 | 2.3531135 |
| recent | 3.3359530 | 3.6263187 | 4.6976036 | 2.6353605 | 2.3845291 |
| removed | 3.3365877 | 3.6273682 | 4.6979742 | 2.6360845 | 2.3849238 |
| exchange | 3.3366448 | 3.6274209 | 4.6980437 | 2.6361512 | 2.3849633 |
| rotate | 3.3366860 | 3.6274770 | 4.6980612 | 2.6361827 | 2.3850232 |
| pooled | 3.3089624 | 3.5758167 | 4.6752746 | 2.6210984 | 2.3636598 |
| fixed | 3.3132915 | 3.5841706 | 4.6789850 | 2.6232624 | 2.3667479 |
| global | 3.3152438 | 3.5525979 | 4.6849593 | 2.6406911 | 2.3827270 |
| alone | 3.2880718 | 3.5245313 | 4.6606381 | 2.6144792 | 2.3526385 |
| native | 3.7041659 | 3.9503916 | 5.0035886 | 3.0093028 | 2.8533805 |

## Split 1

The critical value is 2.7769172. 0 of 60 pairs overlap fillers.

| Contrast | Gain | Joint 97.5% | Pointwise 95% | Wins / losses / ties | Removed | Trimmed gain | Unflagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| recent − posterior | +0.0636806 | [+0.0211306, +0.1062306] | [+0.0361141, +0.0959822] | 47 / 13 / 0 | 3 | +0.0411633 | +0.0636806 |
| removed − posterior | +0.0642003 | [+0.0217258, +0.1066749] | [+0.0366118, +0.0963870] | 50 / 10 / 0 | 3 | +0.0417589 | +0.0642003 |
| exchange − posterior | +0.0642585 | [+0.0217833, +0.1067336] | [+0.0366736, +0.0964446] | 52 / 8 / 0 | 3 | +0.0418169 | +0.0642585 |
| rotate − posterior | +0.0640781 | [+0.0215543, +0.1066020] | [+0.0364518, +0.0962753] | 58 / 2 / 0 | 3 | +0.0416259 | +0.0640781 |
| pooled − posterior | +0.0284330 | [+0.0060324, +0.0508336] | [+0.0139681, +0.0452235] | 36 / 24 / 0 | 3 | +0.0168145 | +0.0284330 |
| fixed − posterior | +0.0339425 | [+0.0077955, +0.0600894] | [+0.0170493, +0.0536037] | 39 / 21 / 0 | 3 | +0.0203501 | +0.0339425 |
| global − posterior | +0.0261478 | [+0.0186333, +0.0336623] | [+0.0210457, +0.0315841] | 58 / 2 / 0 | 3 | +0.0231334 | +0.0261478 |
| alone − posterior | -0.0040147 | [-0.0079400, -0.0000894] | [-0.0066746, -0.0011502] | 18 / 42 / 0 | 3 | -0.0056870 | -0.0040147 |
| native − posterior | +0.4108258 | [+0.2501633, +0.5714884] | [+0.3051878, +0.5310927] | 60 / 0 / 0 | 3 | +0.3396675 | +0.4108258 |

### Gain by domain

| Comparator | English | Chinese | Math | QA |
| --- | ---: | ---: | ---: | ---: |
| recent | +0.0627815 | +0.0698533 | +0.0518997 | +0.0701879 |
| removed | +0.0633149 | +0.0704781 | +0.0520459 | +0.0709624 |
| exchange | +0.0633686 | +0.0705388 | +0.0521116 | +0.0710149 |
| rotate | +0.0634102 | +0.0705793 | +0.0521201 | +0.0702029 |
| pooled | +0.0295167 | +0.0266985 | +0.0247409 | +0.0327759 |
| fixed | +0.0340331 | +0.0327696 | +0.0283710 | +0.0405962 |
| global | +0.0248740 | +0.0269214 | +0.0279205 | +0.0248752 |
| alone | -0.0002493 | -0.0028525 | -0.0025559 | -0.0104010 |
| native | +0.3276820 | +0.6042182 | +0.3709413 | +0.3404619 |

### Mean negative log likelihood

| Reader | Overall | English | Chinese | Math | QA |
| --- | ---: | ---: | ---: | ---: | ---: |
| posterior | 3.2487518 | 3.5652144 | 4.2553887 | 2.8071668 | 2.3672373 |
| recent | 3.3124324 | 3.6279959 | 4.3252420 | 2.8590665 | 2.4374252 |
| removed | 3.3129521 | 3.6285293 | 4.3258669 | 2.8592127 | 2.4381996 |
| exchange | 3.3130103 | 3.6285830 | 4.3259276 | 2.8592784 | 2.4382522 |
| rotate | 3.3128300 | 3.6286246 | 4.3259681 | 2.8592869 | 2.4374402 |
| pooled | 3.2771848 | 3.5947311 | 4.2820873 | 2.8319077 | 2.4000132 |
| fixed | 3.2826943 | 3.5992475 | 4.2881583 | 2.8355378 | 2.4078334 |
| global | 3.2748996 | 3.5900884 | 4.2823102 | 2.8350873 | 2.3921125 |
| alone | 3.2447371 | 3.5649651 | 4.2525362 | 2.8046109 | 2.3568363 |
| native | 3.6595776 | 3.8928964 | 4.8596069 | 3.1781081 | 2.7076992 |

## All 240 histories, descriptive only

0 of 120 pairs overlap fillers. These pooled numbers do not enter any decision.

| Comparator | Gain | Wins / losses / ties | Unflagged |
| --- | ---: | ---: | ---: |
| recent | +0.0556887 | 88 / 32 / 0 | +0.0556887 |
| removed | +0.0562659 | 97 / 23 / 0 | +0.0562659 |
| exchange | +0.0563236 | 101 / 19 / 0 | +0.0563236 |
| rotate | +0.0562540 | 118 / 2 / 0 | +0.0562540 |
| pooled | +0.0245696 | 66 / 54 / 0 | +0.0245696 |
| fixed | +0.0294889 | 74 / 46 / 0 | +0.0294889 |
| global | +0.0265677 | 116 / 4 / 0 | +0.0265677 |
| alone | -0.0020995 | 41 / 79 / 0 | -0.0020995 |
| native | +0.4133678 | 120 / 0 / 0 | +0.4133678 |

### Gain by domain

| Comparator | English | Chinese | Math | QA |
| --- | ---: | ---: | ---: | ---: |
| recent | +0.0825386 | +0.0512277 | +0.0381867 | +0.0508018 |
| removed | +0.0833301 | +0.0517255 | +0.0386218 | +0.0513863 |
| exchange | +0.0833833 | +0.0517906 | +0.0386880 | +0.0514324 |
| rotate | +0.0834321 | +0.0518196 | +0.0387081 | +0.0510564 |
| pooled | +0.0406552 | +0.0184859 | +0.0174763 | +0.0216612 |
| fixed | +0.0470904 | +0.0233766 | +0.0203733 | +0.0271153 |
| global | +0.0267245 | +0.0234396 | +0.0288625 | +0.0272444 |
| alone | +0.0001295 | -0.0036079 | +0.0005183 | -0.0054380 |
| native | +0.3770253 | +0.4714027 | +0.3846787 | +0.4203645 |

### Mean negative log likelihood

| Reader | Overall | English | Chinese | Math | QA |
| --- | ---: | ---: | ---: | ---: | ---: |
| posterior | 3.2685040 | 3.5446187 | 4.4601951 | 2.7090268 | 2.3601754 |
| recent | 3.3241927 | 3.6271573 | 4.5114228 | 2.7472135 | 2.4109771 |
| removed | 3.3247699 | 3.6279488 | 4.5119205 | 2.7476486 | 2.4115617 |
| exchange | 3.3248275 | 3.6280019 | 4.5119856 | 2.7477148 | 2.4116077 |
| rotate | 3.3247580 | 3.6280508 | 4.5120146 | 2.7477348 | 2.4112317 |
| pooled | 3.2930736 | 3.5852739 | 4.4786809 | 2.7265030 | 2.3818365 |
| fixed | 3.2979929 | 3.5917091 | 4.4835717 | 2.7294001 | 2.3872907 |
| global | 3.2950717 | 3.5713431 | 4.4836347 | 2.7378892 | 2.3874198 |
| alone | 3.2664045 | 3.5447482 | 4.4565872 | 2.7095450 | 2.3547374 |
| native | 3.6818718 | 3.9216440 | 4.9315978 | 3.0937054 | 2.7805399 |

These constructed histories cannot establish performance on natural long documents, neural memory at this length or a speedup.
