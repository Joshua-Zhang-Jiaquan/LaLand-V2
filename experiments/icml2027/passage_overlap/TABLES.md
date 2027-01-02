# Adding passage lookup to stronger readers

All three systems predict the last 256 tokens on the same 64 shifted development histories. C4_16 is calibrated phrase copy. RL also uses contextual evidence in the 4K neural window. RA adds keys from the older 12,288 positions. Pooled counts use the 48 eligible value halves. Bag counts use the complete opening.

An affirmative selection decision requires at least 0.002 nats gain over the given base and a positive simultaneous lower limit against the base, rotation and both count controls. Exclusion means the upper bound is below 0.002. The retention tolerance for stopping is 0.002. The work check requires skipping at least one quarter of the lookups.

| Base | Selection | Excluded | Retention | Work | Advance stop |
| --- | ---: | ---: | ---: | ---: | ---: |
| C4_16 | No | No | No | Yes | No |
| RL | No | No | Yes | Yes | No |
| RA | No | Yes | Yes | Yes | No |

## Paired loss differences

Positive differences in nats per target favor the right arm. The two difference rows subtract the latter base-to-selection gain from the former gain. All 17 comparisons share 20,000 stratified draws of whole histories. A dagger marks a zero-scale comparison. Wins require a gain above 10⁻¹² and losses a gain below −10⁻¹².

| Comparison | Gain | Joint 95% | Pointwise 95% | Wins / ties / losses |
| --- | ---: | ---: | ---: | ---: |
| C4_16 / base − select | +0.0099780 | [-0.0000696, +0.0200255] | [+0.0036793, +0.0173112] | 25 / 0 / 39 |
| C4_16 / rotate − select | +0.0031376 | [-0.0043717, +0.0106469] | [-0.0012468, +0.0089214] | 36 / 0 / 28 |
| C4_16 / pool − select | -0.0049445 | [-0.0132319, +0.0033430] | [-0.0106895, +0.0006026] | 23 / 0 / 41 |
| C4_16 / bag − select | -0.0058227 | [-0.0146161, +0.0029706] | [-0.0119776, +0.0000789] | 19 / 0 / 45 |
| C4_16 / select − stop | -0.0032238 | [-0.0079703, +0.0015227] | [-0.0069650, -0.0006424] | 27 / 19 / 18 |
| RL / base − select | -0.0011834 | [-0.0053733, +0.0030064] | [-0.0034395, +0.0021396] | 6 / 0 / 58 |
| RL / rotate − select | +0.0008311 | [-0.0035263, +0.0051886] | [-0.0016116, +0.0042234] | 32 / 0 / 32 |
| RL / pool − select | -0.0002456 | [-0.0040372, +0.0035459] | [-0.0024547, +0.0026930] | 20 / 0 / 44 |
| RL / bag − select | -0.0001778 | [-0.0042757, +0.0039201] | [-0.0025076, +0.0030235] | 14 / 0 / 50 |
| RL / select − stop | +0.0003965 | [-0.0009254, +0.0017184] | [-0.0006213, +0.0011645] | 51 / 4 / 9 |
| RA / base − select | -0.0035133 | [-0.0046544, -0.0023722] | [-0.0041837, -0.0026360] | 4 / 0 / 60 |
| RA / rotate − select | -0.0001685 | [-0.0012763, +0.0009393] | [-0.0009733, +0.0005417] | 35 / 0 / 29 |
| RA / pool − select | -0.0002271 | [-0.0012651, +0.0008109] | [-0.0009602, +0.0004638] | 27 / 0 / 37 |
| RA / bag − select | -0.0001708 | [-0.0011838, +0.0008421] | [-0.0008748, +0.0005122] | 25 / 0 / 39 |
| RA / select − stop | +0.0012907 | [+0.0007402, +0.0018412] | [+0.0008644, +0.0016087] | 57 / 3 / 4 |
| difference / C4_16 − RL | +0.0111614 | [+0.0031797, +0.0191430] | [+0.0062086, +0.0170753] | 51 / 0 / 13 |
| difference / RL − RA | +0.0023299 | [-0.0012339, +0.0058936] | [+0.0006565, +0.0051214] | 58 / 0 / 6 |

## Gains by domain

| Comparison | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: |
| C4_16 / base − select | +0.0054087 | +0.0250663 | +0.0020392 | +0.0073976 |
| C4_16 / rotate − select | -0.0009512 | +0.0125657 | -0.0003745 | +0.0013105 |
| C4_16 / pool − select | -0.0089544 | +0.0023726 | -0.0097519 | -0.0034442 |
| C4_16 / bag − select | -0.0092705 | +0.0005684 | -0.0104962 | -0.0040927 |
| C4_16 / select − stop | -0.0010742 | -0.0071746 | +0.0002386 | -0.0048849 |
| RL / base − select | -0.0031506 | +0.0056973 | -0.0032333 | -0.0040472 |
| RL / rotate − select | -0.0006545 | +0.0049025 | -0.0005426 | -0.0003808 |
| RL / pool − select | -0.0022233 | +0.0022150 | -0.0007903 | -0.0001839 |
| RL / bag − select | -0.0021557 | +0.0028222 | -0.0010438 | -0.0003340 |
| RL / select − stop | +0.0005434 | -0.0008504 | +0.0005394 | +0.0013536 |
| RA / base − select | -0.0041233 | -0.0014615 | -0.0041709 | -0.0042974 |
| RA / rotate − select | -0.0007856 | +0.0002787 | -0.0001842 | +0.0000173 |
| RA / pool − select | -0.0013618 | +0.0006780 | -0.0002226 | -0.0000019 |
| RA / bag − select | -0.0012671 | +0.0008216 | -0.0002209 | -0.0000170 |
| RA / select − stop | +0.0014290 | +0.0006474 | +0.0014775 | +0.0016090 |
| difference / C4_16 − RL | +0.0085593 | +0.0193690 | +0.0052725 | +0.0114448 |
| difference / RL − RA | +0.0009727 | +0.0071589 | +0.0009377 | +0.0002503 |

## Mean losses in nats

| Base | Arm | Overall | English | Chinese | math | QA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C4_16 | base | 3.0349844 | 3.4406133 | 3.6431234 | 2.6651886 | 2.3910124 |
| C4_16 | select | 3.0250064 | 3.4352046 | 3.6180570 | 2.6631494 | 2.3836148 |
| C4_16 | rotate | 3.0281440 | 3.4342534 | 3.6306227 | 2.6627749 | 2.3849252 |
| C4_16 | pool | 3.0200620 | 3.4262502 | 3.6204296 | 2.6533975 | 2.3801706 |
| C4_16 | bag | 3.0191837 | 3.4259341 | 3.6186255 | 2.6526532 | 2.3795221 |
| C4_16 | stop | 3.0282302 | 3.4362788 | 3.6252316 | 2.6629108 | 2.3884997 |
| RL | base | 2.7782805 | 3.2647097 | 3.3958629 | 2.4288616 | 2.0236878 |
| RL | select | 2.7794639 | 3.2678603 | 3.3901656 | 2.4320948 | 2.0277350 |
| RL | rotate | 2.7802951 | 3.2672058 | 3.3950681 | 2.4315522 | 2.0273541 |
| RL | pool | 2.7792183 | 3.2656370 | 3.3923805 | 2.4313045 | 2.0275510 |
| RL | bag | 2.7792861 | 3.2657046 | 3.3929878 | 2.4310510 | 2.0274010 |
| RL | stop | 2.7790674 | 3.2673169 | 3.3910160 | 2.4315554 | 2.0263813 |
| RA | base | 2.6376655 | 3.1199646 | 3.2081150 | 2.3190791 | 1.9035033 |
| RA | select | 2.6411788 | 3.1240879 | 3.2095765 | 2.3232500 | 1.9078007 |
| RA | rotate | 2.6410103 | 3.1233022 | 3.2098553 | 2.3230657 | 1.9078180 |
| RA | pool | 2.6409517 | 3.1227261 | 3.2102546 | 2.3230273 | 1.9077988 |
| RA | bag | 2.6410079 | 3.1228208 | 3.2103982 | 2.3230291 | 1.9077837 |
| RA | stop | 2.6398881 | 3.1226589 | 3.2089291 | 2.3217725 | 1.9061917 |

## Contributions to the change from base to select

Divide each gain sum by all 16,384 targets. The groups depend on the last occurrence in the accepted prefix. They never affect ranking.

| Occurrence group | Targets | C4_16 | RL | RA |
| --- | ---: | ---: | ---: | ---: |
| inside | 14174 | +0.0089770 | -0.0035136 | -0.0030084 |
| boundary | 24 | +0.0000410 | +0.0000506 | -0.0000072 |
| far | 946 | +0.0021605 | +0.0030776 | +0.0001378 |
| unseen | 1240 | -0.0012005 | -0.0007980 | -0.0006355 |

## Additional retrieval work

Each full pass and the corresponding stopped pass use the same index of 2,505,276 array bytes per history. The fixed count controls need no query. Storage excludes the base reader and workspace.

| Schedule | Lookups | Blocks | Value tokens | Skipped |
| --- | ---: | ---: | ---: | ---: |
| Full | 16,384 | 65,536 | 8,388,608 | 0.00% |
| C4_16 stop | 7,938 | 31,752 | 4,064,256 | 51.55% |
| RL stop | 5,034 | 20,136 | 2,577,408 | 69.27% |
| RA stop | 4,397 | 17,588 | 2,251,264 | 73.16% |

The maximum absolute difference in the independent interval calculation was 1.33e-15. The largest discrepancy from direct likelihood products was 1.82e-14 nats.

These are retrospective development comparisons. There are no new greedy accuracies, deployment timings or long-distance claims.
