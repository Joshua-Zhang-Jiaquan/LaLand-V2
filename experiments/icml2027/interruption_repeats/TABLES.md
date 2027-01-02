# Repeated text across a constructed interruption

This post-hoc analysis leaves the original interruption decisions unchanged. In each of 240 development histories, 22 same-domain distractors separate the opening from the final 4,096 tokens seen by F2 at step 11,778. The two splits condition on the frozen donor bank and do not provide independent replications. Gains are comparator minus posterior loss in nats per target. Positive values favor the posterior.

Each of the 256 scored positions belongs to one bin, based on the longest run through that position shared with the original 12,288-token opening. Runs stay inside the scored suffix. Zero means the token never occurs in the opening. These disjoint bins use observed targets and can include later tokens. They serve only to describe the scores after prediction. Each contribution divides the bin’s total gain by all scored positions, so each row sums to the overall gain before rounding. An empty bin contributes zero.

We average both directions of each reciprocal pair. Absolute gains at most 10⁻¹² count as ties. The “Top three” column gives the sum of the three largest positive pair gains divided by the full pair count. If fewer pairs gain, we use all positive pairs. The exclusion check removes both partners when either has a match of at least 32 tokens. The first sensitivity mean weights each surviving pair equally. The second weights domains equally and requires at least one surviving pair in every domain. A dash indicates an undefined mean.

## All 240 histories

14 of 240 histories contain a match of at least 32 tokens. This excludes 14 of 120 pairs. We retain 26 English, 29 Chinese, 27 math and 24 QA pairs.

| Comparator | Gain | Pair median | Positive / tied / negative | Top three | Remaining pairs | Equal domains |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| recent | +0.0556887 | +0.0126755 | 88 / 0 / 32 | +0.0206754 | +0.0327353 | +0.0326396 |
| removed | +0.0562659 | +0.0135547 | 97 / 0 / 23 | +0.0206418 | +0.0332896 | +0.0331974 |
| exchange | +0.0563236 | +0.0136384 | 101 / 0 / 19 | +0.0206426 | +0.0333469 | +0.0332543 |
| rotate | +0.0562540 | +0.0136629 | 118 / 0 / 2 | +0.0206435 | +0.0333848 | +0.0332929 |
| pooled | +0.0245696 | +0.0007018 | 66 / 0 / 54 | +0.0106521 | +0.0116363 | +0.0116276 |
| fixed | +0.0294889 | +0.0029988 | 74 / 0 / 46 | +0.0125741 | +0.0147451 | +0.0147492 |
| alone | -0.0020995 | -0.0053007 | 41 / 0 / 79 | +0.0007774 | -0.0016261 | -0.0016871 |

### Mean gain within each bin

| Comparator | 0 | 1 | 2–4 | 5–16 | 17–31 | ≥32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Targets | 8,542 | 13,013 | 25,574 | 11,250 | 1,429 | 1,632 |
| recent | -0.0180069 | -0.0216232 | +0.0147036 | +0.1590342 | +0.6043742 | +0.5072907 |
| removed | -0.0165634 | -0.0217319 | +0.0151607 | +0.1600644 | +0.6050754 | +0.5074533 |
| exchange | -0.0164743 | -0.0216906 | +0.0152104 | +0.1601351 | +0.6051522 | +0.5074924 |
| rotate | -0.0164396 | -0.0216710 | +0.0152474 | +0.1601942 | +0.6052595 | +0.5034564 |
| pooled | -0.0190486 | -0.0234179 | +0.0002031 | +0.0900328 | +0.3279366 | +0.3004429 |
| fixed | -0.0187132 | -0.0232894 | +0.0017685 | +0.1014056 | +0.3740154 | +0.3395853 |
| alone | +0.0195957 | +0.0178352 | -0.0045380 | -0.0315921 | -0.0338735 | -0.0052679 |

### Contribution to overall gain

| Comparator | 0 | 1 | 2–4 | 5–16 | 17–31 | ≥32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| recent | -0.0025035 | -0.0045798 | +0.0061203 | +0.0291200 | +0.0140568 | +0.0134749 |
| removed | -0.0023028 | -0.0046028 | +0.0063106 | +0.0293087 | +0.0140731 | +0.0134792 |
| exchange | -0.0022904 | -0.0045941 | +0.0063312 | +0.0293216 | +0.0140749 | +0.0134803 |
| rotate | -0.0022856 | -0.0045899 | +0.0063466 | +0.0293324 | +0.0140774 | +0.0133731 |
| pooled | -0.0026483 | -0.0049599 | +0.0000845 | +0.0164855 | +0.0076273 | +0.0079805 |
| fixed | -0.0026017 | -0.0049327 | +0.0007361 | +0.0185679 | +0.0086990 | +0.0090202 |
| alone | +0.0027244 | +0.0037775 | -0.0018889 | -0.0057847 | -0.0007878 | -0.0001399 |

## Split 0

5 of 120 histories contain a match of at least 32 tokens. This excludes 5 of 60 pairs. We retain 14 English, 15 Chinese, 14 math and 12 QA pairs.

| Comparator | Gain | Pair median | Positive / tied / negative | Top three | Remaining pairs | Equal domains |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| recent | +0.0476968 | +0.0095791 | 41 / 0 / 19 | +0.0309410 | +0.0208071 | +0.0209786 |
| removed | +0.0483315 | +0.0107549 | 47 / 0 / 13 | +0.0310073 | +0.0214023 | +0.0215653 |
| exchange | +0.0483886 | +0.0108485 | 49 / 0 / 11 | +0.0310103 | +0.0214606 | +0.0216228 |
| rotate | +0.0484299 | +0.0108701 | 60 / 0 / 0 | +0.0310134 | +0.0215006 | +0.0216640 |
| pooled | +0.0207062 | -0.0000003 | 30 / 0 / 30 | +0.0159812 | +0.0060208 | +0.0060300 |
| fixed | +0.0250353 | +0.0027659 | 35 / 0 / 25 | +0.0188331 | +0.0080078 | +0.0080413 |
| alone | -0.0001844 | -0.0032992 | 23 / 0 / 37 | +0.0011959 | +0.0000949 | +0.0001379 |

### Mean gain within each bin

| Comparator | 0 | 1 | 2–4 | 5–16 | 17–31 | ≥32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Targets | 4,574 | 6,729 | 12,728 | 5,686 | 496 | 507 |
| recent | -0.0191689 | -0.0174083 | +0.0176979 | +0.1088553 | +0.8032810 | +0.8430533 |
| removed | -0.0173818 | -0.0180314 | +0.0183919 | +0.1098198 | +0.8042428 | +0.8444783 |
| exchange | -0.0172760 | -0.0179894 | +0.0184344 | +0.1098817 | +0.8043443 | +0.8445664 |
| rotate | -0.0172238 | -0.0179656 | +0.0184668 | +0.1099497 | +0.8044716 | +0.8445784 |
| pooled | -0.0194301 | -0.0198207 | +0.0038985 | +0.0590066 | +0.4372695 | +0.5055725 |
| fixed | -0.0192654 | -0.0195722 | +0.0054400 | +0.0669571 | +0.4973997 | +0.5764058 |
| alone | +0.0172632 | +0.0190619 | -0.0038783 | -0.0248339 | -0.0394655 | -0.0054235 |

### Contribution to overall gain

| Comparator | 0 | 1 | 2–4 | 5–16 | 17–31 | ≥32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| recent | -0.0028541 | -0.0038132 | +0.0073327 | +0.0201482 | +0.0129696 | +0.0139137 |
| removed | -0.0025880 | -0.0039496 | +0.0076202 | +0.0203267 | +0.0129852 | +0.0139372 |
| exchange | -0.0025723 | -0.0039405 | +0.0076378 | +0.0203381 | +0.0129868 | +0.0139386 |
| rotate | -0.0025645 | -0.0039352 | +0.0076512 | +0.0203507 | +0.0129889 | +0.0139388 |
| pooled | -0.0028930 | -0.0043416 | +0.0016152 | +0.0109216 | +0.0070601 | +0.0083439 |
| fixed | -0.0028685 | -0.0042871 | +0.0022539 | +0.0123932 | +0.0080309 | +0.0095129 |
| alone | +0.0025704 | +0.0041754 | -0.0016069 | -0.0045965 | -0.0006372 | -0.0000895 |

## Split 1

9 of 120 histories contain a match of at least 32 tokens. This excludes 9 of 60 pairs. We retain 12 English, 14 Chinese, 13 math and 12 QA pairs.

| Comparator | Gain | Pair median | Positive / tied / negative | Top three | Remaining pairs | Equal domains |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| recent | +0.0636806 | +0.0139190 | 47 / 0 / 13 | +0.0245754 | +0.0455991 | +0.0451098 |
| removed | +0.0642003 | +0.0145143 | 50 / 0 / 10 | +0.0245294 | +0.0461092 | +0.0456239 |
| exchange | +0.0642585 | +0.0145353 | 52 / 0 / 8 | +0.0245324 | +0.0461655 | +0.0456798 |
| rotate | +0.0640781 | +0.0146115 | 58 / 0 / 2 | +0.0245335 | +0.0462010 | +0.0457158 |
| pooled | +0.0284330 | +0.0040657 | 36 / 0 / 24 | +0.0124592 | +0.0176922 | +0.0175711 |
| fixed | +0.0339425 | +0.0035572 | 39 / 0 / 21 | +0.0146098 | +0.0220107 | +0.0218749 |
| alone | -0.0040147 | -0.0068735 | 18 / 0 / 42 | +0.0013880 | -0.0034820 | -0.0035811 |

### Mean gain within each bin

| Comparator | 0 | 1 | 2–4 | 5–16 | 17–31 | ≥32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Targets | 3,968 | 6,284 | 12,846 | 5,564 | 933 | 1,125 |
| recent | -0.0166675 | -0.0261367 | +0.0117368 | +0.2103133 | +0.4986317 | +0.3559737 |
| removed | -0.0156200 | -0.0256945 | +0.0119592 | +0.2114106 | +0.4991943 | +0.3555673 |
| exchange | -0.0155502 | -0.0256538 | +0.0120161 | +0.2114905 | +0.4992581 | +0.3555844 |
| rotate | -0.0155355 | -0.0256388 | +0.0120576 | +0.2115404 | +0.4993546 | +0.3497240 |
| pooled | -0.0186088 | -0.0272698 | -0.0034584 | +0.1217394 | +0.2698132 | +0.2079978 |
| fixed | -0.0180768 | -0.0272698 | -0.0018694 | +0.1366095 | +0.3084221 | +0.2328582 |
| alone | +0.0222844 | +0.0165215 | -0.0051917 | -0.0384985 | -0.0309007 | -0.0051978 |

### Contribution to overall gain

| Comparator | 0 | 1 | 2–4 | 5–16 | 17–31 | ≥32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| recent | -0.0021529 | -0.0053465 | +0.0049079 | +0.0380919 | +0.0151440 | +0.0130361 |
| removed | -0.0020176 | -0.0052560 | +0.0050009 | +0.0382906 | +0.0151611 | +0.0130213 |
| exchange | -0.0020086 | -0.0052477 | +0.0050247 | +0.0383051 | +0.0151630 | +0.0130219 |
| rotate | -0.0020067 | -0.0052446 | +0.0050421 | +0.0383142 | +0.0151659 | +0.0128073 |
| pooled | -0.0024036 | -0.0055782 | -0.0014462 | +0.0220494 | +0.0081945 | +0.0076171 |
| fixed | -0.0023349 | -0.0055782 | -0.0007817 | +0.0247427 | +0.0093671 | +0.0085275 |
| alone | +0.0028784 | +0.0033796 | -0.0021710 | -0.0069728 | -0.0009385 | -0.0001903 |
