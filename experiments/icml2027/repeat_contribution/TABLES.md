# Where the sparse changes in language loss occur

F2, step 11,778, one training seed. All sparse paths use the same native 4K scores. Each contribution divides the signed sum by **all 61,440 targets**. Positive values favor the right policy. Read each margin separately. Totals include losses on misses.

[Decomposition](DESIGN.md) · [Parent comparison](../ordinary_backoff/TABLES.md)

## Native 4K minus Adaptive 4K

| Right policy group | Targets | Gain | Current | Carried |
|---|---:|---:|---:|---:|
| Total | 61,440 | +0.3264763 | +0.2748357 | +0.0516406 |
| Directly supported | 24,595 | +0.3787277 | +0.2983462 | +0.0803815 |
| gate / four | 14,580 | +0.2388961 | +0.2041980 | +0.0346982 |
| gate / short | 37,754 | +0.0875802 | +0.0706377 | +0.0169424 |
| gate / none | 9,106 | +0.0000000 | +0.0000000 | +0.0000000 |
| length / four plus | 10,418 | +0.2829211 | +0.2247526 | +0.0581685 |
| length / three | 2,941 | +0.0197357 | +0.0188168 | +0.0009189 |
| length / two | 4,753 | +0.0349809 | +0.0271872 | +0.0077937 |
| length / one | 6,483 | +0.0410900 | +0.0275896 | +0.0135004 |
| length / unsupported | 36,845 | -0.0522514 | -0.0235105 | -0.0287409 |
| distance / local 1–32 | 4,651 | +0.0182010 | +0.0133729 | +0.0048281 |
| distance / local 33–256 | 9,427 | +0.1480245 | +0.1112988 | +0.0367258 |
| distance / local 257+ | 10,517 | +0.2125022 | +0.1736745 | +0.0388277 |
| distance / earlier fragment | 0 | +0.0000000 | +0.0000000 | +0.0000000 |
| distance / missed | 27,744 | -0.0456597 | -0.0206000 | -0.0250598 |
| distance / absent | 9,101 | -0.0065917 | -0.0029106 | -0.0036811 |

| Domain | Gain | Supported | Unsupported | Earlier vote | Carried |
|---|---:|---:|---:|---:|---:|
| english | +0.2691656 | +0.3075277 | -0.0383621 | +0.0000000 | +0.0394883 |
| chinese | +0.3674790 | +0.4044381 | -0.0369591 | +0.0000000 | +0.0551812 |
| math | +0.3249276 | +0.3854754 | -0.0605478 | +0.0000000 | +0.0481336 |
| qa | +0.3443330 | +0.4174697 | -0.0731367 | +0.0000000 | +0.0637592 |

## Native 4K minus Adaptive 16K

| Right policy group | Targets | Gain | Current | Carried |
|---|---:|---:|---:|---:|
| Total | 61,440 | +0.3799268 | +0.3247856 | +0.0551411 |
| Directly supported | 27,130 | +0.4457192 | +0.3552817 | +0.0904375 |
| gate / four | 17,955 | +0.2896548 | +0.2498351 | +0.0398196 |
| gate / short | 38,418 | +0.0902720 | +0.0749505 | +0.0153215 |
| gate / none | 5,067 | +0.0000000 | +0.0000000 | +0.0000000 |
| length / four plus | 12,421 | +0.3471950 | +0.2771656 | +0.0700294 |
| length / three | 3,354 | +0.0228666 | +0.0218966 | +0.0009700 |
| length / two | 5,204 | +0.0380619 | +0.0301347 | +0.0079272 |
| length / one | 6,151 | +0.0375957 | +0.0260848 | +0.0115109 |
| length / unsupported | 34,310 | -0.0657925 | -0.0304961 | -0.0352964 |
| distance / local 1–32 | 4,233 | +0.0167167 | +0.0123386 | +0.0043781 |
| distance / local 33–256 | 8,762 | +0.1424638 | +0.1073282 | +0.0351356 |
| distance / local 257+ | 9,713 | +0.2001614 | +0.1631687 | +0.0369927 |
| distance / earlier fragment | 4,422 | +0.0863774 | +0.0724463 | +0.0139311 |
| distance / missed | 29,244 | -0.0612785 | -0.0284555 | -0.0328230 |
| distance / absent | 5,066 | -0.0045139 | -0.0020405 | -0.0024734 |

| Domain | Gain | Supported | Unsupported | Earlier vote | Carried |
|---|---:|---:|---:|---:|---:|
| english | +0.3499269 | +0.3973423 | -0.0474154 | +0.1091940 | +0.0498445 |
| chinese | +0.4130225 | +0.4589665 | -0.0459439 | +0.0688879 | +0.0569968 |
| math | +0.3648149 | +0.4370576 | -0.0722428 | +0.0680972 | +0.0516727 |
| qa | +0.3919428 | +0.4895105 | -0.0975678 | +0.0993305 | +0.0620505 |

## Keyed 4K minus Adaptive 4K

| Right policy group | Targets | Gain | Current | Carried |
|---|---:|---:|---:|---:|
| Total | 61,440 | +0.0875802 | +0.0706377 | +0.0169424 |
| Directly supported | 24,595 | +0.0958066 | +0.0735936 | +0.0222130 |
| gate / four | 14,580 | +0.0000000 | +0.0000000 | +0.0000000 |
| gate / short | 37,754 | +0.0875802 | +0.0706377 | +0.0169424 |
| gate / none | 9,106 | +0.0000000 | +0.0000000 | +0.0000000 |
| length / four plus | 10,418 | +0.0000000 | +0.0000000 | +0.0000000 |
| length / three | 2,941 | +0.0197357 | +0.0188168 | +0.0009189 |
| length / two | 4,753 | +0.0349809 | +0.0271872 | +0.0077937 |
| length / one | 6,483 | +0.0410900 | +0.0275896 | +0.0135004 |
| length / unsupported | 36,845 | -0.0082264 | -0.0029559 | -0.0052706 |
| distance / local 1–32 | 4,651 | +0.0087168 | +0.0061446 | +0.0025722 |
| distance / local 33–256 | 9,427 | +0.0451152 | +0.0330254 | +0.0120898 |
| distance / local 257+ | 10,517 | +0.0419746 | +0.0344236 | +0.0075509 |
| distance / earlier fragment | 0 | +0.0000000 | +0.0000000 | +0.0000000 |
| distance / missed | 27,744 | -0.0062012 | -0.0022331 | -0.0039681 |
| distance / absent | 9,101 | -0.0020252 | -0.0007227 | -0.0013025 |

| Domain | Gain | Supported | Unsupported | Earlier vote | Carried |
|---|---:|---:|---:|---:|---:|
| english | +0.0820838 | +0.0912142 | -0.0091303 | +0.0000000 | +0.0150075 |
| chinese | +0.1126503 | +0.1221878 | -0.0095375 | +0.0000000 | +0.0231828 |
| math | +0.0765724 | +0.0840665 | -0.0074941 | +0.0000000 | +0.0133713 |
| qa | +0.0790141 | +0.0857580 | -0.0067438 | +0.0000000 | +0.0162081 |

## Adaptive 4K minus Adaptive 16K

| Right policy group | Targets | Gain | Current | Carried |
|---|---:|---:|---:|---:|
| Total | 61,440 | +0.0534505 | +0.0488681 | +0.0045823 |
| Directly supported | 27,130 | +0.0737304 | +0.0659702 | +0.0077602 |
| gate / four | 17,955 | +0.0426693 | +0.0383930 | +0.0042763 |
| gate / short | 38,418 | +0.0107812 | +0.0104752 | +0.0003060 |
| gate / none | 5,067 | +0.0000000 | +0.0000000 | +0.0000000 |
| length / four plus | 12,421 | +0.0618991 | +0.0542422 | +0.0076569 |
| length / three | 3,354 | +0.0037322 | +0.0025310 | +0.0012012 |
| length / two | 5,204 | +0.0056964 | +0.0051339 | +0.0005625 |
| length / one | 6,151 | +0.0024027 | +0.0040630 | -0.0016603 |
| length / unsupported | 34,310 | -0.0202800 | -0.0171020 | -0.0031779 |
| distance / local 1–32 | 4,233 | -0.0003589 | -0.0003335 | -0.0000254 |
| distance / local 33–256 | 8,762 | -0.0009936 | -0.0005985 | -0.0003951 |
| distance / local 257+ | 9,713 | -0.0020839 | -0.0020891 | +0.0000052 |
| distance / earlier fragment | 4,422 | +0.0771669 | +0.0689914 | +0.0081755 |
| distance / missed | 29,244 | -0.0192667 | -0.0162408 | -0.0030259 |
| distance / absent | 5,066 | -0.0010132 | -0.0008612 | -0.0001520 |
| support / both | 24,021 | +0.0129795 | +0.0109407 | +0.0020388 |
| support / intact only | 3,109 | +0.0607509 | +0.0550294 | +0.0057215 |
| support / control only | 574 | -0.0091052 | -0.0083020 | -0.0008033 |
| support / neither | 33,736 | -0.0111747 | -0.0088001 | -0.0023747 |
| inputs / same | 37,578 | -0.0007122 | +0.0000000 | -0.0007122 |
| inputs / changed | 23,862 | +0.0541627 | +0.0488681 | +0.0052945 |

| Domain | Gain | Supported | Unsupported | Earlier vote | Carried |
|---|---:|---:|---:|---:|---:|
| english | +0.0807613 | +0.0956864 | -0.0149251 | +0.0991774 | +0.0115598 |
| chinese | +0.0455435 | +0.0598677 | -0.0143242 | +0.0650040 | +0.0014004 |
| math | +0.0398873 | +0.0584771 | -0.0185898 | +0.0613006 | +0.0031378 |
| qa | +0.0476097 | +0.0808905 | -0.0332807 | +0.0831855 | +0.0022313 |

## Exchanged 16K minus Adaptive 16K

| Right policy group | Targets | Gain | Current | Carried |
|---|---:|---:|---:|---:|
| Total | 61,440 | +0.0561796 | +0.0515734 | +0.0046063 |
| Directly supported | 27,130 | +0.0760223 | +0.0677724 | +0.0082498 |
| gate / four | 17,955 | +0.0432009 | +0.0390193 | +0.0041816 |
| gate / short | 38,418 | +0.0129098 | +0.0124852 | +0.0004246 |
| gate / none | 5,067 | +0.0000689 | +0.0000689 | +0.0000000 |
| length / four plus | 12,421 | +0.0624117 | +0.0545341 | +0.0078776 |
| length / three | 3,354 | +0.0039051 | +0.0028190 | +0.0010861 |
| length / two | 5,204 | +0.0062622 | +0.0056844 | +0.0005777 |
| length / one | 6,151 | +0.0034434 | +0.0047349 | -0.0012915 |
| length / unsupported | 34,310 | -0.0198427 | -0.0161991 | -0.0036436 |
| distance / local 1–32 | 4,233 | -0.0001724 | -0.0002129 | +0.0000405 |
| distance / local 33–256 | 8,762 | -0.0002253 | -0.0000208 | -0.0002045 |
| distance / local 257+ | 9,713 | -0.0009167 | -0.0011001 | +0.0001834 |
| distance / earlier fragment | 4,422 | +0.0773367 | +0.0691062 | +0.0082305 |
| distance / missed | 29,244 | -0.0189030 | -0.0154567 | -0.0034463 |
| distance / absent | 5,066 | -0.0009396 | -0.0007424 | -0.0001973 |
| support / both | 24,140 | +0.0150060 | +0.0124482 | +0.0025577 |
| support / intact only | 2,990 | +0.0610163 | +0.0553242 | +0.0056921 |
| support / control only | 848 | -0.0095348 | -0.0086821 | -0.0008526 |
| support / neither | 33,462 | -0.0103079 | -0.0075169 | -0.0027909 |
| inputs / same | 35,710 | -0.0006014 | +0.0000000 | -0.0006014 |
| inputs / changed | 25,730 | +0.0567810 | +0.0515734 | +0.0052077 |

| Domain | Gain | Supported | Unsupported | Earlier vote | Carried |
|---|---:|---:|---:|---:|---:|
| english | +0.0836039 | +0.0979585 | -0.0143546 | +0.0995450 | +0.0110005 |
| chinese | +0.0485815 | +0.0626155 | -0.0140340 | +0.0650409 | +0.0013756 |
| math | +0.0428899 | +0.0609782 | -0.0180883 | +0.0613300 | +0.0034155 |
| qa | +0.0496431 | +0.0825370 | -0.0328938 | +0.0834308 | +0.0026333 |

The first tables use all targets. Domain rows divide by the 15,360 targets in that domain. Supported plus unsupported equals gain. Earlier vote is part of supported. Carried spans both groups.

Current holds the reference state fixed at the same step. Native comparisons use initial sparse states. The short-key comparison uses fixed short priors. Carried includes interactions with the current lookups.

Length uses the longest voting key for the observed target. Distance uses its newest voting successor. Earlier means before the local crop. Missed means present in the prefix without a direct vote. Absent means unseen in the visible prefix. The support margin compares each control with intact 16K. Matching inputs compare the same winning positions and IDs or the same empirical distributions for shorter keys.

These are outcome-defined descriptions on familiar development texts. No additional hypothesis test was run. This accounting cannot establish neural copying, distant reasoning or behavior beyond 16K.
