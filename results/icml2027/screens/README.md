# Matched 16K development screens

The [frozen S17 reader comparison](SHARED.md) tests one shared page pair. Its 363/512 outcome uses a post hoc ID reader and has no role in the training leaderboard.

24 verified component and control runs after the six [objective runs](../objective/README.md). Each consumed 268,435,456 positions at seed 42. Combined scheduling cost for the rows below was 52.451 H100-hours. These comparisons hold positions fixed. Training time, teacher cost, supervision and decoding can differ. All screens are exploratory. No confirmation or benchmark cases enter this table.

The [first state comparison](STATE.md) tracks equal exposure and the initial clock crossing. The [routing interventions](CONDITIONAL.md) reuse three frozen readers. S23 and S24 alone use the [teacher placement adapter](../../../experiments/icml2027/ops/LATENT.md). Every screen has a fixed source, data and checkpoint identity. The comparisons share the seed and data order. Modules initialized after an architectural change can draw different initial weights.

## Language and answers

The text panel scores identical 256-token suffixes in 256 documents across four domains. NLL is in natural units per token. Positive 4K minus 16K favors longer context. Linked NLL scores 1,999 answer tokens with the correct preceding tokens available. Exact requires free generation of each whole answer before showing any correct answer tokens.

| Run | 4K NLL | 16K NLL | 4K − 16K | Bits/byte | Linked NLL | Exact of 512 |
|---|---:|---:|---:|---:|---:|---:|
| [07-evidence](s07-evidence-s42.json) | 7.5751 | 7.5768 | -0.0018 | 2.9176 | 7.1712 | 0 |
| [08-pointer](s08-pointer-s42.json) | 7.3526 | 7.4289 | -0.0763 | 2.8606 | 6.8914 | 0 |
| [09-forget](s09-forget-s42.json) | 7.4848 | 7.6144 | -0.1296 | 2.9320 | 6.9524 | 0 |
| [10-write](s10-write-s42.json) | 7.3159 | 7.4041 | -0.0882 | 2.8511 | 6.8658 | 0 |
| [11-gated](s11-gated-s42.json) | 7.3310 | 7.4167 | -0.0857 | 2.8559 | 6.8417 | 0 |
| [12-add-unadjusted](s12-add-unadjusted-s42.json) | 7.6825 | 7.7472 | -0.0647 | 2.9831 | 7.5855 | 0 |
| [13-gated-unadjusted](s13-gated-unadjusted-s42.json) | 7.3659 | 7.4455 | -0.0796 | 2.8670 | 6.8906 | 0 |
| [14-index](s14-index-s42.json) | 7.1731 | 7.2916 | -0.1185 | 2.8077 | 6.7480 | 0 |
| [17-lexical](s17-lexical-s42.json) | 7.0627 | 7.0744 | -0.0117 | 2.7241 | 3.0222 | 235 |
| [21-local](s21-local-s42.json) | 7.0155 | 7.0249 | -0.0095 | 2.7050 | 2.9575 | 242 |
| [22-persistent](s22-persistent-s42.json) | 7.0258 | 7.0363 | -0.0106 | 2.7094 | 2.9748 | 245 |
| [23-latent](s23-latent-s42.json) | 7.0506 | 7.0571 | -0.0065 | 2.7174 | 2.9777 | 238 |
| [24-latent-persistent](s24-latent-persistent-s42.json) | 7.0315 | 7.0380 | -0.0066 | 2.7101 | 2.9969 | 229 |
| [25-hl-ar](s25-hl-ar-s42.json) | 6.9663 | 6.9662 | +0.0001 | 2.6824 | 3.0373 | 242 |
| [26-hl-ar-loop](s26-hl-ar-loop-s42.json) | 6.9417 | 6.9548 | -0.0131 | 2.6780 | 3.0015 | 236 |
| [27-flat](s27-flat-s42.json) | 6.9517 | 6.9757 | -0.0241 | 2.6861 | 3.0760 | 217 |
| [28-flat-loop](s28-flat-loop-s42.json) | 6.9462 | 6.9672 | -0.0211 | 2.6828 | 3.0705 | 221 |
| [29-flat-ar](s29-flat-ar-s42.json) | 6.6571 | 6.6824 | -0.0253 | 2.5731 | 3.1033 | 221 |
| [30-flat-ar-loop](s30-flat-ar-loop-s42.json) | 6.5917 | 6.6271 | -0.0354 | 2.5519 | 3.0921 | 219 |
| [31-one](s31-one-s42.json) | 7.0509 | 7.0639 | -0.0130 | 2.7200 | 2.9621 | 243 |
| [32-four](s32-four-s42.json) | 7.0375 | 7.0478 | -0.0103 | 2.7139 | 2.9836 | 240 |
| [33-untied](s33-untied-s42.json) | 7.0571 | 7.0671 | -0.0100 | 2.7213 | 3.0172 | 232 |
| [34-dense](s34-dense-s42.json) | 6.5831 | 6.6297 | -0.0466 | 2.5528 | 6.6934 | 0 |
| [35-window](s35-window-s42.json) | 6.0480 | 6.0480 | +0.0000 | 2.3289 | 6.5347 | 0 |

## Retrieval and generation

The first column of counts requires all evidence pages for a question. Each of the next four columns counts exact answers out of 128. The last two columns use separate English and Chinese single-key probes with 20 questions per language. Net is exact minus exact with evidence removed. A dash means that an explicit route or a subtraction counter is unavailable.

| Slot | All pages of 512 | Span | Update | Math | Related | Regions EN / ZH | Net EN / ZH |
|---|---:|---:|---:|---:|---:|---:|---:|
| 07 | 2 | 0 | 0 | 0 | 0 | 0 / 1 | 0 / 0 |
| 08 | 2 | 0 | 0 | 0 | 0 | 0 / 1 | 0 / 0 |
| 09 | 1 | 0 | 0 | 0 | 0 | 1 / 1 | 0 / 0 |
| 10 | 2 | 0 | 0 | 0 | 0 | 1 / 1 | 0 / 0 |
| 11 | 8 | 0 | 0 | 0 | 0 | 0 / 4 | 0 / 0 |
| 12 | 0 | 0 | 0 | 0 | 0 | 2 / 2 | 0 / 0 |
| 13 | 4 | 0 | 0 | 0 | 0 | 0 / 2 | 0 / 0 |
| 14 | 5 | 0 | 0 | 0 | 0 | 0 / 2 | 0 / 0 |
| 17 | 359 | 122 | 113 | 0 | 0 | 20 / 20 | 1 / 3 |
| 21 | 359 | 123 | 119 | 0 | 0 | 20 / 20 | 2 / 4 |
| 22 | 359 | 124 | 121 | 0 | 0 | 20 / 20 | 4 / 5 |
| 23 | 359 | 122 | 116 | 0 | 0 | 20 / 20 | 1 / 2 |
| 24 | 359 | 121 | 108 | 0 | 0 | 20 / 20 | 1 / 5 |
| 25 | 359 | 121 | 121 | 0 | 0 | 20 / 20 | 4 / 2 |
| 26 | 359 | 121 | 115 | 0 | 0 | 20 / 20 | 1 / 5 |
| 27 | 359 | 123 | 94 | 0 | 0 | 20 / 20 | 3 / 8 |
| 28 | 359 | 123 | 98 | 0 | 0 | 20 / 20 | 4 / 7 |
| 29 | 359 | 123 | 98 | 0 | 0 | 20 / 20 | 0 / 7 |
| 30 | 359 | 122 | 97 | 0 | 0 | 20 / 20 | 0 / 6 |
| 31 | 359 | 122 | 121 | 0 | 0 | 20 / 20 | 3 / 4 |
| 32 | 359 | 121 | 119 | 0 | 0 | 20 / 20 | 1 / 3 |
| 33 | 359 | 121 | 111 | 0 | 0 | 20 / 20 | 1 / 4 |
| 34 | — | 0 | 0 | 0 | 0 | — / — | 0 / 0 |
| 35 | — | 0 | 0 | 0 | 0 | — / — | 0 / 0 |

## Paired changes

The left slot minus the right slot measures each contrast. Lower NLL and higher exact are favorable. Intervals are the middle 95% of 10,000 paired document bootstrap draws stratified by domain or language and task. The 512 questions share 32 documents. These intervals describe variation within this panel, with a single seed and no multiplicity correction. When all trials fail, the bootstrap cannot quantify uncertainty about future successes. See the [registered comparisons](../../../experiments/icml2027/campaign/README.md) and [full estimates](paired.json).

| Slots | Text NLL at 16K | Linked NLL | Linked exact in percentage points |
|---|---:|---:|---:|
| 08-07 | -0.1479 [-0.1960, -0.1063] | -0.2798 [-0.3660, -0.1666] | +0.0000 [+0.0000, +0.0000] |
| 09-08 | +0.1854 [+0.1479, +0.2262] | +0.0610 [+0.0170, +0.1057] | +0.0000 [+0.0000, +0.0000] |
| 10-08 | -0.0248 [-0.0435, -0.0061] | -0.0257 [-0.0699, +0.0201] | +0.0000 [+0.0000, +0.0000] |
| 11-08 | -0.0123 [-0.0308, +0.0067] | -0.0497 [-0.0888, -0.0141] | +0.0000 [+0.0000, +0.0000] |
| 11-09 | -0.1977 [-0.2314, -0.1665] | -0.1107 [-0.1525, -0.0687] | +0.0000 [+0.0000, +0.0000] |
| 11-10 | +0.0125 [-0.0069, +0.0329] | -0.0241 [-0.0667, +0.0153] | +0.0000 [+0.0000, +0.0000] |
| 12-08 | +0.3182 [+0.2705, +0.3682] | +0.6940 [+0.6493, +0.7389] | +0.0000 [+0.0000, +0.0000] |
| 13-11 | +0.0288 [-0.0013, +0.0543] | +0.0489 [+0.0059, +0.0945] | +0.0000 [+0.0000, +0.0000] |
| 13-12 | -0.3017 [-0.3568, -0.2523] | -0.6949 [-0.7336, -0.6565] | +0.0000 [+0.0000, +0.0000] |
| 14-08 | -0.1373 [-0.1653, -0.1094] | -0.1434 [-0.1935, -0.0942] | +0.0000 [+0.0000, +0.0000] |
| 17-08 | -0.3545 [-0.3986, -0.3116] | -3.8692 [-4.1318, -3.6030] | +45.8984 [+43.7451, +47.8516] |
| 17-14 | -0.2172 [-0.2624, -0.1761] | -3.7258 [-3.9976, -3.4520] | +45.8984 [+43.7451, +47.8516] |
| 17-34 | +0.4447 [+0.3325, +0.5462] | -3.6712 [-3.9380, -3.3942] | +45.8984 [+43.7451, +47.8516] |
| 17-35 | +1.0264 [+0.9336, +1.1076] | -3.5125 [-3.7806, -3.2282] | +45.8984 [+43.7451, +47.8516] |
| 21-17 | -0.0495 [-0.0587, -0.0400] | -0.0648 [-0.0857, -0.0440] | +1.3672 [+0.5859, +2.1484] |
| 21-34 | +0.3953 [+0.2866, +0.4935] | -3.7359 [-4.0073, -3.4519] | +47.2656 [+44.9219, +49.2188] |
| 21-35 | +0.9769 [+0.8877, +1.0554] | -3.5773 [-3.8506, -3.2872] | +47.2656 [+44.9219, +49.2188] |
| 22-21 | +0.0114 [+0.0039, +0.0188] | +0.0174 [-0.0166, +0.0511] | +0.5859 [+0.0000, +1.3672] |
| 23-21 | +0.0322 [+0.0230, +0.0409] | +0.0203 [-0.0129, +0.0539] | -0.7812 [-1.7578, +0.1953] |
| 24-22 | +0.0017 [-0.0054, +0.0086] | +0.0221 [-0.0089, +0.0517] | -3.1250 [-4.4922, -1.7578] |
| 24-23 | -0.0191 [-0.0271, -0.0112] | +0.0191 [-0.0028, +0.0388] | -1.7578 [-2.7344, -0.5859] |
| 25-17 | -0.1082 [-0.1251, -0.0905] | +0.0151 [-0.0242, +0.0541] | +1.3672 [+0.3906, +2.3438] |
| 26-21 | -0.0702 [-0.0841, -0.0558] | +0.0440 [+0.0041, +0.0901] | -1.1719 [-1.9531, -0.3906] |
| 26-25 | -0.0114 [-0.0221, -0.0007] | -0.0359 [-0.0727, +0.0012] | -1.1719 [-2.1484, -0.3906] |
| 27-17 | -0.0987 [-0.1169, -0.0818] | +0.0538 [+0.0259, +0.0861] | -3.5156 [-5.2734, -1.9531] |
| 28-21 | -0.0577 [-0.0771, -0.0400] | +0.1131 [+0.0774, +0.1524] | -4.1016 [-5.6641, -2.7344] |
| 28-27 | -0.0085 [-0.0119, -0.0050] | -0.0055 [-0.0169, +0.0062] | +0.7812 [+0.0000, +1.5625] |
| 29-25 | -0.2838 [-0.3085, -0.2594] | +0.0660 [+0.0131, +0.1168] | -4.1016 [-5.2734, -2.9297] |
| 29-27 | -0.2933 [-0.3151, -0.2708] | +0.0273 [-0.0051, +0.0619] | +0.7812 [-0.1953, +1.7578] |
| 30-26 | -0.3277 [-0.3506, -0.3048] | +0.0906 [+0.0368, +0.1399] | -3.3203 [-4.6875, -2.1484] |
| 30-28 | -0.3401 [-0.3662, -0.3138] | +0.0216 [-0.0073, +0.0511] | -0.3906 [-0.9766, +0.0000] |
| 30-29 | -0.0553 [-0.0684, -0.0417] | -0.0112 [-0.0540, +0.0283] | -0.3906 [-0.9766, +0.0000] |
| 31-21 | +0.0389 [+0.0293, +0.0481] | +0.0046 [-0.0293, +0.0402] | +0.1953 [-0.3906, +0.9766] |
| 32-21 | +0.0229 [+0.0149, +0.0305] | +0.0262 [-0.0013, +0.0577] | -0.3906 [-0.9766, +0.1953] |
| 33-21 | +0.0421 [+0.0346, +0.0496] | +0.0598 [+0.0226, +0.0983] | -1.9531 [-3.3203, -0.3906] |

## Eight-H100 profiles

Rates cover 100 synchronized updates after 20 warmups. The matrix estimate applies the sampled update's operator counts to that window and includes replay. GPU busy measures time with running kernels. Board use averages telemetry over time and GPUs. Flags count suspect sampled background coordinates. The final column includes startup, development and checkpoint time within each successful job. It excludes the separate teacher preparation and subsequent scoring jobs.

| Slot | Params M | Positions/s | GPU busy | GiB/card | Board use | Matrix TFLOP/s/card | Flags | H100-hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 07 | 199.64 | 416,551 | 98.64% | 72.35 | 90.84% | 61.4 | 0 | 1.951 |
| 08 | 199.69 | 416,769 | 98.30% | 72.35 | 90.84% | 61.4 | 0 | 1.951 |
| 09 | 199.85 | 412,664 | 99.00% | 72.55 | 91.09% | 60.9 | 0 | 1.944 |
| 10 | 199.85 | 411,781 | 98.38% | 71.96 | 90.35% | 60.8 | 0 | 1.978 |
| 11 | 200.02 | 414,081 | 98.53% | 71.85 | 90.21% | 61.3 | 0 | 1.964 |
| 12 | 199.69 | 420,482 | 99.06% | 72.35 | 90.84% | 62.0 | 0 | 1.904 |
| 13 | 200.02 | 414,940 | 98.58% | 71.87 | 90.24% | 61.4 | 0 | 1.940 |
| 14 | 199.69 | 418,157 | 99.13% | 72.35 | 90.84% | 61.7 | 0 | 1.947 |
| 17 | 199.69 | 421,739 | 99.36% | 72.35 | 90.84% | 62.2 | 0 | 1.938 |
| 21 | 200.20 | 410,460 | 98.37% | 72.14 | 90.57% | 61.0 | 0 | 1.991 |
| 22 | 200.30 | 411,112 | 98.27% | 72.11 | 90.53% | 61.1 | 0 | 2.000 |
| 23 | 200.20 | 348,682 | 99.09% | 72.51 | 91.04% | 61.0 | 0 | 2.289 |
| 24 | 200.30 | 348,930 | 99.31% | 72.52 | 91.05% | 61.0 | 0 | 2.491 |
| 25 | 199.69 | 366,933 | 99.34% | 72.66 | 91.23% | 60.6 | 0 | 2.047 |
| 26 | 200.20 | 360,934 | 98.29% | 72.47 | 90.99% | 60.1 | 0 | 2.118 |
| 27 | 199.69 | 417,887 | 99.22% | 71.78 | 90.12% | 62.1 | 0 | 2.309 |
| 28 | 200.20 | 409,380 | 98.77% | 72.39 | 90.89% | 61.2 | 0 | 2.362 |
| 29 | 199.69 | 361,071 | 99.35% | 71.68 | 89.99% | 60.1 | 0 | 2.302 |
| 30 | 200.20 | 357,389 | 99.03% | 72.23 | 90.69% | 59.9 | 0 | 2.304 |
| 31 | 200.20 | 417,800 | 99.13% | 72.45 | 90.97% | 61.9 | 0 | 1.944 |
| 32 | 200.20 | 410,106 | 99.36% | 70.83 | 88.93% | 61.3 | 0 | 1.980 |
| 33 | 200.48 | 411,347 | 98.50% | 72.14 | 90.58% | 61.1 | 0 | 1.967 |
| 34 | 199.68 | 424,391 | 98.67% | 71.93 | 90.31% | 192.9 | — | 1.773 |
| 35 | 199.68 | 129,725 | 89.76% | 71.21 | 89.41% | 26.2 | — | 5.056 |
