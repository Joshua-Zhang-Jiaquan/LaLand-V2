# Tracking a passage across successive predictions

**Exploratory development comparison at step 11,650.** F2 with a 4,096-position neural window and a 262,144-position continuation index scored **4.312675 nats per target** with position tracking. All paths use the same local neural scores.

| Question | Required comparisons | Positive lower bounds throughout |
|---|---|---|
| Improvement over both existing policies | Local and full posteriors | No |
| Added value of tracking position | No carry and unkeyed carry | No |
| Added value of distant entries | Local, buffer and exchange | No |
| Joint advantage | All seven controls | No |

The reference B combines the native 4K reader with a local continuation index. The candidate shares prior probability equally between B and a predictor that tracks up to four earlier positions. A correct successor can pass credit to the next position in the same passage. The controls change the history or the carry rule. All new policies keep the same outer mixture with B.

The buffer retains 131,328 positions. Exchange replaces the first 130,816 positions with the partner’s opening. The closest replaced successor lies 131,073 positions before the first target. Widths include the 256 targets, and lookup sees only previously accepted tokens.

## Paired gains

Each gain subtracts the candidate loss from the control loss. Positive values favor tracking full-history positions. The intervals use 10,000 shared bootstrap draws of whole reciprocal pairs within language, ten English and ten Chinese pairs per draw, PCG64 seed 42. Each simultaneous band uses the 95th percentile of the largest absolute centered error across seven contrasts in that slot group. Only strictly positive lower bounds for the all-target bands count toward the decisions. A missed threshold leaves the claim open.

Pair signs use a tie tolerance of 10⁻¹² nats per target. The final columns remove up to three pairs with the largest positive effects and show the remaining mean. This sensitivity check and the first and later slots are descriptive.

### All 10,240 targets

| Control | Gain | Paired 95% CI | Simultaneous 95% band | English | Chinese | Pairs + / − / = | Median | Removed | Remaining mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Local posterior B | +0.0240267 | [+0.00324767, +0.0557805] | [-0.00507275, +0.0531262] | +0.0402361 | +0.00781733 | 8 / 12 / 0 | -0.000380829 | 3 | +0.00366487 |
| Original full posterior | +0.0100651 | [+0.000121091, +0.0200594] | [-0.0190344, +0.0391645] | +0.0144704 | +0.00565973 | 16 / 4 / 0 | +0.00554736 | 3 | +0.00311734 |
| Track local positions | +0.0203863 | [-0.000681393, +0.0522132] | [-0.0087132, +0.0494857] | +0.0366165 | +0.00415599 | 3 / 17 / 0 | -0.000291672 | 3 | -0.000778466 |
| No carry | +0.012955 | [+0.000706064, +0.0325647] | [-0.0161444, +0.0420545] | +0.0226664 | +0.00324365 | 8 / 12 / 0 | -0.000387894 | 3 | +0.000795109 |
| Unkeyed carry | +0.000106307 | [-0.00144515, +0.0015384] | [-0.0289931, +0.0292058] | -0.000847955 | +0.00106057 | 12 / 2 / 6 | +9.2489e-06 | 3 | -0.000621717 |
| Track buffered positions | +0.0151418 | [-0.000406657, +0.0450349] | [-0.0139577, +0.0442412] | +0.0303188 | -3.52993e-05 | 2 / 13 / 5 | -5.64555e-05 | 2 | -0.000274927 |
| Exchange opening | +0.0147448 | [-0.000290408, +0.0441336] | [-0.0143547, +0.0438443] | +0.0295043 | -1.46884e-05 | 6 / 12 / 2 | -9.08474e-06 | 3 | -0.000199106 |

### 320 block starts

| Control | Gain | Paired 95% CI | Simultaneous 95% band | English | Chinese | Pairs + / − / = | Median | Removed | Remaining mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Local posterior B | +0.0135999 | [-0.000326834, +0.0376373] | [-0.0146948, +0.0418946] | +0.0258208 | +0.00137893 | 7 / 6 / 7 | 0 | 3 | -2.29455e-05 |
| Original full posterior | +0.000226349 | [-0.0300679, +0.0223228] | [-0.0280683, +0.028521] | -0.0106739 | +0.0111266 | 9 / 4 / 7 | 0 | 3 | -0.0115942 |
| Track local positions | +0.0133038 | [-0.000190403, +0.0377443] | [-0.0149909, +0.0415984] | +0.0263284 | +0.000279075 | 5 / 6 / 9 | 0 | 3 | -0.000217662 |
| No carry | +0.00954275 | [-0.00019386, +0.0276564] | [-0.0187519, +0.0378374] | +0.0178185 | +0.00126696 | 8 / 2 / 10 | 0 | 3 | +1.37927e-05 |
| Unkeyed carry | -0.00138471 | [-0.00421598, +6.2323e-05] | [-0.0296794, +0.02691] | -0.00277042 | +9.90445e-07 | 4 / 4 / 12 | 0 | 3 | -0.00165686 |
| Track buffered positions | +0.0112282 | [-0.000320952, +0.03407] | [-0.0170665, +0.0395229] | +0.0224565 | 0 | 3 / 3 / 14 | 0 | 3 | -0.000171186 |
| Exchange opening | +0.0096499 | [-0.00547994, +0.0344353] | [-0.0186448, +0.0379446] | +0.0192998 | -4.73233e-11 | 3 / 4 / 13 | 0 | 3 | -0.00241196 |

### 9,920 later positions

| Control | Gain | Paired 95% CI | Simultaneous 95% band | English | Chinese | Pairs + / − / = | Median | Removed | Remaining mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Local posterior B | +0.0243631 | [+0.00335899, +0.0563513] | [-0.00497551, +0.0537016] | +0.0407011 | +0.00802502 | 8 / 12 / 0 | -0.000377238 | 3 | +0.00377844 |
| Original full posterior | +0.0103825 | [+0.000488622, +0.0203464] | [-0.0189561, +0.039721] | +0.0152815 | +0.00548337 | 16 / 4 / 0 | +0.00538659 | 3 | +0.0033658 |
| Track local positions | +0.0206147 | [-0.000696484, +0.0527304] | [-0.00872384, +0.0499533] | +0.0369484 | +0.00428105 | 3 / 17 / 0 | -0.000302044 | 3 | -0.000796556 |
| No carry | +0.0130651 | [+0.00072206, +0.0327364] | [-0.0162735, +0.0424037] | +0.0228228 | +0.00330742 | 8 / 12 / 0 | -0.000407831 | 3 | +0.000820178 |
| Unkeyed carry | +0.000154404 | [-0.00134976, +0.00160165] | [-0.0291842, +0.029493] | -0.00078594 | +0.00109475 | 11 / 3 / 6 | +7.32018e-06 | 3 | -0.000589168 |
| Track buffered positions | +0.015268 | [-0.000418016, +0.0453948] | [-0.0140706, +0.0446066] | +0.0305724 | -3.6438e-05 | 2 / 13 / 5 | -5.82766e-05 | 2 | -0.00028212 |
| Exchange opening | +0.0149092 | [-0.000230718, +0.044557] | [-0.0144294, +0.0442477] | +0.0298335 | -1.51622e-05 | 7 / 11 / 2 | -2.02644e-06 | 3 | -0.00017614 |

## Prediction loss

| Policy | Mean NLL | Paired 95% CI | English | Chinese | First slot | Later slots | Maximum prefix excess over B (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local posterior B | 4.336702 | [4.137741, 4.528189] | 3.883084 | 4.790320 | 4.699699 | 4.324992 | — |
| Original full posterior | 4.322740 | [4.128260, 4.508742] | 3.857318 | 4.788162 | 4.686326 | 4.311011 | — |
| Track local positions | 4.333061 | [4.131067, 4.527360] | 3.879464 | 4.786658 | 4.699403 | 4.321244 | +0.44453 |
| No carry | 4.325630 | [4.127372, 4.515250] | 3.865514 | 4.785746 | 4.695642 | 4.313694 | +0.288481 |
| Unkeyed carry | 4.312781 | [4.115643, 4.500302] | 3.842000 | 4.783563 | 4.684715 | 4.300783 | +0.556948 |
| Track buffered positions | 4.327817 | [4.124509, 4.523999] | 3.873166 | 4.782467 | 4.697328 | 4.315897 | +0.510865 |
| Exchange opening | 4.327420 | [4.123984, 4.523487] | 3.872352 | 4.782488 | 4.695750 | 4.315538 | +0.52117 |
| Track full positions | 4.312675 | [4.114996, 4.500648] | 3.842848 | 4.782502 | 4.686100 | 4.300629 | +0.539609 |

The six new policies have a log(2) nat excess bound from the start of each suffix. It does not apply to arbitrary interior spans. The final column includes the empty prefix. The largest absolute difference from the independent probability calculation was 3.553e-15 nats per prediction.

## How often did a match continue?

Each count is a target site. Remote carry means a winner in the exchanged region inherited credit in the intact stream. A correct remote carry matched the target ID. The last column counts sites where the keyed and unkeyed mixtures differed by over 10⁻¹² in half the sum of absolute coefficient differences over B and token masses.

| Language | Targets | Match | Carry | Remote carry | Correct remote carry | Different mixture |
|---|---:|---:|---:|---:|---:|---:|
| All | 10240 | 1466 | 802 | 104 | 63 | 883 |
| English | 5120 | 875 | 483 | 100 | 63 | 482 |
| Chinese | 5120 | 591 | 319 | 4 | 0 | 401 |

## Scope and verification

These 40 packed development histories share one training seed and recur at both checkpoints. The stages differ in weights and width. Direct copying and cross-source repetition may explain gains. The comparison cannot establish distant reasoning by the trained network, performance on unseen documents, a hardware speedup or eligibility to scale.

The [protocol](DESIGN.md) reuses the [published parent](../short_report_262/trained-11650.json). The public audit checks commitments and necessary aggregate identities. Reproducing individual postings, probability updates, exclusions and resampled intervals requires the private replay.

Aggregate SHA-256 `251c14d472352dc24cb3729bb96efe031544e3ac90147fb5cf36de7308306ffe`

Parent SHA-256 `faa9eaf3c4acd0b40a9e0dcb087d6c45932dbfeec2b4426b895423c950c60c1b`
