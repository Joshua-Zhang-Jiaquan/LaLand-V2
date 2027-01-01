# Tracking a passage across successive predictions

**Primary development comparison at step 11,778.** F2 with a 4,096-position neural window and a 524,288-position continuation index scored **4.187981 nats per target** with position tracking. All paths use the same local neural scores.

| Question | Required comparisons | Positive lower bounds throughout |
|---|---|---|
| Improvement over both existing policies | Local and full posteriors | No |
| Added value of tracking position | No carry and unkeyed carry | No |
| Added value of distant entries | Local, buffer and exchange | No |
| Joint advantage | All seven controls | No |

The reference B combines the native 4K reader with a local continuation index. The candidate shares prior probability equally between B and a predictor that tracks up to four earlier positions. A correct successor can pass credit to the next position in the same passage. The controls change the history or the carry rule. All new policies keep the same outer mixture with B.

The buffer retains 266,240 positions. Exchange replaces the first 258,048 positions with the partner’s opening. The closest replaced successor lies 265,985 positions before the first target. Widths include the 256 targets, and lookup sees only previously accepted tokens.

## Paired gains

Each gain subtracts the candidate loss from the control loss. Positive values favor tracking full-history positions. The intervals use 10,000 shared bootstrap draws of whole reciprocal pairs within language, ten English and ten Chinese pairs per draw, PCG64 seed 42. Each simultaneous band uses the 95th percentile of the largest absolute centered error across seven contrasts in that slot group. Only strictly positive lower bounds for the all-target bands count toward the decisions. A missed threshold leaves the claim open.

Pair signs use a tie tolerance of 10⁻¹² nats per target. The final columns remove up to three pairs with the largest positive effects and show the remaining mean. This sensitivity check and the first and later slots are descriptive.

### All 10,240 targets

| Control | Gain | Paired 95% CI | Simultaneous 95% band | English | Chinese | Pairs + / − / = | Median | Removed | Remaining mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Local posterior B | +0.128217 | [+0.00750218, +0.340045] | [-0.0795824, +0.336017] | +0.247925 | +0.00850958 | 10 / 10 / 0 | +0.000274447 | 3 | +0.00678518 |
| Original full posterior | +0.0207552 | [+0.00387443, +0.04218] | [-0.187044, +0.228555] | +0.0357708 | +0.0057395 | 16 / 4 / 0 | +0.0103914 | 3 | +0.00561684 |
| Track local positions | +0.124569 | [+0.0037302, +0.336192] | [-0.0832306, +0.332369] | +0.24429 | +0.00484763 | 7 / 13 / 0 | -0.00020019 | 3 | +0.00237167 |
| No carry | +0.0653619 | [+0.00201996, +0.173855] | [-0.142438, +0.273161] | +0.128117 | +0.00260626 | 7 / 13 / 0 | -0.000448283 | 3 | +0.00193549 |
| Unkeyed carry | +2.29601e-05 | [-0.0014943, +0.00152763] | [-0.207777, +0.207823] | -0.00105258 | +0.0010985 | 13 / 3 / 4 | +1.14643e-05 | 3 | -0.000834201 |
| Track buffered positions | +0.104262 | [+0.000141135, +0.311553] | [-0.103538, +0.312062] | +0.207807 | +0.000717537 | 8 / 11 / 1 | -3.55688e-05 | 3 | +9.93878e-05 |
| Exchange opening | +0.0906278 | [-0.0274628, +0.309539] | [-0.117172, +0.298427] | +0.204747 | -0.023491 | 9 / 10 / 1 | -9.27038e-06 | 3 | -0.0153995 |

### 320 block starts

| Control | Gain | Paired 95% CI | Simultaneous 95% band | English | Chinese | Pairs + / − / = | Median | Removed | Remaining mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Local posterior B | +0.134897 | [+0.00273605, +0.37508] | [-0.105287, +0.375082] | +0.265296 | +0.00449885 | 8 / 6 / 6 | 0 | 3 | +0.0028088 |
| Original full posterior | -0.00139008 | [-0.0348535, +0.0235807] | [-0.241574, +0.238794] | -0.0125452 | +0.00976501 | 9 / 5 / 6 | 0 | 3 | -0.0136056 |
| Track local positions | +0.134311 | [+0.00172196, +0.375216] | [-0.105873, +0.374495] | +0.265552 | +0.00306902 | 6 / 7 / 7 | 0 | 3 | +0.00165303 |
| No carry | +0.0623499 | [+0.000544354, +0.167688] | [-0.177834, +0.302534] | +0.124232 | +0.000467461 | 12 / 1 / 7 | +5.96495e-05 | 3 | +0.00038778 |
| Unkeyed carry | -0.00117571 | [-0.00362675, +7.72161e-05] | [-0.24136, +0.239008] | -0.00235244 | +1.02103e-06 | 5 / 4 / 11 | 0 | 3 | -0.00142731 |
| Track buffered positions | +0.120121 | [-0.000793878, +0.359748] | [-0.120063, +0.360305] | +0.237385 | +0.00285622 | 3 / 9 / 8 | 0 | 3 | -0.000568485 |
| Exchange opening | +0.0943657 | [-0.0597697, +0.352968] | [-0.145818, +0.33455] | +0.226661 | -0.0379298 | 6 / 9 / 5 | 0 | 3 | -0.0309209 |

### 9,920 later positions

| Control | Gain | Paired 95% CI | Simultaneous 95% band | English | Chinese | Pairs + / − / = | Median | Removed | Remaining mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Local posterior B | +0.128002 | [+0.00765395, +0.33896] | [-0.078752, +0.334756] | +0.247365 | +0.00863895 | 10 / 10 / 0 | +0.0002833 | 3 | +0.00690749 |
| Original full posterior | +0.0214695 | [+0.00454137, +0.0433554] | [-0.185284, +0.228223] | +0.0373294 | +0.00560964 | 16 / 4 / 0 | +0.0103095 | 3 | +0.00606564 |
| Track local positions | +0.124255 | [+0.00378309, +0.334962] | [-0.0824991, +0.331009] | +0.243604 | +0.004905 | 6 / 14 / 0 | -0.000233338 | 3 | +0.00239485 |
| No carry | +0.065459 | [+0.00205494, +0.174081] | [-0.141295, +0.272213] | +0.128243 | +0.00267525 | 7 / 13 / 0 | -0.000469811 | 3 | +0.00196342 |
| Unkeyed carry | +6.16269e-05 | [-0.00143334, +0.00159176] | [-0.206692, +0.206815] | -0.00101064 | +0.0011339 | 12 / 4 / 4 | +1.18342e-05 | 3 | -0.00081658 |
| Track buffered positions | +0.103751 | [+0.000104233, +0.310074] | [-0.103003, +0.310504] | +0.206852 | +0.000648547 | 7 / 12 / 1 | -4.24124e-05 | 3 | +4.94271e-05 |
| Exchange opening | +0.0905072 | [-0.0264959, +0.308132] | [-0.116247, +0.297261] | +0.20404 | -0.0230252 | 7 / 12 / 1 | -2.25276e-05 | 3 | -0.014937 |

## Prediction loss

| Policy | Mean NLL | Paired 95% CI | English | Chinese | First slot | Later slots | Maximum prefix excess over B (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local posterior B | 4.316198 | [4.122267, 4.502972] | 3.844818 | 4.787578 | 4.662004 | 4.305043 | — |
| Original full posterior | 4.208736 | [3.977638, 4.419198] | 3.632664 | 4.784808 | 4.525717 | 4.198511 | — |
| Track local positions | 4.312550 | [4.114281, 4.501845] | 3.841184 | 4.783916 | 4.661418 | 4.301296 | +0.447537 |
| No carry | 4.253343 | [4.058572, 4.440461] | 3.725011 | 4.781674 | 4.589457 | 4.242500 | +0.213762 |
| Unkeyed carry | 4.188004 | [3.942301, 4.407402] | 3.595841 | 4.780167 | 4.525931 | 4.177103 | +0.564215 |
| Track buffered positions | 4.292243 | [4.099343, 4.475969] | 3.804700 | 4.779786 | 4.647228 | 4.280792 | +0.53465 |
| Exchange opening | 4.278609 | [4.072408, 4.470953] | 3.801640 | 4.755577 | 4.621473 | 4.267548 | +0.55351 |
| Track full positions | 4.187981 | [3.942325, 4.407696] | 3.596893 | 4.779068 | 4.527107 | 4.177041 | +0.558603 |

The six new policies have a log(2) nat excess bound from the start of each suffix. It does not apply to arbitrary interior spans. The final column includes the empty prefix. The largest absolute difference from the independent probability calculation was 3.553e-15 nats per prediction.

## How often did a match continue?

Each count is a target site. Remote carry means a winner in the exchanged region inherited credit in the intact stream. A correct remote carry matched the target ID. The last column counts sites where the keyed and unkeyed mixtures differed by over 10⁻¹² in half the sum of absolute coefficient differences over B and token masses.

| Language | Targets | Match | Carry | Remote carry | Correct remote carry | Different mixture |
|---|---:|---:|---:|---:|---:|---:|
| All | 10240 | 1850 | 1068 | 293 | 252 | 1021 |
| English | 5120 | 1219 | 741 | 281 | 248 | 609 |
| Chinese | 5120 | 631 | 327 | 12 | 4 | 412 |

## Scope and verification

These 40 packed development histories share one training seed and recur at both checkpoints. The stages differ in weights and width. Direct copying and cross-source repetition may explain gains. The comparison cannot establish distant reasoning by the trained network, performance on unseen documents, a hardware speedup or eligibility to scale.

The [protocol](DESIGN.md) reuses the [published parent](../short_endpoint/trained-11778.json). The public audit checks commitments and necessary aggregate identities. Reproducing individual postings, probability updates, exclusions and resampled intervals requires the private replay.

Aggregate SHA-256 `7a389cbb4ad5d81ad0f28232e93bcc671b04c53e7641a634f60b8f01d539769b`

Parent SHA-256 `6f61ff6cc9ba85143cf30bb63c13df01642e31c53b6d2bff967773f0216498b0`
