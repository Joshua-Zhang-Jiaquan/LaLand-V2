# A 4K neural reader with a 524K continuation index

At step 11,778, F2 with a 4K neural window and a full continuation index scored **4.208736 nats per target**. It did not clear the joint test against all five controls. The two comparisons for useful sparse information beyond 262K did not clear their joint threshold.

All paths use the same trained weights, two queries and learned copy head. The 4K and 524K neural windows contain 3,840 and 524,032 prompt tokens plus the same 256 targets. The added index predicts continuations from previously observed tokens. Its local, buffered and full views span 4,096, 266,240 and 524,288 positions including targets.

## Paired differences

Positive gains mean lower loss for the 4K neural reader with the full index. Each gain subtracts its loss from the control loss. The buffer drops the first 258,048 positions. The exchange substitutes the partner’s opening for those positions and keeps neural scores fixed. Both preserve the last 262,144 positions and a 4,096-token guard.

Each of 10 English and 10 Chinese reciprocal pairs has equal weight. The 10,000 paired bootstrap draws resample whole pairs within language using PCG64 with seed 42. Each simultaneous band uses the 95th percentile of the largest absolute centered error across five controls. Only strictly positive lower limits on all targets count toward the two decisions. Block starts and later positions provide separate diagnostics.

The final columns remove up to three pairs with the largest positive gains and report the remaining mean. This sensitivity check leaves the decisions unchanged.

### All 10,240 targets

| Control | Gain | Paired 95% CI | Simultaneous 95% band | English | Chinese | Pairs + / − / = | Median | Removed | Remaining mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 524K neural, native | +0.252249 | [+0.105083, +0.457054] | [+0.0562419, +0.448256] | +0.337276 | +0.167221 | 20 / 0 / 0 | +0.0876985 | 3 | +0.105595 |
| 524K neural, full index | +0.0187735 | [+0.00859454, +0.028923] | [-0.177233, +0.214781] | +0.0100352 | +0.0275118 | 16 / 4 / 0 | +0.0205343 | 3 | +0.0125147 |
| 4K neural, local index | +0.107462 | [-0.00581657, +0.302096] | [-0.0885449, +0.303469] | +0.212154 | +0.00277008 | 4 / 16 / 0 | -0.00476155 | 3 | -0.00606212 |
| 4K neural, buffer index | +0.0939697 | [-0.00195776, +0.283116] | [-0.102037, +0.289977] | +0.187314 | +0.000625643 | 7 / 12 / 1 | -0.000178321 | 3 | -0.00154818 |
| 4K neural, exchanged index | +0.0824253 | [-0.0275657, +0.281038] | [-0.113582, +0.278432] | +0.185576 | -0.0207254 | 7 / 12 / 1 | -0.000988825 | 3 | -0.0156781 |

### 320 block starts

| Control | Gain | Paired 95% CI | Simultaneous 95% band | English | Chinese | Pairs + / − / = | Median | Removed | Remaining mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 524K neural, native | +0.00996875 | [-0.0926863, +0.12621] | [-0.233241, +0.253178] | -0.0605818 | +0.0805193 | 9 / 11 / 0 | -0.0210534 | 3 | -0.0615067 |
| 524K neural, full index | -0.0344097 | [-0.0957304, +0.0228482] | [-0.277619, +0.2088] | -0.0600237 | -0.00879569 | 8 / 12 / 0 | -0.0238606 | 3 | -0.0682129 |
| 4K neural, local index | +0.136288 | [-0.00339315, +0.378302] | [-0.106922, +0.379497] | +0.277841 | -0.00526616 | 6 / 7 / 7 | 0 | 3 | -0.00548199 |
| 4K neural, buffer index | +0.12182 | [-0.00266433, +0.363093] | [-0.121389, +0.36503] | +0.239178 | +0.00446239 | 4 / 8 / 8 | 0 | 3 | -0.00249788 |
| 4K neural, exchanged index | +0.084637 | [-0.0832529, +0.348153] | [-0.158572, +0.327846] | +0.216583 | -0.0473093 | 6 / 9 / 5 | 0 | 3 | -0.0474765 |

### 9,920 later positions

| Control | Gain | Paired 95% CI | Simultaneous 95% band | English | Chinese | Pairs + / − / = | Median | Removed | Remaining mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 524K neural, native | +0.260064 | [+0.10842, +0.47174] | [+0.0644805, +0.455648] | +0.350111 | +0.170018 | 19 / 1 / 0 | +0.0897181 | 3 | +0.10959 |
| 524K neural, full index | +0.0204891 | [+0.0102297, +0.0308613] | [-0.175095, +0.216073] | +0.0122952 | +0.0286831 | 15 / 5 / 0 | +0.0225953 | 3 | +0.0139562 |
| 4K neural, local index | +0.106532 | [-0.00606057, +0.299542] | [-0.0890516, +0.302116] | +0.210035 | +0.00302931 | 4 / 16 / 0 | -0.0048547 | 3 | -0.00608083 |
| 4K neural, buffer index | +0.0930713 | [-0.0021875, +0.280681] | [-0.102512, +0.288655] | +0.185641 | +0.000501878 | 7 / 12 / 1 | -0.000184073 | 3 | -0.00172691 |
| 4K neural, exchanged index | +0.082354 | [-0.0257016, +0.278851] | [-0.11323, +0.277938] | +0.184576 | -0.0198678 | 7 / 12 / 1 | -0.00156153 | 3 | -0.0149248 |

## Loss by neural window and index

Native uses the learned pointer alone for copying. Each block has one first slot and 31 later slots.

| Neural | Index | Mean NLL | Paired 95% CI | English | Chinese | First | Later |
|---|---|---:|---:|---:|---:|---:|---:|
| 4K | native | 4.448876 | [4.303751, 4.592461] | 3.978634 | 4.919118 | 4.694130 | 4.440965 |
| 4K | local | 4.316198 | [4.122267, 4.502972] | 3.844818 | 4.787578 | 4.662004 | 4.305043 |
| 4K | buffer | 4.302706 | [4.113193, 4.483613] | 3.819978 | 4.785433 | 4.647537 | 4.291582 |
| 4K | full | 4.208736 | [3.977638, 4.419198] | 3.632664 | 4.784808 | 4.525717 | 4.198511 |
| 4K | exchange | 4.291161 | [4.090079, 4.481048] | 3.818240 | 4.764082 | 4.610354 | 4.280865 |
| 524K | native | 4.460985 | [4.322474, 4.593372] | 3.969941 | 4.952029 | 4.535686 | 4.458575 |
| 524K | local | 4.321918 | [4.132779, 4.503451] | 3.828273 | 4.815562 | 4.504902 | 4.316015 |
| 524K | buffer | 4.307502 | [4.120662, 4.484675] | 3.801762 | 4.813241 | 4.504438 | 4.301149 |
| 524K | full | 4.227509 | [3.991213, 4.441350] | 3.642699 | 4.812320 | 4.491307 | 4.219000 |
| 524K | exchange | 4.295870 | [4.097348, 4.482472] | 3.800408 | 4.791333 | 4.470869 | 4.290225 |

## Sparse successor choices

Counts refer to target sites. The first three comparisons count changes to the normalized successor distribution relative to the full index. A remote winner comes from the exchanged region in the intact history, at least 265,985 positions before the target. The final column counts sites where at least one such winner matches the observed target.

| Language | Targets | Local | Buffer | Exchange | Remote winner | Correct remote winner |
|---|---:|---:|---:|---:|---:|---:|
| All | 10240 | 965 | 497 | 650 | 531 | 321 |
| English | 5120 | 744 | 437 | 518 | 459 | 298 |
| Chinese | 5120 | 221 | 60 | 132 | 72 | 23 |

## Native prediction checks

All contrasts use CPU BF16 predictions. The GPU development logs check numerical agreement on 40 packed histories. Absolute discrepancies use the native loss per history.

| Neural | CPU | GPU | CPU minus GPU | Mean absolute | Maximum absolute |
|---|---:|---:|---:|---:|---:|
| 4K | 4.4488762 | 4.4483023 | +0.000573883 | 0.00163293 | 0.00498319 |
| 524K | 4.4609847 | 4.4608543 | +0.000130378 | 0.00149771 | 0.00468034 |

## Scope and verification

These results concern one seed and repeatedly examined packed development histories. Repetitions across sources may explain sparse matches. The comparison cannot establish long-document reasoning, distant information retained by neural state, generalization or eligibility to scale. The 136.47× ratio compares prompt lengths only. The index still reads the full history. Latency and peak memory remain unmeasured.

The [protocol](DESIGN.md) reuses the intact scores from the [matched replay](../remote_endpoint/evidence/step-11778.json). Step 11,650 binds the shorter crop only. The [final decision](../gate_margins/evidence/F2-11778.json) and [four-reader evidence](../window_gain/evidence/windows-11778.json) identify the training endpoint. The public audit checks commitments and aggregate identities. Verifying individual histories, lookup order, mutations and resampled intervals requires the private archives.

Aggregate SHA-256 `6f61ff6cc9ba85143cf30bb63c13df01642e31c53b6d2bff967773f0216498b0`

Matched replay SHA-256 `fafb4781809b22d609156bfe9491625212d00adaf46b5e02966bb81e24290335`
