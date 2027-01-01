# Can a 4K neural reader use a 262K continuation index?

**Public cross-check complete.** The [four-reader record](../window_gain/evidence/windows-11650.json) reproduces the neural input binding and both GPU means.

Cycle-four F2 at step 11,650 used two queries and its learned pointer throughout. The focal path combines a 4,096-token neural window with a 262,144-token continuation index. Gains are control minus focal negative log likelihood in nats per target. Positive values favor the focal path.

## What changed

- Against native 262K prediction the gain was +0.173528 with a simultaneous band of [+0.0846302, +0.262426] (lower loss).
- With the full index fixed, shortening the neural window gave +0.0194205 with a simultaneous band of [-0.0694776, +0.108319] (inconclusive).
- With the neural window fixed at 4K, expanding the index from 4K to 262K gave +0.0139616 with a simultaneous band of [-0.0749365, +0.10286] (inconclusive).
- **All five simultaneous lower bounds above zero** — no.
- **Evidence for useful entries beyond 131K** — the two required comparisons did not both pass. Against the last 131,328 tokens the gain was +0.0109231 with a simultaneous band of [-0.077975, +0.0998211] (inconclusive). Against replacement of the earliest 130,816 tokens it was +0.0124229 with a simultaneous band of [-0.0764752, +0.101321] (inconclusive).

With the index held fixed, the neural context comparison remains unresolved. The experiment has no equivalence margin.

The neural writer processed 3,840 or 261,888 prompt positions. The focal index still ingests the full history and both neural paths score 256 targets per history. The 68.2× prompt-length ratio gives no measured latency, memory or energy saving.

## Paired effects

Each of 20 reciprocal pairs contributes equally. The 10,000 draws resample whole pairs within language, ten English and ten Chinese per draw (PCG64 seed 42). The 95% simultaneous bands use the 95th percentile of the largest absolute centered error across five comparisons separately in each slot group. Only the all-target bands determine the two conclusions above.

Pair counts show positive, negative and tied gains. The final two columns remove up to three pairs with the largest strictly positive gains and average the remaining pairs. This sensitivity check cannot change the decision. Comparisons use unrounded values.

### All 10,240 targets

| Control | Gain | Paired 95% CI | Simultaneous 95% band | English | Chinese | Pairs + / − / = | Median | Removed | Remaining mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 262K neural, no index | +0.173528 | [+0.0937432, +0.272775] | [+0.0846302, +0.262426] | +0.187247 | +0.15981 | 20 / 0 / 0 | +0.0768683 | 3 | +0.100856 |
| 262K neural, full index | +0.0194205 | [+0.00962871, +0.0296607] | [-0.0694776, +0.108319] | +0.0154467 | +0.0233942 | 17 / 3 / 0 | +0.0176431 | 3 | +0.0130162 |
| 4K neural, local index | +0.0139616 | [-0.0098177, +0.0459687] | [-0.0749365, +0.10286] | +0.0257656 | +0.00215761 | 3 / 17 / 0 | -0.00330327 | 3 | -0.0102206 |
| 4K neural, buffered index | +0.0109231 | [-0.00524117, +0.0392184] | [-0.077975, +0.0998211] | +0.02229 | -0.000443888 | 3 / 12 / 5 | -9.53871e-05 | 3 | -0.00420846 |
| 4K neural, exchanged index | +0.0124229 | [-0.0026632, +0.0398729] | [-0.0764752, +0.101321] | +0.0245887 | +0.000257021 | 8 / 10 / 2 | -5.93131e-06 | 3 | -0.00198533 |

### 320 block starts

| Control | Gain | Paired 95% CI | Simultaneous 95% band | English | Chinese | Pairs + / − / = | Median | Removed | Remaining mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 262K neural, no index | -0.000892909 | [-0.0914113, +0.105781] | [-0.0983315, +0.0965457] | -0.0393923 | +0.0376064 | 9 / 11 / 0 | -0.0310703 | 3 | -0.0685348 |
| 262K neural, full index | -0.0312952 | [-0.0874913, +0.0248015] | [-0.128734, +0.0661434] | -0.026296 | -0.0362944 | 8 / 12 / 0 | -0.0230522 | 3 | -0.0679968 |
| 4K neural, local index | +0.0133735 | [-0.0134795, +0.0479039] | [-0.0840651, +0.110812] | +0.0364947 | -0.0097477 | 4 / 6 / 10 | 0 | 3 | -0.0107291 |
| 4K neural, buffered index | +0.00953261 | [-0.000105359, +0.0287252] | [-0.087906, +0.106971] | +0.0190652 | 0 | 2 / 3 / 15 | 0 | 2 | -5.48442e-05 |
| 4K neural, exchanged index | +0.0106274 | [-0.00384051, +0.0315888] | [-0.0868112, +0.108066] | +0.0212547 | +5.32907e-16 | 4 / 2 / 14 | 0 | 3 | -0.00228816 |

### 9,920 later positions

| Control | Gain | Paired 95% CI | Simultaneous 95% band | English | Chinese | Pairs + / − / = | Median | Removed | Remaining mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 262K neural, no index | +0.179155 | [+0.0978374, +0.279687] | [+0.0890686, +0.269241] | +0.194558 | +0.163752 | 20 / 0 / 0 | +0.0827554 | 3 | +0.105394 |
| 262K neural, full index | +0.0210565 | [+0.0107357, +0.0319104] | [-0.0690297, +0.111143] | +0.0167933 | +0.0253196 | 16 / 4 / 0 | +0.0195529 | 3 | +0.0139848 |
| 4K neural, local index | +0.0139806 | [-0.0099238, +0.046171] | [-0.0761056, +0.104067] | +0.0254195 | +0.00254165 | 3 / 17 / 0 | -0.00352509 | 3 | -0.0103828 |
| 4K neural, buffered index | +0.0109679 | [-0.00540892, +0.0395563] | [-0.0791183, +0.101054] | +0.022394 | -0.000458207 | 3 / 12 / 5 | -9.84641e-05 | 3 | -0.00434346 |
| 4K neural, exchanged index | +0.0124808 | [-0.00270102, +0.0401118] | [-0.0776054, +0.102567] | +0.0246962 | +0.000265312 | 8 / 10 / 2 | -6.12264e-06 | 3 | -0.00197824 |

## Loss by path

Native includes the trained pointer. Each other path adds the same causal posterior. The exchanged index uses the partner’s opening while neural inputs stay fixed. Each 32-token block contributes one start and 31 later positions.

| Neural | Index | Mean NLL | Paired 95% CI | English | Chinese | Block start | Later |
|---|---|---:|---:|---:|---:|---:|---:|
| 4K | native | 4.470574 | [4.319834, 4.617419] | 4.020009 | 4.921138 | 4.732372 | 4.462129 |
| 4K | local | 4.336702 | [4.137741, 4.528189] | 3.883084 | 4.790320 | 4.699699 | 4.324992 |
| 4K | buffer | 4.333663 | [4.132566, 4.527751] | 3.879608 | 4.787718 | 4.695859 | 4.321979 |
| 4K | full | 4.322740 | [4.128260, 4.508742] | 3.857318 | 4.788162 | 4.686326 | 4.311011 |
| 4K | exchange | 4.335163 | [4.134209, 4.529000] | 3.881907 | 4.788419 | 4.696953 | 4.323492 |
| 262K | native | 4.496268 | [4.345722, 4.642452] | 4.044565 | 4.947972 | 4.685433 | 4.490166 |
| 262K | local | 4.357231 | [4.156791, 4.546802] | 3.900413 | 4.814049 | 4.654113 | 4.347654 |
| 262K | buffer | 4.354534 | [4.150476, 4.547387] | 3.897952 | 4.811116 | 4.655012 | 4.344841 |
| 262K | full | 4.342160 | [4.145876, 4.527643] | 3.872765 | 4.811556 | 4.655031 | 4.332068 |
| 262K | exchange | 4.355966 | [4.152339, 4.548844] | 3.900100 | 4.811831 | 4.655934 | 4.346289 |

## Where the sparse choices changed

Counts are target sites. The first three comparisons count changes in normalized successor probabilities relative to the full index. The last two count sites with a winning successor at least 131,073 tokens back in the exchanged region, then sites where such a successor matches the target. Tied postings can agree on a token. A shorter crop can also clip the key of a retained successor.

| Language | Targets | Local | Buffer | Exchange | Remote winner | Correct remote winner |
|---|---:|---:|---:|---:|---:|---:|
| All | 10240 | 565 | 232 | 313 | 259 | 116 |
| English | 5120 | 385 | 211 | 279 | 236 | 112 |
| Chinese | 5120 | 180 | 21 | 34 | 23 | 4 |

## Numerical check and scope

The comparisons above use CPU BF16 predictions on identical targets. The stored native GPU means provide an implementation check. Absolute errors below use 40 per-history loss differences.

| Neural | CPU | GPU | CPU minus GPU | Mean absolute | Maximum absolute |
|---|---:|---:|---:|---:|---:|
| 4K | 4.4705736 | 4.4704333 | +0.000140351 | 0.00128545 | 0.00428408 |
| 262K | 4.4962683 | 4.4961323 | +0.000136049 | 0.00191365 | 0.00519268 |

The [coverage audit](../donor_65/coverage.json) finds no individual member spanning 65,536 prior tokens plus 256 targets. Remote matches here cross packed member boundaries. Repetition, near duplicates and preprocessing may explain a gain. These repeatedly examined constructed development histories measure continuation likelihood. They cannot establish integration of distant facts in a continuous document or justify model selection, training changes or access to held-out data.

The [protocol](../short_reader_262/DESIGN.md) covers one seed and one checkpoint. The [boundary](../boundary_snapshot/evidence/F2-11650.json) and [decision](../gate_margins/evidence/F2-11650.json) include the additional 131K check. The aggregate records eight future-label perturbations. The [public verifier](README.md) checks identities and arithmetic. Replay of postings, predictions, clipping and uncertainty from individual pairs requires the private capture.

Aggregate SHA-256 `faa9eaf3c4acd0b40a9e0dcb087d6c45932dbfeec2b4426b895423c950c60c1b`
