# Loss decomposition on bounded candidate lists

S is the primary reader. Its development priority is **scoring**. The reused panel contains 64 documents with 15,144 repeated and 1,240 unseen targets. All paths score the same 16,384 targets.

X is the full contextual teacher. B denotes the actual bounded reader on each row. J assigns X's probabilities to the repeated IDs on B's list and uses the native conditional distribution over the remaining vocabulary. Split separates the remaining previously seen IDs from unseen IDs. C clips J's singleton log tilts to [−12, +12]. The teacher supplies information to these projections. This analysis cannot establish achievable serving cost or learned quality. It makes no model selection.

## Development priorities

| Reader | Priority | Approximate retention on this panel |
|---|---|---|
| L | unresolved | unresolved |
| S | scoring | unresolved |
| F | scoring | unresolved |
| R | scoring | unresolved |

Scoring requires B − C of at least 0.01 nat with positive joint lower limits for both B − C and dominance. Coverage requires C − X of at least 0.01 nat, a positive joint lower limit for C − X and a negative joint upper limit for dominance. Approximate retention requires the joint upper limit for C − X to be below 0.05 nat. Each required contrast must be nondegenerate. Decisions use unrounded numbers.

## Paired effects in nats per target

Positive loss differences favor the second path. Dominance subtracts C − X from B − C. The repeat and unseen rows partition split − X. Each contribution includes zeros outside its group and uses all targets in the column. The four domain columns show means over 4,096 targets each.

The residual C − X equals (C − J) + (J − split) + (split − X). It includes clipping and the treatment of unlisted mass. These signed empirical gaps can be negative. A coverage priority alone cannot identify which listed IDs would help.

One simultaneous 95% band covers 32 contrasts. The paired bootstrap uses 20,000 whole-document draws stratified by domain with PCG64 seed 177313. The standardized critical value is 2.758367.

| Reader | Contrast | Mean | Joint 95% | English | Chinese | math | QA |
|---|---|---:|---:|---:|---:|---:|---:|
| L | B − C | +0.204280 | [+0.156837, +0.251723] | +0.165121 | +0.252635 | +0.176634 | +0.222730 |
| L | C − X | +0.161142 | [+0.121517, +0.200767] | +0.146017 | +0.210227 | +0.129736 | +0.158586 |
| L | dominance | +0.043138 | [-0.001374, +0.087650] | +0.019104 | +0.042408 | +0.046898 | +0.064143 |
| L | C − J | +0.005033 | [-0.001487, +0.011553] | +0.013427 | +0.002162 | -0.000047 | +0.004590 |
| L | J − split | +0.027809 | [+0.019012, +0.036606] | +0.020115 | +0.031283 | +0.022860 | +0.036978 |
| L | split − X | +0.128300 | [+0.094084, +0.162516] | +0.112475 | +0.176782 | +0.106924 | +0.117018 |
| L | repeat | +0.125375 | [+0.091550, +0.159200] | +0.104681 | +0.175939 | +0.105025 | +0.115855 |
| L | unseen | +0.002925 | [+0.000524, +0.005325] | +0.007795 | +0.000843 | +0.001899 | +0.001163 |
| S | B − C | +0.199373 | [+0.156066, +0.242681] | +0.169709 | +0.242721 | +0.164124 | +0.220940 |
| S | C − X | +0.124267 | [+0.094340, +0.154194] | +0.126990 | +0.154461 | +0.099560 | +0.116057 |
| S | dominance | +0.075106 | [+0.034422, +0.115791] | +0.042719 | +0.088260 | +0.064564 | +0.104883 |
| S | C − J | +0.005671 | [-0.001294, +0.012636] | +0.014184 | +0.003165 | -0.000056 | +0.005391 |
| S | J − split | +0.021180 | [+0.013265, +0.029096] | +0.016838 | +0.022126 | +0.018540 | +0.027217 |
| S | split − X | +0.097416 | [+0.072700, +0.122132] | +0.095968 | +0.129170 | +0.081076 | +0.083449 |
| S | repeat | +0.094491 | [+0.070185, +0.118797] | +0.088174 | +0.128327 | +0.079177 | +0.082285 |
| S | unseen | +0.002925 | [+0.000524, +0.005325] | +0.007795 | +0.000843 | +0.001899 | +0.001163 |
| F | B − C | +0.207587 | [+0.162167, +0.253007] | +0.176722 | +0.250173 | +0.172651 | +0.230802 |
| F | C − X | +0.110075 | [+0.081882, +0.138267] | +0.118878 | +0.135467 | +0.085229 | +0.100726 |
| F | dominance | +0.097512 | [+0.057477, +0.137547] | +0.057845 | +0.114707 | +0.087422 | +0.130075 |
| F | C − J | +0.005777 | [-0.001239, +0.012794] | +0.014500 | +0.003285 | -0.000051 | +0.005374 |
| F | J − split | +0.018836 | [+0.011746, +0.025925] | +0.015887 | +0.017802 | +0.016447 | +0.025207 |
| F | split − X | +0.085462 | [+0.062356, +0.108568] | +0.088490 | +0.114379 | +0.068833 | +0.070146 |
| F | repeat | +0.082537 | [+0.059901, +0.105173] | +0.080695 | +0.113537 | +0.066934 | +0.068982 |
| F | unseen | +0.002925 | [+0.000524, +0.005325] | +0.007795 | +0.000843 | +0.001899 | +0.001163 |
| R | B − C | +0.207759 | [+0.161246, +0.254273] | +0.177991 | +0.252747 | +0.170314 | +0.229985 |
| R | C − X | +0.109584 | [+0.082352, +0.136817] | +0.111581 | +0.133423 | +0.088582 | +0.104752 |
| R | dominance | +0.098175 | [+0.054524, +0.141826] | +0.066410 | +0.119324 | +0.081732 | +0.125233 |
| R | C − J | +0.005818 | [-0.001218, +0.012854] | +0.014663 | +0.003231 | -0.000047 | +0.005426 |
| R | J − split | +0.018583 | [+0.011316, +0.025850] | +0.014963 | +0.017757 | +0.016710 | +0.024902 |
| R | split − X | +0.085183 | [+0.063061, +0.107306] | +0.081955 | +0.112435 | +0.071919 | +0.074425 |
| R | repeat | +0.082258 | [+0.060511, +0.104005] | +0.074160 | +0.111592 | +0.070020 | +0.073261 |
| R | unseen | +0.002925 | [+0.000524, +0.005325] | +0.007795 | +0.000843 | +0.001899 | +0.001163 |

## Loss levels and rounding

The repeat and unseen NLL columns give conditional means. An em dash marks an empty group. Source values down to −0.00001 nat remain unchanged. Counts of negative NLL and minima cover every target on that path.

| Path | NLL | Repeat NLL | Unseen NLL | Negative count | Minimum |
|---|---:|---:|---:|---:|---:|
| X | 2.640240 | 2.184825 | 8.202167 | 0 | 2.71100419e-05 |
| L | 3.005661 | 2.614957 | 7.777301 | 0 | 1.94584411e-08 |
| L_J | 2.796348 | 2.394032 | 7.709802 | 0 | 2.71100419e-05 |
| L_split | 2.768539 | 2.320466 | 8.240813 | 0 | 2.71100419e-05 |
| L_C | 2.801381 | 2.399706 | 7.706997 | 0 | 2.71100419e-05 |
| S | 2.963880 | 2.564581 | 7.840478 | 0 | 7.43863806e-08 |
| S_J | 2.758836 | 2.350228 | 7.749128 | 0 | 2.71100419e-05 |
| S_split | 2.737655 | 2.287053 | 8.240813 | 0 | 2.71100419e-05 |
| S_C | 2.764507 | 2.356604 | 7.746180 | 0 | 2.71100419e-05 |
| F | 2.957901 | 2.555591 | 7.871284 | 0 | 6.64340742e-08 |
| F_J | 2.744537 | 2.332467 | 7.777107 | 0 | 2.71100419e-05 |
| F_split | 2.725701 | 2.274121 | 8.240813 | 0 | 2.71100419e-05 |
| F_C | 2.750314 | 2.338967 | 7.774064 | 0 | 2.71100419e-05 |
| R | 2.957583 | 2.555360 | 7.869893 | 0 | 6.95307554e-08 |
| R_J | 2.744006 | 2.331810 | 7.778116 | 0 | 2.71100419e-05 |
| R_split | 2.725423 | 2.273819 | 8.240813 | 0 | 2.71100419e-05 |
| R_C | 2.749824 | 2.338347 | 7.775153 | 0 | 2.71100419e-05 |

The maximum spread of the four split losses at any unseen target is 0 nat.

Only the upstream projection can verify agreement of J, split and X on explicitly listed target hits. The aggregate panel cannot identify those hits.
