# Does the final F2 reader use the opening beyond 262K?

[Registered comparisons](DESIGN.md) · [Reproduction](README.md) · [Panel coverage](../donor_65/coverage.json)

**The two native lower bounds did not both exceed zero.** The disabled control matched exactly. The controlled linear lower bound did not exceed zero.

All three predictions use F2 at 10B positions on a single CPU thread with BF16. The final 256 target IDs are identical. Every exchanged token has at least 265,984 intervening positions before the first target.

| View | Native loss | Pointer disabled |
|---|---:|---:|
| 262K crop | 4.473631 | 4.546910 |
| 524K intact | 4.460985 | 4.546992 |
| 524K exchanged | 4.475247 | 4.547335 |

Effects in nats per target. Positive native length and exchange contrasts favor the intact full view. First and later refer to slots of each 32-token block.

| Contrast | Mean [95% interval] | English | Chinese | First | Later |
|---|---:|---:|---:|---:|---:|
| 262K minus intact 524K | +0.012647 [-0.005322, +0.045233] | +0.032159 | -0.006866 | +0.111387 | +0.009462 |
| Exchanged minus intact 524K | +0.014262 [-0.004618, +0.047477] | +0.034794 | -0.006269 | +0.125100 | +0.010687 |
| 262K minus intact, pointer off | -0.000082 [-0.001858, +0.001828] | +0.000820 | -0.000984 | -0.002818 | +0.000006 |
| Exchanged minus intact, pointer off | +0.000342 [-0.002637, +0.002875] | +0.001610 | -0.000925 | +0.002782 | +0.000264 |
| Exchange at fixed addresses | -0.000655 [-0.002937, +0.000855] | +0.000519 | -0.001828 | +0.003036 | -0.000774 |
| Exchange at fixed addresses, pointer off | -0.000656 [-0.003078, +0.000916] | +0.000470 | -0.001782 | +0.002253 | -0.000750 |
| As above, linear paths disabled | +0.000000 [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.000000 | +0.000000 |
| Difference due to enabling linear paths | -0.000656 [-0.003078, +0.000916] | +0.000470 | -0.001782 | +0.002253 | -0.000750 |
| One minus two queries, 262K | +0.000140 [-0.000351, +0.000676] | -0.000011 | +0.000292 | -0.000198 | +0.000151 |
| One minus two queries, 524K | +0.000145 [-0.000210, +0.000476] | +0.000229 | +0.000060 | -0.001808 | +0.000208 |
| Extra length gain from query two | +0.000005 [-0.000560, +0.000590] | +0.000241 | -0.000232 | -0.001611 | +0.000057 |
| Extra exchange contrast from query two | +0.000611 [+0.000150, +0.001059] | +0.000614 | +0.000609 | -0.001336 | +0.000674 |
| Extra length gain with pointer | +0.012729 [-0.005343, +0.045581] | +0.031339 | -0.005882 | +0.114206 | +0.009455 |
| Extra exchange contrast with pointer | +0.013920 [-0.004362, +0.046935] | +0.033184 | -0.005344 | +0.122318 | +0.010423 |

Intervals use 10,000 paired bootstrap draws over ten reciprocal pairs per language. Both directions stay together. The intervals are pointwise and conditional on one training seed. No math or QA histories enter this panel.

## Routing and precision checks

Of 320 scored blocks per view, the following counts track either of the two ordered historical pages. A block may count in multiple columns.

| Full view | In exchanged region | In buffer | Pair differs from crop |
|---|---:|---:|---:|
| Intact | 56 | 0 | 56 |
| Exchanged | 55 | 0 | 55 |

With the pointer and both linear paths off at fixed addresses, 0 of 10,240 target losses and 0 of 320 block inputs differed under exchange. Maximum absolute loss difference was 0.

The intact GPU record averaged 4.4608543 nats. The CPU minus GPU mean was +0.0001304, with maximum absolute per-history difference 0.0046803. All contrasts use CPU scores.

Cropping also resets the state, token positions and counts. Exchanging a prefix at fixed length better isolates its identity. The backgrounds pack multiple source records. Neither language has a target with 262,144 prior tokens from its own record. Even a positive effect could reflect cross-record repetition. This analysis cannot establish reasoning over a single long document or generalization beyond development data.
