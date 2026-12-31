# Separating the observed score from lags, gate history and slot position

This secondary specification follows the [primary freeze](DESIGN.md). Register it before looking at any calibration fits. Preserve the original C versus D decision and the same population, optimizer and intervals. These are diagnostic comparisons, never candidate selection. C has three features. Each secondary fit adds exactly one scalar to C, as does D.

| Control | Added scalar at slot t |
|---|---|
| Last | (q[t−1]−g[t−1])/8, zero initially |
| Gate | Exponential mean of prior g, same 7/8 retention and zero start |
| Slot | t/31, starting at t=0 |

For a direct check use D's fitted weights with the state clamped to zero. This counterfactual must predict exactly like D at the first position. For every document verify C−D = (C−D_zero) + (D_zero−D) on loss, separately for first, later and all slots. Report paired 16K and 4K differences for D against each new fit. Include the difference of differences using the same sampled documents at both widths. A change at the first slot against C comes only from re-estimating its three coefficients.

The state has magnitude at most 1−(7/8)^t at block slot t. Its half-life is 5.19 observed tokens and it resets at every block. The state is informed by observed gate scores. They are neither error labels nor predictions of retrieval correctness. The state does not transport information beyond a block. Above-chance discrimination on an independent long-range task would require separate evidence.

Use original log-keep and log-copy probabilities to recover the baseline logit without inverting a rounded probability. Sum duplicate-ID mass on the 32 positions, with zero for an unsupported observation. Require two valid history pages on all scored blocks. Skip calibration on the empty bank in the streaming reference. For self-fed decoding each branch would have to use its own realized token prefix. A deployment also incurs observation matching and synchronized scalar updates. Savings or overhead require machine measurements.
