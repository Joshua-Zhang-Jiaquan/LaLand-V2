# What made longer context more expensive in language loss?

**On S17, changing either kind of read reduced the 16K loss on this development panel.** With the entire prefix still encoded, rebuilding only the additive read from the recent span lowered causal loss by 0.003346 nats per token [0.002172, 0.004634]. Restricting the search instead lowered loss by 0.011005 [0.001228, 0.020322] and removed all 1,191 distant page slots. The first intervention still permits exact distant reads. Test that option on questions that require the older pages before considering any architecture change.

[Design](../../../experiments/icml2027/read_horizon/DESIGN.md) · [Aggregate](read-horizon.json) · [Reproduction](../../../experiments/icml2027/read_horizon/README.md) · [Public verification](../../../experiments/icml2027/horizon_results/README.md) · [Parent](SHARED.md)

## Paired comparison

S17 is the 200M lexical model at step 512, seed 42. The same 256 documents supply eight 32-token prediction blocks each, totaling 65,536 scored suffix tokens. Full and recent refer to the visible part of the full 16,384 positions or the fixed last 4,096 positions. The four 16K interventions hold the encoder history, absolute positions, visible page and trained pointer weights fixed. The separate 4K comparison has its own encoder pass. The table gives causal next-token loss in nats per token. Lower is better.

| Cell | Additive state | Lexical search | Loss | Reduction from FF | Paired 95% interval | Documents better / worse / tied |
|---|---|---|---:|---:|---:|---:|
| FF | Full | Full | 7.074343 | — | — | — |
| RF, primary | Recent | Full | 7.070996 | 0.003346 | [0.002172, 0.004634] | 174 / 82 / 0 |
| FR | Full | Recent | 7.063338 | 0.011005 | [0.001228, 0.020322] | 140 / 94 / 22 |
| RR | Recent | Recent | 7.061424 | 0.012919 | [0.002948, 0.022258] | 151 / 105 / 0 |
| S | Separate 4K | Separate 4K | 7.062619 | 0.011724 | [0.001888, 0.021033] | 155 / 101 / 0 |

The recent sum uses only additive page writes within the span. Each exact page is subtracted only if it contributed to that sum. For RF, earlier pages can still reach the exact bank and copy head. The count adjustment follows the retained mass. The treatment combines this adjustment and the choice of included writes.

## How the effects overlap

Restricting the lexical search changed at least one selected page in 920 of 2,048 blocks from 234 documents. In 585 blocks both ordered slots changed. All 920 affected blocks originally included a distant page. FF minus FR was 0.024497 [0.002723, 0.045940] in that subset and exactly zero on the other 1,128 blocks. A row-level gain on this panel does not imply distant evidence was irrelevant.

The sum of the two individual improvements overstates their combined gain by 0.001432 [0.001020, 0.001870]. Averaging the two possible orders of intervention gives the following decomposition of the original 16K minus 4K loss. Confidence intervals here and above are pointwise paired document intervals from 10,000 resamples within the four equally weighted domains.

| Term | Nats per token | Paired 95% interval |
|---|---:|---:|
| Additive read | +0.002630 | [0.001516, 0.003854] |
| Historical page search | +0.010289 | [0.000512, 0.019589] |
| RR minus S, residual | −0.001195 | [−0.003094, +0.000747] |
| Total, FF minus S | +0.011724 | [0.001888, 0.021033] |

The residual includes everything that still differs after the two restrictions. It cannot identify the separate effects of positions, hidden history and numerical differences.

## Domain results

Each row uses 64 documents. Positive values mean the indicated restriction reduced loss. English showed a negative point estimate for restricting search, with substantial uncertainty.

| Domain | Recent additive state, FF minus RF | Recent search, FF minus FR | Blocks with changed pages / 512 |
|---|---:|---:|---:|
| English | +0.002227 [0.000904, 0.003613] | −0.007569 [−0.030736, 0.011787] | 248 |
| Chinese | +0.004022 [0.001826, 0.007089] | +0.028520 [0.006898, 0.051221] | 241 |
| Mathematics | +0.001588 [−0.000636, 0.003719] | +0.015385 [0.000532, 0.031432] | 206 |
| QA | +0.005548 [0.002387, 0.008867] | +0.007682 [−0.010137, 0.024437] | 225 |

## Scope and integrity

The single-threaded CPU BF16 replay resumed from sealed batches after shared host memory pressure. All 128 batches completed. The full read reproduced the parent. Both reviews of the same packet produced identical aggregate bytes, SHA-256 `1b87af6de0804e7d14c884fb6037464f584dfe57722362ea01441e9cd2c20165`. The public arithmetic checks and five checker tests passed. A second review checks reproducibility of the analysis and adds no observations.

This is an exploratory comparison on one known development panel. It does not establish a training change, higher task accuracy, a latency advantage or a result above 16K. The 38-arm screen and locked suites remain unchanged.
