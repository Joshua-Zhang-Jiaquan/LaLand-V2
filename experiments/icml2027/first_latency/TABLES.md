# One or two reads at the final F2 weights

[Design](DESIGN.md) · [Reproduction](README.md)

The primary paired median live/single CPU ratio through eight predictions including prefill was **1.00586 [0.91749, 1.02963]**. Above one favors the single read. A positive live minus single difference also favors the single read.

All 16 measured requests used a fresh 16,128-ID synthetic prefix, batch one, native pointer, BF16 autocast without the parameter cache and shared FP32 weights. Live issued two query projections and single issued one for the same block in the untimed checks. Each arm repeated its own output signature.

| Clock | Phase | Live ms | Single ms | Paired ratio | Paired difference ms |
|---|---|---:|---:|---:|---:|
| cpu | Prefill | 565.34421 | 567.85782 | 1.00455 [0.80431, 1.07801] | 2.43349 [-138.25655, 42.20192] |
| cpu | Block preparation | 7.38754 | 6.48584 | 1.12358 [1.04017, 1.17899] | 0.82659 [0.27752, 1.12182] |
| cpu | First score and append | 287.73437 | 285.86460 | 1.01387 [0.96356, 1.15423] | 3.92803 [-10.68904, 44.18034] |
| cpu | Scores 2–8 and appends | 1883.88476 | 1890.51891 | 0.99714 [0.94616, 1.03169] | -5.45588 [-107.31154, 58.99965] |
| cpu | Through first, including prefill | 863.56232 | 855.91164 | 1.02282 [0.86034, 1.05741] | 19.60671 [-139.65279, 47.61640] |
| cpu | Through eight, including prefill | 2751.90971 | 2735.29058 | 1.00586 [0.91749, 1.02963] | 16.01559 [-246.96433, 80.88581] |
| cpu | Total, repeat | 2755.60026 | 2722.19624 | 1.02178 [0.97763, 1.02963] | 58.76474 [-62.31792, 80.88581] |
| cpu | Total, absent | 2751.90971 | 2754.37820 | 0.99918 [0.91749, 1.01016] | -2.29811 [-246.96433, 27.72920] |
| wall | Prefill | 1893.77323 | 1912.51330 | 0.99540 [0.72123, 1.37636] | -7.74937 [-583.09960, 575.28143] |
| wall | Block preparation | 7.43984 | 6.93630 | 1.07760 [0.10049, 1.16908] | 0.63847 [-67.04813, 4.65373] |
| wall | First score and append | 993.81304 | 992.44010 | 1.04581 [0.88669, 1.40627] | 45.88880 [-113.16089, 293.52456] |
| wall | Scores 2–8 and appends | 6268.15133 | 6159.20014 | 1.01768 [0.79110, 1.17707] | 108.95119 [-1503.01174, 1005.34428] |
| wall | Through first, including prefill | 2890.52005 | 2902.43966 | 1.01554 [0.84153, 1.27545] | 45.08033 [-492.06096, 688.89543] |
| wall | Through eight, including prefill | 9193.04421 | 9102.34989 | 1.01692 [0.83047, 1.15114] | 154.03152 [-1714.18300, 1299.75359] |
| wall | Total, repeat | 9090.39572 | 9191.87633 | 1.01722 [0.83047, 1.15114] | 59.30702 [-1714.18300, 1299.75359] |
| wall | Total, absent | 9193.04421 | 9102.34989 | 1.01692 [1.00678, 1.04631] | 154.03152 [61.76818, 393.78636] |

Times are medians. Ratios and differences summarize paired measurements and show the minimum and maximum in brackets. Eight pairs cover two fixtures. Each prediction recomputes the decoder over its 32-slot block. Loading, view construction, external suffix overlays, block writeback and final release are excluded. The ranges describe this shared CPU run and cannot establish GPU speed, quality or scaling.

Python 3.12.3, Torch 2.8.0a0+5228986c39.nv25.06, CPU capability AVX512.

Aggregate SHA-256 `58862ab4a0209f363cf2e7959ff7dc7c9f6c93929c3ef40fbcb4a62312ea1f4f`
