# Does access to distant text help ordinary predictions?

The step-2,048 paired development report gives an inconclusive 4K-to-16K change in the flat corrected reader. All 40 direct binding probes succeed. A short repeated key does not establish that retrieval helps ordinary text. This analysis is exploratory and uses the same unsealed sources. Training, admission criteria and sealed evaluations stay unchanged.

## Freeze before counting

First use the **F2 step-2,048** checkpoint. The four registered domains each contribute 59 existing documents, one 256-token continuation per document. Keep all 1,888 prediction blocks and all 60,416 targets. Every block's group is determined solely from its past. The retained control is F1 at the same step and exposure. Other checkpoints require their own complete report. No search over length cutoffs, documents or outcomes.

| Group | Definition before predicting each block |
|---|---|
| Local | Both selected pages are also available inside the 4K window. |
| Remote with a contiguous cue | At least one selected page is outside that window and contains the last four visible tokens in order, followed by at least one more token on that page. |
| Other remote | At least one selected page is outside that window, without the cue above. |

The cue is exact within one 16-token page. The extra token's **identity** is irrelevant to the partition. The cutoff is fixed across the eight teacher-forced blocks because the two inputs end at the same place. Selection is evaluated in both windows with the native router. Shift the short-window page coordinates into the full window. Neither the grouping nor the intervention uses correct answer IDs. Additional context can still influence the linear state, writer and position-dependent computation.

## Matched intervention

Score three prefixes for every prediction. S uses the last 4,096 positions. L uses all 16,384 positions. C uses all 16,384 positions and substitutes the address pair obtained in S, leaving the full writer, latent mechanism and total history fixed. Rebuild the sparse and linear partition before the decoder. No other source text changes. The intervention identifies the joint effect of changing which pages receive exact attention and which contributions return to the background. It does not isolate the effect of removing all historical information.

Use the same strict-prefix autoregressive scorer, copying enabled and disabled at readout. Native L and C with identical selected pairs must agree. Primary endpoint is mean full-block S minus L negative log likelihood, in nats per target across all blocks. Decompose it into C minus L for address substitution and S minus C for the remaining change. A positive value favors the longer prefix or the native full address. Also report the first predicted token, effects with the pointer disabled and domain means. Group contrasts are descriptive. The grouping is based on the full router's choice.

Resample whole documents 10,000 times within domain at seed 42. Preserve all blocks, modes and paired addresses when sampling. Reweight by each cell's observed number of blocks. Omit confidence bands when fewer than ten distinct documents contribute or more than 1% of draws have empty denominators. Do not infer training-seed robustness, cross-model wins or long-context capability from a subgroup. Reconcile CPU native losses against the original development report and make numerical differences visible.
