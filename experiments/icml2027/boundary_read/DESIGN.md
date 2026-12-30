# Does a timely page read change the first answer?

The [coverage check](../query_coverage/README.md) found zero hits under exhaustive search for the first prediction in both step-512 controls. When the last key was visible, a fresh search over the same legal pages found 27 of 40 sparse and 28 of 40 hybrid probes. The following protocol is fixed before executing the decoder interventions. This is exploratory work on the same development prompts. It cannot alter any screen, continuation, eligibility threshold or paired selection.

## What to change

Load each of the registered S37 and S38 step-512 checkpoints on CPU. Use one thread, inference mode and FP32. Use the exact 16,384-position development prompts from the [original replay](../query_replay/DESIGN.md), 20 English and 20 Chinese, each intact and evidence removed. Preserve the 16,352-token prompt and canonical four-token answer. Do not use confirmation data.

Compute a shared state from the first 16,351 visible IDs for each history, using the frozen model and its usual 4,096-token chunks. The final open block contains 31 tokens. Branch from that immutable state, change the selected pages for **one final visible token**, commit that token and use its logits to predict the first answer token. Keep all earlier states, page keys, local attention, recency and background rules. Never recompute an earlier hidden state using the later key. This is an extra read at a known prompt boundary. It does not implement or measure a one-read-per-block model.

All choices use exactly two distinct pages from indices 0 through 1,018, excluding the recency page. The refreshed queries use the latest 16 visible embeddings, including the last key, against this same pool. No live ranking has access to the answers, evidence coordinates or future tokens. Compute rankings before grading or constructing the two oracle arms. Keep interventions separate even when they select identical ordered pairs.

| Intervention | Pair at the last visible token |
|---|---|
| Native | Original pair from the frozen open block |
| Exact bucket | Same four angular lookups with the refreshed query |
| Singles | Sixteen bucket probes with at most 64 postings |
| Cube | Thirty-two bucket probes with at most 64 postings |
| Full | Exhaustive cosine ranking of the 1,019 eligible pages using the refreshed query |
| Evidence | The known evidence location and one legal companion |
| Wrong | A distractor 17 pages later modulo the legal pool and the same companion |

The bounded variants follow the [fixed posting rules](../query_multiprobe/DESIGN.md). Choose the first native page distinct from both oracle addresses as the companion. If necessary take the most recent other eligible page. Use the same procedure on the removed history, where the original evidence address contains ordinary text. The oracle branches require hidden placement information and can never count as deployable retrieval.

## Outcomes and checks

Use the deployed greedy four-ID prediction method after each commit. No teacher forcing enters generation. Compute log loss of the correct first token only after obtaining the scores. Per model the primary contrasts are the intact first-token loss for **Evidence minus Wrong** and **Full minus Native**. A negative difference favors the first named variant. Record each arm's first-token accuracy, greedy exact match, page-hit count on intact prompts and intact minus removed net exact. Report the other variants and the same comparisons on removed histories as descriptive checks. Retain adverse outcomes, even if no answer changes. Resample 20 paired prompts with replacement per language, sharing the draw across histories and variants. Report pointwise percentile 95% intervals from 10,000 PCG64 draws with seed 20261230. Do not pool models or claim independent replication.

On generated inputs verify both reader families, address legality, identity with the native split call and invariance to branch order. With real probes check the intact read counts against the independently reproduced common-pool index measurements and report the CPU native split against the published GPU counts. A different final chunk can change rounding. Record discrepancies. Retain a private digest and one recoverable unit per prompt pair. Verify coverage and replay the analysis independently before releasing only aggregate results. No additional GPU allocation is requested.
