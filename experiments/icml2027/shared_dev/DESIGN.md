# Single retrieval comparison on the frozen S17 reader

The earlier [development result](../../../results/icml2027/screens/SELECTOR.md) used separate lexical and protected routes. The primary question is whether selecting the protected pages once, then feeding the exact same pair to K/V attention and the raw-ID pointer, preserves the improvement over the original lexical model. A second question is whether changing the shared pair affects language loss in the 28 slots per block that the mixture never directly changes.

## Frozen decisions

Use the S17 step 512 weights, training-only selector, beta 0.5, greedy reveal order, existing random seeds and the same CPU BF16 scoring conventions. The lexical and protected interventions each supply a single prepared bank. Record neural only and neural plus copy under each route. No oracle, reader training, threshold search or GPU allocation. The protected choice may use bridge postings and raw IDs of candidates. Include those costs. Page addresses, token arrays, traces, per-document results and retrieved IDs stay private.

Use all 32 linked documents at 16K and six variants of each of 40 single-key cases. Use the same final 256 tokens on 256 documents with 4K and 16K contexts. No validation set other than this development inventory may be loaded. Preserve both positive and negative effects. The design was specified with the earlier S17 selector results known. Tiny fixtures and an execution smoke on two queries and two text documents inform implementation checks. It is exploratory.

## Comparisons

Report four cells, the protected mixture minus lexical neural reference, the protected neural change, the copying effect within each route and their interaction. Report linked full-answer exact and answer-token-weighted causal NLL separately. Include the first query per document, all four task strata, 40 original and removed net single-key outcomes and the five other layouts individually. Use equal-domain suffix NLL including all positions, the change on inactive slots, the penalty on unsupported targets and 4K minus 16K. Positive NLL differences mean degradation.

Keep document pairs aligned for 10,000 common resamples within language by task for linked outcomes, within language for single-key cases and within domain for text. Report percentile 95% intervals at a single training seed. Preserve the six single-key conditions as repeated measurements, with no multiplication of the effective sample count.

## Integrity

Each cohort has a fixed order and one persisted receipt per completed document or text batch. Re-entry requires the last independently logged digest. At final replay require input identities, reference page pairs, copy support, ordered prefixes, cost identities, finite scores and exact sample counts. Reject future pages, changed bindings, extra lookups or an inconsistent score decomposition. Compare the lexical neural branch with the original CPU baseline. Distinguish structural counters and per-index payloads from measured hardware latency or end-to-end peak memory.
