# Independent context evaluation protocol

## Capacity and permissions

The [metadata-only audit](capacity.json) uses the historical pre-split source index. It verifies the index checksum and reads document lengths for pilot-eligible English and Chinese CC shards after the historical source and panel exclusions. A second pass discards entire source shards touched by any of the 110 continuation releases or the constructed development set. The original screen draws from a further 167 shards whose identities remain unresolved in this audit. No corpus tokens or sealed cases are needed. Reproduce the aggregate from the pilot data root with `python -m evaluation.capacity --data "$DATA"`.

The counts below are **upper bounds** after whole-shard exclusion, before resolving original screen overlap, duplicate families, content and contamination. Longer candidates also count at shorter minimum lengths.

| Language | ≥16,384 | ≥65,536 | ≥131,072 | ≥262,144 | ≥524,288 |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | 40,247 | 3,087 | 664 | 23 | 2 |
| Chinese | 6,389 | 805 | 192 | 5 | 1 |

Single-document cohorts at 262K and 524K cannot support the planned 200 trials per language from this source. Natural language metrics must report the actual independently cleared count at each available length. Empty cohorts remain unmeasured. There is no basis here for a natural 524K capability claim.

The controlled memory panel needs 199,884,800 positions per language. Packing from documents of 1,024–16,383 positions and permanently discarding each last member's unused tail needs at most 216,267,800 positions per language. Even excluding the 167 largest remaining shards by short-document volume leaves 3,553,910,193 English and 1,424,542,642 Chinese positions before content checks. The worst-case values in the audit bound each column separately. Different columns can correspond to different worst-case exclusion lists.

## Corpus preparation and lock

1. Obtain the independent audit of history, screen, all training stages, prior development, benchmark and split exclusion. Reject exact and near-duplicate families. Pin the audit, tokenizer and source manifest digests. No held-out fitting.
2. After protocol lock, provide the cleared metadata to `capacity.allocation`. Its stable ordering uses only source digests and language. It allocates longest natural spans first, up to 200 per language and length, using the final suffix. A source belongs to a single cohort. Controlled streams use short sources only and consume each source at most once. The plan, families and case-level digests stay private.
3. An independent custodian materializes the assigned streams and freezes their content commitments. `long_context.schedule` verifies 200 distinct streams in every language and length, disjoint member families, tokenizer and audit receipts. The confirmation schedule requires a separately pinned manifest digest. None of these routines loads a sealed split.
4. Keep the 524K standalone launcher on hold. Only score approved inventories within the evidence gates. No held-out payload, selected ID or generated case is included here.

## Measurements

`long_context.score_context` uses the same 256-token suffix with 4,096 positions, full context, and a permutation of historical 128-token blocks that preserves the latest 4,096 positions. Evidence removal requires prior annotations and equal-length neutral replacements. Leave it absent when no annotations exist. Report natural and constructed results separately.

`long_context.evaluate_trial` inserts fresh page-aligned key/value bindings with randomized within-region offsets. The generated block is absent from the entire prefix. The deployed router receives no evidence location. Conditions are intact, evidence removed, a later overwrite, and an unrelated query before and after that overwrite. The five branches reuse only byte-identical prefixes at the model's normal 4,096-token commit boundaries. A depth bin is the floor of ten times the gap divided by the context length. The gap runs from the end of evidence to the beginning of the query key. Each language and length contains twenty documents per bin. The last five bins at 524,288 contribute 100 independent gaps strictly above 262,144 per language.

The report separates raw page availability, coarse or induced regions, candidates, shortlist and selected-page recall, exact recovery given a hit, intact minus removed exact, latest and stale answers, unrelated accuracy and conditional preservation. Oracle selection never contributes to this report. Every condition shares the same generation noise. The independent panel is a different population from the 40 recurring development probes.

`inference.prefill` handles aligned batches without artificial padding. `read` clamps an incomplete clean prompt. `continuation_nll` exposes one preceding token at a time and `choose` requires the declared sum or mean normalization. Generation uses a per-row seed, offset by 1,000,003 per additional block. EOS terminates the visible answer. The evaluator records scheduled block slots separately from visible output length. The implementation rejects requests that would truncate context.
