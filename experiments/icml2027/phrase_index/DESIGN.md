# Do recent partial matches displace an older intact phrase?

## Motivation and scope

The [joint switch](../../../results/icml2027/screens/JOINT.md) retained 66 extra linked answers yet failed to improve original single-key recall. The frozen [address selector](../layout_diagnosis/README.md) already saw evaluation on synthetic layouts with isolated keys, revisions and competing matches. A bounded retrieval index can lose the only useful location before the reader sees it. Here we ask whether a different allocation of the same posting bytes can preserve a complete phrase while keeping the number of page reads bounded.

This is an exploratory operator comparison. We know the generator uses eight-token keys and deliberately use that width. The original layouts and selector performance are known. The two new 16K extensions are specified before measuring the new variants. Neither the construction nor a positive result can establish performance on natural documents or on other key lengths. Keep all existing workers, schedules, training configurations and gates unchanged. No accelerator, external evaluation, training data, held-out cases or 524K run.

## Three matched contexts

Use all 16 families of the [frozen synthetic generator](../layout_transfer/README.md). Preserve the seven conditions, five source offsets and nine query shifts. Each of the 5,040 short prefixes has two matched extensions. The 4,064-token prefix and 16,352-token extensions allow 32 slots in the 4K and 16K spans. The first 253 and last one original pages remain identical across all three versions.

* **Short.** Use the original 254 pages.
* **Neutral.** Insert 768 new pages immediately before the final visible query page. In family i draw 12,288 distinct IDs with NumPy PCG64 seeded by [20261230, i, 768]. Sample without replacement from the ascending 248,070-ID vocabulary after excluding the union of the family's original prefixes and labels. Reuse these same added pages for every layout of that family.
* **Crowded.** Change just four of the inserted pages. In inserted pages 740 and 757 replace the first seven positions by the first seven IDs of the query key. In pages 741 and 758 replace them by its final seven. Use zero-based numbering. These four recent partial matches together repeat every key unigram and adjacent pair at least twice. They never contain the complete key or a reply. No original reply, revision, alias or query moves within its page.

Only immutable clean prefixes cross the lookup boundary. Recover the key using the registered shift for construction only. Do not pass the key, query location, domain, layout or arm label to a selector. Check the original family commitments, extension digest, family coverage, disjoint fill, inserted spans and the 28 changed ID positions before invoking the reader. Require byte-identical panel commitments on repetition. Labels can be used after predictions to score the required page, complete address and missing-evidence failures.

## Independent intervention on posting and ranking

Keep the [original protected search](../bridge_probe/conditional.py), bridge, age convention, visible page, exact verification of nominated content and frozen support selector. Choose one lexical pair and one protected pair in each condition. Recompute the protection decision for those lexical nominations using the same guarded bridge. Feeding the same index to two rankers is an offline comparison. Each individual method uses one index, never their union.

| Posting layout | Unigram | Bigram | Consecutive eight | Direct slots probed |
|---|---:|---:|---:|---:|
| Original | Latest two | Latest two | None | 62 |
| Phrase | Latest one | Latest two | Latest one | 55 |

Each entry stores a page number plus one as a 16-bit unsigned integer. Unigrams and consecutive eights each use 2¹⁸ buckets per slot, and bigrams retain the two original slots over 2¹⁸ buckets. Each layout uses exactly 2 MiB of lexical postings plus the same 6 MiB bridge and the same separate page archive. Use the most recent distinct page for the new slot. The new bucket is a deterministic rolling integer polynomial over eight consecutive raw IDs with multiplier 1,000,003 modulo 2¹⁸, starting from zero. A bucket match can nominate a page, never certify a phrase. The newest visible page is excluded. Retain exact lexical scoring, positive-score filtering and the original recency fallback. Count actual candidates, posting slots, updates, page reads, frequency probes and auxiliary allocation. Report the extra verification work. Equal table size does not imply equal runtime.

Cross each layout with two rankers. **Weighted** is the original distinct unigram/bigram score with the same chronological tie break. **Exact first** gives first priority to a complete, contiguous eight-ID match anywhere within both pages, verified by raw equality. Then use the original score and tie break. Keep the whole two-page limit. Do not change the bridge rule, address weights or gate. Preserve the original weighted result exactly on every query. Independently reconstruct latest postings, candidates, ranking, tie breaks and direct pairs, and compare streaming appends with single append.

## Measurements

The primary estimate is the **fraction of crowded direct queries retaining the required reply page in the lexical pair**, phrase plus exact-first minus original weighted. Use all 720 direct layouts, also report neutral minus short and crowded minus neutral for each method. Publish the posting-only and rank-only cells and their interaction. Report gains, losses and all-zero denominators explicitly. Repeat for both required pages on indirect queries. Separate direct retrieval from the protected pair, support retained by the selector, standalone four-ID exact proposals and those actually accepted by the unchanged lookup. Report unsupported commitments on both missing conditions, and stale proposals on revision conditions. The synthetic comparison measures addresses. It cannot infer which answer a language model would generate. Require the original short-panel baseline to reproduce the published selected-reader counts.

Use family-paired percentile intervals on the primary contrast with 10,000 PCG64 draws of 16 whole families at seed 20261230. Repeat the primary mean and quantiles by a second calculation. Treat all placements within a family as dependent. Run two fresh, complete processes under different batch boundaries and require the same public outcomes and counts. Publish only aggregate records. A positive primary lower bound together with no loss in neutral direct lexical success would justify a separate natural-data investigation. No result can nominate a training arm or open another split.
