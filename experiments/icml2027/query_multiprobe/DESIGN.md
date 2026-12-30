# Can more angular buckets improve retrieval within 64 posting slots?

This follow-up fixes the policies and comparisons before measuring any revised lookup. The [coverage diagnostic](../query_coverage/DESIGN.md) motivated the question. On the later read its native and exhaustive pairs recovered 4 and 27 of 40 evidence pages for S37 and 6 and 28 for S38. The same development trials inform this design, so all comparisons remain exploratory.

## Fixed search budget

Use the verified step-512 S37 and S38 embedding tables separately. Reuse the [original projection seed](../controls/config.py), four tables, twelve bits per table, FP32 normalized mean of 16 tied embeddings per page and zero-as-positive sign convention. In each table order the 12 query projections by increasing absolute FP32 margin, breaking ties by lower bit index. Denote the three weakest bits in that order by a, b and c.

| Policy | Buckets per table | Newest IDs per bucket | Bucket lookups | Maximum posting reads |
|---|---:|---:|---:|---:|
| Exact | Original | 16 | 4 | 64 |
| Singles | Original, flip a, flip b, flip c | 4 | 16 | 64 |
| Cube | All eight subsets of a, b and c | 2 | 32 | 64 |

Stream legal page IDs in ascending order into independent capped queues per policy, table and bucket. Insert each page into one bucket per table. Delay insertion of the page reserved for recency. Read only the requested buckets, count empty probes, and visit each occupied posting once, including cross-table duplicates. No overflow traversal, replacement probes or query-dependent extension is allowed. Deduplicate the IDs. When fewer than two remain, use the original nearest legal page fill. Score only these candidates by the FP32 inner product of the normalized means with the query. Keep the best 16 and take the top two, breaking ties by smaller page ID. Count the fill separately. The stored cap, actual entries inspected and number of scored pages are distinct quantities.

## Fixed read points and grading

Reproduce the same 20 English and 20 Chinese development probes using [query replay](../query_replay/DESIGN.md). The first read uses only the prefix through token count 16,320. Its query is page 1,019 with legal pages 0 through 1,018. The next read uses the prefix through 16,352, with query page 1,021 and legal pages 0 through 1,020. Also evaluate that later query on the first legal pool and the edited later query on the later legal pool. Change only the last eight IDs using the same unrelated key control. Do not pass an answer, target location, future token or exhaustive ranking into the online search. Use the original grouping for projection arithmetic.

After the bounded decisions are fixed, verify the exact policy against the frozen router and compute exhaustive cosine rankings as a separate reference. The common-pool full ranking uses the same later query and only the earlier legal IDs. Verify the common-pool exact policy independently. Only then grade the evidence coordinate. Abort on a route or budget disagreement. Use generated cases to cross-check all three online policies against an independent exhaustive implementation, including ties, recency, repeated buckets and empty results.

The primary comparison is paired evidence gains and losses for each revised top two against Exact on the intact next read. For every read point and policy report bucket lookups, empty probes, inspected entries, distinct postings, fallback additions and distinct candidates scored. Report candidate, shortlist and pair overlap with Exact and the exhaustive top 64, 16 and two respectively, including zero, one and two shared selected pages. Report evidence gains, losses, both hits and both misses against both references. Also compare first to next, first to the common-pool next query, common pool to all later legal pages, and intact next to edited next within each policy.

Keep denominators of 20 per language and 40 overall. Use a single CPU thread and one trial at a time. Repeat each public aggregate in a fresh process and compare bytes. Publish only counts, metadata and digests. The 64-slot limit covers logical posting reads in this diagnostic. Index writes, projection work, empty bucket probes, deduplication, scoring and the separate reference scans have their own costs. This study cannot demonstrate equal latency, improved answer generation, long-context performance or eligibility. It leaves training, serving, nomination and registered evaluation unchanged.
