# Bounded angular multi-probe diagnostic

The [prospective comparison](DESIGN.md) measures whether distributing 64 posting slots across more buckets changes evidence retrieval in S37 and S38. These are existing step-512 development screens. No weights change and no answer probabilities are computed. Each model has its own output.

## Reproduction

Start at the repository root with the research environment. Use the same public report digest, local step-512 checkpoint, adjacent sidecar and development data root as [query replay](../query_replay/README.md). Supply the independently verified raw file hash of the earlier [coverage result](../query_coverage/README.md) and use the same PyTorch build. Set `SLOT` to 37 or 38 and `OUT` to an existing private scratch directory.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s experiments/icml2027/query_multiprobe/tests
args=(--slot "$SLOT" --sha256 "$REPORT_SHA" --checkpoint "$CHECKPOINT" --data "$DATA"
      --coverage "$COVERAGE" --coverage-sha256 "$COVERAGE_SHA")
python -B -m query_multiprobe "${args[@]}" > "$OUT/probe-$SLOT-a.json"
python -B -m query_multiprobe "${args[@]}" > "$OUT/probe-$SLOT-b.json"
cmp "$OUT/probe-$SLOT-a.json" "$OUT/probe-$SLOT-b.json"
```

Only the two `--coverage` arguments are optional. With those arguments the replayed coverage document must reproduce the pinned CLI bytes, including its original explicit replay hash or null when omitted. Without them the earlier searches and checks still run, and `verified_coverage_sha256` is null. Keep the raw inputs private.

## What the diagnostic counts

* [Online postings](online.py) use four tables with a maximum of 4,096 queues each. Each policy retains 16, 4 or 2 integer IDs per occupied queue. The original bucket is always probed. Singles adds the three individual weak-bit flips. Cube combines the three flips in all eight ways. Equal absolute query margins favor lower bit indices. A dictionary lookup contributes one probe even if empty. Each occupied entry inspected counts once, including IDs duplicated across tables. No overflow list is consulted.
* [Prefix ingestion](lookup.py) streams in 4,096-token chunks and delays insertion of the latest page. The first decision precedes loading the last 32 token embeddings. The later query first sees the same legal pages, then two more after their insertion. The final-key edit reuses that later index. Fixed zeros maintain projection batch shapes when a query or an insertion has only one live row. The online path gathers and scores only the returned candidates, including any nearest-page fill. The prefix embedding bank itself grows with length.
* [Reference searches](diagnostic.py) run separately after the online decisions. The original route must agree with Exact. The common-pool exact lookup uses the first legal pool followed by the later query page. Restricting the exhaustive order to any policy's actual candidate set must reproduce its full ranking. Only then does [grading](summary.py) use the evidence position. All totals cover 20 probes per language and 40 pooled.

## Reading the output

The primary counts are in `overall.reads.next.singles.vs_exact.evidence.selected` and the corresponding `cube` field. A gain means the new method found the evidence when the reference missed. A loss reverses that direction. The cells also count hits at both and misses at both. For each read, `vs_full` uses the exhaustive top 64, 16 or two as the reference for candidates, shortlist or selected pages. `shared_ids` sums set intersections and `selected_shared_histogram` counts shared pages in the pair regardless of order. `slots` supplies the observed set sizes.

`work_totals` records probes, empty probes, inspected entries, distinct postings, fallback additions and scored pages. The adjacent maxima show the worst per-read entry and candidate counts. `changes` compares the same method at two frontiers. Read `first_to_common` for the query change on identical history, `common_to_next` for the two new legal pages and `next_to_edited` for sensitivity to the final key. CPU and original GPU first-read counts remain separate.

More probes can change index traffic and reduce per-bucket coverage. The entry limit gives no guarantee of equivalent latency, bandwidth, language quality or long-context transfer. The reference scans, query projections and index construction are outside the lookup counters. No result affects finalist eligibility.

## Step-512 results

The [S37 sparse](../../../results/icml2027/screens/multiprobe-37.json) and [S38 hybrid](../../../results/icml2027/screens/multiprobe-38.json) outputs each reproduced exactly on two CPU processes. The runs passed the corresponding `coverage-37.json` and `coverage-38.json` and their reviewed digests using the optional flags above. Both prior coverage records and the original timing runs were reconstructed. All eleven generated checks passed twice.

**The default query still found zero of 40 evidence pages under every policy.** The table shows the next query, after the last eight IDs become visible. Each score counts evidence among the two selected pages. Gains and losses compare each modified policy with Exact on the same prompts. Work is averaged over 40 lookups. Counts exclude the separate exhaustive scan.

| Control | Rule | Hits /40 | English /20 | Chinese /20 | Gains / losses | Bucket probes | Entries inspected | Distinct pages scored |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| S37 | Exact | 4 | 0 | 4 | — | 4 | 24.60 | 23.90 |
| S37 | Singles | 8 | 4 | 4 | 5 / 1 | 16 | 31.80 | 29.40 |
| S37 | Cube | 11 | 6 | 5 | 10 / 3 | 32 | 33.23 | 30.25 |
| S38 | Exact | 6 | 2 | 4 | — | 4 | 26.05 | 24.98 |
| S38 | Singles | 6 | 3 | 3 | 2 / 2 | 16 | 32.50 | 30.00 |
| S38 | Cube | 11 | 6 | 5 | 8 / 3 | 32 | 33.83 | 30.70 |

The later query against the earlier legal pool gave the same total hit counts. Replacing the final key with the unrelated key left zero Cube hits on both models. Full cosine search on the intact next query found 27 pages for S37 and 28 for S38. Cube kept at most 61 occupied posting entries in either model on that query. It made eight times as many bucket probes as Exact and inspected more entries on average. Matching the 64-slot ceiling does not match the actual work. The three lost hits in each model also matter.

The [decoder experiment](../boundary_read/DESIGN.md) will test whether a last-token read using the visible key changes predictions. All results use the same development prompts that motivated the design.

| File | SHA-256 |
|---|---|
| multiprobe-37.json | `2c1593411affe65559bf5063c82e9bcd33001c6548915a6455b9b2661329e7e0` |
| multiprobe-38.json | `99ccc920580fb330301866827fd3f0578da1af32d0a509e9fa08a552dc3424ce` |
