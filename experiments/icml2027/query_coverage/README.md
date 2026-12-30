# Where the native page search loses evidence

The [design](DESIGN.md) uses the same 40 development probes as [query replay](../query_replay/README.md). It compares the native sparse and hybrid control searches separately against an exhaustive scan over the same legal page embeddings. The calculation uses the retained step-512 table. It reads no test or confirmation split and computes no answer score.

## Reproduce one arm

From the repository root, use the existing research environment. Supply the reviewed public report file digest, retained step-512 checkpoint with adjacent sidecar, and the same development root as the original replay. Use slot 37 for sparse or 38 for hybrid. Keep all inputs and individual cases private.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s experiments/icml2027/query_coverage/tests
args=(--slot "$SLOT" --sha256 "$REPORT_SHA" --checkpoint "$CHECKPOINT" --data "$DATA")
python -B -m query_coverage "${args[@]}" > "$OUT/coverage-a.json"
python -B -m query_coverage "${args[@]}" > "$OUT/coverage-b.json"
cmp "$OUT/coverage-a.json" "$OUT/coverage-b.json"
```

To cross-check an independently saved original replay from the same environment, add `--replay "$REPLAY" --replay-sha256 "$REPLAY_SHA"` to both calls. The file digest and all decoded fields must agree. `query_replay_sha256` always refers to the original CLI's sorted, indented output with its final newline. The optional `verified_prior_sha256` commits to the exact supplied bytes.

The [binding checks](../query_replay/binding.py) verify the control source, report, request, checkpoint and sidecar. The original panel loader verifies its own digest. The driver maps the retained checkpoint on CPU, accesses the token table, and processes one row at a time. CPU FP32 search uses up to 4,096 embeddings per lookup chunk, up to 1,022 completed page means and one exhaustive score per legal page. The original reference route also uses bounded candidate gathers. No all-pairs score matrix or full decoder is built.

## Read the counts

The [search](search.py) receives the visible prefix. It uses the original grouping for projection, with fixed zeros for the opening block when reproducing the first read. It excludes the query page from both searches. The intact and edited decisions must match all ordered native candidate, shortlist, selected and region slots before [grading](grade.py) uses any placement. The unrelated-key change is limited to the final eight prompt IDs. The automatic recency page is outside this diagnostic.

* `native_outcome_by_full_rank` counts the five exclusive outcomes against four exhaustive rank ranges at each intact read. A projection miss has no same-table bucket match. A posting loss has a match beyond the newest 16 in every matching table. An admitted page may miss the 16-page shortlist, miss the chosen pair, or be selected. The four rank bins sum across all outcomes to 20 per language or 40 pooled.
* Each paired table reports hits before and after the named comparison, hits at both, misses at both, gains and losses. In `native_to_full_top2` a gain is a page recovered only by exhaustive search. A loss means the bounded search promoted a lower-ranked page into its selected pair.
* `first_to_next` uses each read's full legal pool. `next_to_edited` compares the intact next query with the unrelated-key query. The `collision` and `posted` fields cover membership before and after capping. `fallback` counts admission by nearest-page fill. It is already included in `candidates`.
* `first_to_next_common_pool` fixes the historical pool at 1,019 pages and changes the query. `next_common_to_all` keeps that next query and adds the two newly legal pages. On an unchanged deterministic ordering the latter can lose evidence from a fixed top count but cannot gain it.
* `first_reference` retains the original GPU counts and signed CPU differences. A matching total does not guarantee matching trials. CPU reduction order can affect near ties.

These measurements describe retrieval on a reused development panel. They do not establish a downstream generation benefit or a feasible serving cost for exhaustive search.

## What the trained lookups missed

Two fresh processes for each arm reproduced the [S37](../../../results/icml2027/screens/coverage-37.json) and [S38](../../../results/icml2027/screens/coverage-38.json) aggregates exactly. They also reconstructed both [original replay files](../query_replay/README.md#step-512-development-result). We passed the corresponding original replay file and its digest explicitly in both repetitions. All eleven generated tests passed in each of two processes.

| 40 intact development prompts per arm | S37 sparse | S38 hybrid |
|---|---:|---:|
| First read, native pair / exhaustive pair | 0 / 0 | 0 / 0 |
| Next read, native pair / exhaustive pair | 4 / 27 | 6 / 28 |
| Next query on the first pool, exhaustive pair | 27 | 28 |
| Next read, exhaustive top 16 | 33 | 34 |
| Next read, exhaustive top 64 | 35 | 35 |
| Next read, exhaustive pair after unrelated key edit | 1 | 1 |
| Next read, exhaustive pair in English / Chinese | 14 / 13 | 15 / 13 |

For the intact next query, the native and exhaustive pairs shared the evidence in four S37 and five S38 prompts. Exhaustive scanning gained the evidence on 23 prompts for each model and lost it once for S38. Each complete search used 1,021 eligible page scores in this diagnostic. The native algorithm considers at most 64 postings before deduplication, fill and ranking. Direct exhaustive search is an expensive reference.

| What happened to a page in the exhaustive top two on the next read? | S37 | S38 |
|---|---:|---:|
| No same-table angular bucket matched | 22 | 21 |
| Matched, outside every capped posting list | 1 | 2 |
| Removed during shortlisting or pair selection | 0 | 0 |
| Selected | 4 | 5 |
| Exhaustive hits | 27 | 28 |

The next query and first query also differ in the 16 tokens used to form the mean. Both the common-pool comparison and the key edit support testing when the model issues its lookup. Most later misses of high-ranked pages occur in the angular index. The [next experiment](../query_multiprobe/DESIGN.md) varies the number of buckets read while holding the posting budget fixed. The 40 trials informed the design. These checks leave answer generation, long-context recall and compute cost unresolved.

| File | SHA-256 |
|---|---|
| coverage-37.json | `850ae869dfd37c674270875cbcc3d1c7acf4692bb3b70c0e277a03d274f08c9c` |
| coverage-38.json | `3611b89da280580e66b825208aedbc98bca9562de20ac4ac68eb951f835ac4c5` |
