# Conditional routing in a single lexical index

Can the model access a record that shares no words with the visible query? Keep the same 16-token pages, the three latest distinct page IDs per bucket and the 6 MiB lexical table per request. The [proposed lookup](lookup.py) allocates 46 of the original 62 posting slots to the direct query and 16 to a conditional query. Both use the same ordered event list. Only the final pair and the automatically included most recent page enter the corrected K/V read. No extra K/V fetch, loop, learned parameter or write is required. The additional ID accesses and serial dependency have a cost.

## Policy fixed before development scoring

1. Exclude the visible page from nomination. Read the latest eligible posting of each query token and up to two of each adjacent pair. Apply the native exact comparison, repeated-key rule, recency weighting and fallback. Call the first two pages A and B.
2. Take up to the last eight adjacent pairs in A that are absent from the query. For each, read the two most recent postings. This budget includes collisions, repeated addresses and any postings consumed by A or B. Deduplicate by page for the final shortlist. C can be any page in this second set other than A or B.
3. Count distinct exact trigrams shared by the query with A and B as F and S. Let R count distinct trigrams shared by A and C with neither constituent bigram in the query. Maximize R, preferring the newer page on ties. Replace B only if both A and B are present, min(F, R) is at least two and it exceeds S. The first stage can differ from the native reader because it uses one posting per unigram.
4. Finish the original partition, normalized linear read, exact read and optional residual correction with the resulting pair. Keep all addresses fixed throughout generation. The new [reader](reader.py) binds this operation privately and explicitly marks the new configuration. Running jobs and default model construction remain unchanged.

The [earlier bridge](../bridge_probe/README.md) uses a separate bigram index and frequency reads. The [rank-protected comparison](../bridge_probe/CONDITIONAL.md) searches both that bridge and the complete lexical selector. Their results informed this design. The current rule trades part of the original unigram budget for a second lookup in one table. It cannot recover an arbitrary alias whose source page is missing from the first pass.

## Training-only coverage

Replay the [same three previously examined training packets](../bridge_probe/TRAINING.md). The [scorer](training.py) verifies all release and data checksums. It checks the original marginal counts against the frozen earlier replay and uses labels only after selection. Every query sees its own strictly bounded prefix. These are repeated queries from 3,072 training rows, with 16 queries per row. Counts describe routing, with no language-model inference or evidence of generalization.

| Task | Queries | Original 62 | Direct 46 | Conditional 46 + 16 | Earlier protected dual search |
|---|---:|---:|---:|---:|---:|
| Two-hop | 12,256 | 15 | 17 | 10,594 | 10,958 |
| Two operands | 9,808 | 8,753 | 8,749 | 8,749 | 8,754 |
| Direct span | 19,744 | 19,067 | 19,067 | 19,064 | 19,009 |
| Updated record | 7,344 | 7,117 | 7,117 | 7,117 | 7,112 |

[Full counts](training_counts.json) and [historical protected counts](../bridge_probe/evidence/conditional-coverage.json) use complete required evidence among the two selected pages. Two-hop recovery rises from 0.12% to 86.44%. The new method loses four operand cases and three spans. Protected dual search still finds 364 additional two-hop pairs in aggregate. Compute, route quality and answer quality need separate comparisons.

## Cost and reproducibility

Each query reads up to 62 postings, plus the provisional two pages' raw IDs for reranking. One flat ID archive holds 4 bytes per token. The implementation charges repeated gathering from archive chunks. The additional search and trigram comparisons replace part of the original token comparisons. The final pair can change even without a successful second hop.

[Single-thread synthetic CPU times](cpu_timing.json) include the selector only. Both orders received two warmups and eight timed repetitions. At batch one the 16K parallel lookup took 43.38 ms for the original and 41.54 ms for the conditional selector. A single read on an existing prefix took 0.381 and 0.878 ms. At batch eight those single-read times were 0.845 and 1.363 ms. The timing fixture has substantial artificial repetition. The two selectors chose different pairs for about half its prefill queries. CPU results cannot establish H100 cost or whole-model throughput.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m pytest -q -p no:cacheprovider --import-mode=importlib experiments/icml2027/one_index/tests
python -B -m one_index.training --training-root "$TRAINING_ROOT"
python -B -m one_index.cost --device cpu --repeats 8
```

## Frozen-reader intervention

Start with F2 and F1 step 2,048 of round four. Use the existing 32 bilingual development documents, all 512 queries and 1,999 answer tokens. Primary exploratory endpoint is exact greedy generation on all 128 two-hop queries. Report complete page coverage, first-token accuracy, answer NLL and copy-off results alongside it. Include all three other task types, stale replies and changes in ordinary 4K text loss. Resample whole documents within task and language using 10,000 paired draws at seed 42. Four documents per language and task give limited resolution. These are reused development sources and a single seed. No test panel, selection gate or deployment settings change.

The [intervention](development.py) shares the frozen tensors and clean committed prefixes. It scores both selectors using the native AR decoder. It checks that the full prediction bank equals the native bank given the same prefix-derived pair. This verification introduces duplicate work and supplies no timing estimate. The answer scorer alone sees the annotations. An improvement in page recovery without better answers would motivate training to use the extra information before making any scaling decision.

```sh
python -B -m one_index.development --pilot "$PILOT" --private "$PRIVATE" \
  --expected "$PAYLOAD_SHA256" --checkpoint "$CHECKPOINT"
python -B -m one_index.development --pilot "$PILOT" --private "$PRIVATE" \
  --expected "$PAYLOAD_SHA256" --receipt "$RECEIPT"
```

Keep per-document receipts outside the result directory. To resume an interrupted run, supply both the checkpoint and the last independently retained cumulative receipt. For aggregate replay omit the checkpoint. The receipt binds the immutable response files and code version. Private predictions, labels and data remain outside the repository.

## Paired language check

Reuse the [registered development texts](../shared_text/README.md). Each reader sees the same frozen checkpoint and committed prefix. Recompute its own answer block states and scores with the assigned selector. Report how often the final pair changes and the full per-domain losses with the copy head active and disabled. Test the shared prefix against two independent prefills.

```sh
python -B -m one_index.text --pilot "$PILOT" --primary "$PRIMARY" --base "$BASE" \
  --checkpoint "$CHECKPOINT" --expected "$PAYLOAD_SHA256"
```

### Review before scoring

A second review separated the effect of using 46 direct postings from the effect of redirecting the second address. Score the provisional direct pair as a third condition, using only its observed prefixes. Compare native against provisional, provisional against final, and native against final. The native comparison remains primary. Binary outcomes are hit counts with gain expressed as a proportion. Record changes to ordered pairs, including reorderings. Training reports list changed sets and reorderings separately.

The initial prototype also included unranked residual postings in diagnostic shortlist positions after the selected pair. The revision excludes every unselected residual posting. The verified direct ranking supplies the remaining positions. This leaves both selected IDs unchanged. Reproduce the earlier training counts exactly before interpreting the new results. The cost report distinguishes packed training lookup, write-only commit and read-only queries. The counters for exact candidate comparisons are separate from novelty, distinctness and boundary hash checks.

The revised implementation [reproduced the same training counts](training_counts.json) byte for byte after excluding unverified residual postings from diagnostic shortlist tails. A [timing recheck](cpu_recheck.json) compares both on the same inputs. The original `prefill_16384` label refers to packed lookup and index update for all blocks. A clean context commit uses the same write-only function for both variants. Its timing differences illustrate shared-host variability. In the second run, a single query cost 0.384 ms versus 0.880 ms at batch one and 0.844 ms versus 1.384 ms at batch eight. The proposed route is slower on these CPU queries. The packed and write measurements do not establish a speedup.
