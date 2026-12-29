# A bounded lexical prefix proposal

The [training-only binding audit](BINDING.md) found that sharing the last prompt token alone leaves many plausible pages. This simulator explores one replacement routing option. There is no change to any trained model or active configuration. Source [lexical_probe.py](tests/lexical_probe.py) includes both the index and the separate scoring code.

## Mechanism

Each 16-token page emits its token IDs and adjacent token pairs. One direct table stores unigram postings. A second stores hashed pair postings. Each bucket keeps the three latest distinct page IDs. The most recent completed page is already read automatically, leaving two admissible matches per key. Each table has 262,144 buckets. Together they use 6 MiB of int32 storage per stream.

At a block boundary, use every token and adjacent pair of the most recent complete page. This gives at most 62 posting probes, including possible duplicates. Deduplicate candidate IDs and compare their actual tokens and adjacent pairs. Count a distinct token match once and a distinct pair twice. Resolve ties by preferring a more recent candidate. If fewer than two candidates remain, fill using earlier pages. The selector receives just the clean prefix. It has no task type, annotated offsets, string constants, source locations or labels.

The first variant scores these matches uniformly. The second gives a smooth preference to the most recently observed tokens. If a matching unigram or pair ends at zero-based position j within the visible page, its contribution is multiplied by 1 + j/16. Repeated query features use their latest occurrence. This weighting was proposed after seeing the uniform ranking failures. It is exploratory.

## Training-only screen

On the first query in each linked training row, the scorer used identical candidate pools for both variants. The table shows actual counts. For arithmetic, both operand pages are required. For related lookup, both hops are required. Updates require the current record.

| Task | Rows | All required in candidates | Uniform top two | Boundary-weighted top two | Uniform reply first | Boundary-weighted reply first |
|---|---:|---:|---:|---:|---:|---:|
| Span | 1,234 | 1,204 | 1,169 | 1,204 | 391 | 1,197 |
| Related | 766 | 30 | 5 | 7 | 0 | 0 |
| Update | 459 | 447 | 447 | 447 | 352 | 342 |
| Arithmetic | 613 | 563 | 563 | 563 | — | — |

Of 843 first-ranked span errors under uniform overlap, 834 returned a distractor containing the complete visible fragment immediately before the annotated query. This was checked only after selection. The training generator reuses text for filler. A repeated filler fragment can therefore match as strongly as the requested binding. Boundary weighting reduced that count to 25 distractors in 37 first-ranked errors. It increased stale-first update reads from 94 to 104. The low two-hop coverage remains a separate limitation. These counts measure page routing only. They do not establish answer accuracy, success on new data or long-context behavior.

## Scope and next comparison

The simulator constructs postings from complete training prefixes by sorting before each query. It enforces the bounded table and lookup limits, while prefill time and CPU throughput are outside this comparison. A production variant would update the same table per completed segment, reuse a token archive for reranking, report per-layer and host traffic and qualify replay on the target hardware. A 524,288-token raw ID archive requires another 2 MiB per stream. Verify collision and recency failure rates as length increases. Treat this option as one existing router comparison, keeping the overall search budget unchanged.

The safe results are [uniform](evidence/lexical_uniform.json) and [boundary-weighted](evidence/lexical_boundary.json). Use the [architecture environment](README.md) and the three pinned training bundles. No held-out panel is needed.

```bash
python experiments/icml2027/architecture/tests/lexical_probe.py --training-root "$TRAINING_ROOT"
python experiments/icml2027/architecture/tests/lexical_probe.py --training-root "$TRAINING_ROOT" --boundary
python -m pytest -q experiments/icml2027/architecture/tests/test_lexical.py
```
