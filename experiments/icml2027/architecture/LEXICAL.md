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

The simulator constructs postings from complete training prefixes by sorting before each query. It enforces the bounded table and lookup limits, while prefill time and CPU throughput are outside this comparison. The model implementation below updates the table per completed segment and reuses the token archive for reranking. Per-layer traffic and replay still require qualification on the target hardware. A 524,288-token raw ID archive requires another 2 MiB per stream. Verify collision and recency failure rates as length increases. Treat this option as one existing router comparison, keeping the overall search budget unchanged.

The safe results are [uniform](evidence/lexical_uniform.json) and [boundary-weighted](evidence/lexical_boundary.json). Use the [architecture environment](README.md) and the three pinned training bundles. No held-out panel is needed.

```bash
python experiments/icml2027/architecture/tests/lexical_probe.py --training-root "$TRAINING_ROOT"
python experiments/icml2027/architecture/tests/lexical_probe.py --training-root "$TRAINING_ROOT" --boundary
python -m pytest -q experiments/icml2027/architecture/tests/test_lexical.py
```

## Model option

Use the standard [training and inference API](README.md). Both masked and autoregressive decoders support the boundary-weighted variant. The uniform rule remains a simulator comparison.

```python
cfg = architecture.preset(
    "200m", retrieval="lexical", supervision="none", archive="device",
    memory="gated", correction="surviving", copy_dim=64,
)
model = architecture.build_model(cfg)
```

The model freezes and bypasses both learned router projections, while preserving their parameter names for strict weight reuse. Its router auxiliary loss is zero. Training evidence never enters the selector. The scorer can still apply marked forced-page, no-sparse, no-copy and value-shuffle diagnostics. Disable the pointer by setting `copy_dim=0`. Both choices keep one shared int32 raw token archive in `Carry.copy_ids`. The former projected route archive has zero feature width. This option requires complete device-resident archives, at most 262,144 text IDs and a maximum length of 524,288 tokens. The FIFO eviction control is incompatible with access to older pages.

[lexical.py](lexical.py) sorts 31 integer events per new page within a segment. Consecutive occurrences of the same bucket on one page form one run. Two backward jumps past complete runs give the preceding distinct pages for each key. Merge with the latest two IDs of the prior segment. The three ranks in each bucket are nondecreasing, so an integer maximum over all writes commits the new state without mutating its predecessor. A segment's first block reads the prior table, skipping rank zero because the automatically read page owns that rank. Internal block boundaries use the two predecessor lists of the immediately preceding page. Future writes cannot enter either result. Read-only decoding never inserts speculative pages, even with a partial answer prefix.

For every query, exact token comparisons and adjacent matching diagonals remove hash collisions. Repeated visible features use their latest position. Scores are integer multiples of the formula above. Ties prefer the larger absolute page ID. The selector returns 62 ranked candidate slots with padding, followed by the first 16 as shortlist and the first two as actual historical reads. An automatic recent page is accounted separately. The four reported region IDs are induced by the shortlist. They measure no independent coarse search.

## Resource checks

`diagnostics["lexical"]` reports counts for one preparation call. The [profile driver](tests/profile_lexical.py) accumulates those counts across segments and separately times a tiny training step including replay. Counts describe application-level operations, including padded lanes. Each query uses 62 posting probes, 15,872 token equality comparisons and 13,950 neighboring-pair checks across candidates. Each new page contributes 31 sorted events and 93 integer write offers. A new segment with a prior table also reads up to two prior entries per event and 62 entries for its first query. Sorting cost depends on segment length. The 62-slot search is independent of total history.

One current index uses 6 MiB per row. Functional insertion creates a fresh snapshot, including when committing a single generated block. A raw ID archive uses 64 KiB at 16K or 2 MiB at 524K. The existing doubling scheme gathers from every live archive chunk. Its physical reads and merge work vary with history. Replay may retain earlier snapshots at group boundaries. These costs are additional to K/V, the linear memory and the language model.

In a [single-thread CPU measurement](evidence/lexical_profile.json) the two segmentations at each length gave identical ranked pages and identical final posting tables. These rows time only the index and raw ID archive on synthetic tokens from the 248,070-ID vocabulary.

| Positions | Segment | CPU ms | Posting probes | Snapshot writes | Raw ID gather bytes |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 16,384 | 40.5 | 31,744 | 6 MiB | 2,064,384 |
| 16,384 | 4,096 | 44.4 | 31,744 | 24 MiB | 2,580,480 |
| 524,288 | 8,192 | 1,462.2 | 1,015,808 | 384 MiB | 199,213,056 |
| 524,288 | 4,096 | 1,570.8 | 1,015,808 | 768 MiB | 231,727,104 |

The full tiny FP32 model used 16,384 positions, gated memory, two persistent deterministic rounds and the copy head. Packed and streamed objectives differed by less than 0.000001 and all 64 trainable gradients matched within absolute 0.00001 and relative 0.001 tolerance. The packed run spent 46 ms in lookup. With four 4,096-token segments in groups of two, the streamed run retained one index snapshot before backward and spent 124 ms in lookup over four forward calls and six replay calls. These are single-run CPU diagnostics. GPU performance, full-model 524K behavior and accuracy with general source offsets remain open. The [shifted-source comparison](RANK.md) shows why page retrieval alone is insufficient.

```bash
python -m pytest -q experiments/icml2027/architecture/tests/test_lexical_model.py
python experiments/icml2027/architecture/tests/profile_lexical.py --out lexical-profile.json
```
