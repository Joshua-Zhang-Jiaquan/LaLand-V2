# One pair for S17 and the content reader

This is a post hoc CPU development diagnostic. It leaves the checkpoint, copy head, selector, content reader and four-reveal diffusion schedule frozen. It contains no checkpoint or document loader. It makes no claim of a training gain, faster inference, equal lookup work or held-out generalization.

## Paired design

Run each row under both route conditions. Each route produces both probability conditions from the **same** preparation.

| Route | Native output | Mixed output |
|---|---|---|
| `native` | S17 with the deployed lexical pair | Same pair and S17, plus the fixed half-strength ID reader |
| `protected` | S17 with the rank-protected pair | Same protected pair and S17, plus the same ID reader |

Compare native outputs across rows of this table to isolate the routing change. Compare mixed and native within a row to isolate the reader at fixed routing. The earlier `chain_dev` experiment allowed a distinct protected lookup for the ID reader. Its aggregate measures a different intervention. The selector can mask the companion **inside** the ID reader. This never changes the pair used by the S17 copy head or exact K/V attention.

## Flow and causality

* `route.Core` binds the frozen `architecture.network.Model.prepare` bytecode to private dependencies for one call. It does not patch model classes, process globals or the checkpoint. It accepts only CPU evaluation with lexical retrieval, local single-pass additive surviving correction, 64-wide copy and token diffusion.
* Clean prefixes pass through the original 4096-token commit loop. This S17 variant skips all routing during a commit. Its K/V and linear writes are route independent. Native commits build the deployed lexical index. Protected commits instead build a single `ConditionalIndex` sharing its int32 ID storage with the copy archive. Only the newest page stays out of the protected postings until the next append. Keep the enclosing stream to continue a protected prefix.
* At a query, native uses one lexical decision. Protected uses one `compare_routes()` decision including its direct and bridge searches, retaining the direct first rank. It never also calls the model's lexical lookup. Search candidates use raw IDs only. The permissive alternative is unused. Neither condition passes force, task, evidence, oracle pages, answer length or gold IDs into selection.
* The two unique chosen pages must strictly precede the separate recency page. The original partition reads these three pages once from K and once from V. It removes the two selected contributions from the old linear aggregate, which already excludes recency. A diagnostic recomputation verifies the frozen additive subtraction exactly and incurs extra CPU work. This check concerns the implemented subtraction, without certifying real-arithmetic accuracy.
* The existing copy head gathers the two pages' IDs once. The second reader receives those bank IDs, their positions and the final 16 visible IDs. No archive handle reaches that reader. Each reveal reuses the same bank. Both generations finish before a target affects scoring. A linked continuation commits clean source text, including preceding real answers.
* For terminal batched language scoring, each protected decision precedes insertion of its clean block. Native uses the original exclusive prefix lookup. The encoder computes clean suffix writes in parallel with block-exclusive plans. At slot `k` the decoder sees only earlier slots in that block and uses time `4 - k // 8`. The final clean block is appended for accounting even though no scored query sees it. This closes the stream.

## Runner contract

Supply a caller-verified frozen CPU S17 and `chain_dev.mix.Frozen`. Pin the source, profile and input identities in the external runner. The examples use a single CPU thread, inference mode and BF16 autocast with caching disabled.

```python
import torch
import shared_reader as sr

with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
    for route in sr.ROUTES:
        answers = sr.document(model, reader, tokens, annotations, task, seed, route=route)
        captures = sr.single(model, reader, doc, d, j, route=route, n=16384)
        natural = sr.language(model, reader, docs, cap, route=route, suffix=256)
```

`tokens` and `doc` are one-dimensional NumPy clean ID arrays. `annotations` use the aligned linked answer bounds. The task and evidence are used only to score stale answers. `single` uses the six unchanged development layouts. `docs` is a NumPy array of shape `[B,N]`. The language probe scores the last `suffix` tokens of its last `cap` positions. Use a positive suffix aligned to 32 and at least 64 prefix tokens. Account for vocabulary projection memory when choosing B.

For direct tensor use, `Stream(model, reader, route).commit(ids)` appends CPU int64 `[B,N]` complete clean blocks. After at least 64 prefix tokens, `.prepare(seed)` returns one read-only `Ready` per new boundary. `.prepare_suffix(ids)` instead prepares a terminal sequence of `S` blocks. `ready.pair` has shape `[B,S,2]`, `ready.top` has shape `[B,S,4]`, and `ready.work` contains one dictionary per batch row. `ready.generate()` expects a single read-only query and returns native and mixed tuples of full greedy tokens, first logits and first four fully masked logits. `ready.causal(gold)` returns native and mixed NLL arrays, both `[B,S,32]`, with gold aligned to the prepared blocks.

* Each answer extends `chain_dev.generate.score` with `pair` and `work`. `changed_companion` refers to the conditional replacement relative to direct lookup, always zero in the native condition. `use_both` records the ID selector. The `single` result contains `identity` and `scores` keyed by layout.
* Each language row extends `chain_dev.language.score` with `pairs`, `work`, `changed_companion`, `native_nll`, `mixed_nll` and `inactive_nll`. All losses are sums in nats. Divide the first two by the suffix length. The inactive loss covers 28 slots per block, where the mixture is exactly unchanged. `delta` is mixed minus native. Keep row-level pairs, addresses and fingerprints private.
* For active slots the mixed distribution is `(1 - 0.5 M) p + 0.5 a`, where `M` is total addressed mass and `a` sums every occurrence of each source token. The half-strength gate preserves learned abstention. Causal scoring computes the corresponding log change in FP64. Generation uses the unchanged `chain_dev.generate.augmented` projection and reveal logic.

## Work counters

`validate_work(work, route, start=..., stop=..., queries=...)` checks each row separately. Cursors count **tokens**. Work counts begin at the previous scored boundary. Byte fields describe storage at the end of the current boundary.

| Case | Start | Stop | Queries |
|---|---|---|---|
| Linked | Previous cut, initially 0 | Current cut | 1 |
| Single layout | 0 | Length of the actual prefix | 1 |
| Language | 0 | cap | suffix / 32 |

For `Q` blocks each route uses `3Q` K pages, `3Q` V pages and `2Q` copy-ID pages with zero additional pointer lookups. These are logical archive requests. Native `Pages.fetch` may execute masked physical gathers on every chunk. `duplicate_pages` must be zero. `duplicate_ids` sums repeated occurrences beyond the first per token across the two selected pages in each block, before optional masking.

| Per row | Native | Protected |
|---|---:|---:|
| Direct posting slots per query | 62 | 62 |
| Extra bridge posting slots per query | 0 | 30–62 |
| Frequency reads per query | 0 | 0–30 |
| Candidate pages per query | 62 padded lanes | 4–128 staged pages including the final four rerank inputs |
| Persistent posting and frequency arrays | 6 MiB | 8 MiB |
| ID bytes currently used | 4 × stop | 4 × stop |
| Reserved ID payload | 4 × stop | 2 MiB |

Protected indexing delays one page at the initial append. The candidate count can include a repeated ID page between the direct and bridge stages. Each stage is bounded and can involve multiple posting probes. A single protected decision therefore does not imply a single hash probe. Byte totals exclude temporary allocations, Python objects, the common K/V and neural state, model weights and scoring tensors. Counts exclude the paired reveals, diagnostic subtraction check, likelihood evaluation and instrumentation. They are unsuitable as throughput measurements.

## Reproduction

From an integrated checkout with the frozen dependencies available, use the following synthetic tests.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
python -m pytest -q experiments/icml2027/shared_reader/tests
```

Tests use random tiny models, artificial IDs, public synthetic reader weights and constant selector fixtures. The test oracle alone may force the independently reconstructed pair or fetch reference IDs. Checks cover exact FP32/BF16 predictions, linked and single-key controls, normalized full-vocabulary probabilities with repeated IDs, 28 inactive slots, changed future labels, independent batch rows, snapshots across commits, actual lookup and gather calls, storage release, malformed routes and tampered counters. These checks do not measure development results.
