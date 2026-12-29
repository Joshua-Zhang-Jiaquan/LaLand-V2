# LaLand-V2 development evaluation

## Phase A · frozen pilot

Run one frozen pilot checkpoint at a time on a single 8× H100 node. Use the repository root and a private empty output directory. Send launcher logs outside the output directory. Set `DATA` to the existing hl-block200 data root, `CKPT` to a stable checkpoint with its sibling JSON receipt, and `OUT` to a fresh directory. The script never changes the checkpoint.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 \
    --module evaluation.diagnose --checkpoint "$CKPT" --data "$DATA" --out "$OUT" --repeats 2
```

This entry point accepts the original A and B 128-step screens and B continuation from the three audited trainer revisions. It checks the checkpoint digest, embedded metadata, pilot source, configuration, optimizer presence, cursor and data release lineage. Every rank verifies the pinned development panel. No sealed set is loaded. Require `complete.json` and matching digests for both outputs before reporting results. Keep `trials.json` private. It contains synthetic bindings, individual predictions and probe fingerprints. Only `diagnostic.json` contains publishable aggregates.

The first repeat reproduces the historical development probe on 20 English and 20 Chinese documents at 16,384 positions. Repeats draw fresh bindings and reveal orders on those same documents. Each trial compares intact evidence, evidence removed, a later update, and an unrelated binding under the same reveal noise. Unchanged pilot H computes a prefix-only plan. All interventions operate on the subsequent L history read.

| Mode | History available to L |
| --- | --- |
| learned | Most recent page and learned pair, plus corrected background |
| oracle / wrong | Most recent and one common learned page with either the target or a random incorrect page |
| recent3 / recent1 | Most recent three pages or one page |
| shuffle | Learned selection with values rotated by one token across the two distant pages |
| linear_only | All history in the linear background |
| sparse_only | Learned selection with zero background |

Whenever pages change, the script subtracts the new selected writes from the preceding state and recomputes the background count. The shuffle uses the actual original writes for subtraction. With evidence removed, the oracle reads the original location, now filled with unmodified text. Forced reads use known locations for diagnosis only. A change in oracle behavior cannot establish learned retrieval.

The intact targets span four tokens. `nll` is their mean first-pass fully masked cross-entropy in nats, `first_nll` scores the next token, `exact` scores the four-token generated answer after the pilot reveal schedule, and `matches` counts matching tokens out of four. Hits distinguish the four coarse regions, 16-page candidate list, and two selected distant pages. Net exact subtracts removed-evidence exact. Confidence intervals use 10,000 paired bootstrap draws by document within language after averaging repeats. These development results cannot authorize scaling or a long-context claim on their own.

Run the isolated CPU test suite with the same import paths.

```bash
OMP_NUM_THREADS=1 python -m pytest -q experiments/icml2027/evaluation/tests
```

## Matched development scores

`evaluation.development.evaluate(m, root, rank, world, n, retrieve)` returns one shard of the development panel. `aggregate(parts)` verifies every shard and returns a report. `select(a, b)` compares strict causal NLL using a stratified paired document bootstrap. `gate(report, reference)` applies 14/20 region hits and two net exact recoveries independently in English and Chinese. The short-context 2% regression limit applies separately in English, Chinese, math and QA. The short-context check uses causal NLL and, for diffusion, internal masked CE as well. Recent-only, bounded and indexed arms label region coverage induced by the final shortlist separately from explicit coarse top-four lookup.

The 256-document development panel uses 64 equal-length suffixes each for English, Chinese, math and QA. Every score uses the same last 256 tokens of the first 16,384 positions, once with 4,096 positions and once with all 16,384. The model sees the clean earlier blocks via exclusive prefix preparation. Diffusion predicts slot k with only its preceding slots visible at level ceil((32−k)/8). The causal decoder shifts clean labels internally and masks future attention. Perplexity and bits per byte derive from causal NLL only. Byte counts use the pinned ByteLevel tokenizer at `hl-next16/raw/tokenizer.json` beside the pilot data root, counting split UTF-8 bytes exactly and rejecting special tokens. The `denoise` field is null on causal decoders.

At retrieval checkpoints above 16K the same code scores the last 256 positions of 40 constructed streams with a short prefix and the requested context. It reports these separately. The 40 development binding probes retain the historical varying insertion positions. At 524K all of their gaps exceed 262,144. These probes use constructed data and remain distinct from independent locked trials.

## Matched linked-answer diagnostics

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 \
    --module evaluation.score_checkpoint --data "$DATA" --out "$OUT" \
    --checkpoint "$CKPT1" "$CKPT2" --oracle --language
```

The command takes one or more stable checkpoints, processed serially in a single allocation. The frozen pilot receipts, released normalization screen and matching research snapshot are supported from step 128. Use a new private directory. `--oracle` and `--language` are optional. Exclude forced controls for architectures with a disabled sparse path or a bounded eviction control. Each ordinal directory contains `aggregate.json`, private `rows.json` and `complete.json`. Require valid nested completion digests before using the root `index.json`. Keep all case-level data private.

The fixed development slice uses English and Chinese documents 20–35 from the pinned panel. These documents were excluded from the original training inventory and do not overlap the historical binding probe documents 0–19. They are also used by the general language panel. The original linked generator with a new deterministic development seed produces four documents per language and task, 16 queries per document, 512 answers and 1,999 answer tokens. The task types are span lookup, related two-hop lookup, arithmetic and overwritten records. The generator, tokenizer, panel and generated bindings are digest-pinned.

Every query commits only its preceding clean text, including earlier gold answers in that document. A dummy all-mask next block drives the live router. Greedy prediction finishes before teacher forcing reveals any answer tokens. `causal_nll` scores each answer token with only preceding slots visible. `first_nll` scores the first token. `masked_nll` is the internal first-pass masked-block loss for diffusion. Answer NLLs are token weighted. Exact accuracy and first-token scores are query weighted. All measures under `learned` use the live selected pages. Retrieval recall credits the later page for an update, both pages for two-hop and arithmetic, and one page for a span. The optional correct and incorrect forced pairs are secondary controls with recomputed background. They retain a common companion on one-page tasks. Confidence intervals resample whole documents within each language and task for 10,000 paired draws.

The separate `--language` option evaluates the fixed natural 4K and 16K suffix panel. No external suite, independent confirmation set or sealed test data is read by this program.

See the [independent context protocol and metadata-only feasibility audit](LONG_CONTEXT.md).

See the [paired scientific review protocol](DECISIONS.md).

## Single-pass comparator scoring

`evaluation.controls` supplies the development and linked interfaces for independent causal comparators. It uses the same 256-token suffixes and prompt commitments as the experimental arms. The control's shifted hidden state at each position predicts that position's label. CPU tests reconcile the initial token with deployed prediction and compare conditional answer NLL to independent prefix scoring.

Dense GQA, windowed GQA and recurrent linear controls have no page selector. Their routing fields are explicitly null and `region_metric` is `unavailable`. The EN/ZH net recovery and all four short NLL checks still apply. A routed confirmation candidate cannot use this exemption. Sparse and hybrid controls report the route supporting the first predicted token. Their top-four regions are induced by the shortlist and face the same 14/20 development threshold. No oracle answer appears in a deployed control score.

See the [locked export adapter protocol](BENCHMARKS.md).

See the [synchronized serving and memory replay protocol](SERVING.md).

## Optional copy readout

The copy-aware snapshot routes every score through the deployed vocabulary/pointer mixture when `copy_dim` is enabled. Use the same serial launcher with `--oracle --language --head-off` for the matched offline contrast. This snapshot changes the research evaluator identity. Keep existing workers and historical checkpoint snapshots unchanged. On checkpoints with no copy head the launcher marks the ablation unavailable. Independent controls use deployed routing only and must omit `--oracle`.

For each linked query, the active and vocabulary-only branches share the identical prepared plan, bank, route and reveal seed. The same rule applies within the forced correct and wrong controls. Disabling the readout performs no additional lookup. In free generation, earlier predicted differences can change later hidden states. Conditional NLL instead uses identical gold prefixes, making it the direct readout comparison. The language panel scores both heads on the very same hidden tensors. Disabled-minus-live NLL is positive when copying reduces loss. Disabled-minus-live exact accuracy is negative when copying improves generation. Confidence intervals use 10,000 paired document draws.

The CPU regression tests compare complete slot logits to independent next-token calls that extend the prefix by precisely one token at a time, in both decoder modes, on two rows and across a block boundary. They also verify shared routing under ablation, live greedy prediction parity and the number of historical reads. Their synthetic outcomes are implementation checks only.
